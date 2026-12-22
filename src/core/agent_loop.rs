use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, watch};

use crate::config::HarnessConfig;
use crate::context::{ContextCompactor, TokenEstimator};
use crate::core::events::AgentEvent;
use crate::core::loop_detector::LoopDetector;
use crate::llm::{parse_tool_calls, LlmClient, LlmError};
use crate::storage::{SqliteStore, TurnMetric};
use crate::tools::{ApprovalHandler, AutoDenyAll, PermissionGate, ToolExecContext, ToolRegistry};
use crate::types::{Message, Role, SessionState, SessionStatus, ToolResult};

const DEFAULT_LOOP_THRESHOLD: usize = 3;

/// Core execution loop: prompt -> context compaction -> streaming inference -> hybrid tool parsing ->
/// schema validation -> permission gate -> tool execution -> SQLite checkpoint -> feedback.
pub struct AgentLoop {
    pub config: HarnessConfig,
    pub client: LlmClient,
    pub session: SessionState,
    pub registry: ToolRegistry,
    pub gate: PermissionGate,
    pub loop_detector: LoopDetector,
    pub approval_handler: Arc<dyn ApprovalHandler>,
    pub estimator: TokenEstimator,
    pub compactor: ContextCompactor,
    pub store: Option<Arc<SqliteStore>>,
}

impl AgentLoop {
    /// Construct a Phase 1-compatible loop with no tools registered.
    pub fn new(config: HarnessConfig, client: LlmClient, session: SessionState) -> Self {
        let gate = PermissionGate::new(config.policy.clone());
        let compactor = ContextCompactor::new(config.ctx_size);
        Self {
            config,
            client,
            session,
            registry: ToolRegistry::new(),
            gate,
            loop_detector: LoopDetector::new(DEFAULT_LOOP_THRESHOLD),
            approval_handler: Arc::new(AutoDenyAll),
            estimator: TokenEstimator::new(),
            compactor,
            store: None,
        }
    }

    /// Construct a full tool-enabled loop with registry and approval handler.
    pub fn with_tools(
        config: HarnessConfig,
        client: LlmClient,
        session: SessionState,
        registry: ToolRegistry,
        approval_handler: Arc<dyn ApprovalHandler>,
    ) -> Self {
        let gate = PermissionGate::new(config.policy.clone());
        let compactor = ContextCompactor::new(config.ctx_size);
        Self {
            config,
            client,
            session,
            registry,
            gate,
            loop_detector: LoopDetector::new(DEFAULT_LOOP_THRESHOLD),
            approval_handler,
            estimator: TokenEstimator::new(),
            compactor,
            store: None,
        }
    }

    /// Attach a SQLite store for automatic session checkpointing and tool run auditing.
    pub fn with_store(mut self, store: Arc<SqliteStore>) -> Self {
        self.store = Some(store);
        self
    }

    fn persist_checkpoint(&self) {
        if let Some(store) = &self.store {
            let _ = store.save_session(&self.session);
        }
    }

    /// Execute a user turn through as many tool-calling iterations as needed until
    /// a final assistant answer, hard limit, loop detection, or cancellation.
    pub async fn run_turn(
        &mut self,
        user_input: &str,
        event_tx: mpsc::Sender<AgentEvent>,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<(), LlmError> {
        self.session
            .messages
            .push(Message::new(Role::User, user_input));
        self.session.consecutive_parse_errors = 0;
        self.loop_detector.record_success();

        let tool_defs = self.registry.openai_definitions();
        let exec_ctx = ToolExecContext {
            workspace_root: self.session.workspace_root.clone(),
            timeout: Duration::from_secs(self.config.tool_timeout_secs),
            max_output_bytes: self.config.max_tool_output_bytes,
        };

        let mut turn_iteration: usize = 0;

        loop {
            if turn_iteration >= self.config.max_iterations {
                let msg = format!(
                    "hard per-turn iteration limit reached ({}/{}). The task may need more iterations; raise max_iterations in config.toml or split the request.",
                    turn_iteration, self.config.max_iterations
                );
                self.session.status = SessionStatus::Aborted(msg.clone());
                self.persist_checkpoint();
                let _ = event_tx.send(AgentEvent::Error(msg)).await;
                return Ok(());
            }

            turn_iteration += 1;
            self.session.iteration += 1;

            // Compact context before inference if approaching ctx_size budget.
            let report = self
                .compactor
                .compact_with_llm_fallback(
                    &mut self.session.messages,
                    &self.estimator,
                    &self.client,
                    &mut cancel_rx,
                )
                .await;
            if report.level > 0 {
                let _ = event_tx.send(AgentEvent::ContextCompacted(report)).await;
            }

            let iter_start = Instant::now();
            let mut first_token_ms: Option<u64> = None;

            let result = self
                .client
                .stream_chat(
                    &self.session.messages,
                    &tool_defs,
                    |delta, is_reasoning| {
                        if first_token_ms.is_none() {
                            first_token_ms = Some(iter_start.elapsed().as_millis() as u64);
                        }
                        if is_reasoning {
                            let _ = event_tx.try_send(AgentEvent::ReasoningDelta(delta.len()));
                        } else {
                            let _ = event_tx.try_send(AgentEvent::TokenDelta(delta.to_string()));
                        }
                    },
                    &mut cancel_rx,
                )
                .await;

            let total_ms = iter_start.elapsed().as_millis().max(1) as u64;
            let ttft_ms = first_token_ms.unwrap_or(total_ms);

            let completion = match result {
                Ok(c) => c,
                Err(LlmError::Cancelled) => {
                    self.persist_checkpoint();
                    let _ = event_tx.send(AgentEvent::Cancelled).await;
                    return Err(LlmError::Cancelled);
                }
                Err(err) => {
                    self.persist_checkpoint();
                    let _ = event_tx.send(AgentEvent::Error(err.to_string())).await;
                    return Err(err);
                }
            };

            let (prompt_tokens, completion_tokens) = match completion.usage {
                Some(u) => {
                    self.estimator.calibrate(&self.session.messages, u.prompt_tokens);
                    self.session.total_prompt_tokens += u.prompt_tokens;
                    self.session.total_completion_tokens += u.completion_tokens;
                    (Some(u.prompt_tokens), Some(u.completion_tokens))
                }
                None => (None, None),
            };

            let parsed = parse_tool_calls(&completion.raw_tool_calls, &completion.content);

            let pt = prompt_tokens
                .unwrap_or_else(|| self.estimator.estimate_messages(&self.session.messages) as u64);
            let ct = completion_tokens
                .unwrap_or_else(|| ((completion.content.len() as f32 / 3.8).ceil() as u64).max(1));
            let metric = TurnMetric {
                session_id: self.session.session_id.clone(),
                iteration: turn_iteration,
                ttft_ms,
                total_ms,
                prompt_tokens: pt,
                completion_tokens: ct,
                tokens_per_sec: TurnMetric::compute_tps(ct, total_ms),
                parse_errors: parsed.errors.len(),
            };
            self.persist_checkpoint();
            if let Some(store) = &self.store {
                let _ = store.record_turn_metric(&metric);
            }
            let _ = event_tx.send(AgentEvent::Metrics(metric)).await;

            // Handle malformed tool_call JSON with bounded recovery retries.
            if !parsed.errors.is_empty() && parsed.calls.is_empty() {
                self.session.consecutive_parse_errors += 1;
                let err_summary = parsed.errors.join("; ");
                let _ = event_tx
                    .send(AgentEvent::ParseRetry {
                        attempt: self.session.consecutive_parse_errors,
                        max_retries: self.config.max_parse_retries,
                        error: err_summary.clone(),
                    })
                    .await;

                if self.session.consecutive_parse_errors >= self.config.max_parse_retries {
                    let msg = format!(
                        "aborted turn after {} consecutive tool parse errors: {}",
                        self.session.consecutive_parse_errors, err_summary
                    );
                    self.session.status = SessionStatus::Aborted(msg.clone());
                    let _ = event_tx.send(AgentEvent::Error(msg)).await;
                    return Ok(());
                }

                if !completion.content.is_empty() {
                    self.session
                        .messages
                        .push(Message::new(Role::Assistant, completion.content));
                }
                self.session.messages.push(Message::new(
                    Role::User,
                    format!(
                        "Your previous tool call had invalid JSON: {err_summary}. Please retry with valid JSON matching the tool schema."
                    ),
                ));
                continue;
            }

            // No tool calls -> final assistant text response.
            if parsed.calls.is_empty() {
                self.session.consecutive_parse_errors = 0;
                let mut final_content = completion.content;
                if completion.finish_reason.as_deref() == Some("length") {
                    let notice = "\n\n[aviso: respuesta cortada por límite max_tokens]";
                    final_content.push_str(notice);
                    let _ = event_tx.try_send(AgentEvent::TokenDelta(notice.to_string()));
                }
                self.session
                    .messages
                    .push(Message::new(Role::Assistant, final_content.clone()));
                self.persist_checkpoint();
                let _ = event_tx
                    .send(AgentEvent::TurnFinished {
                        content: final_content,
                        prompt_tokens,
                        completion_tokens,
                    })
                    .await;
                return Ok(());
            }

            // Record assistant message containing the requested tool calls.
            self.session.consecutive_parse_errors = 0;
            let mut assistant_msg = Message::new(Role::Assistant, completion.content);
            assistant_msg.tool_calls = parsed.calls.clone();
            self.session.messages.push(assistant_msg);

            // Execute each tool call sequentially with validation, policy gate, and loop detection.
            for call in parsed.calls {
                let _ = event_tx.send(AgentEvent::ToolCallStarted(call.clone())).await;

                let tool_result = match self.registry.validate_call(&call) {
                    Err(validation_err) => ToolResult {
                        tool_call_id: call.id.clone(),
                        tool_name: call.name.clone(),
                        ok: false,
                        output: validation_err,
                        truncated: false,
                        original_bytes: 0,
                        duration_ms: 0,
                    },
                    Ok(tool) => {
                        let risk = tool.risk();
                        match self
                            .gate
                            .check(&call, risk, self.approval_handler.as_ref())
                            .await
                        {
                            Err(denied_msg) => ToolResult {
                                tool_call_id: call.id.clone(),
                                tool_name: call.name.clone(),
                                ok: false,
                                output: denied_msg,
                                truncated: false,
                                original_bytes: 0,
                                duration_ms: 0,
                            },
                            Ok(()) => self.registry.execute_tool(tool, &call, &exec_ctx).await,
                        }
                    }
                };

                if let Some(store) = &self.store {
                    let _ = store.record_tool_run(&self.session.session_id, &tool_result);
                }

                let mut tool_msg = Message::new(Role::Tool, tool_result.output.clone());
                tool_msg.tool_call_id = Some(call.id.clone());
                self.session.messages.push(tool_msg);
                self.persist_checkpoint();

                let failed = !tool_result.ok;
                let err_text = tool_result.output.clone();
                let _ = event_tx.send(AgentEvent::ToolCallFinished(tool_result)).await;

                if failed {
                    if self
                        .loop_detector
                        .record_failure(&call.name, &call.arguments, &err_text)
                    {
                        let msg = format!(
                            "infinite loop detected: tool '{}' failed {} times identically",
                            call.name,
                            self.loop_detector.consecutive_failures()
                        );
                        self.session.status = SessionStatus::Aborted(msg.clone());
                        let _ = event_tx.send(AgentEvent::LoopDetected(msg)).await;
                        return Ok(());
                    }
                } else {
                    self.loop_detector.record_success();
                }
            }
        }
    }
}
