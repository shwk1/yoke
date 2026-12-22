use tokio::sync::watch;

use crate::context::TokenEstimator;
use crate::llm::LlmClient;
use crate::types::{Message, Role};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactionReport {
    /// 0 = no compaction, 1 = old tool outputs collapsed, 2 = sliding window, 3 = LLM summary fallback
    pub level: u8,
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub collapsed_tools: usize,
    pub dropped_messages: usize,
}

/// Deterministic-first context compactor with optional LLM summary fallback.
#[derive(Debug, Clone)]
pub struct ContextCompactor {
    pub ctx_size: usize,
    pub trigger_ratio: f32,
    pub keep_recent: usize,
}

impl ContextCompactor {
    pub fn new(ctx_size: usize) -> Self {
        Self {
            ctx_size,
            trigger_ratio: 0.80,
            keep_recent: 6,
        }
    }

    pub fn token_budget(&self) -> usize {
        ((self.ctx_size as f32) * self.trigger_ratio) as usize
    }

    /// Run Level 1 (collapse old tool outputs) and Level 2 (sliding window preserving
    /// system prompt + first user prompt + recent turns).
    pub fn compact_deterministic(
        &self,
        messages: &mut Vec<Message>,
        estimator: &TokenEstimator,
    ) -> CompactionReport {
        let budget = self.token_budget();
        let before_tokens = estimator.estimate_messages(messages);

        let mut report = CompactionReport {
            level: 0,
            before_tokens,
            after_tokens: before_tokens,
            collapsed_tools: 0,
            dropped_messages: 0,
        };

        if before_tokens <= budget {
            return report;
        }

        // Level 1: Collapse old Role::Tool outputs outside the recent window.
        let recent_start = messages.len().saturating_sub(self.keep_recent);
        for msg in &mut messages[..recent_start] {
            if msg.role == Role::Tool {
                if let Some(content) = &msg.content {
                    if content.len() > 120 {
                        let orig = content.len();
                        msg.content = Some(format!("[output omitido: {orig} bytes]"));
                        msg.estimated_tokens = estimator.estimate_message(msg);
                        report.collapsed_tools += 1;
                    }
                }
            }
        }

        let after_l1 = estimator.estimate_messages(messages);
        if report.collapsed_tools > 0 {
            report.level = 1;
            report.after_tokens = after_l1;
        }
        if after_l1 <= budget {
            return report;
        }

        // Level 2: Sliding window preserving leading System messages, first User message, and recent tail.
        let mut keep_indices = Vec::new();
        let mut first_user_kept = false;
        for (idx, msg) in messages.iter().enumerate() {
            if msg.role == Role::System {
                keep_indices.push(idx);
            } else if msg.role == Role::User && !first_user_kept {
                keep_indices.push(idx);
                first_user_kept = true;
            }
        }

        let tail_start = messages.len().saturating_sub(self.keep_recent);
        for idx in tail_start..messages.len() {
            if !keep_indices.contains(&idx) {
                keep_indices.push(idx);
            }
        }
        keep_indices.sort_unstable();

        if keep_indices.len() < messages.len() {
            let dropped = messages.len() - keep_indices.len();
            let mut compacted = Vec::with_capacity(keep_indices.len() + 1);
            let mut inserted_marker = false;
            let mut prev_idx: Option<usize> = None;

            for idx in keep_indices {
                if let Some(prev) = prev_idx {
                    if idx > prev + 1 && !inserted_marker {
                        let mut marker = Message::new(
                            Role::System,
                            format!(
                                "[... {dropped} mensajes intermedios omitidos por límite de contexto ...]"
                            ),
                        );
                        marker.estimated_tokens = estimator.estimate_message(&marker);
                        compacted.push(marker);
                        inserted_marker = true;
                    }
                }
                compacted.push(messages[idx].clone());
                prev_idx = Some(idx);
            }

            *messages = compacted;
            report.level = 2;
            report.dropped_messages = dropped;
            report.after_tokens = estimator.estimate_messages(messages);
        }

        report
    }

    /// Run deterministic compaction first; only if still over budget, request a short
    /// summary from the local LLM (Level 3 fallback).
    pub async fn compact_with_llm_fallback(
        &self,
        messages: &mut Vec<Message>,
        estimator: &TokenEstimator,
        client: &LlmClient,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> CompactionReport {
        let mut report = self.compact_deterministic(messages, estimator);
        let budget = self.token_budget();
        if report.after_tokens <= budget || messages.len() <= 3 {
            return report;
        }

        let summary_prompt = vec![
            Message::new(
                Role::System,
                "Resume brevemente en máximo 6 viñetas los hechos, archivos y decisiones clave de esta conversación.",
            ),
            Message::new(
                Role::User,
                messages
                    .iter()
                    .filter_map(|m| m.content.as_deref())
                    .collect::<Vec<_>>()
                    .join("\n---\n"),
            ),
        ];

        if let Ok(comp) = client
            .stream_chat(&summary_prompt, &[], |_, _| {}, cancel_rx)
            .await
        {
            if !comp.content.trim().is_empty() {
                let mut rebuilt = Vec::new();
                if let Some(first_sys) = messages.iter().find(|m| m.role == Role::System) {
                    rebuilt.push(first_sys.clone());
                }
                let mut summary_msg = Message::new(
                    Role::System,
                    format!("[Resumen de contexto previo]\n{}", comp.content.trim()),
                );
                summary_msg.estimated_tokens = estimator.estimate_message(&summary_msg);
                rebuilt.push(summary_msg);

                let tail_start = messages.len().saturating_sub(2);
                rebuilt.extend_from_slice(&messages[tail_start..]);

                *messages = rebuilt;
                report.level = 3;
                report.after_tokens = estimator.estimate_messages(messages);
            }
        }

        report
    }
}
