use std::collections::BTreeMap;
use std::time::Duration;
use futures_util::StreamExt;
use serde::Serialize;
use serde_json::Value;
use thiserror::Error;
use tokio::sync::watch;

use crate::config::HarnessConfig;
use crate::llm::sse::{SseEvent, SseParseError, SseParser, TokenUsage};
use crate::llm::tool_parser::RawToolCall;
use crate::types::{Message, Role};

const CONNECT_TIMEOUT_SECS: u64 = 5;
const CHUNK_IDLE_TIMEOUT_SECS: u64 = 300;

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("HTTP request failed: {0}")]
    Request(#[from] reqwest::Error),
    #[error("server returned HTTP {status}: {body}")]
    HttpStatus { status: u16, body: String },
    #[error("SSE stream idle timeout after {0}s")]
    StreamTimeout(u64),
    #[error("SSE parse error: {0}")]
    Sse(#[from] SseParseError),
    #[error("request cancelled")]
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct StreamCompletion {
    pub content: String,
    pub raw_tool_calls: Vec<RawToolCall>,
    pub finish_reason: Option<String>,
    pub usage: Option<TokenUsage>,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    temperature: f32,
    max_tokens: u32,
    stream: bool,
    stream_options: StreamOptions,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<Value>,
}

#[derive(Serialize)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Serialize)]
struct WireMessage<'a> {
    role: Role,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<WireToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
}

#[derive(Serialize)]
struct WireToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: WireFunction,
}

#[derive(Serialize)]
struct WireFunction {
    name: String,
    arguments: String,
}

/// HTTP streaming client for OpenAI-compatible local inference servers (`llama.cpp`, Ollama).
#[derive(Debug, Clone)]
pub struct LlmClient {
    http: reqwest::Client,
    endpoint: String,
    api_key: Option<String>,
    model: String,
    temperature: f32,
    max_tokens: u32,
}

impl LlmClient {
    pub fn new(config: &HarnessConfig) -> Result<Self, LlmError> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(CONNECT_TIMEOUT_SECS))
            .build()?;

        Ok(Self {
            http,
            endpoint: config.endpoint.clone(),
            api_key: config.api_key.clone(),
            model: config.model.clone(),
            temperature: config.temperature,
            max_tokens: config.max_tokens,
        })
    }

    pub fn set_model(&mut self, model: String) {
        self.model = model;
    }

    /// Query `{endpoint}/models` (best-effort, 2s timeout) to auto-detect the active model
    /// loaded by a local server such as `llama-server` (launched via HELM) or Ollama.
    pub async fn detect_first_model(&self) -> Option<String> {
        let url = format!("{}/models", self.endpoint);
        let mut req = self.http.get(&url).timeout(Duration::from_secs(2));
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let json: Value = resp.json().await.ok()?;
        json.get("data")?
            .as_array()?
            .first()?
            .get("id")?
            .as_str()
            .map(|s| s.to_string())
    }

    /// Stream a chat completion with optional OpenAI tool definitions.
    /// `on_delta(text, is_reasoning)` is invoked for both content and `reasoning_content` deltas.
    pub async fn stream_chat<F>(
        &self,
        messages: &[Message],
        tools: &[Value],
        mut on_delta: F,
        cancel_rx: &mut watch::Receiver<bool>,
    ) -> Result<StreamCompletion, LlmError>
    where
        F: FnMut(&str, bool),
    {
        if *cancel_rx.borrow() {
            return Err(LlmError::Cancelled);
        }

        let wire_messages: Vec<WireMessage<'_>> = messages
            .iter()
            .map(|m| WireMessage {
                role: m.role,
                content: m.content.as_deref(),
                tool_calls: m
                    .tool_calls
                    .iter()
                    .map(|tc| WireToolCall {
                        id: tc.id.clone(),
                        kind: "function",
                        function: WireFunction {
                            name: tc.name.clone(),
                            arguments: tc.arguments.to_string(),
                        },
                    })
                    .collect(),
                tool_call_id: m.tool_call_id.as_deref(),
            })
            .collect();

        let body = ChatRequest {
            model: &self.model,
            messages: wire_messages,
            temperature: self.temperature,
            max_tokens: self.max_tokens,
            stream: true,
            stream_options: StreamOptions {
                include_usage: true,
            },
            tools: tools.to_vec(),
        };

        let url = format!("{}/chat/completions", self.endpoint);
        let mut req = self.http.post(&url).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let response = tokio::select! {
            res = req.send() => res?,
            _ = wait_cancel(cancel_rx) => return Err(LlmError::Cancelled),
        };

        let status = response.status();
        if !status.is_success() {
            let err_body = response.text().await.unwrap_or_default();
            return Err(LlmError::HttpStatus {
                status: status.as_u16(),
                body: err_body,
            });
        }

        let mut stream = response.bytes_stream();
        let mut parser = SseParser::new();
        let mut full_content = String::new();
        let mut assembled_tools: BTreeMap<usize, RawToolCall> = BTreeMap::new();
        let mut finish_reason = None;
        let mut usage = None;
        let mut done = false;

        while !done {
            let next_chunk = tokio::select! {
                res = tokio::time::timeout(Duration::from_secs(CHUNK_IDLE_TIMEOUT_SECS), stream.next()) => {
                    match res {
                        Ok(item) => item,
                        Err(_) => return Err(LlmError::StreamTimeout(CHUNK_IDLE_TIMEOUT_SECS)),
                    }
                }
                _ = wait_cancel(cancel_rx) => {
                    return Err(LlmError::Cancelled);
                }
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };
            let bytes = chunk_res?;
            let events = parser.feed(&bytes)?;
            for ev in events {
                match ev {
                    SseEvent::ContentDelta(delta) => {
                        on_delta(&delta, false);
                        full_content.push_str(&delta);
                    }
                    SseEvent::ReasoningDelta(delta) => {
                        on_delta(&delta, true);
                    }
                    SseEvent::ToolCallDelta(td) => {
                        let entry = assembled_tools.entry(td.index).or_default();
                        if let Some(id) = td.id {
                            if !id.is_empty() {
                                entry.id = id;
                            }
                        }
                        if let Some(name) = td.name {
                            entry.name.push_str(&name);
                        }
                        if let Some(args) = td.arguments_chunk {
                            entry.arguments_raw.push_str(&args);
                        }
                    }
                    SseEvent::FinishReason(r) => finish_reason = Some(r),
                    SseEvent::Usage(u) => usage = Some(u),
                    SseEvent::Done => {
                        done = true;
                        break;
                    }
                }
            }
        }

        for ev in parser.finish()? {
            match ev {
                SseEvent::ContentDelta(delta) => {
                    on_delta(&delta, false);
                    full_content.push_str(&delta);
                }
                SseEvent::ReasoningDelta(delta) => {
                    on_delta(&delta, true);
                }
                SseEvent::ToolCallDelta(td) => {
                    let entry = assembled_tools.entry(td.index).or_default();
                    if let Some(id) = td.id {
                        if !id.is_empty() {
                            entry.id = id;
                        }
                    }
                    if let Some(name) = td.name {
                        entry.name.push_str(&name);
                    }
                    if let Some(args) = td.arguments_chunk {
                        entry.arguments_raw.push_str(&args);
                    }
                }
                SseEvent::FinishReason(r) => finish_reason = Some(r),
                SseEvent::Usage(u) => usage = Some(u),
                SseEvent::Done => {}
            }
        }

        Ok(StreamCompletion {
            content: full_content,
            raw_tool_calls: assembled_tools.into_values().collect(),
            finish_reason,
            usage,
        })
    }
}

async fn wait_cancel(cancel_rx: &mut watch::Receiver<bool>) {
    loop {
        if *cancel_rx.borrow() {
            return;
        }
        if cancel_rx.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}
