use crate::context::CompactionReport;
use crate::storage::TurnMetric;
use crate::types::{ToolCall, ToolResult};

/// Typed events emitted by the agent loop toward CLI/TUI and telemetry.
#[derive(Debug, Clone)]
pub enum AgentEvent {
    TokenDelta(String),
    ReasoningDelta(usize),
    ToolCallStarted(ToolCall),
    ToolCallFinished(ToolResult),
    ContextCompacted(CompactionReport),
    Metrics(TurnMetric),
    ParseRetry {
        attempt: usize,
        max_retries: usize,
        error: String,
    },
    LoopDetected(String),
    TurnFinished {
        content: String,
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
    },
    Cancelled,
    Error(String),
}
