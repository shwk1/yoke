use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Role of a message in the OpenAI-compatible conversation history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// Origin of a parsed tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CallSource {
    Native,
    RescuedFromContent,
}

/// Structured invocation of a tool requested by the model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
    pub source: CallSource,
}

/// A single turn/entry stored in session history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub id: i64,
    pub role: Role,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    pub estimated_tokens: usize,
    pub created_at: i64,
}

impl Message {
    /// Construct a new text message with an approximate token estimate.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        let text = content.into();
        let estimated_tokens = (text.len() / 4).max(1);
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        Self {
            id: 0,
            role,
            content: Some(text),
            tool_calls: Vec::new(),
            tool_call_id: None,
            estimated_tokens,
            created_at,
        }
    }
}

/// Risk classification governing tool execution approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolRisk {
    ReadOnly,
    Write,
    Exec,
}

/// Standardized output returned by any tool execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    pub tool_call_id: String,
    pub tool_name: String,
    pub ok: bool,
    pub output: String,
    pub truncated: bool,
    pub original_bytes: usize,
    pub duration_ms: u64,
}

/// Lifecycle state of a harness session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionStatus {
    Active,
    WaitingApproval,
    Completed,
    Aborted(String),
}

/// Mutable state for an active or resumable agent session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionState {
    pub session_id: String,
    pub workspace_root: PathBuf,
    pub messages: Vec<Message>,
    pub iteration: usize,
    pub consecutive_parse_errors: usize,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub status: SessionStatus,
}

impl SessionState {
    /// Create a fresh session rooted at `workspace_root`.
    pub fn new(workspace_root: PathBuf) -> Self {
        Self {
            session_id: Uuid::new_v4().to_string(),
            workspace_root,
            messages: Vec::new(),
            iteration: 0,
            consecutive_parse_errors: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            status: SessionStatus::Active,
        }
    }
}
