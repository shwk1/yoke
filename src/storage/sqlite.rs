use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension};
use thiserror::Error;

use crate::storage::telemetry::TurnMetric;
use crate::types::{Message, Role, SessionState, SessionStatus, ToolCall, ToolResult};

const INIT_SQL: &str = include_str!("../../migrations/0001_init.sql");

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("I/O error creating DB directory: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("storage lock poisoned")]
    LockPoisoned,
    #[error("limit exceeded: {0}")]
    LimitExceeded(String),
}

#[derive(Debug, Clone)]
pub struct SessionSummary {
    pub session_id: String,
    pub workspace_root: String,
    pub iteration: usize,
    pub message_count: usize,
    pub status: SessionStatus,
    pub updated_at: i64,
}

/// Thread-safe local SQLite store (WAL mode) for sessions, messages, tool traces, and metrics.
pub struct SqliteStore {
    conn: Mutex<Connection>,
}

impl SqliteStore {
    pub fn open(path: &Path) -> Result<Self, StorageError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(path)?;
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON;")?;
        conn.execute_batch(INIT_SQL)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn open_in_memory() -> Result<Self, StorageError> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        conn.execute_batch(INIT_SQL)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// SECURITY: bound the size of a single message/tool-call payload.
    ///
    /// `save_session` rewrites the *entire* message history inside one
    /// transaction on every turn. A model (or a prompt-injected tool result)
    /// can emit an arbitrarily large `content` string; without a cap, one
    /// oversized message makes every subsequent save O(history) in both time
    /// and memory, and the DB file grows without bound — a practical DoS.
    /// The cap is applied on save; oversized payloads are rejected with an
    /// error the agent loop can surface to the model.
    pub const MAX_MESSAGE_BYTES: usize = 4 * 1024 * 1024; // 4 MiB per message

    /// Validate a session state before persisting it.
    fn validate_state(state: &SessionState) -> Result<(), StorageError> {
        if state.messages.len() > 100_000 {
            return Err(StorageError::LimitExceeded(format!(
                "session has {} messages (max 100000)",
                state.messages.len()
            )));
        }
        for (i, msg) in state.messages.iter().enumerate() {
            if let Some(content) = &msg.content {
                if content.len() > Self::MAX_MESSAGE_BYTES {
                    return Err(StorageError::LimitExceeded(format!(
                        "message {i} content is {} bytes (max {})",
                        content.len(),
                        Self::MAX_MESSAGE_BYTES
                    )));
                }
            }
            // Tool-call arguments are model-controlled JSON; cap the serialized size too.
            if !msg.tool_calls.is_empty() {
                let json = serde_json::to_string(&msg.tool_calls)?;
                if json.len() > Self::MAX_MESSAGE_BYTES {
                    return Err(StorageError::LimitExceeded(format!(
                        "message {i} tool_calls payload is {} bytes (max {})",
                        json.len(),
                        Self::MAX_MESSAGE_BYTES
                    )));
                }
            }
        }
        Ok(())
    }

    /// Atomically upsert session metadata and its current message list.
    pub fn save_session(&self, state: &SessionState) -> Result<(), StorageError> {
        Self::validate_state(state)?;
        let mut conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let tx = conn.transaction()?;

        let status_json = serde_json::to_string(&state.status)?;
        let updated_at = now_unix_secs();

        tx.execute(
            "INSERT INTO sessions (
                session_id, workspace_root, iteration, consecutive_parse_errors,
                total_prompt_tokens, total_completion_tokens, status_json, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(session_id) DO UPDATE SET
                workspace_root = excluded.workspace_root,
                iteration = excluded.iteration,
                consecutive_parse_errors = excluded.consecutive_parse_errors,
                total_prompt_tokens = excluded.total_prompt_tokens,
                total_completion_tokens = excluded.total_completion_tokens,
                status_json = excluded.status_json,
                updated_at = excluded.updated_at",
            params![
                state.session_id,
                state.workspace_root.to_string_lossy().as_ref(),
                state.iteration as i64,
                state.consecutive_parse_errors as i64,
                state.total_prompt_tokens as i64,
                state.total_completion_tokens as i64,
                status_json,
                updated_at,
            ],
        )?;

        tx.execute(
            "DELETE FROM messages WHERE session_id = ?1",
            params![state.session_id],
        )?;

        let mut stmt = tx.prepare(
            "INSERT INTO messages (
                session_id, seq, role, content, tool_calls_json, tool_call_id, estimated_tokens, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        )?;

        for (seq, msg) in state.messages.iter().enumerate() {
            let role_str = role_to_str(msg.role);
            let tool_calls_json = serde_json::to_string(&msg.tool_calls)?;
            stmt.execute(params![
                state.session_id,
                seq as i64,
                role_str,
                msg.content.as_deref(),
                tool_calls_json,
                msg.tool_call_id.as_deref(),
                msg.estimated_tokens as i64,
                msg.created_at,
            ])?;
        }
        drop(stmt);

        tx.commit()?;
        Ok(())
    }

    /// Load a previously saved session and its ordered message history.
    pub fn load_session(&self, session_id: &str) -> Result<Option<SessionState>, StorageError> {
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;

        let row = conn
            .query_row(
                "SELECT workspace_root, iteration, consecutive_parse_errors,
                        total_prompt_tokens, total_completion_tokens, status_json
                 FROM sessions WHERE session_id = ?1",
                params![session_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, i64>(3)?,
                        r.get::<_, i64>(4)?,
                        r.get::<_, String>(5)?,
                    ))
                },
            )
            .optional()?;

        let Some((ws, iter, parse_errs, pt, ct, status_json)) = row else {
            return Ok(None);
        };

        let status: SessionStatus = serde_json::from_str(&status_json)?;

        let mut stmt = conn.prepare(
            "SELECT id, role, content, tool_calls_json, tool_call_id, estimated_tokens, created_at
             FROM messages WHERE session_id = ?1 ORDER BY seq ASC",
        )?;

        let rows = stmt.query_map(params![session_id], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, i64>(6)?,
            ))
        })?;

        let mut messages = Vec::new();
        for item in rows {
            let (id, role_str, content, tc_json, tool_call_id, est, created_at) = item?;
            let tool_calls: Vec<ToolCall> = serde_json::from_str(&tc_json)?;
            messages.push(Message {
                id,
                role: str_to_role(&role_str),
                content,
                tool_calls,
                tool_call_id,
                estimated_tokens: est.max(0) as usize,
                created_at,
            });
        }

        Ok(Some(SessionState {
            session_id: session_id.to_string(),
            workspace_root: PathBuf::from(ws),
            messages,
            iteration: iter.max(0) as usize,
            consecutive_parse_errors: parse_errs.max(0) as usize,
            total_prompt_tokens: pt.max(0) as u64,
            total_completion_tokens: ct.max(0) as u64,
            status,
        }))
    }

    /// List recent sessions ordered by `updated_at DESC`.
    pub fn list_sessions(&self, limit: usize) -> Result<Vec<SessionSummary>, StorageError> {
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            "SELECT s.session_id, s.workspace_root, s.iteration, s.status_json, s.updated_at,
                    (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id)
             FROM sessions s
             ORDER BY s.updated_at DESC
             LIMIT ?1",
        )?;

        let rows = stmt.query_map(params![limit as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, i64>(5)?,
            ))
        })?;

        let mut out = Vec::new();
        for row in rows {
            let (session_id, workspace_root, iter, status_json, updated_at, msg_count) = row?;
            let status: SessionStatus = serde_json::from_str(&status_json)?;
            out.push(SessionSummary {
                session_id,
                workspace_root,
                iteration: iter.max(0) as usize,
                message_count: msg_count.max(0) as usize,
                status,
                updated_at,
            });
        }
        Ok(out)
    }

    /// Record an individual tool execution trace for auditing.
    pub fn record_tool_run(
        &self,
        session_id: &str,
        result: &ToolResult,
    ) -> Result<(), StorageError> {
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        conn.execute(
            "INSERT INTO tool_runs (
                session_id, tool_call_id, tool_name, ok, truncated, original_bytes, duration_ms, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                session_id,
                result.tool_call_id,
                result.tool_name,
                if result.ok { 1 } else { 0 },
                if result.truncated { 1 } else { 0 },
                result.original_bytes as i64,
                result.duration_ms as i64,
                now_unix_secs(),
            ],
        )?;
        Ok(())
    }

    /// Persist per-iteration inference telemetry (TTFT, latency, tokens/s, parse errors).
    pub fn record_turn_metric(&self, metric: &TurnMetric) -> Result<(), StorageError> {
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        conn.execute(
            "INSERT INTO turn_metrics (
                session_id, iteration, ttft_ms, total_ms, prompt_tokens,
                completion_tokens, tokens_per_sec, parse_errors, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                metric.session_id,
                metric.iteration as i64,
                metric.ttft_ms as i64,
                metric.total_ms as i64,
                metric.prompt_tokens as i64,
                metric.completion_tokens as i64,
                metric.tokens_per_sec,
                metric.parse_errors as i64,
                now_unix_secs(),
            ],
        )?;
        Ok(())
    }

    /// Query recorded turn metrics for a session ordered by iteration.
    pub fn list_turn_metrics(&self, session_id: &str) -> Result<Vec<TurnMetric>, StorageError> {
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            "SELECT iteration, ttft_ms, total_ms, prompt_tokens, completion_tokens, tokens_per_sec, parse_errors
             FROM turn_metrics WHERE session_id = ?1 ORDER BY id ASC",
        )?;

        let rows = stmt.query_map(params![session_id], |r| {
            Ok(TurnMetric {
                session_id: session_id.to_string(),
                iteration: r.get::<_, i64>(0)?.max(0) as usize,
                ttft_ms: r.get::<_, i64>(1)?.max(0) as u64,
                total_ms: r.get::<_, i64>(2)?.max(0) as u64,
                prompt_tokens: r.get::<_, i64>(3)?.max(0) as u64,
                completion_tokens: r.get::<_, i64>(4)?.max(0) as u64,
                tokens_per_sec: r.get::<_, f64>(5)?,
                parse_errors: r.get::<_, i64>(6)?.max(0) as usize,
            })
        })?;

        let mut out = Vec::new();
        for item in rows {
            out.push(item?);
        }
        Ok(out)
    }
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn role_to_str(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn str_to_role(s: &str) -> Role {
    match s {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        _ => Role::User,
    }
}
