use std::path::PathBuf;
use serde_json::json;

use yoke::context::{ContextCompactor, TokenEstimator};
use yoke::storage::SqliteStore;
use yoke::types::{CallSource, Message, Role, SessionState, ToolCall, ToolResult};

#[test]
fn test_compactor_level1_collapses_old_tool_outputs() {
    let estimator = TokenEstimator::new();
    let mut compactor = ContextCompactor::new(220);
    compactor.keep_recent = 2;

    let mut msgs = vec![
        Message::new(Role::System, "Eres un asistente."),
        Message::new(Role::User, "Lee el archivo grande."),
        Message::new(Role::Tool, "A".repeat(1200)), // old tool output -> should collapse
        Message::new(Role::Assistant, "Entendido."),
        Message::new(Role::Tool, "B".repeat(200)), // recent -> must remain intact
    ];

    let rep = compactor.compact_deterministic(&mut msgs, &estimator);
    assert_eq!(rep.level, 1);
    assert_eq!(rep.collapsed_tools, 1);
    assert!(msgs[2]
        .content
        .as_deref()
        .unwrap()
        .contains("[output omitido: 1200 bytes]"));
    assert_eq!(msgs[4].content.as_deref().unwrap().len(), 200);
}

#[test]
fn test_compactor_level2_sliding_window_preserves_system_and_first_user() {
    let estimator = TokenEstimator::new();
    let mut compactor = ContextCompactor::new(150);
    compactor.keep_recent = 2;

    let mut msgs = vec![
        Message::new(Role::System, "SYSTEM_PROMPT"),
        Message::new(Role::User, "FIRST_USER_GOAL"),
        Message::new(Role::Assistant, "middle 1 ".repeat(30)),
        Message::new(Role::User, "middle 2 ".repeat(30)),
        Message::new(Role::Assistant, "middle 3 ".repeat(30)),
        Message::new(Role::User, "RECENT_USER"),
        Message::new(Role::Assistant, "RECENT_ASSISTANT"),
    ];

    let rep = compactor.compact_deterministic(&mut msgs, &estimator);
    assert_eq!(rep.level, 2);
    assert!(rep.dropped_messages >= 2);
    assert_eq!(msgs[0].content.as_deref(), Some("SYSTEM_PROMPT"));
    assert_eq!(msgs[1].content.as_deref(), Some("FIRST_USER_GOAL"));
    assert_eq!(
        msgs.last().and_then(|m| m.content.as_deref()),
        Some("RECENT_ASSISTANT")
    );
}

#[test]
fn test_token_estimator_calibrates_from_usage() {
    let mut estimator = TokenEstimator::new();
    let before = estimator.chars_per_token();
    let msgs = vec![Message::new(Role::User, "x".repeat(400))];
    // Server says 400 chars = 160 tokens (2.5 chars/token)
    estimator.calibrate(&msgs, 160);
    assert!(estimator.chars_per_token() < before);
}

#[test]
fn test_sqlite_save_load_list_and_tool_run() {
    let db_path = std::env::temp_dir().join(format!(
        "harness_test_{}.db",
        uuid::Uuid::new_v4().simple()
    ));
    let store = SqliteStore::open(&db_path).unwrap();

    let mut session = SessionState::new(PathBuf::from("/tmp/ws"));
    session.iteration = 2;
    session.total_prompt_tokens = 120;
    session.total_completion_tokens = 45;

    let mut assistant = Message::new(Role::Assistant, "voy a leer");
    assistant.tool_calls.push(ToolCall {
        id: "call_1".into(),
        name: "read_file".into(),
        arguments: json!({ "path": "Cargo.toml" }),
        source: CallSource::Native,
    });
    session.messages.push(Message::new(Role::User, "lee Cargo.toml"));
    session.messages.push(assistant);

    store.save_session(&session).unwrap();
    store
        .record_tool_run(
            &session.session_id,
            &ToolResult {
                tool_call_id: "call_1".into(),
                tool_name: "read_file".into(),
                ok: true,
                output: "[package]".into(),
                truncated: false,
                original_bytes: 9,
                duration_ms: 4,
            },
        )
        .unwrap();

    let loaded = store.load_session(&session.session_id).unwrap().unwrap();
    assert_eq!(loaded.session_id, session.session_id);
    assert_eq!(loaded.iteration, 2);
    assert_eq!(loaded.messages.len(), 2);
    assert_eq!(loaded.messages[1].tool_calls.len(), 1);
    assert_eq!(loaded.messages[1].tool_calls[0].name, "read_file");

    let list = store.list_sessions(10).unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].session_id, session.session_id);
    assert_eq!(list[0].message_count, 2);

    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
    let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
}
