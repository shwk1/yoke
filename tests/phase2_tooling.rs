use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};

use yoke::config::{HarnessConfig, PermissionPolicy};
use yoke::core::{AgentEvent, AgentLoop};
use yoke::llm::{parse_tool_calls, LlmClient, RawToolCall};
use yoke::tools::{
    AutoDenyAll, PatchFileTool, PermissionGate, ReadFileTool, RunShellTool, Tool, ToolExecContext,
    ToolRegistry, WebSearchTool,
};
use yoke::types::{CallSource, SessionState, SessionStatus, ToolCall, ToolRisk};

async fn spawn_repeating_sse_server(responses: Vec<String>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        for body in responses {
            if let Ok((mut socket, _)) = listener.accept().await {
                let mut req_buf = [0u8; 8192];
                let _ = socket.read(&mut req_buf).await;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body}"
                );
                let _ = socket.write_all(resp.as_bytes()).await;
                let _ = socket.flush().await;
            }
        }
    });

    format!("http://{addr}/v1")
}

#[test]
fn test_hybrid_tool_parser_repairs_and_rescues() {
    // 1. Native tool call with trailing comma
    let native = vec![RawToolCall {
        id: "call_1".into(),
        name: "read_file".into(),
        arguments_raw: r#"{"path": "Cargo.toml",}"#.into(),
    }];
    let out = parse_tool_calls(&native, "");
    assert!(out.errors.is_empty());
    assert_eq!(out.calls.len(), 1);
    assert_eq!(out.calls[0].source, CallSource::Native);
    assert_eq!(out.calls[0].arguments["path"], "Cargo.toml");

    // 2. Rescued from content <tool_call> tag with trailing comma
    let content = "Voy a leer el archivo.\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"Cargo.toml\",}}\n</tool_call>";
    let out2 = parse_tool_calls(&[], content);
    assert!(out2.errors.is_empty());
    assert_eq!(out2.calls.len(), 1);
    assert_eq!(out2.calls[0].source, CallSource::RescuedFromContent);
    assert_eq!(out2.calls[0].name, "read_file");
    assert_eq!(out2.calls[0].arguments["path"], "Cargo.toml");
}

#[test]
fn test_registry_rejects_unknown_tool_and_invalid_schema() {
    let registry = ToolRegistry::with_defaults();

    let unknown = ToolCall {
        id: "c1".into(),
        name: "bash".into(),
        arguments: json!({}),
        source: CallSource::Native,
    };
    let err = registry.validate_call(&unknown).err().unwrap();
    assert!(err.contains("unknown tool 'bash'"));
    assert!(err.contains("run_shell"));

    let bad_args = ToolCall {
        id: "c2".into(),
        name: "read_file".into(),
        arguments: json!({ "start_line": "not-an-int" }),
        source: CallSource::Native,
    };
    let err2 = registry.validate_call(&bad_args).err().unwrap();
    assert!(err2.contains("invalid arguments"));
}

#[tokio::test]
async fn test_path_traversal_blocked() {
    let ctx = ToolExecContext {
        workspace_root: std::env::current_dir().unwrap(),
        timeout: Duration::from_secs(5),
        max_output_bytes: 4096,
    };

    let read_err = ReadFileTool
        .execute(json!({ "path": "../../../../etc/passwd" }), &ctx)
        .await
        .unwrap_err();
    assert!(read_err.to_string().contains("escapes workspace"));

    let patch_err = PatchFileTool
        .execute(
            json!({ "path": "../outside_harness_test.txt", "old_text": "", "new_text": "x" }),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(patch_err.to_string().contains("escapes workspace"));
}

#[tokio::test]
async fn test_run_shell_timeout_kills_process_group() {
    let ctx = ToolExecContext {
        workspace_root: std::env::current_dir().unwrap(),
        timeout: Duration::from_secs(1),
        max_output_bytes: 4096,
    };

    let start = Instant::now();
    let res = RunShellTool
        .execute(json!({ "command": "sleep 60 & sleep 60", "timeout_secs": 1 }), &ctx)
        .await;
    let elapsed = start.elapsed();

    assert!(res.is_err());
    assert!(res.unwrap_err().to_string().contains("timed out"));
    assert!(
        elapsed < Duration::from_secs(4),
        "timeout cleanup took too long: {elapsed:?}"
    );
}

#[tokio::test]
async fn test_loop_detector_aborts_on_third_identical_failure() {
    let sse_unknown_tool = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"ls\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();

    let endpoint = spawn_repeating_sse_server(vec![
        sse_unknown_tool.clone(),
        sse_unknown_tool.clone(),
        sse_unknown_tool,
    ])
    .await;

    let mut cfg = HarnessConfig::default();
    cfg.endpoint = endpoint;
    let client = LlmClient::new(&cfg).unwrap();
    let session = SessionState::new(PathBuf::from("."));
    let mut agent = AgentLoop::with_tools(
        cfg,
        client,
        session,
        ToolRegistry::with_defaults(),
        Arc::new(AutoDenyAll),
    );

    let (tx, mut rx) = mpsc::channel(64);
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    agent.run_turn("run ls", tx, cancel_rx).await.unwrap();

    let mut saw_loop = false;
    while let Some(ev) = rx.recv().await {
        if matches!(ev, AgentEvent::LoopDetected(_)) {
            saw_loop = true;
        }
    }

    assert!(saw_loop);
    assert!(matches!(agent.session.status, SessionStatus::Aborted(_)));
}

#[tokio::test]
async fn test_parse_retry_aborts_at_max_parse_retries() {
    let sse_broken_json = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    )
    .to_string();

    let endpoint = spawn_repeating_sse_server(vec![
        sse_broken_json.clone(),
        sse_broken_json.clone(),
        sse_broken_json,
    ])
    .await;

    let mut cfg = HarnessConfig::default();
    cfg.endpoint = endpoint;
    cfg.max_parse_retries = 3;
    let client = LlmClient::new(&cfg).unwrap();
    let session = SessionState::new(PathBuf::from("."));
    let mut agent = AgentLoop::with_tools(
        cfg,
        client,
        session,
        ToolRegistry::with_defaults(),
        Arc::new(AutoDenyAll),
    );

    let (tx, mut rx) = mpsc::channel(64);
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    agent.run_turn("read cargo", tx, cancel_rx).await.unwrap();

    let mut retries = 0;
    let mut saw_error = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            AgentEvent::ParseRetry { .. } => retries += 1,
            AgentEvent::Error(e) if e.contains("consecutive tool parse errors") => saw_error = true,
            _ => {}
        }
    }

    assert_eq!(retries, 3);
    assert!(saw_error);
    assert!(matches!(agent.session.status, SessionStatus::Aborted(_)));
}

#[tokio::test]
async fn test_permission_gate_auto_readonly_and_denies_exec() {
    let mut gate = PermissionGate::new(PermissionPolicy::AskWriteExec);
    let read_call = ToolCall {
        id: "r1".into(),
        name: "read_file".into(),
        arguments: json!({ "path": "Cargo.toml" }),
        source: CallSource::Native,
    };
    let exec_call = ToolCall {
        id: "e1".into(),
        name: "run_shell".into(),
        arguments: json!({ "command": "echo hi" }),
        source: CallSource::Native,
    };

    assert!(gate.check(&read_call, ToolRisk::ReadOnly, &AutoDenyAll).await.is_ok());
    let deny = gate.check(&exec_call, ToolRisk::Exec, &AutoDenyAll).await;
    assert!(deny.is_err());
    assert!(deny.unwrap_err().contains("user denied"));
}

#[tokio::test]
async fn test_web_search_tool_parses_searxng_and_is_readonly() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        if let Ok((mut socket, _)) = listener.accept().await {
            let mut req_buf = [0u8; 4096];
            let _ = socket.read(&mut req_buf).await;
            let body = r#"{"results":[{"title":"Rust Lang","url":"https://www.rust-lang.org","content":"Systems programming language"}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = socket.write_all(resp.as_bytes()).await;
            let _ = socket.flush().await;
        }
    });

    let tool = WebSearchTool::new(format!("http://{addr}"));
    assert_eq!(tool.risk(), ToolRisk::ReadOnly);

    let ctx = ToolExecContext {
        workspace_root: std::env::current_dir().unwrap(),
        timeout: Duration::from_secs(5),
        max_output_bytes: 4096,
    };
    let out = tool
        .execute(json!({ "query": "rust", "max_results": 3 }), &ctx)
        .await
        .unwrap();
    assert!(out.contains("Rust Lang"));
    assert!(out.contains("https://www.rust-lang.org"));
}
