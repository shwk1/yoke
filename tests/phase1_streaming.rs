use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};

use yoke::config::{HarnessConfig, PermissionPolicy};
use yoke::core::{AgentEvent, AgentLoop};
use yoke::llm::{LlmClient, LlmError};
use yoke::types::{Role, SessionState};

async fn spawn_mock_sse_server(chunks: Vec<&'static [u8]>, delay_between_ms: u64) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        if let Ok((mut socket, _)) = listener.accept().await {
            let mut req_buf = [0u8; 4096];
            let _ = socket.read(&mut req_buf).await;

            let headers = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            let _ = socket.write_all(headers).await;

            for chunk in chunks {
                if socket.write_all(chunk).await.is_err() {
                    break;
                }
                let _ = socket.flush().await;
                if delay_between_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(delay_between_ms)).await;
                }
            }
        }
    });

    format!("http://{addr}/v1")
}

#[test]
fn test_config_example_loads_and_validates() {
    let cfg = HarnessConfig::load(Some(Path::new("config.example.toml"))).unwrap();
    assert_eq!(cfg.endpoint, "http://127.0.0.1:8080/v1");
    assert_eq!(cfg.model, "local-model");
    assert_eq!(cfg.ctx_size, 32768);
    assert_eq!(cfg.max_tokens, 8192);
    assert_eq!(cfg.max_iterations, 25);
    assert_eq!(cfg.policy, PermissionPolicy::AskWriteExec);
}

#[tokio::test]
async fn test_sse_fragmented_streaming_and_usage() {
    // Split mid-JSON and mid-UTF8 ("¡Hola") across separate TCP writes
    let chunks: Vec<&'static [u8]> = vec![
        b"data: {\"choices\":[{\"delta\":{\"content\":\"\xC2",
        b"\xA1Hola\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\" mundo!\"}}]}\n\n",
        b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":5,\"total_tokens\":17}}\n\n",
        b"data: [DONE]\n\n",
    ];
    let endpoint = spawn_mock_sse_server(chunks, 10).await;

    let mut cfg = HarnessConfig::default();
    cfg.endpoint = endpoint;
    let client = LlmClient::new(&cfg).unwrap();
    let session = SessionState::new(PathBuf::from("."));
    let mut agent = AgentLoop::new(cfg, client, session);

    let (tx, mut rx) = mpsc::channel(32);
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    agent.run_turn("saluda", tx, cancel_rx).await.unwrap();

    let mut streamed = String::new();
    let mut finished = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            AgentEvent::TokenDelta(d) => streamed.push_str(&d),
            AgentEvent::Metrics(_) => {}
            AgentEvent::TurnFinished {
                content,
                prompt_tokens,
                completion_tokens,
            } => {
                assert_eq!(content, "¡Hola mundo!");
                assert_eq!(prompt_tokens, Some(12));
                assert_eq!(completion_tokens, Some(5));
                finished = true;
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    assert!(finished);
    assert_eq!(streamed, "¡Hola mundo!");
    assert_eq!(agent.session.iteration, 1);
    assert_eq!(agent.session.messages.len(), 2);
    assert_eq!(agent.session.messages[0].role, Role::User);
    assert_eq!(agent.session.messages[1].role, Role::Assistant);
    assert_eq!(agent.session.total_prompt_tokens, 12);
    assert_eq!(agent.session.total_completion_tokens, 5);
}

#[tokio::test]
async fn test_sse_stream_cancellation() {
    let chunks: Vec<&'static [u8]> = vec![
        b"data: {\"choices\":[{\"delta\":{\"content\":\"primero\"}}]}\n\n",
        b"data: {\"choices\":[{\"delta\":{\"content\":\"segundo\"}}]}\n\n",
        b"data: [DONE]\n\n",
    ];
    let endpoint = spawn_mock_sse_server(chunks, 5000).await;

    let mut cfg = HarnessConfig::default();
    cfg.endpoint = endpoint;
    let client = LlmClient::new(&cfg).unwrap();
    let session = SessionState::new(PathBuf::from("."));
    let mut agent = AgentLoop::new(cfg, client, session);

    let (tx, mut rx) = mpsc::channel(32);
    let (cancel_tx, cancel_rx) = watch::channel(false);

    let handle = tokio::spawn(async move { agent.run_turn("test cancel", tx, cancel_rx).await });

    // Wait for first delta, then cancel immediately
    match rx.recv().await {
        Some(AgentEvent::TokenDelta(d)) => assert_eq!(d, "primero"),
        other => panic!("expected first TokenDelta, got {other:?}"),
    }
    cancel_tx.send(true).unwrap();

    let res = handle.await.unwrap();
    assert!(matches!(res, Err(LlmError::Cancelled)));

    let mut saw_cancelled = false;
    while let Some(ev) = rx.recv().await {
        if matches!(ev, AgentEvent::Cancelled) {
            saw_cancelled = true;
        }
    }
    assert!(saw_cancelled);
}
