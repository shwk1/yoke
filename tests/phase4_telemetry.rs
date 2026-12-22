use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};

use yoke::config::HarnessConfig;
use yoke::core::{AgentEvent, AgentLoop};
use yoke::llm::LlmClient;
use yoke::storage::SqliteStore;
use yoke::tools::{AutoDenyAll, ToolRegistry};
use yoke::types::SessionState;

#[tokio::test]
async fn test_turn_metrics_persisted_to_sqlite_and_emitted() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        if let Ok((mut socket, _)) = listener.accept().await {
            let mut req_buf = [0u8; 4096];
            let _ = socket.read(&mut req_buf).await;
            let body = concat!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"Hola telemetria\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":10,\"total_tokens\":40}}\n\n",
                "data: [DONE]\n\n"
            );
            let _ = socket.write_all(body.as_bytes()).await;
            let _ = socket.flush().await;
        }
    });

    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let mut cfg = HarnessConfig::default();
    cfg.endpoint = format!("http://{addr}/v1");

    let client = LlmClient::new(&cfg).unwrap();
    let session = SessionState::new(PathBuf::from("."));
    let session_id = session.session_id.clone();

    let mut agent = AgentLoop::with_tools(
        cfg,
        client,
        session,
        ToolRegistry::with_defaults(),
        Arc::new(AutoDenyAll),
    )
    .with_store(Arc::clone(&store));

    let (tx, mut rx) = mpsc::channel(32);
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    agent.run_turn("ping", tx, cancel_rx).await.unwrap();

    let mut saw_metric_event = false;
    while let Some(ev) = rx.recv().await {
        if let AgentEvent::Metrics(m) = ev {
            assert_eq!(m.iteration, 1);
            assert_eq!(m.prompt_tokens, 30);
            assert_eq!(m.completion_tokens, 10);
            assert!(m.tokens_per_sec > 0.0);
            saw_metric_event = true;
        }
    }
    assert!(saw_metric_event);

    let persisted = store.list_turn_metrics(&session_id).unwrap();
    assert_eq!(persisted.len(), 1);
    assert_eq!(persisted[0].prompt_tokens, 30);
    assert_eq!(persisted[0].completion_tokens, 10);
    assert!(persisted[0].total_ms >= 1);
    assert!(persisted[0].tokens_per_sec > 0.0);
}
