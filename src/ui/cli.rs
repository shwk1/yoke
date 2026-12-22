use std::io::{self, Write};
use async_trait::async_trait;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::{mpsc, watch};

use crate::core::{AgentEvent, AgentLoop};
use crate::tools::{ApprovalDecision, ApprovalHandler};
use crate::types::{ToolCall, ToolRisk};

/// Interactive terminal approval prompt for `Write` and `Exec` tools.
pub struct CliApprovalHandler;

#[async_trait]
impl ApprovalHandler for CliApprovalHandler {
    async fn request_approval(&self, call: &ToolCall, risk: ToolRisk) -> ApprovalDecision {
        let call_name = call.name.clone();
        let args_pretty = serde_json::to_string_pretty(&call.arguments).unwrap_or_default();

        tokio::task::spawn_blocking(move || {
            eprintln!("\n[approval required] tool='{call_name}' risk={risk:?}");
            eprintln!("arguments:\n{args_pretty}");
            eprint!("Approve? [a]pprove once / [s]ession approve / [d]eny (default: d): ");
            let _ = io::stderr().flush();

            let mut line = String::new();
            if io::stdin().read_line(&mut line).is_err() {
                return ApprovalDecision::Deny;
            }
            match line.trim().to_ascii_lowercase().as_str() {
                "a" | "y" | "yes" => ApprovalDecision::ApproveOnce,
                "s" | "session" => ApprovalDecision::ApproveSession,
                _ => ApprovalDecision::Deny,
            }
        })
        .await
        .unwrap_or(ApprovalDecision::Deny)
    }
}

/// Execute a single prompt and stream the response to stdout.
pub async fn run_one_shot(
    agent: &mut AgentLoop,
    prompt: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    execute_turn_with_ctrl_c(agent, prompt).await;
    Ok(())
}

/// Interactive terminal REPL supporting `/exit`, `/quit`, EOF, and Ctrl+C turn cancellation.
pub async fn run_repl(agent: &mut AgentLoop) -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "Yoke (model: {}, endpoint: {}, tools: {:?}) — type /exit to quit.",
        agent.config.model,
        agent.config.endpoint,
        agent.registry.list_names()
    );

    let stdin = tokio::io::stdin();
    let mut lines = BufReader::new(stdin).lines();

    loop {
        print!("\n> ");
        io::stdout().flush()?;

        let line = tokio::select! {
            res = lines.next_line() => match res? {
                Some(l) => l,
                None => break,
            },
            _ = tokio::signal::ctrl_c() => {
                println!("\nExiting.");
                break;
            }
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/exit" | "/quit") {
            break;
        }

        execute_turn_with_ctrl_c(agent, trimmed).await;
    }

    Ok(())
}

async fn execute_turn_with_ctrl_c(agent: &mut AgentLoop, prompt: &str) {
    let (event_tx, mut event_rx) = mpsc::channel::<AgentEvent>(256);
    let (cancel_tx, cancel_rx) = watch::channel(false);

    let printer = tokio::spawn(async move {
        let mut stdout = io::stdout();
        while let Some(ev) = event_rx.recv().await {
            match ev {
                AgentEvent::TokenDelta(delta) => {
                    let _ = stdout.write_all(delta.as_bytes());
                    let _ = stdout.flush();
                }
                AgentEvent::ReasoningDelta(_) => {}
                AgentEvent::ToolCallStarted(call) => {
                    eprintln!("\n[tool -> {} ({:?})]", call.name, call.source);
                }
                AgentEvent::ToolCallFinished(res) => {
                    eprintln!(
                        "[tool <- {} ok={} {}ms truncated={}]",
                        res.tool_name, res.ok, res.duration_ms, res.truncated
                    );
                }
                AgentEvent::ContextCompacted(rep) => {
                    eprintln!(
                        "\n[context compacted L{}: {} -> {} est. tokens]",
                        rep.level, rep.before_tokens, rep.after_tokens
                    );
                }
                AgentEvent::Metrics(m) => {
                    eprintln!(
                        "[metrics iter={} ttft={}ms total={}ms {:.1} tok/s]",
                        m.iteration, m.ttft_ms, m.total_ms, m.tokens_per_sec
                    );
                }
                AgentEvent::ParseRetry {
                    attempt,
                    max_retries,
                    error,
                } => {
                    eprintln!("\n[parse retry {attempt}/{max_retries}] {error}");
                }
                AgentEvent::LoopDetected(msg) => {
                    eprintln!("\n[loop detected] {msg}");
                }
                AgentEvent::TurnFinished {
                    prompt_tokens,
                    completion_tokens,
                    ..
                } => {
                    println!();
                    if let (Some(pt), Some(ct)) = (prompt_tokens, completion_tokens) {
                        eprintln!("[tokens: prompt={pt}, completion={ct}]");
                    }
                }
                AgentEvent::Cancelled => {
                    println!("\n[cancelled]");
                }
                AgentEvent::Error(err) => {
                    eprintln!("\n[error] {err}");
                }
            }
        }
    });

    let turn_fut = agent.run_turn(prompt, event_tx, cancel_rx);
    tokio::pin!(turn_fut);

    let mut cancelled = false;
    loop {
        tokio::select! {
            _res = &mut turn_fut => break,
            _ = tokio::signal::ctrl_c(), if !cancelled => {
                cancelled = true;
                let _ = cancel_tx.send(true);
            }
        }
    }

    let _ = printer.await;
}
