use std::io;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::Terminal;
use tokio::sync::{mpsc, oneshot, watch, Mutex};

use crate::core::{AgentEvent, AgentLoop};
use crate::tools::{ApprovalDecision, ApprovalHandler};
use crate::types::{ToolCall, ToolRisk};

pub struct PendingApproval {
    pub call: ToolCall,
    pub risk: ToolRisk,
    pub responder: oneshot::Sender<ApprovalDecision>,
}

/// Bridges `PermissionGate` requests from the background agent task to the TUI modal.
pub struct TuiApprovalHandler {
    tx: mpsc::Sender<PendingApproval>,
}

impl TuiApprovalHandler {
    pub fn channel() -> (Arc<Self>, mpsc::Receiver<PendingApproval>) {
        let (tx, rx) = mpsc::channel(8);
        (Arc::new(Self { tx }), rx)
    }
}

#[async_trait]
impl ApprovalHandler for TuiApprovalHandler {
    async fn request_approval(&self, call: &ToolCall, risk: ToolRisk) -> ApprovalDecision {
        let (resp_tx, resp_rx) = oneshot::channel();
        let req = PendingApproval {
            call: call.clone(),
            risk,
            responder: resp_tx,
        };
        if self.tx.send(req).await.is_err() {
            return ApprovalDecision::Deny;
        }
        resp_rx.await.unwrap_or(ApprovalDecision::Deny)
    }
}

struct TuiState {
    transcript: Vec<String>,
    streaming_line: String,
    input: String,
    scroll: u16,
    auto_scroll: bool,
    last_max_scroll: u16,
    busy: bool,
    thinking_chars: usize,
    model: String,
    ctx_size: usize,
    max_iterations: usize,
    iteration: usize,
    last_prompt_tokens: u64,
    last_tps: f64,
    last_ttft_ms: u64,
    pending_approval: Option<PendingApproval>,
}

/// Launch the interactive `ratatui` terminal interface.
pub async fn run_tui(
    agent: Arc<Mutex<AgentLoop>>,
    mut approval_rx: mpsc::Receiver<PendingApproval>,
) -> Result<(), Box<dyn std::error::Error>> {
    let (model, ctx_size, max_iterations, initial_iter) = {
        let guard = agent.lock().await;
        (
            guard.config.model.clone(),
            guard.config.ctx_size,
            guard.config.max_iterations,
            guard.session.iteration,
        )
    };

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = run_tui_loop(
        &mut terminal,
        agent,
        &mut approval_rx,
        TuiState {
            transcript: vec![
                "Yoke TUI — Enter: enviar | Ctrl+C: cancelar/salir | Esc: salir".to_string(),
            ],
            streaming_line: String::new(),
            input: String::new(),
            scroll: 0,
            auto_scroll: true,
            last_max_scroll: 0,
            busy: false,
            thinking_chars: 0,
            model,
            ctx_size,
            max_iterations,
            iteration: initial_iter,
            last_prompt_tokens: 0,
            last_tps: 0.0,
            last_ttft_ms: 0,
            pending_approval: None,
        },
    )
    .await;

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    res
}

async fn run_tui_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    agent: Arc<Mutex<AgentLoop>>,
    approval_rx: &mut mpsc::Receiver<PendingApproval>,
    mut state: TuiState,
) -> Result<(), Box<dyn std::error::Error>> {
    let (event_tx, mut event_rx) = mpsc::channel::<AgentEvent>(256);
    let mut active_cancel: Option<watch::Sender<bool>> = None;

    loop {
        // Drain pending agent events
        while let Ok(ev) = event_rx.try_recv() {
            match ev {
                AgentEvent::TokenDelta(d) => state.streaming_line.push_str(&d),
                AgentEvent::ReasoningDelta(n) => state.thinking_chars += n,
                AgentEvent::ToolCallStarted(c) => {
                    flush_streaming(&mut state);
                    state.thinking_chars = 0;
                    state
                        .transcript
                        .push(format!("[tool -> {} ({:?})]", c.name, c.source));
                }
                AgentEvent::ToolCallFinished(r) => {
                    state.transcript.push(format!(
                        "[tool <- {} ok={} {}ms truncated={}]",
                        r.tool_name, r.ok, r.duration_ms, r.truncated
                    ));
                }
                AgentEvent::ContextCompacted(rep) => {
                    state.transcript.push(format!(
                        "[context compacted L{}: {} -> {} est. tokens]",
                        rep.level, rep.before_tokens, rep.after_tokens
                    ));
                }
                AgentEvent::Metrics(m) => {
                    state.iteration = m.iteration;
                    state.last_prompt_tokens = m.prompt_tokens;
                    state.last_tps = m.tokens_per_sec;
                    state.last_ttft_ms = m.ttft_ms;
                }
                AgentEvent::ParseRetry {
                    attempt,
                    max_retries,
                    error,
                } => {
                    state
                        .transcript
                        .push(format!("[parse retry {attempt}/{max_retries}] {error}"));
                }
                AgentEvent::LoopDetected(msg) => {
                    flush_streaming(&mut state);
                    state.transcript.push(format!("[loop detected] {msg}"));
                    state.busy = false;
                    state.thinking_chars = 0;
                    active_cancel = None;
                }
                AgentEvent::TurnFinished { .. } => {
                    flush_streaming(&mut state);
                    state.busy = false;
                    state.thinking_chars = 0;
                    active_cancel = None;
                }
                AgentEvent::Cancelled => {
                    flush_streaming(&mut state);
                    state.transcript.push("[cancelled]".to_string());
                    state.busy = false;
                    state.thinking_chars = 0;
                    active_cancel = None;
                }
                AgentEvent::Error(err) => {
                    flush_streaming(&mut state);
                    state.transcript.push(format!("[error] {err}"));
                    state.busy = false;
                    state.thinking_chars = 0;
                    active_cancel = None;
                }
            }
        }

        // Check for incoming tool approval requests
        if state.pending_approval.is_none() {
            if let Ok(req) = approval_rx.try_recv() {
                state.pending_approval = Some(req);
            }
        }

        terminal.draw(|f| draw_ui(f, &mut state))?;

        if event::poll(Duration::from_millis(30))? {
            if let Event::Key(key) = event::read()? {
                // Modal intercepts all keys when an approval is pending
                if let Some(req) = state.pending_approval.take() {
                    match key.code {
                        KeyCode::Char('a') | KeyCode::Char('y') => {
                            let _ = req.responder.send(ApprovalDecision::ApproveOnce);
                        }
                        KeyCode::Char('s') => {
                            let _ = req.responder.send(ApprovalDecision::ApproveSession);
                        }
                        KeyCode::Char('d') | KeyCode::Char('n') | KeyCode::Esc => {
                            let _ = req.responder.send(ApprovalDecision::Deny);
                        }
                        _ => {
                            state.pending_approval = Some(req);
                        }
                    }
                    continue;
                }

                if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
                    if let Some(cancel) = &active_cancel {
                        let _ = cancel.send(true);
                    } else {
                        break;
                    }
                    continue;
                }

                match key.code {
                    KeyCode::Esc if !state.busy => break,
                    KeyCode::PageUp => {
                        state.auto_scroll = false;
                        state.scroll = state.scroll.saturating_sub(5);
                    }
                    KeyCode::PageDown => {
                        state.scroll = (state.scroll.saturating_add(5)).min(state.last_max_scroll);
                        if state.scroll >= state.last_max_scroll {
                            state.auto_scroll = true;
                        }
                    }
                    KeyCode::Up if !state.busy => {
                        state.auto_scroll = false;
                        state.scroll = state.scroll.saturating_sub(1);
                    }
                    KeyCode::Down if !state.busy => {
                        state.scroll = (state.scroll.saturating_add(1)).min(state.last_max_scroll);
                        if state.scroll >= state.last_max_scroll {
                            state.auto_scroll = true;
                        }
                    }
                    KeyCode::End => {
                        state.auto_scroll = true;
                        state.scroll = state.last_max_scroll;
                    }
                    KeyCode::Enter if !state.busy => {
                        let prompt = state.input.trim().to_string();
                        state.input.clear();
                        if prompt.is_empty() {
                            continue;
                        }
                        if matches!(prompt.as_str(), "/exit" | "/quit") {
                            break;
                        }
                        state.transcript.push(format!("> {prompt}"));
                        state.auto_scroll = true;
                        state.thinking_chars = 0;
                        state.busy = true;
                        let (cancel_tx, cancel_rx) = watch::channel(false);
                        active_cancel = Some(cancel_tx);

                        let agent_clone = Arc::clone(&agent);
                        let tx_clone = event_tx.clone();
                        tokio::spawn(async move {
                            let mut guard = agent_clone.lock().await;
                            let _ = guard.run_turn(&prompt, tx_clone, cancel_rx).await;
                        });
                    }
                    KeyCode::Backspace if !state.busy => {
                        state.input.pop();
                    }
                    KeyCode::Char(c) if !state.busy => {
                        state.input.push(c);
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(())
}

fn flush_streaming(state: &mut TuiState) {
    if !state.streaming_line.is_empty() {
        let line = std::mem::take(&mut state.streaming_line);
        state.transcript.push(line);
    }
}

fn draw_ui(f: &mut ratatui::Frame<'_>, state: &mut TuiState) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(5),
            Constraint::Length(1),
            Constraint::Length(3),
        ])
        .split(f.area());

    let mut lines: Vec<Line<'_>> = Vec::new();
    for entry in &state.transcript {
        if entry.is_empty() {
            lines.push(Line::from(""));
        } else {
            for sub in entry.split('\n') {
                lines.push(Line::from(sub));
            }
        }
    }
    if !state.streaming_line.is_empty() {
        for sub in state.streaming_line.split('\n') {
            lines.push(Line::from(Span::styled(
                sub,
                Style::default().fg(Color::Cyan),
            )));
        }
    }

    let inner_width = chunks[0].width.saturating_sub(2).max(1) as usize;
    let inner_height = chunks[0].height.saturating_sub(2) as usize;
    let wrapped_lines: usize = lines
        .iter()
        .map(|l| {
            let w = l.width();
            if w == 0 {
                1
            } else {
                w.div_ceil(inner_width)
            }
        })
        .sum();
    let max_scroll = wrapped_lines.saturating_sub(inner_height).min(u16::MAX as usize) as u16;
    state.last_max_scroll = max_scroll;
    if state.auto_scroll {
        state.scroll = max_scroll;
    } else if state.scroll > max_scroll {
        state.scroll = max_scroll;
    }

    let chat = Paragraph::new(lines)
        .block(Block::default().borders(Borders::ALL).title(" Yoke "))
        .wrap(Wrap { trim: false })
        .scroll((state.scroll, 0));
    f.render_widget(chat, chunks[0]);

    let mode_label = if state.pending_approval.is_some() {
        "APPROVAL".to_string()
    } else if state.busy && state.streaming_line.is_empty() && state.thinking_chars > 0 {
        format!("THINKING ({}c)", state.thinking_chars)
    } else if state.busy && state.streaming_line.is_empty() {
        "PREFILL".to_string()
    } else if state.busy {
        "STREAMING".to_string()
    } else {
        "IDLE".to_string()
    };
    let status_text = format!(
        " {} | model={} | ctx={}/{} | {:.1} tok/s | ttft={}ms | iter={}/{}",
        mode_label,
        state.model,
        state.last_prompt_tokens,
        state.ctx_size,
        state.last_tps,
        state.last_ttft_ms,
        state.iteration,
        state.max_iterations
    );
    let status = Paragraph::new(status_text)
        .style(Style::default().bg(Color::DarkGray).fg(Color::White));
    f.render_widget(status, chunks[1]);

    // Wrap the prompt and keep the tail visible so long input never
    // overflows the box (cursor stays at the end of the text).
    let input_inner_w = chunks[2].width.saturating_sub(2).max(1) as usize;
    let input_inner_h = chunks[2].height.saturating_sub(2) as usize;
    let wrapped_count: usize = state
        .input
        .split('\n')
        .map(|sub| {
            let w = sub.chars().count();
            if w == 0 {
                1
            } else {
                w.div_ceil(input_inner_w)
            }
        })
        .sum();
    let input_scroll = wrapped_count.saturating_sub(input_inner_h) as u16;
    let input = Paragraph::new(state.input.as_str())
        .wrap(Wrap { trim: false })
        .scroll((input_scroll, 0))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(if state.busy { " Busy (Ctrl+C to cancel) " } else { " Prompt " }),
        );
    f.render_widget(input, chunks[2]);

    if let Some(req) = &state.pending_approval {
        let area = centered_rect(70, 50, f.area());
        f.render_widget(Clear, area);
        let args_str = serde_json::to_string_pretty(&req.call.arguments).unwrap_or_default();
        let body = format!(
            "Tool: {}  (Risk: {:?})\n\nArguments:\n{}\n\n[a] Aprobar una vez   [s] Siempre en sesión   [d] Denegar",
            req.call.name, req.risk, args_str
        );
        let modal = Paragraph::new(body)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Aprobación Requerida ")
                    .border_style(Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
            )
            .wrap(Wrap { trim: false });
        f.render_widget(modal, area);
    }
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let popup_layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);

    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(popup_layout[1])[1]
}
