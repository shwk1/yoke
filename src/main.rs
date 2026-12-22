use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::Arc;
use clap::Parser;
use tokio::sync::Mutex;

use yoke::config::HarnessConfig;
use yoke::core::AgentLoop;
use yoke::llm::LlmClient;
use yoke::storage::SqliteStore;
use yoke::tools::ToolRegistry;
use yoke::types::{Message, Role, SessionState};
use yoke::ui::cli::{self, CliApprovalHandler};
use yoke::ui::tui::{self, TuiApprovalHandler};

#[derive(Debug, Parser)]
#[command(name = "yoke", about = "Yoke — local AI agent harness (OpenAI-compatible)")]
struct CliArgs {
    /// Path to TOML configuration file
    #[arg(long)]
    config: Option<PathBuf>,

    /// Override OpenAI-compatible base endpoint URL
    #[arg(long)]
    endpoint: Option<String>,

    /// Override model name
    #[arg(long)]
    model: Option<String>,

    /// Override max completion tokens per inference call
    #[arg(long)]
    max_tokens: Option<u32>,

    /// Run a single prompt non-interactively and exit
    #[arg(long)]
    prompt: Option<String>,

    /// Resume a previously saved session by ID
    #[arg(long)]
    resume: Option<String>,

    /// List recent sessions stored in SQLite and exit
    #[arg(long)]
    list_sessions: bool,

    /// Force plain CLI mode without TUI
    #[arg(long)]
    no_tui: bool,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = CliArgs::parse();

    let default_user_cfg = std::env::var_os("HOME")
        .map(PathBuf::from)
        .map(|h| h.join(".config/yoke/config.toml"))
        .filter(|p| p.exists());
    let cfg_path = args.config.as_deref().or(default_user_cfg.as_deref());

    let mut cfg = HarnessConfig::load(cfg_path)?;
    if let Some(ep) = args.endpoint {
        cfg.endpoint = ep;
    }
    let explicit_model = args.model.is_some();
    if let Some(m) = args.model {
        cfg.model = m;
    }
    if let Some(mt) = args.max_tokens {
        cfg.max_tokens = mt;
    }
    cfg.validate()?;

    let store = Arc::new(SqliteStore::open(&cfg.db_path)?);

    if args.list_sessions {
        let sessions = store.list_sessions(20)?;
        if sessions.is_empty() {
            println!("No sessions found in {}", cfg.db_path.display());
        } else {
            for s in sessions {
                println!(
                    "{} | iter={} | msgs={} | status={:?} | ws={}",
                    s.session_id, s.iteration, s.message_count, s.status, s.workspace_root
                );
            }
        }
        return Ok(());
    }

    let session = match args.resume {
        Some(ref id) => match store.load_session(id)? {
            Some(loaded) => {
                eprintln!(
                    "[resumed session {} ({} messages, iter {})]",
                    loaded.session_id,
                    loaded.messages.len(),
                    loaded.iteration
                );
                loaded
            }
            None => {
                return Err(format!("session '{id}' not found in {}", cfg.db_path.display()).into());
            }
        },
        None => {
            let mut s = SessionState::new(std::env::current_dir()?);
            s.messages.push(Message::new(
                Role::System,
                "Eres un agente local ejecutándose en Yoke. Tienes acceso a herramientas del workspace (`read_file`, `patch_file`, `search_text`, `run_shell`) y a `web_search` (SearXNG local, de uso libre y automático en todo momento) para consultar documentación, noticias o datos actualizados siempre que lo necesites.",
            ));
            s
        }
    };

    let mut client = LlmClient::new(&cfg)?;
    if !explicit_model && cfg.model == "local-model" {
        if let Some(detected) = client.detect_first_model().await {
            cfg.model = detected.clone();
            client.set_model(detected);
        }
    }
    let mut registry = ToolRegistry::with_searxng(&cfg.searxng_url);
    for (name, bytes) in &cfg.tool_output_caps {
        registry.set_output_cap(name, *bytes);
    }

    let use_cli = args.prompt.is_some() || args.no_tui || !std::io::stdout().is_terminal();

    if use_cli {
        let mut agent = AgentLoop::with_tools(
            cfg,
            client,
            session,
            registry,
            Arc::new(CliApprovalHandler),
        )
        .with_store(store);

        if let Some(prompt) = args.prompt {
            cli::run_one_shot(&mut agent, &prompt).await?;
        } else {
            cli::run_repl(&mut agent).await?;
        }
    } else {
        let (approval_handler, approval_rx) = TuiApprovalHandler::channel();
        let agent = AgentLoop::with_tools(cfg, client, session, registry, approval_handler)
            .with_store(store);
        tui::run_tui(Arc::new(Mutex::new(agent)), approval_rx).await?;
    }

    Ok(())
}
