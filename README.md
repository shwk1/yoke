# Yoke

A local AI agent harness for OpenAI-compatible inference servers (such as `llama.cpp`), written in Rust.

## Features

- Terminal UI and plain CLI modes, plus one-shot prompts.
- Workspace tools: `read_file`, `patch_file`, `search_text`, `run_shell`, and `web_search` through SearXNG.
- Permission policy that asks before writing or executing.
- Sessions stored in SQLite and resumable.
- Context compaction and loop detection.

## Run

```bash
cargo run --release
cargo run --release -- --prompt "summarize this repository"
```

| Option | Purpose |
| :--- | :--- |
| `--config <path>` | TOML configuration file |
| `--endpoint <url>` | OpenAI-compatible base URL |
| `--model <name>` | Model name |
| `--max-tokens <n>` | Completion token limit |
| `--prompt <text>` | Run one prompt and exit |
| `--resume <id>` | Resume a saved session |
| `--list-sessions` | List recent sessions |
| `--no-tui` | Plain CLI mode |

## Configuration

Copy `config.example.toml` to `~/.config/yoke/config.toml` and adjust it.

`run_shell` executes commands on your machine. Review each approval request before accepting it.

## Tests

```bash
cargo test
```
