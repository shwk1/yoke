use std::path::{Path, PathBuf};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Execution permission policy for registered tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionPolicy {
    /// Automatically execute read-only tools; deny write/exec tools.
    AutoReadOnly,
    /// Automatically execute read-only tools; prompt user for write/exec tools.
    AskWriteExec,
    /// Allow only explicitly listed tool names without prompting.
    Allowlist(Vec<String>),
    /// Allow read-only tools and block all exec tools.
    DenyExec,
}

impl Default for PermissionPolicy {
    fn default() -> Self {
        Self::AskWriteExec
    }
}

/// Declarative configuration for the agent harness.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct HarnessConfig {
    pub endpoint: String,
    pub api_key: Option<String>,
    pub model: String,
    pub temperature: f32,
    pub max_tokens: u32,
    pub ctx_size: usize,
    pub max_iterations: usize,
    pub max_parse_retries: usize,
    pub tool_timeout_secs: u64,
    pub max_tool_output_bytes: usize,
    /// Per-tool output cap overrides, e.g. `{ run_shell = 65536 }`.
    pub tool_output_caps: std::collections::BTreeMap<String, usize>,
    pub policy: PermissionPolicy,
    pub db_path: PathBuf,
    pub searxng_url: String,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:8080/v1".to_string(),
            api_key: None,
            model: "local-model".to_string(),
            temperature: 0.2,
            max_tokens: 8192,
            ctx_size: 32768,
            max_iterations: 50,
            max_parse_retries: 3,
            tool_timeout_secs: 30,
            max_tool_output_bytes: 16_384,
            tool_output_caps: std::collections::BTreeMap::new(),
            policy: PermissionPolicy::default(),
            db_path: PathBuf::from(".yoke/sessions.db"),
            searxng_url: "http://127.0.0.1:8888".to_string(),
        }
    }
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("failed to parse TOML config: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("invalid configuration: {0}")]
    Validation(String),
}

impl HarnessConfig {
    /// Load configuration from an optional TOML file, falling back to defaults if `path` is None,
    /// then apply environment variable overrides and validate.
    pub fn load(path: Option<&Path>) -> Result<Self, ConfigError> {
        let mut cfg = match path {
            Some(p) => {
                let raw = std::fs::read_to_string(p).map_err(|source| ConfigError::Io {
                    path: p.to_path_buf(),
                    source,
                })?;
                toml::from_str::<Self>(&raw)?
            }
            None => Self::default(),
        };

        cfg.apply_env_overrides();
        cfg.validate()?;
        Ok(cfg)
    }

    /// Apply environment overrides (`YOKE_ENDPOINT`, `YOKE_MODEL`, `YOKE_API_KEY`).
    pub fn apply_env_overrides(&mut self) {
        if let Ok(val) = std::env::var("YOKE_ENDPOINT") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                self.endpoint = trimmed.to_string();
            }
        }
        if let Ok(val) = std::env::var("YOKE_MODEL") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                self.model = trimmed.to_string();
            }
        }
        if let Ok(val) = std::env::var("YOKE_API_KEY") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                self.api_key = Some(trimmed.to_string());
            }
        }
        if let Ok(val) = std::env::var("YOKE_SEARXNG_URL") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                self.searxng_url = trimmed.trim_end_matches('/').to_string();
            }
        }
    }

    /// Normalize and validate critical configuration invariants.
    pub fn validate(&mut self) -> Result<(), ConfigError> {
        self.endpoint = self.endpoint.trim_end_matches('/').to_string();
        if self.endpoint.is_empty() {
            return Err(ConfigError::Validation("endpoint cannot be empty".into()));
        }
        if self.model.trim().is_empty() {
            return Err(ConfigError::Validation("model cannot be empty".into()));
        }
        if self.ctx_size == 0 {
            return Err(ConfigError::Validation("ctx_size must be > 0".into()));
        }
        if self.max_iterations == 0 {
            return Err(ConfigError::Validation("max_iterations must be > 0".into()));
        }
        for (name, bytes) in &self.tool_output_caps {
            if !(1024..=131_072).contains(bytes) {
                return Err(ConfigError::Validation(format!(
                    "tool_output_caps['{name}'] must be between 1024 and 131072, got {bytes}"
                )));
            }
        }
        Ok(())
    }
}
