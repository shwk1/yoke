use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{json, Value};

use crate::tools::{truncate_output, ToolError};
use crate::types::{ToolCall, ToolResult, ToolRisk};

/// Execution context passed to every tool invocation.
#[derive(Debug, Clone)]
pub struct ToolExecContext {
    pub workspace_root: PathBuf,
    pub timeout: Duration,
    pub max_output_bytes: usize,
}

/// Modular tool contract implemented by all built-in and custom tools.
#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn risk(&self) -> ToolRisk;
    fn parameters_schema(&self) -> Value;
    async fn execute(&self, args: Value, ctx: &ToolExecContext) -> Result<String, ToolError>;
}

/// Registry holding all available tools, schema validation, and OpenAI definitions.
#[derive(Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
    /// Per-tool output cap overrides (bytes). Tools listed here use their override
    /// instead of the global `max_output_bytes`, clamped to [1 KiB, 128 KiB].
    output_cap_overrides: BTreeMap<String, usize>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self {
            tools: BTreeMap::new(),
            output_cap_overrides: BTreeMap::new(),
        }
    }

    pub fn with_defaults() -> Self {
        Self::with_searxng("http://127.0.0.1:8888")
    }

    pub fn with_searxng(searxng_url: &str) -> Self {
        let mut reg = Self::new();
        reg.register(Arc::new(crate::tools::ReadFileTool));
        reg.register(Arc::new(crate::tools::PatchFileTool));
        reg.register(Arc::new(crate::tools::SearchTextTool));
        reg.register(Arc::new(crate::tools::RunShellTool));
        if !searxng_url.trim().is_empty() {
            reg.register(Arc::new(crate::tools::WebSearchTool::new(searxng_url)));
        }
        reg
    }

    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        self.tools.insert(tool.name().to_string(), tool);
    }

    /// Override the output cap for a specific tool (e.g. give `run_shell` a larger
    /// budget than read-only tools). Clamped to [1 KiB, 128 KiB].
    pub fn set_output_cap(&mut self, tool_name: &str, bytes: usize) {
        self.output_cap_overrides
            .insert(tool_name.to_string(), bytes.clamp(1024, 128 * 1024));
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    pub fn list_names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    /// Export tool definitions in OpenAI `tools` JSON format.
    pub fn openai_definitions(&self) -> Vec<Value> {
        self.tools
            .values()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name(),
                        "description": t.description(),
                        "parameters": t.parameters_schema(),
                    }
                })
            })
            .collect()
    }

    /// Validate arguments against the tool's JSON Schema before execution.
    pub fn validate_call(&self, call: &ToolCall) -> Result<Arc<dyn Tool>, String> {
        let Some(tool) = self.get(&call.name) else {
            let valid = self.list_names().join(", ");
            return Err(format!(
                "unknown tool '{}'. Available tools: [{}]",
                call.name, valid
            ));
        };

        let schema = tool.parameters_schema();
        let validator = jsonschema::validator_for(&schema)
            .map_err(|e| format!("internal schema error for '{}': {e}", call.name))?;

        let errors: Vec<String> = validator
            .iter_errors(&call.arguments)
            .map(|e| e.to_string())
            .collect();

        if !errors.is_empty() {
            return Err(format!(
                "invalid arguments for tool '{}': {}. Expected schema: {}",
                call.name,
                errors.join("; "),
                schema
            ));
        }

        Ok(tool)
    }

    /// Execute a validated tool and wrap/truncate its output into a `ToolResult`.
    pub async fn execute_tool(
        &self,
        tool: Arc<dyn Tool>,
        call: &ToolCall,
        ctx: &ToolExecContext,
    ) -> ToolResult {
        let start = Instant::now();
        // Per-call output cap override (clamped to [1 KiB, configured max]) so the
        // model can request more output for a specific command without changing config.
        let cap = self
            .output_cap_overrides
            .get(&call.name)
            .copied()
            .unwrap_or(ctx.max_output_bytes);
        match tool.execute(call.arguments.clone(), ctx).await {
            Ok(raw_output) => {
                let (output, truncated, original_bytes) =
                    truncate_output(&raw_output, cap);
                ToolResult {
                    tool_call_id: call.id.clone(),
                    tool_name: call.name.clone(),
                    ok: true,
                    output,
                    truncated,
                    original_bytes,
                    duration_ms: start.elapsed().as_millis() as u64,
                }
            }
            Err(err) => {
                let raw = format!("error: {err}");
                let (output, truncated, original_bytes) =
                    truncate_output(&raw, cap);
                ToolResult {
                    tool_call_id: call.id.clone(),
                    tool_name: call.name.clone(),
                    ok: false,
                    output,
                    truncated,
                    original_bytes,
                    duration_ms: start.elapsed().as_millis() as u64,
                }
            }
        }
    }
}
