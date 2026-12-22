use async_trait::async_trait;
use serde_json::{json, Value};

use crate::tools::{resolve_workspace_path, Tool, ToolError, ToolExecContext};
use crate::types::ToolRisk;

/// Read a UTF-8 text file inside the workspace with optional 1-based line bounds.
pub struct ReadFileTool;

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &'static str {
        "read_file"
    }

    fn description(&self) -> &'static str {
        "Read a text file within the workspace. Optionally specify 1-based start_line and end_line."
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::ReadOnly
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Relative or workspace-contained path" },
                "start_line": { "type": "integer", "minimum": 1 },
                "end_line": { "type": "integer", "minimum": 1 }
            },
            "required": ["path"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolExecContext) -> Result<String, ToolError> {
        let path_str = args["path"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidArgs("missing 'path'".into()))?;
        let target = resolve_workspace_path(&ctx.workspace_root, path_str, false)?;

        let content = tokio::fs::read_to_string(&target).await?;
        let start_line = args.get("start_line").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
        let end_line = args.get("end_line").and_then(|v| v.as_u64()).map(|v| v as usize);

        let lines: Vec<&str> = content.lines().collect();
        if lines.is_empty() {
            return Ok(String::new());
        }

        let start_idx = start_line.saturating_sub(1).min(lines.len());
        let end_idx = end_line.map(|e| e.min(lines.len())).unwrap_or(lines.len());
        if start_idx >= end_idx {
            return Ok(String::new());
        }

        let numbered = lines[start_idx..end_idx]
            .iter()
            .enumerate()
            .map(|(i, line)| format!("{:>4} | {}", start_idx + i + 1, line))
            .collect::<Vec<_>>()
            .join("\n");

        Ok(numbered)
    }
}
