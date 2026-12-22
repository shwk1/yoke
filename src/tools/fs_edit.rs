use async_trait::async_trait;
use serde_json::{json, Value};

use crate::tools::{resolve_workspace_path, Tool, ToolError, ToolExecContext};
use crate::types::ToolRisk;

/// Apply an exact text replacement to a file inside the workspace (or create a new file when `old_text` is empty).
pub struct PatchFileTool;

#[async_trait]
impl Tool for PatchFileTool {
    fn name(&self) -> &'static str {
        "patch_file"
    }

    fn description(&self) -> &'static str {
        "Patch an existing file by replacing a unique exact `old_text` match with `new_text`, or create a new file if `old_text` is empty."
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Write
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Workspace-contained file path" },
                "old_text": { "type": "string", "description": "Exact existing text to replace (empty to create new file)" },
                "new_text": { "type": "string", "description": "Replacement or new file content" }
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolExecContext) -> Result<String, ToolError> {
        let path_str = args["path"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidArgs("missing 'path'".into()))?;
        let old_text = args["old_text"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidArgs("missing 'old_text'".into()))?;
        let new_text = args["new_text"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidArgs("missing 'new_text'".into()))?;

        let target = resolve_workspace_path(&ctx.workspace_root, path_str, old_text.is_empty())?;

        if old_text.is_empty() {
            if let Some(parent) = target.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            tokio::fs::write(&target, new_text).await?;
            return Ok(format!("wrote {} bytes to {}", new_text.len(), path_str));
        }

        let current = tokio::fs::read_to_string(&target).await?;
        let matches = current.matches(old_text).count();
        if matches == 0 {
            return Err(ToolError::Execution(format!(
                "old_text not found in '{path_str}'"
            )));
        }
        if matches > 1 {
            return Err(ToolError::Execution(format!(
                "old_text matched {matches} times in '{path_str}'; provide more surrounding context for a unique match"
            )));
        }

        let updated = current.replacen(old_text, new_text, 1);
        tokio::fs::write(&target, &updated).await?;
        Ok(format!(
            "patched '{}' ({} -> {} bytes)",
            path_str,
            current.len(),
            updated.len()
        ))
    }
}
