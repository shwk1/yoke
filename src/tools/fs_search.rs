use async_trait::async_trait;
use ignore::WalkBuilder;
use serde_json::{json, Value};

use crate::tools::{resolve_workspace_path, Tool, ToolError, ToolExecContext};
use crate::types::ToolRisk;

/// Search for a substring across workspace files while respecting `.gitignore`.
pub struct SearchTextTool;

#[async_trait]
impl Tool for SearchTextTool {
    fn name(&self) -> &'static str {
        "search_text"
    }

    fn description(&self) -> &'static str {
        "Search for plain text across files in the workspace (respects .gitignore)."
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::ReadOnly
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "minLength": 1 },
                "path": { "type": "string", "description": "Optional subdirectory inside workspace" },
                "max_results": { "type": "integer", "minimum": 1, "maximum": 200 }
            },
            "required": ["query"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolExecContext) -> Result<String, ToolError> {
        let query = args["query"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidArgs("missing 'query'".into()))?
            .to_string();
        let sub_path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let max_results = args
            .get("max_results")
            .and_then(|v| v.as_u64())
            .unwrap_or(50) as usize;

        let root = resolve_workspace_path(&ctx.workspace_root, sub_path, false)?;
        let workspace_canon = std::fs::canonicalize(&ctx.workspace_root)?;

        let matches = tokio::task::spawn_blocking(move || -> Vec<String> {
            let mut results = Vec::new();
            let walker = WalkBuilder::new(&root)
                .hidden(true)
                .git_ignore(true)
                .build();

            for entry in walker.flatten() {
                if results.len() >= max_results {
                    break;
                }
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let Ok(content) = std::fs::read_to_string(path) else {
                    continue;
                };
                let rel = path
                    .strip_prefix(&workspace_canon)
                    .unwrap_or(path)
                    .display()
                    .to_string();
                for (idx, line) in content.lines().enumerate() {
                    if line.contains(&query) {
                        results.push(format!("{rel}:{}: {}", idx + 1, line.trim()));
                        if results.len() >= max_results {
                            break;
                        }
                    }
                }
            }
            results
        })
        .await
        .map_err(|e| ToolError::Execution(e.to_string()))?;

        if matches.is_empty() {
            Ok("no matches found".to_string())
        } else {
            Ok(matches.join("\n"))
        }
    }
}
