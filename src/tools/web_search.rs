use std::time::Duration;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tools::{Tool, ToolError, ToolExecContext};
use crate::types::ToolRisk;

/// Local SearXNG web search tool (`ReadOnly` -> runs automatically without prompting).
pub struct WebSearchTool {
    base_url: String,
    http: reqwest::Client,
}

impl WebSearchTool {
    pub fn new(base_url: impl Into<String>) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            http,
        }
    }
}

#[derive(Debug, Deserialize)]
struct SearxResponse {
    #[serde(default)]
    results: Vec<SearxResult>,
}

#[derive(Debug, Deserialize)]
struct SearxResult {
    #[serde(default)]
    title: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    content: String,
}

#[async_trait]
impl Tool for WebSearchTool {
    fn name(&self) -> &'static str {
        "web_search"
    }

    fn description(&self) -> &'static str {
        "Search the web via local SearXNG for up-to-date information, docs, news, or facts. Read-only and always available."
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::ReadOnly
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "minLength": 1, "description": "Search query" },
                "categories": { "type": "string", "description": "Optional SearXNG category (e.g. general, it, science, news)" },
                "max_results": { "type": "integer", "minimum": 1, "maximum": 20 }
            },
            "required": ["query"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolExecContext) -> Result<String, ToolError> {
        let query = args["query"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidArgs("missing 'query'".into()))?;
        let categories = args.get("categories").and_then(|v| v.as_str());
        let max_results = args
            .get("max_results")
            .and_then(|v| v.as_u64())
            .unwrap_or(8) as usize;

        let url = format!("{}/search", self.base_url);
        let mut params = vec![("q", query), ("format", "json")];
        if let Some(cat) = categories {
            if !cat.trim().is_empty() {
                params.push(("categories", cat));
            }
        }

        let resp = self
            .http
            .get(&url)
            .query(&params)
            .timeout(ctx.timeout.min(Duration::from_secs(15)))
            .send()
            .await
            .map_err(|e| {
                ToolError::Execution(format!("SearXNG unreachable at {}: {e}", self.base_url))
            })?;

        if !resp.status().is_success() {
            return Err(ToolError::Execution(format!(
                "SearXNG returned HTTP {}",
                resp.status().as_u16()
            )));
        }

        let data: SearxResponse = resp
            .json()
            .await
            .map_err(|e| ToolError::Execution(format!("invalid SearXNG JSON response: {e}")))?;

        if data.results.is_empty() {
            return Ok("no search results found".to_string());
        }

        let formatted = data
            .results
            .into_iter()
            .take(max_results)
            .enumerate()
            .map(|(i, r)| {
                let snippet = r.content.trim();
                if snippet.is_empty() {
                    format!("{}. {} — {}", i + 1, r.title.trim(), r.url.trim())
                } else {
                    format!(
                        "{}. {} — {}\n   {}",
                        i + 1,
                        r.title.trim(),
                        r.url.trim(),
                        snippet
                    )
                }
            })
            .collect::<Vec<_>>()
            .join("\n");

        Ok(formatted)
    }
}
