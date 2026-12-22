use serde_json::Value;
use uuid::Uuid;

use crate::types::{CallSource, ToolCall};

/// Raw tool call assembled from streamed native deltas before JSON validation.
#[derive(Debug, Clone, Default)]
pub struct RawToolCall {
    pub id: String,
    pub name: String,
    pub arguments_raw: String,
}

/// Result of hybrid tool-call extraction and basic JSON repair.
#[derive(Debug, Default)]
pub struct ParseOutcome {
    pub calls: Vec<ToolCall>,
    pub errors: Vec<String>,
}

/// Extract tool calls preferring native OpenAI `tool_calls`, falling back to rescuing
/// `<tool_call>...</tool_call>` or fenced JSON blocks from `content`.
pub fn parse_tool_calls(native: &[RawToolCall], content: &str) -> ParseOutcome {
    let mut outcome = ParseOutcome::default();

    if !native.is_empty() {
        for raw in native {
            let id = if raw.id.trim().is_empty() {
                format!("call_{}", Uuid::new_v4().simple())
            } else {
                raw.id.clone()
            };
            let name = raw.name.trim().to_string();
            if name.is_empty() {
                outcome
                    .errors
                    .push("native tool call missing function name".to_string());
                continue;
            }
            let args_str = if raw.arguments_raw.trim().is_empty() {
                "{}".to_string()
            } else {
                repair_json(&raw.arguments_raw)
            };
            match serde_json::from_str::<Value>(&args_str) {
                Ok(arguments) => outcome.calls.push(ToolCall {
                    id,
                    name,
                    arguments,
                    source: CallSource::Native,
                }),
                Err(err) => outcome.errors.push(format!(
                    "malformed JSON arguments for tool '{name}': {err} (raw: {})",
                    raw.arguments_raw
                )),
            }
        }
        return outcome;
    }

    // Fallback: rescue tool calls embedded in assistant text content.
    let candidates = extract_content_candidates(content);
    for candidate in candidates {
        let repaired = repair_json(&candidate);
        match serde_json::from_str::<Value>(&repaired) {
            Ok(Value::Object(mut map)) => {
                let Some(Value::String(name)) = map.remove("name") else {
                    continue;
                };
                let arguments = match map.remove("arguments") {
                    Some(Value::String(s)) => {
                        let rep_args = repair_json(&s);
                        match serde_json::from_str::<Value>(&rep_args) {
                            Ok(v) => v,
                            Err(err) => {
                                outcome.errors.push(format!(
                                    "malformed rescued arguments string for tool '{name}': {err}"
                                ));
                                continue;
                            }
                        }
                    }
                    Some(v) => v,
                    None => Value::Object(serde_json::Map::new()),
                };
                outcome.calls.push(ToolCall {
                    id: format!("call_{}", Uuid::new_v4().simple()),
                    name,
                    arguments,
                    source: CallSource::RescuedFromContent,
                });
            }
            Ok(_) => {}
            Err(err) => {
                outcome
                    .errors
                    .push(format!("malformed rescued tool_call JSON: {err}"));
            }
        }
    }

    outcome
}

/// Extract candidate JSON blocks from `<tool_call>...</tool_call>` tags or ```json fences.
fn extract_content_candidates(content: &str) -> Vec<String> {
    let mut out = Vec::new();

    // 1. Explicit <tool_call>...</tool_call> tags
    let mut rest = content;
    while let Some(start) = rest.find("<tool_call>") {
        let after_start = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after_start.find("</tool_call>") {
            let inner = after_start[..end].trim();
            if !inner.is_empty() {
                out.push(inner.to_string());
            }
            rest = &after_start[end + "</tool_call>".len()..];
        } else {
            break;
        }
    }
    if !out.is_empty() {
        return out;
    }

    // 2. Markdown ```json ... ``` blocks that look like tool calls
    let mut fence_rest = content;
    while let Some(start) = fence_rest.find("```json") {
        let after = &fence_rest[start + "```json".len()..];
        if let Some(end) = after.find("```") {
            let block = after[..end].trim();
            if block.contains("\"name\"") {
                out.push(block.to_string());
            }
            fence_rest = &after[end + 3..];
        } else {
            break;
        }
    }

    out
}

/// Minimal deterministic JSON repair for common local-LLM syntax glitches:
/// strips markdown fences and removes trailing commas before `}` or `]`.
pub fn repair_json(raw: &str) -> String {
    let trimmed = raw.trim();
    let unfenced = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .unwrap_or(trimmed)
        .trim();
    let unfenced = unfenced.strip_suffix("```").unwrap_or(unfenced).trim();

    // Remove trailing commas before '}' or ']' outside string literals.
    let chars: Vec<char> = unfenced.chars().collect();
    let mut result = String::with_capacity(unfenced.len());
    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];
        if in_string {
            result.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }

        if c == '"' {
            in_string = true;
            result.push(c);
            i += 1;
            continue;
        }

        if c == ',' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && (chars[j] == '}' || chars[j] == ']') {
                // Skip trailing comma
                i += 1;
                continue;
            }
        }

        result.push(c);
        i += 1;
    }

    result
}
