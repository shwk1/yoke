use serde::Deserialize;
use thiserror::Error;

/// Token usage reported by OpenAI-compatible servers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
pub struct TokenUsage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
}

/// Incremental delta for a streamed OpenAI tool_call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallDelta {
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments_chunk: Option<String>,
}

/// Decoded event emitted by the incremental SSE parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SseEvent {
    ContentDelta(String),
    ReasoningDelta(String),
    ToolCallDelta(ToolCallDelta),
    FinishReason(String),
    Usage(TokenUsage),
    Done,
}

#[derive(Debug, Error)]
pub enum SseParseError {
    #[error("invalid JSON in SSE data line: {source}; payload={payload}")]
    InvalidJson {
        payload: String,
        source: serde_json::Error,
    },
}

#[derive(Debug, Deserialize)]
struct RawChunk {
    #[serde(default)]
    choices: Vec<RawChoice>,
    #[serde(default)]
    usage: Option<TokenUsage>,
}

#[derive(Debug, Deserialize)]
struct RawChoice {
    #[serde(default)]
    delta: RawDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RawDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<RawDeltaToolCall>,
}

#[derive(Debug, Default, Deserialize)]
struct RawDeltaToolCall {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<RawDeltaFunction>,
}

#[derive(Debug, Default, Deserialize)]
struct RawDeltaFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

/// Incremental Server-Sent Events parser resilient to arbitrary TCP chunk splits.
#[derive(Debug, Default)]
pub struct SseParser {
    buf: Vec<u8>,
}

impl SseParser {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Feed raw bytes from the HTTP stream and extract any complete SSE events.
    pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<SseEvent>, SseParseError> {
        self.buf.extend_from_slice(chunk);
        let mut events = Vec::new();

        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = self.buf.drain(..=pos).collect();
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            self.process_line(&line, &mut events)?;
        }

        Ok(events)
    }

    /// Flush any trailing buffered line if the stream ended without a final newline.
    pub fn finish(&mut self) -> Result<Vec<SseEvent>, SseParseError> {
        if self.buf.is_empty() {
            return Ok(Vec::new());
        }
        let mut line_bytes = std::mem::take(&mut self.buf);
        if line_bytes.last() == Some(&b'\r') {
            line_bytes.pop();
        }
        let line = String::from_utf8_lossy(&line_bytes);
        let mut events = Vec::new();
        self.process_line(&line, &mut events)?;
        Ok(events)
    }

    fn process_line(&self, line: &str, out: &mut Vec<SseEvent>) -> Result<(), SseParseError> {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            return Ok(());
        }

        let Some(data) = trimmed.strip_prefix("data:") else {
            return Ok(());
        };
        let payload = data.trim();
        if payload.is_empty() {
            return Ok(());
        }
        if payload == "[DONE]" {
            out.push(SseEvent::Done);
            return Ok(());
        }

        let chunk: RawChunk =
            serde_json::from_str(payload).map_err(|source| SseParseError::InvalidJson {
                payload: payload.to_string(),
                source,
            })?;

        if let Some(usage) = chunk.usage {
            out.push(SseEvent::Usage(usage));
        }
        if let Some(choice) = chunk.choices.into_iter().next() {
            if let Some(content) = choice.delta.content {
                if !content.is_empty() {
                    out.push(SseEvent::ContentDelta(content));
                }
            }
            if let Some(reasoning) = choice.delta.reasoning_content {
                if !reasoning.is_empty() {
                    out.push(SseEvent::ReasoningDelta(reasoning));
                }
            }
            for tc in choice.delta.tool_calls {
                let (name, arguments_chunk) = match tc.function {
                    Some(f) => (f.name, f.arguments),
                    None => (None, None),
                };
                out.push(SseEvent::ToolCallDelta(ToolCallDelta {
                    index: tc.index,
                    id: tc.id,
                    name,
                    arguments_chunk,
                }));
            }
            if let Some(reason) = choice.finish_reason {
                out.push(SseEvent::FinishReason(reason));
            }
        }
        Ok(())
    }
}
