use crate::types::Message;

const MESSAGE_OVERHEAD_TOKENS: usize = 6;

/// Fast approximate token estimator calibrated against server-reported `prompt_tokens`.
#[derive(Debug, Clone)]
pub struct TokenEstimator {
    chars_per_token: f32,
}

impl Default for TokenEstimator {
    fn default() -> Self {
        Self {
            chars_per_token: 3.8,
        }
    }
}

impl TokenEstimator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn chars_per_token(&self) -> f32 {
        self.chars_per_token
    }

    pub fn message_chars(msg: &Message) -> usize {
        let content_len = msg.content.as_deref().map(str::len).unwrap_or(0);
        let tools_len: usize = msg
            .tool_calls
            .iter()
            .map(|tc| tc.name.len() + tc.arguments.to_string().len())
            .sum();
        content_len + tools_len
    }

    pub fn estimate_message(&self, msg: &Message) -> usize {
        let chars = Self::message_chars(msg);
        let text_tokens = (chars as f32 / self.chars_per_token).ceil() as usize;
        text_tokens + MESSAGE_OVERHEAD_TOKENS
    }

    pub fn estimate_messages(&self, messages: &[Message]) -> usize {
        messages.iter().map(|m| self.estimate_message(m)).sum()
    }

    /// Exponential moving average calibration using actual `prompt_tokens` from the local server.
    pub fn calibrate(&mut self, messages: &[Message], actual_prompt_tokens: u64) {
        if actual_prompt_tokens < 16 {
            return;
        }
        let total_chars: usize = messages.iter().map(Self::message_chars).sum();
        if total_chars == 0 {
            return;
        }
        let observed = (total_chars as f32 / actual_prompt_tokens as f32).clamp(2.0, 6.0);
        self.chars_per_token = (self.chars_per_token * 0.7) + (observed * 0.3);
    }
}
