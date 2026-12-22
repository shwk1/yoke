use serde_json::Value;

/// Detects repeated identical failing tool invocations to break infinite local-LLM loops.
///
/// The detector tracks a sliding window of recent failure signatures. A loop is
/// declared only when the *same* signature appears `threshold` times within that
/// window, so interleaved progress (other tool calls, different errors) resets
/// the streak instead of accumulating toward a false positive.
#[derive(Debug, Clone)]
pub struct LoopDetector {
    threshold: usize,
    window_size: usize,
    recent_failures: Vec<String>,
}

impl LoopDetector {
    pub fn new(threshold: usize) -> Self {
        Self {
            threshold: threshold.max(2),
            window_size: 8,
            recent_failures: Vec::new(),
        }
    }

    /// Record a failed tool call. Returns `true` if the same failure signature
    /// occurred `threshold` times within the recent window.
    pub fn record_failure(&mut self, tool_name: &str, args: &Value, error_msg: &str) -> bool {
        let err_prefix: String = error_msg.chars().take(160).collect();
        let sig = format!("{tool_name}|{}|{err_prefix}", args);

        self.recent_failures.push(sig.clone());
        if self.recent_failures.len() > self.window_size {
            let excess = self.recent_failures.len() - self.window_size;
            self.recent_failures.drain(..excess);
        }

        let count = self.recent_failures.iter().filter(|s| **s == sig).count();
        count >= self.threshold
    }

    /// Reset the failure window on any successful tool execution.
    pub fn record_success(&mut self) {
        self.recent_failures.clear();
    }

    /// Count of the most recent failure signature within the window.
    pub fn consecutive_failures(&self) -> usize {
        let Some(last) = self.recent_failures.last() else {
            return 0;
        };
        self.recent_failures.iter().filter(|s| *s == last).count()
    }
}
