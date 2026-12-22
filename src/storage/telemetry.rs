use serde::{Deserialize, Serialize};

/// Per-iteration inference telemetry persisted to SQLite (`turn_metrics`) and streamed to the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnMetric {
    pub session_id: String,
    pub iteration: usize,
    pub ttft_ms: u64,
    pub total_ms: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub tokens_per_sec: f64,
    pub parse_errors: usize,
}

impl TurnMetric {
    pub fn compute_tps(completion_tokens: u64, total_ms: u64) -> f64 {
        if completion_tokens == 0 || total_ms == 0 {
            return 0.0;
        }
        (completion_tokens as f64) / (total_ms as f64 / 1000.0)
    }
}
