use std::sync::{Arc, Mutex};
use std::path::Path;
use std::fs;
use std::io::Write;

/// Per-expert routing statistics collected during inference.
///
/// Tracks how often each expert is selected by the router and the
/// accumulated routing weights, enabling downstream analysis such
/// as expert pruning (REAP) or VRAM optimization.
#[derive(Debug, Clone)]
pub struct RouterStatistics {
    selection_counts: Vec<u64>,
    accumulated_weights: Vec<f64>,
}

impl RouterStatistics {
    pub fn new() -> Self {
        Self {
            selection_counts: Vec::new(),
            accumulated_weights: Vec::new(),
        }
    }

    /// Record routing decisions for one batch of tokens.
    ///
    /// `topk_ids` and `topk_weights` should correspond to the flattened
    /// index/weight pairs from the router (length = num_tokens × top_k).
    /// Vectors are grown automatically to fit any expert index seen.
    pub fn record(&mut self, topk_ids: &[u32], topk_weights: &[f32]) {
        for (&id, &w) in topk_ids.iter().zip(topk_weights.iter()) {
            let idx = id as usize;
            if idx >= self.selection_counts.len() {
                self.selection_counts.resize(idx + 1, 0);
                self.accumulated_weights.resize(idx + 1, 0.0);
            }
            self.selection_counts[idx] += 1;
            self.accumulated_weights[idx] += w as f64;
        }
    }

    /// Number of experts tracked (largest expert index seen + 1).
    pub fn num_experts(&self) -> usize {
        self.selection_counts.len()
    }

    /// Raw selection counts per expert.
    pub fn selection_counts(&self) -> &[u64] {
        &self.selection_counts
    }

    /// Accumulated routing weight per expert.
    pub fn accumulated_weights(&self) -> &[f64] {
        &self.accumulated_weights
    }

    /// Fraction of all (token, expert) selections that chose each expert.
    pub fn selection_frequencies(&self) -> Vec<f64> {
        let total: u64 = self.selection_counts.iter().sum();
        if total == 0 {
            return vec![0.0; self.selection_counts.len()];
        }
        self.selection_counts
            .iter()
            .map(|&c| c as f64 / total as f64)
            .collect()
    }

    /// Mean routing weight for each expert across all selections.
    pub fn average_weights(&self) -> Vec<f64> {
        self.selection_counts
            .iter()
            .zip(self.accumulated_weights.iter())
            .map(|(&count, &weight)| {
                if count == 0 {
                    0.0
                } else {
                    weight / count as f64
                }
            })
            .collect()
    }

    /// Reset all counters to zero.
    pub fn reset(&mut self) {
        for c in &mut self.selection_counts {
            *c = 0;
        }
        for w in &mut self.accumulated_weights {
            *w = 0.0;
        }
    }

    /// Save a human-readable summary to `path`.
    ///
    /// Writes per-expert selection count, frequency, accumulated weight,
    /// and average routing weight as a CSV.
    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        let mut file = fs::File::create(path)?;
        writeln!(file, "expert,selection_count,frequency,accumulated_weight,average_weight")?;
        let total: u64 = self.selection_counts.iter().sum();
        for (i, (&count, &acc)) in self.selection_counts.iter().zip(self.accumulated_weights.iter()).enumerate() {
            let freq = if total > 0 { count as f64 / total as f64 } else { 0.0 };
            let avg = if count > 0 { acc / count as f64 } else { 0.0 };
            writeln!(file, "{i},{count},{freq:.8},{acc:.8},{avg:.8}")?;
        }
        Ok(())
    }
}

impl Default for RouterStatistics {
    fn default() -> Self {
        Self::new()
    }
}

/// A shared statistics collector that can be attached to MoE layers.
pub type SharedRouterStatistics = Arc<Mutex<RouterStatistics>>;
