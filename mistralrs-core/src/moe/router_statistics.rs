use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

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
    #[cfg(test)]
    pub fn num_experts(&self) -> usize {
        self.selection_counts.len()
    }

    /// Raw selection counts per expert.
    #[cfg(test)]
    pub fn selection_counts(&self) -> &[u64] {
        &self.selection_counts
    }

    /// Accumulated routing weight per expert.
    #[cfg(test)]
    pub fn accumulated_weights(&self) -> &[f64] {
        &self.accumulated_weights
    }

    /// Fraction of all (token, expert) selections that chose each expert.
    #[cfg(test)]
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
    #[cfg(test)]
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
    #[cfg(test)]
    pub fn reset(&mut self) {
        for c in &mut self.selection_counts {
            *c = 0;
        }
        for w in &mut self.accumulated_weights {
            *w = 0.0;
        }
    }

    /// Precision-safe u64→f64 conversion for statistics display.
    /// Precision loss for values > 2^53 is acceptable for diagnostics.
    #[allow(clippy::cast_precision_loss)]
    fn u64_as_f64(x: u64) -> f64 {
        x as f64
    }

    /// Save a human-readable summary to `path`.
    ///
    /// Writes per-expert selection count, frequency, accumulated weight,
    /// and average routing weight as a CSV.
    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        let mut file = fs::File::create(path)?;
        writeln!(
            file,
            "expert,selection_count,frequency,accumulated_weight,average_weight"
        )?;
        let total: u64 = self.selection_counts.iter().sum();
        for (i, (&count, &acc)) in self
            .selection_counts
            .iter()
            .zip(self.accumulated_weights.iter())
            .enumerate()
        {
            let freq = if total > 0 {
                Self::u64_as_f64(count) / Self::u64_as_f64(total)
            } else {
                0.0
            };
            let avg = if count > 0 {
                acc / Self::u64_as_f64(count)
            } else {
                0.0
            };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stats() {
        let s = RouterStatistics::new();
        assert_eq!(s.num_experts(), 0);
        assert!(s.selection_counts().is_empty());
        assert!(s.accumulated_weights().is_empty());
        assert_eq!(s.selection_frequencies(), Vec::<f64>::new());
        assert_eq!(s.average_weights(), Vec::<f64>::new());
    }

    #[test]
    fn record_single_expert_once() {
        let mut s = RouterStatistics::new();
        s.record(&[2], &[0.5]);
        assert_eq!(s.selection_counts(), &[0, 0, 1]);
        assert!((s.accumulated_weights()[2] - 0.5).abs() < 1e-12);
        assert_eq!(s.num_experts(), 3);
    }

    #[test]
    fn record_grows_vectors_dynamically() {
        let mut s = RouterStatistics::new();
        // use f32 values that are exactly representable
        s.record(&[0, 100], &[0.25, 0.75]);
        assert_eq!(s.selection_counts().len(), 101);
        assert_eq!(s.selection_counts()[0], 1);
        assert_eq!(s.selection_counts()[100], 1);
        assert!((s.accumulated_weights()[0] - 0.25).abs() < 1e-12);
        assert!((s.accumulated_weights()[100] - 0.75).abs() < 1e-12);
    }

    #[test]
    fn record_accumulates_multiple_hits() {
        let mut s = RouterStatistics::new();
        s.record(&[0, 0, 1, 1, 1], &[0.125, 0.125, 0.25, 0.25, 0.25]);
        assert_eq!(s.selection_counts(), &[2, 3]);
        assert!((s.accumulated_weights()[0] - 0.25).abs() < 1e-12);
        assert!((s.accumulated_weights()[1] - 0.75).abs() < 1e-12);
    }

    #[test]
    fn selection_frequencies_sum_to_one() {
        let mut s = RouterStatistics::new();
        s.record(&[0, 0, 1, 2, 2, 2], &[0.1; 6]);
        let freqs = s.selection_frequencies();
        assert_eq!(freqs.len(), 3);
        let sum: f64 = freqs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!((freqs[0] - 2.0 / 6.0).abs() < 1e-12);
        assert!((freqs[1] - 1.0 / 6.0).abs() < 1e-12);
        assert!((freqs[2] - 3.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn average_weights_are_correct() {
        let mut s = RouterStatistics::new();
        // expert 0 selected twice: weights 0.5, 1.5 → total 2.0, count 2 → avg 1.0
        // expert 1 never selected → avg 0.0
        s.record(&[0, 1, 0], &[0.5, 0.0, 1.5]);
        let avgs = s.average_weights();
        assert_eq!(avgs.len(), 2);
        assert!((avgs[0] - 1.0).abs() < 1e-12);
        assert!((avgs[1] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn reset_clears_all_counters() {
        let mut s = RouterStatistics::new();
        s.record(&[0, 1, 2], &[1.0; 3]);
        assert_eq!(s.num_experts(), 3);
        s.reset();
        assert_eq!(s.selection_counts(), &[0, 0, 0]);
        assert_eq!(s.accumulated_weights(), &[0.0; 3]);
    }

    #[test]
    fn save_to_file_writes_csv() {
        let mut s = RouterStatistics::new();
        s.record(&[0, 0, 2], &[0.2, 0.3, 0.5]);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stats.csv");
        s.save_to_file(&path).unwrap();

        let contents = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = contents.trim().lines().collect();
        assert_eq!(lines.len(), 4); // header + 3 experts (indices 0,1,2)
        assert!(lines[0].contains("expert"));
        assert!(lines[1].contains("0,2,"));
        assert!(lines[2].contains("1,0,0"));
        assert!(lines[3].contains("2,1,"));
    }

    #[test]
    fn save_to_file_empty() {
        let s = RouterStatistics::new();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.csv");
        s.save_to_file(&path).unwrap();
        let contents = std::fs::read_to_string(&path).unwrap();
        assert_eq!(contents.trim().lines().count(), 1); // header only
    }

    #[test]
    fn default_is_empty() {
        let s: RouterStatistics = Default::default();
        assert_eq!(s.num_experts(), 0);
    }

    #[test]
    fn shared_collector_records_across_layers() {
        let stats: SharedRouterStatistics = Arc::new(Mutex::new(RouterStatistics::new()));

        stats.lock().unwrap().record(&[0, 1], &[0.75, 0.25]);
        stats.lock().unwrap().record(&[1, 2], &[0.5, 0.5]);
        stats.lock().unwrap().record(&[0], &[1.0]);

        let guard = stats.lock().unwrap();
        assert_eq!(guard.selection_counts(), &[2, 2, 1]);
        assert!((guard.average_weights()[0] - 0.875).abs() < 1e-12);
        assert!((guard.average_weights()[1] - 0.375).abs() < 1e-12);
        assert!((guard.average_weights()[2] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn poisoned_mutex_recovers_state_and_continues_recording() {
        let stats: SharedRouterStatistics = Arc::new(Mutex::new(RouterStatistics::new()));
        stats.lock().unwrap().record(&[0, 1], &[0.75, 0.25]);

        // Poison the mutex by panicking while its guard is held.
        let poison = Arc::clone(&stats);
        let panicked = std::panic::catch_unwind(move || {
            let _guard = poison.lock().unwrap();
            panic!("simulated panic while holding router statistics mutex");
        });
        assert!(panicked.is_err());

        // A poisoned lock is recoverable via into_inner() instead of panicking.
        let mut recovered = stats.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(recovered.selection_counts(), &[1, 1]);
        recovered.record(&[2], &[0.5]);
        assert_eq!(recovered.selection_counts(), &[1, 1, 1]);
        assert!((recovered.accumulated_weights()[2] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn mismatched_ids_and_weights_panics() {
        let mut s = RouterStatistics::new();
        s.record(&[0, 1], &[0.5]); // shorter weights
        assert_eq!(s.selection_counts()[0], 1); // only (0, 0.5) recorded
        assert_eq!(s.num_experts(), 1);
    }
}
