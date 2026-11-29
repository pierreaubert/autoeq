use clap::Parser;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::watch;

/// Broadcasts a latched shutdown request to queued and active benchmark work.
#[derive(Clone)]
pub(super) struct ShutdownSignal {
    requested: Arc<AtomicBool>,
    changed: watch::Sender<bool>,
}

impl ShutdownSignal {
    pub(super) fn new() -> Self {
        let (changed, _receiver) = watch::channel(false);
        Self {
            requested: Arc::new(AtomicBool::new(false)),
            changed,
        }
    }

    pub(super) fn request(&self) {
        if !self.requested.swap(true, Ordering::AcqRel) {
            self.changed.send_replace(true);
        }
    }

    pub(super) fn is_requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }

    pub(super) async fn cancelled(&self) {
        let mut receiver = self.changed.subscribe();
        loop {
            if *receiver.borrow_and_update() || self.is_requested() {
                return;
            }
            if receiver.changed().await.is_err() {
                return;
            }
        }
    }
}

impl Default for ShutdownSignal {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Parser, Debug, Clone)]
#[command(
    author,
    about = "Benchmark AutoEQ optimizations across cached speakers"
)]
pub struct BenchArgs {
    #[command(flatten)]
    pub base: crate::cli::Args,

    /// Limit to first 5 speakers for quick smoke run
    #[arg(long, default_value_t = false)]
    pub smoke_test: bool,

    /// Number of parallel jobs (0 = use all logical cores)
    #[arg(long, default_value_t = 0)]
    pub jobs: usize,
}

/// Compute mean and sample standard deviation of a slice.
/// Returns (mean, std). For n == 0 returns None. For n == 1, std = 0.0.
pub(super) fn mean_std(data: &[f64]) -> Option<(f64, f64)> {
    let n = data.len();
    if n == 0 {
        return None;
    }
    let mean = data.iter().sum::<f64>() / (n as f64);
    if n == 1 {
        return Some((mean, 0.0));
    }
    let var_num: f64 = data
        .iter()
        .map(|&x| {
            let dx = x - mean;
            dx * dx
        })
        .sum();
    let std = (var_num / ((n - 1) as f64)).sqrt();
    Some((mean, std))
}

pub(super) fn percentile_sorted(sorted: &[f64], quantile: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let q = quantile.clamp(0.0, 1.0);
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let weight = pos - lo as f64;
        sorted[lo] * (1.0 - weight) + sorted[hi] * weight
    }
}

#[derive(Debug, Clone)]
pub(super) struct DistributionSummary {
    pub(super) n: usize,
    pub(super) mean: f64,
    pub(super) std: f64,
    pub(super) min: f64,
    pub(super) p10: f64,
    pub(super) p25: f64,
    pub(super) median: f64,
    pub(super) p75: f64,
    pub(super) p90: f64,
    pub(super) max: f64,
}

pub(super) fn distribution_summary(data: &[f64]) -> Option<DistributionSummary> {
    let mut sorted: Vec<f64> = data.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    let (mean, std) = mean_std(&sorted)?;
    Some(DistributionSummary {
        n: sorted.len(),
        mean,
        std,
        min: sorted[0],
        p10: percentile_sorted(&sorted, 0.10),
        p25: percentile_sorted(&sorted, 0.25),
        median: percentile_sorted(&sorted, 0.50),
        p75: percentile_sorted(&sorted, 0.75),
        p90: percentile_sorted(&sorted, 0.90),
        max: sorted[sorted.len() - 1],
    })
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::BenchArgs;

    #[test]
    fn bench_args_parses_with_jobs_and_smoke_test() {
        let args =
            BenchArgs::try_parse_from(["benchmark-autoeq-speaker", "--jobs", "4", "--smoke-test"])
                .unwrap();
        assert_eq!(args.jobs, 4);
        assert!(args.smoke_test);
    }
}
