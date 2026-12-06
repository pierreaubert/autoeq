
use super::helpers::log_frequency_weights;

/// Lower weighted quantile: the first value (in ascending order) whose
/// cumulative weight reaches `quantile` times the total positive, finite
/// weight. Returns `0.0` when no usable value/weight pair exists, mirroring
/// [`percentile`]. Unlike [`percentile`], duplicating or densifying bins in a
/// narrow band only adds that band's measure weight, so the result is stable
/// under grid refinement for a fixed underlying response.
pub(crate) fn weighted_percentile(values: &[f64], weights: &[f64], quantile: f64) -> f64 {
    let mut pairs: Vec<(f64, f64)> = values
        .iter()
        .copied()
        .zip(weights.iter().copied())
        .filter(|(value, weight)| value.is_finite() && weight.is_finite() && *weight > 0.0)
        .collect();
    if pairs.is_empty() {
        return 0.0;
    }
    pairs.sort_by(|left, right| {
        left.0
            .partial_cmp(&right.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let total: f64 = pairs.iter().map(|(_, weight)| *weight).sum();
    if !total.is_finite() || total <= 0.0 {
        return 0.0;
    }
    let target = quantile.clamp(0.0, 1.0) * total;
    let mut accumulated = 0.0;
    for (value, weight) in &pairs {
        accumulated += *weight;
        if accumulated >= target {
            return *value;
        }
    }
    pairs.last().map(|(value, _)| *value).unwrap_or(0.0)
}

pub(in super::super) fn weighted_rms(frequencies_hz: &[f64], values: &[f64]) -> f64 {
    values
        .iter()
        .zip(log_frequency_weights(frequencies_hz))
        .map(|(value, weight)| value * value * weight)
        .sum::<f64>()
        .sqrt()
}

pub(in super::super) fn weighted_mean(frequencies_hz: &[f64], values: &[f64]) -> f64 {
    values
        .iter()
        .zip(log_frequency_weights(frequencies_hz))
        .map(|(value, weight)| value * weight)
        .sum()
}
