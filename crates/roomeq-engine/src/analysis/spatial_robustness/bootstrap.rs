use super::bootstrap_config::BootstrapConfig;
use super::helpers::percentile_sorted;
use super::helpers::validate_spatial_curves;
use super::rms::rms_average_weighted;
use super::types::BootstrapBand;
use crate::analysis::Curve;
use crate::analysis::error::{AutoeqError, Result};
use ndarray::Array1;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn resample_case_count(nominal_count: usize, effective_sample_size: Option<f64>) -> usize {
    effective_sample_size
        .filter(|value| value.is_finite() && *value > 0.0)
        .map(|value| value.round().clamp(1.0, nominal_count as f64) as usize)
        .unwrap_or(nominal_count)
}

/// Generate B bootstrap-resampled RMS-averaged curves and return per-frequency
/// confidence band statistics.
///
/// Uses case-bootstrap: at each iteration, resample N indices with replacement
/// from the N input curves, compute [`rms_average_weighted`] on the resampled
/// set, and accumulate. The returned band reports per-bin α/2 and 1-α/2
/// percentiles, the median, and the sample standard deviation across resamples.
///
/// Constraints:
/// - All curves must share the same frequency grid (validated upstream).
/// - `num_resamples` must be > 0.
/// - `alpha` must be in (0, 1).
/// - Single-curve input degenerates: the band collapses to the input curve
///   with zero width (the only resample possible is the curve itself).
pub fn bootstrap_band(
    curves: &[Curve],
    config: &BootstrapConfig,
    weights: Option<&[f64]>,
) -> Result<BootstrapBand> {
    validate_spatial_curves(curves)?;
    if config.num_resamples == 0 {
        return Err(AutoeqError::InvalidConfiguration {
            message: "bootstrap num_resamples must be > 0".to_string(),
        });
    }
    if !(0.0..1.0).contains(&config.alpha) || config.alpha <= 0.0 {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!("bootstrap alpha must be in (0, 1), got {}", config.alpha),
        });
    }

    let n = curves.len();
    let resample_count = resample_case_count(n, config.effective_sample_size);
    let num_bins = curves[0].freq.len();
    let b = config.num_resamples;

    // Storage: resampled_means[bin][resample] — reshaped at percentile time.
    let mut resampled_means: Vec<Vec<f64>> = vec![Vec::with_capacity(b); num_bins];

    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut indices: Vec<usize> = vec![0; resample_count];
    let mut resampled: Vec<Curve> = Vec::with_capacity(n);
    let mut resampled_weights: Option<Vec<f64>> = weights.map(|_| Vec::with_capacity(n));

    for _ in 0..b {
        for slot in indices.iter_mut() {
            *slot = rng.random_range(0..n);
        }

        resampled.clear();
        if let Some(buf) = resampled_weights.as_mut() {
            buf.clear();
        }
        for &idx in &indices {
            resampled.push(curves[idx].clone());
            if let (Some(buf), Some(src)) = (resampled_weights.as_mut(), weights) {
                buf.push(src[idx]);
            }
        }

        let mean_curve = rms_average_weighted(&resampled, resampled_weights.as_deref());
        for (bin, samples) in resampled_means.iter_mut().enumerate() {
            samples.push(mean_curve.spl[bin]);
        }
    }

    let lower_q = config.alpha / 2.0;
    let upper_q = 1.0 - config.alpha / 2.0;

    let mut lower_spl = Array1::<f64>::zeros(num_bins);
    let mut median_spl = Array1::<f64>::zeros(num_bins);
    let mut upper_spl = Array1::<f64>::zeros(num_bins);
    let mut per_bin_std = Array1::<f64>::zeros(num_bins);

    for bin in 0..num_bins {
        let samples = &mut resampled_means[bin];
        // Percentile via sort + interpolation.
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        lower_spl[bin] = percentile_sorted(samples, lower_q);
        median_spl[bin] = percentile_sorted(samples, 0.5);
        upper_spl[bin] = percentile_sorted(samples, upper_q);

        // Sample std (unbiased, /(B-1)) across resamples.
        let mean: f64 = samples.iter().copied().sum::<f64>() / samples.len() as f64;
        let var = if samples.len() > 1 {
            samples.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (samples.len() - 1) as f64
        } else {
            0.0
        };
        per_bin_std[bin] = var.sqrt();
    }

    let freq = curves[0].freq.clone();
    let make_curve = |spl: Array1<f64>| Curve {
        freq: freq.clone(),
        spl,
        phase: None,
        ..Default::default()
    };

    Ok(BootstrapBand {
        lower: make_curve(lower_spl),
        median: make_curve(median_spl),
        upper: make_curve(upper_spl),
        per_bin_std,
    })
}

/// Return a bootstrap band and whether repeated captures establish precision.
///
/// The band describes resampling of supplied curves, not capture repeatability.
/// `independent_repeat_count` must count independently captured takes under the
/// same conditions; spatial positions alone are not repeats. A singleton band
/// can have zero spread without establishing measurement precision.
///
/// # Errors
/// Returns the same validation errors as [`bootstrap_band`].
pub fn bootstrap_band_with_repeatability_evidence(
    curves: &[Curve],
    config: &BootstrapConfig,
    weights: Option<&[f64]>,
    independent_repeat_count: usize,
) -> Result<(BootstrapBand, RepeatabilityEvidence)> {
    let band = bootstrap_band(curves, config, weights)?;
    let evidence = if independent_repeat_count < 2 {
        RepeatabilityEvidence::InsufficientIndependentRepeats
    } else {
        RepeatabilityEvidence::IndependentRepeatsDeclared
    };
    Ok((band, evidence))
}

/// Availability of independent capture repeatability evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepeatabilityEvidence {
    /// Fewer than two independent takes were declared.
    InsufficientIndependentRepeats,
    /// Multiple takes were declared; their precision is not inferred here.
    IndependentRepeatsDeclared,
}

/// Generate a bank of B bootstrap-resampled RMS-averaged curves.
///
/// Used by upstream optimizer wiring (`compute_multi_objective_fitness`) to build
/// a fixed sample bank once at setup time. Pass the same `seed` as `bootstrap_band`
/// for reproducibility of CI plots vs optimizer state.
pub fn bootstrap_resampled_curves(
    curves: &[Curve],
    config: &BootstrapConfig,
    weights: Option<&[f64]>,
) -> Result<Vec<Curve>> {
    validate_spatial_curves(curves)?;
    if config.num_resamples == 0 {
        return Err(AutoeqError::InvalidConfiguration {
            message: "bootstrap num_resamples must be > 0".to_string(),
        });
    }

    let n = curves.len();
    let resample_count = resample_case_count(n, config.effective_sample_size);
    let b = config.num_resamples;
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut indices: Vec<usize> = vec![0; resample_count];
    let mut resampled: Vec<Curve> = Vec::with_capacity(n);
    let mut resampled_weights: Option<Vec<f64>> = weights.map(|_| Vec::with_capacity(n));
    let mut output: Vec<Curve> = Vec::with_capacity(b);

    for _ in 0..b {
        for slot in indices.iter_mut() {
            *slot = rng.random_range(0..n);
        }

        resampled.clear();
        if let Some(buf) = resampled_weights.as_mut() {
            buf.clear();
        }
        for &idx in &indices {
            resampled.push(curves[idx].clone());
            if let (Some(buf), Some(src)) = (resampled_weights.as_mut(), weights) {
                buf.push(src[idx]);
            }
        }

        output.push(rms_average_weighted(
            &resampled,
            resampled_weights.as_deref(),
        ));
    }

    Ok(output)
}
#[cfg(test)]
mod repeatability_tests {
    use super::*;

    #[test]
    fn singleton_zero_spread_does_not_establish_repeatability() {
        let curve = Curve {
            freq: Array1::from_vec(vec![40.0, 80.0]),
            spl: Array1::from_vec(vec![80.0, 80.0]),
            ..Default::default()
        };
        let (band, evidence) = bootstrap_band_with_repeatability_evidence(
            &[curve],
            &BootstrapConfig::default(),
            None,
            1,
        )
        .unwrap();
        assert!(band.per_bin_std.iter().all(|x| *x < 1e-10));
        assert_eq!(
            evidence,
            RepeatabilityEvidence::InsufficientIndependentRepeats
        );
    }
}
