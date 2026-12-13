use super::bootstrap_config::BootstrapConfig;
use super::helpers::percentile_sorted;
use super::helpers::validate_spatial_curves;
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

fn precompute_power_matrix(curves: &[Curve], num_bins: usize) -> Vec<f64> {
    let mut power = Vec::with_capacity(curves.len() * num_bins);
    for curve in curves {
        for &spl in curve.spl.iter() {
            power.push(10.0_f64.powf(spl / 10.0));
        }
    }
    power
}

fn sanitize_source_weights(n: usize, weights: Option<&[f64]>) -> Option<Vec<f64>> {
    let src = weights?;
    if src.len() < n {
        return None;
    }
    Some(
        src[..n]
            .iter()
            .map(|&w| if w.is_finite() && w > 0.0 { w } else { 0.0 })
            .collect(),
    )
}

fn accumulate_resample_seat_weights(
    indices: &[usize],
    clean_src: Option<&[f64]>,
    seat_weights: &mut [f64],
) {
    seat_weights.fill(0.0);
    let resample_count = indices.len();
    if resample_count == 0 {
        return;
    }
    if let Some(clean_w) = clean_src {
        let mut sum = 0.0;
        for &idx in indices {
            let w = clean_w[idx];
            seat_weights[idx] += w;
            sum += w;
        }
        if sum <= f64::EPSILON {
            seat_weights.fill(0.0);
            let inv_m = 1.0 / resample_count as f64;
            for &idx in indices {
                seat_weights[idx] += inv_m;
            }
        } else {
            let inv_sum = 1.0 / sum;
            for w in seat_weights.iter_mut() {
                *w *= inv_sum;
            }
        }
    } else {
        let inv_m = 1.0 / resample_count as f64;
        for &idx in indices {
            seat_weights[idx] += inv_m;
        }
    }
}

fn accumulate_power_spl(
    power_matrix: &[f64],
    seat_weights: &[f64],
    num_bins: usize,
    power_scratch: &mut [f64],
) {
    power_scratch.fill(0.0);
    for (seat, &w) in seat_weights.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let row = &power_matrix[seat * num_bins..(seat + 1) * num_bins];
        for (acc, &p) in power_scratch.iter_mut().zip(row.iter()) {
            *acc += w * p;
        }
    }
    for val in power_scratch.iter_mut() {
        *val = 10.0 * (*val).max(1e-12).log10();
    }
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

    let power_matrix = precompute_power_matrix(curves, num_bins);
    let clean_src = sanitize_source_weights(n, weights);

    // Flat storage: resampled_means[bin * b + iter] avoids num_bins separate heap allocations.
    let mut resampled_means: Vec<f64> = vec![0.0; num_bins * b];

    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut indices: Vec<usize> = vec![0; resample_count];
    let mut seat_weights: Vec<f64> = vec![0.0; n];
    let mut spl_scratch: Vec<f64> = vec![0.0; num_bins];

    for iter in 0..b {
        for slot in indices.iter_mut() {
            *slot = rng.random_range(0..n);
        }
        accumulate_resample_seat_weights(&indices, clean_src.as_deref(), &mut seat_weights);
        accumulate_power_spl(&power_matrix, &seat_weights, num_bins, &mut spl_scratch);
        for (bin, &spl) in spl_scratch.iter().enumerate() {
            resampled_means[bin * b + iter] = spl;
        }
    }

    let lower_q = config.alpha / 2.0;
    let upper_q = 1.0 - config.alpha / 2.0;

    let mut lower_spl = Array1::<f64>::zeros(num_bins);
    let mut median_spl = Array1::<f64>::zeros(num_bins);
    let mut upper_spl = Array1::<f64>::zeros(num_bins);
    let mut per_bin_std = Array1::<f64>::zeros(num_bins);

    for bin in 0..num_bins {
        let samples = &mut resampled_means[bin * b..(bin + 1) * b];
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
    let num_bins = curves[0].freq.len();
    let b = config.num_resamples;
    let power_matrix = precompute_power_matrix(curves, num_bins);
    let clean_src = sanitize_source_weights(n, weights);
    let freq = curves[0].freq.clone();

    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut indices: Vec<usize> = vec![0; resample_count];
    let mut seat_weights: Vec<f64> = vec![0.0; n];
    let mut output: Vec<Curve> = Vec::with_capacity(b);

    for _ in 0..b {
        for slot in indices.iter_mut() {
            *slot = rng.random_range(0..n);
        }
        accumulate_resample_seat_weights(&indices, clean_src.as_deref(), &mut seat_weights);
        let mut spl_vec = vec![0.0; num_bins];
        accumulate_power_spl(&power_matrix, &seat_weights, num_bins, &mut spl_vec);
        let resolution = autoeq_core::resolution::MeasurementResolution::combine(
            indices.iter().map(|&idx| curves[idx].retained_resolution()),
        );
        output.push(Curve {
            freq: freq.clone(),
            spl: Array1::from_vec(spl_vec),
            phase: None,
            resolution,
            ..Default::default()
        });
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

    #[test]
    fn weighted_bootstrap_matches_rms_average_weighted_per_draw() {
        use super::super::rms::rms_average_weighted;

        let freq = Array1::from_vec(vec![30.0, 60.0, 120.0, 240.0]);
        let curves = vec![
            Curve {
                freq: freq.clone(),
                spl: Array1::from_vec(vec![76.0, 82.0, 79.0, 80.0]),
                ..Default::default()
            },
            Curve {
                freq: freq.clone(),
                spl: Array1::from_vec(vec![84.0, 78.0, 81.0, 77.0]),
                ..Default::default()
            },
            Curve {
                freq: freq.clone(),
                spl: Array1::from_vec(vec![80.0, 80.0, 74.0, 83.0]),
                ..Default::default()
            },
        ];
        let weights = [0.6, 0.4, 0.0];
        let cfg = BootstrapConfig {
            num_resamples: 32,
            alpha: 0.1,
            seed: 42,
            effective_sample_size: None,
        };
        let fast = bootstrap_resampled_curves(&curves, &cfg, Some(&weights)).unwrap();

        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        for resampled_curve in &fast {
            let draw: Vec<usize> = (0..curves.len())
                .map(|_| rng.random_range(0..curves.len()))
                .collect();
            let slow_curves: Vec<Curve> = draw.iter().map(|&i| curves[i].clone()).collect();
            let slow_weights: Vec<f64> = draw.iter().map(|&i| weights[i]).collect();
            let expected = rms_average_weighted(&slow_curves, Some(&slow_weights));
            for (&a, &b) in resampled_curve.spl.iter().zip(expected.spl.iter()) {
                assert!((a - b).abs() < 1e-12, "fast={a} vs slow={b}");
            }
        }
    }
}
