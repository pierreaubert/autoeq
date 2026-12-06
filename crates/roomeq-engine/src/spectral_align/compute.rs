use super::consts::MAX_FLAT_GAIN_DB;
use super::consts::MAX_SHELF_GAIN_DB;
use super::consts::MIN_CORRECTION_DB;
use super::consts::fit_shelf_gain_iterative;
use super::grid::align_curves_to_common_grid;
use super::types::SpectralAlignmentResult;
use crate::Curve;
use log::warn;
use ndarray::Array1;
use std::collections::HashMap;

/// Target-relative level above a limited correction band. Require an octave of
/// measured upper-band support; never extrapolate a subwoofer into a main.
/// Integration in log frequency makes the reference independent of bin density.
pub fn upper_band_target_reference(
    curve: &Curve,
    target: &Curve,
    correction_max: f64,
) -> Option<f64> {
    if !correction_max.is_finite()
        || correction_max <= 0.0
        || curve.freq != target.freq
        || curve.freq.len() != curve.spl.len()
        || target.spl.len() != curve.freq.len()
        || !roomeq_analysis::frequency_grid::is_valid_frequency_grid(&curve.freq)
    {
        return None;
    }
    let upper = curve.freq.last()?.min(20_000.0);
    let lower = correction_max.max(curve.freq[0]);
    if upper < 2.0 * lower {
        return None;
    }
    target_reference_in_band(curve, target, lower, upper)
}

/// Reference a relative target to the speaker's measured usable passband.
///
/// The reference must not depend on where EQ filters are allowed. Otherwise a
/// bass-only request normalizes away a bass excess and gives each speaker a
/// different broadband target. The passband also excludes subwoofer stopbands.
pub fn measured_target_reference(curve: &Curve, target: &Curve) -> Option<f64> {
    if curve.freq != target.freq
        || curve.freq.len() != curve.spl.len()
        || target.spl.len() != curve.freq.len()
        || !roomeq_analysis::frequency_grid::is_valid_frequency_grid(&curve.freq)
    {
        return None;
    }
    // A requested target slope is not speaker rolloff. Detect support after
    // removing that shape so a bass rise plus a downward target tilt does not
    // incorrectly classify a main speaker as a subwoofer.
    let neutral = Curve {
        freq: curve.freq.clone(),
        spl: &curve.spl - &target.spl,
        ..Curve::default()
    };
    let (band, _) = roomeq_analysis::response_metrics::detect_fullrange_passband_and_mean(&neutral);
    let (mut lower, mut upper) = band?;
    // Use the same midrange reference as speaker calibration when supported.
    // Moving the correction ceiling must not move this reference into treble
    // rolloff. Band-limited bass sources instead use their measured passband.
    let reference_low = lower.max(500.0);
    let reference_high = upper.min(2_000.0);
    if reference_high >= 2.0 * reference_low {
        lower = reference_low;
        upper = reference_high;
    }
    target_reference_in_band(curve, target, lower, upper)
}

/// Use an unaffected midband reference for bass-limited correction.
///
/// Full-band EQ retains its ordinary in-band normalization. Bass-only EQ can
/// instead anchor to the common 500–2,000 Hz calibration band, provided the
/// measured speaker supports at least one octave there. Band-limited speakers
/// instead use their usable passband when it extends beyond correction.
pub fn limited_correction_target_reference(
    curve: &Curve,
    target: &Curve,
    correction_max: f64,
) -> Option<f64> {
    if !correction_max.is_finite()
        || correction_max >= 500.0
        || curve.freq != target.freq
        || curve.spl.len() != target.spl.len()
        || curve.freq.len() != curve.spl.len()
        || !roomeq_analysis::frequency_grid::is_valid_frequency_grid(&curve.freq)
    {
        return None;
    }
    let neutral = Curve {
        freq: curve.freq.clone(),
        spl: &curve.spl - &target.spl,
        ..Curve::default()
    };
    let (band, _) = roomeq_analysis::response_metrics::detect_fullrange_passband_and_mean(&neutral);
    let (low, high) = band?;
    let reference_low = low.max(500.0);
    let reference_high = high.min(2_000.0);
    if reference_high >= 2.0 * reference_low {
        target_reference_in_band(curve, target, reference_low, reference_high)
    } else if correction_max < high {
        target_reference_in_band(curve, target, low, high)
    } else {
        None
    }
}

fn target_reference_in_band(curve: &Curve, target: &Curve, lower: f64, upper: f64) -> Option<f64> {
    let mut area = 0.0;
    let mut span = 0.0;
    for i in 1..curve.freq.len() {
        let lo = curve.freq[i - 1].max(lower);
        let hi = curve.freq[i].min(upper);
        if hi <= lo {
            continue;
        }
        let x0 = curve.freq[i - 1].ln();
        let dx = curve.freq[i].ln() - x0;
        let y0 = curve.spl[i - 1] - target.spl[i - 1];
        let y1 = curve.spl[i] - target.spl[i];
        if !y0.is_finite() || !y1.is_finite() {
            return None;
        }
        let a = (lo.ln() - x0) / dx;
        let b = (hi.ln() - x0) / dx;
        let width = hi.ln() - lo.ln();
        area += (y0 + 0.5 * (a + b) * (y1 - y0)) * width;
        span += width;
    }
    (span > 0.0).then_some(area / span)
}

/// Compute spectral alignment corrections for all channels.
///
/// 1. Computes a pointwise-average reference curve.
/// 2. For each channel, fits `lowshelf + highshelf + flat_gain` to the
///    difference `channel - reference` via weighted least squares.
/// 3. Clamps shelf gains to ±`MAX_SHELF_GAIN_DB` and skips corrections
///    smaller than `MIN_CORRECTION_DB`.
/// 4. Renormalizes flat gains so the mean across channels is zero.
///
/// Returns an empty map when there is only one channel (nothing to align).
pub fn compute_spectral_alignment(
    curves: &HashMap<String, Curve>,
    sample_rate: f64,
    min_freq: f64,
    max_freq: f64,
) -> HashMap<String, SpectralAlignmentResult> {
    if curves.len() <= 1 {
        return HashMap::new();
    }

    // Coverage and mixed-source workflows can legitimately carry different
    // measured spans or sampling grids. Reconcile them before pointwise math.
    let first_curve = curves.values().next().unwrap();
    let aligned_curves;
    let curves = if curves.values().any(|curve| {
        !roomeq_analysis::frequency_grid::same_frequency_grid(&first_curve.freq, &curve.freq)
    }) {
        let Some(aligned) = align_curves_to_common_grid(curves) else {
            warn!("Spectral alignment skipped: channels have no valid shared frequency span");
            return HashMap::new();
        };
        aligned_curves = aligned;
        &aligned_curves
    } else {
        curves
    };
    let freq = &curves.values().next().unwrap().freq;

    // Bass-only EQ must not infer a broadband trim from a bass-only shelf fit.
    // Its upper band owns the level reference used during target preparation.
    // Only align levels here: upper-band spectral shape is outside EQ scope.
    let zero_target = Curve {
        freq: freq.clone(),
        spl: Array1::zeros(freq.len()),
        ..Curve::default()
    };
    let upper_levels: Option<Vec<_>> = curves
        .iter()
        .map(|(name, curve)| {
            upper_band_target_reference(curve, &zero_target, max_freq).map(|level| (name, level))
        })
        .collect();
    if let Some(levels) = upper_levels {
        let reference = levels.iter().map(|(_, level)| level).sum::<f64>() / levels.len() as f64;
        return levels
            .into_iter()
            .map(|(name, level)| {
                let gain = (reference - level).clamp(-MAX_FLAT_GAIN_DB, MAX_FLAT_GAIN_DB);
                (
                    name.clone(),
                    SpectralAlignmentResult {
                        lowshelf_gain_db: 0.0,
                        highshelf_gain_db: 0.0,
                        flat_gain_db: if gain.abs() < MIN_CORRECTION_DB {
                            0.0
                        } else {
                            gain
                        },
                        residual_rms_db: 0.0,
                    },
                )
            })
            .collect();
    }

    // Build mask: only consider frequencies within [min_freq, max_freq]
    let mask: Vec<bool> = freq
        .iter()
        .map(|&f| f >= min_freq && f <= max_freq)
        .collect();
    let n_active: usize = mask.iter().filter(|m| **m).count();
    if n_active < 3 {
        return HashMap::new();
    }

    // Extract active frequencies
    let active_freq: Array1<f64> = Array1::from(
        freq.iter()
            .zip(mask.iter())
            .filter(|(_, m)| **m)
            .map(|(f, _)| *f)
            .collect::<Vec<_>>(),
    );

    // Compute reference curve (pointwise average of all channels' SPL, masked)
    let reference_spl = compute_reference_curve(curves, &mask, n_active);

    // Compute octave-spaced weights
    let weights = compute_octave_weights(&active_freq);

    // Fit each channel using iterative Gauss-Newton solver
    let mut results: HashMap<String, SpectralAlignmentResult> = HashMap::new();

    for (name, curve) in curves {
        // Extract active SPL for this channel
        let channel_spl: Array1<f64> = Array1::from(
            curve
                .spl
                .iter()
                .zip(mask.iter())
                .filter(|(_, m)| **m)
                .map(|(s, _)| *s)
                .collect::<Vec<_>>(),
        );

        // diff = channel - reference
        let diff = &channel_spl - &reference_spl;

        // Iteratively fit shelf + gain to the difference. The fit tells us what
        // the channel IS relative to reference; the correction is the negative.
        let (ls_fit, hs_fit, flat_fit, residual_rms) =
            fit_shelf_gain_iterative(&diff, &active_freq, sample_rate, &weights);

        // Negate to get corrections. Shelf gains are independent per channel;
        // flat gains are mean-centered below before the final clamp.
        let ls_gain = (-ls_fit).clamp(-MAX_SHELF_GAIN_DB, MAX_SHELF_GAIN_DB);
        let hs_gain = (-hs_fit).clamp(-MAX_SHELF_GAIN_DB, MAX_SHELF_GAIN_DB);
        let flat_gain = -flat_fit;

        results.insert(
            name.clone(),
            SpectralAlignmentResult {
                lowshelf_gain_db: ls_gain,
                highshelf_gain_db: hs_gain,
                flat_gain_db: flat_gain,
                residual_rms_db: residual_rms,
            },
        );
    }

    // Renormalize before clamping: subtract mean flat_gain so net system level
    // doesn't shift, then apply the absolute flat-gain safety limit once.
    let mean_flat: f64 =
        results.values().map(|r| r.flat_gain_db).sum::<f64>() / results.len() as f64;
    for result in results.values_mut() {
        result.flat_gain_db =
            (result.flat_gain_db - mean_flat).clamp(-MAX_FLAT_GAIN_DB, MAX_FLAT_GAIN_DB);
    }

    // Zero out corrections that are too small
    for result in results.values_mut() {
        if result.lowshelf_gain_db.abs() < MIN_CORRECTION_DB {
            result.lowshelf_gain_db = 0.0;
        }
        if result.highshelf_gain_db.abs() < MIN_CORRECTION_DB {
            result.highshelf_gain_db = 0.0;
        }
        if result.flat_gain_db.abs() < MIN_CORRECTION_DB {
            result.flat_gain_db = 0.0;
        }
    }

    results
}

/// Compute inter-channel deviation (ICD) across all channels.
///
/// At each shared frequency point, computes the max-min spread across channels.
/// Returns RMS and peak statistics in the midrange (200-4000 Hz) and full
/// passband (f3 to 10 kHz).
///
/// Curves are normalized to their own mean in the analysis range before
/// comparison, so absolute level differences don't inflate the metric —
/// only spectral shape differences count.
pub fn compute_inter_channel_deviation(
    final_curves: &HashMap<String, Curve>,
    f3_hz: f64,
) -> roomeq_model::InterChannelDeviation {
    use roomeq_model::InterChannelDeviation;

    let empty = InterChannelDeviation {
        deviation_per_freq: Vec::new(),
        midrange_rms_db: 0.0,
        passband_rms_db: 0.0,
        midrange_peak_db: 0.0,
        midrange_peak_freq: 0.0,
    };

    if final_curves.len() <= 1 {
        return empty;
    }

    // Reconcile different measured spans or sampling grids before pointwise
    // deviation math.
    let first_curve = match final_curves.values().next() {
        Some(c) => c,
        None => return empty,
    };
    let aligned_curves;
    let final_curves = if final_curves.values().any(|curve| {
        !roomeq_analysis::frequency_grid::same_frequency_grid(&first_curve.freq, &curve.freq)
    }) {
        let Some(aligned) = align_curves_to_common_grid(final_curves) else {
            warn!("Inter-channel deviation skipped: channels have no valid shared frequency span");
            return empty;
        };
        aligned_curves = aligned;
        &aligned_curves
    } else {
        final_curves
    };
    let freq = &final_curves.values().next().unwrap().freq;
    let n = freq.len();

    // Normalize each curve: subtract its mean in the analysis range (f3..10kHz)
    // so we compare spectral shape, not absolute level
    let normalized: Vec<(&String, Vec<f64>)> = final_curves
        .iter()
        .map(|(name, curve)| {
            let mut sum = 0.0;
            let mut count = 0usize;
            for i in 0..curve.spl.len().min(n) {
                let f = freq[i];
                if f >= f3_hz && f <= 10000.0 {
                    sum += curve.spl[i];
                    count += 1;
                }
            }
            let mean = if count > 0 { sum / count as f64 } else { 0.0 };
            let norm_spl: Vec<f64> = curve.spl.iter().map(|&s| s - mean).collect();
            (name, norm_spl)
        })
        .collect();

    // Compute per-frequency max-min spread
    let mut deviation_per_freq = Vec::with_capacity(n);
    let mut midrange_sum_sq = 0.0;
    let mut midrange_count = 0usize;
    let mut midrange_peak_db: f64 = 0.0;
    let mut midrange_peak_freq: f64 = 0.0;
    let mut passband_sum_sq = 0.0;
    let mut passband_count = 0usize;

    for i in 0..n {
        let f = freq[i];

        let mut min_spl = f64::INFINITY;
        let mut max_spl = f64::NEG_INFINITY;

        for (_name, spl) in &normalized {
            if i < spl.len() {
                min_spl = min_spl.min(spl[i]);
                max_spl = max_spl.max(spl[i]);
            }
        }

        let spread = max_spl - min_spl;
        deviation_per_freq.push((f, spread));

        // Midrange: 200-4000 Hz
        if (200.0..=4000.0).contains(&f) {
            midrange_sum_sq += spread * spread;
            midrange_count += 1;
            if spread > midrange_peak_db {
                midrange_peak_db = spread;
                midrange_peak_freq = f;
            }
        }

        // Passband: F3 to 10 kHz
        if f >= f3_hz && f <= 10000.0 {
            passband_sum_sq += spread * spread;
            passband_count += 1;
        }
    }

    let midrange_rms = if midrange_count > 0 {
        (midrange_sum_sq / midrange_count as f64).sqrt()
    } else {
        0.0
    };
    let passband_rms = if passband_count > 0 {
        (passband_sum_sq / passband_count as f64).sqrt()
    } else {
        0.0
    };

    InterChannelDeviation {
        deviation_per_freq,
        midrange_rms_db: midrange_rms,
        passband_rms_db: passband_rms,
        midrange_peak_db,
        midrange_peak_freq,
    }
}

/// Compute broadband alignment corrections to match a specific target curve.
///
/// Unlike `compute_spectral_alignment` which matches channels to their average,
/// this function matches a single channel to an explicit target curve.
/// This is used for "Broadband Target Matching" before fine EQ.
pub fn compute_target_alignment(
    curve: &Curve,
    target: &Curve,
    min_freq: f64,
    max_freq: f64,
    sample_rate: f64,
) -> Option<SpectralAlignmentResult> {
    if !roomeq_analysis::frequency_grid::is_valid_frequency_grid(&curve.freq)
        || !roomeq_analysis::frequency_grid::is_valid_frequency_grid(&target.freq)
        || curve.spl.len() != curve.freq.len()
        || target.spl.len() != target.freq.len()
        || curve.spl.iter().any(|value| !value.is_finite())
        || target.spl.iter().any(|value| !value.is_finite())
    {
        return None;
    }

    let aligned_target =
        if roomeq_analysis::frequency_grid::same_frequency_grid(&curve.freq, &target.freq) {
            target.clone()
        } else {
            autoeq_core::interpolate_log_space(&curve.freq, target)
        };

    let overlap_min = min_freq.max(curve.freq[0]).max(target.freq[0]);
    let overlap_max = max_freq
        .min(curve.freq[curve.freq.len() - 1])
        .min(target.freq[target.freq.len() - 1]);
    if overlap_max <= overlap_min {
        return None;
    }

    // Build mask: only consider frequencies within [min_freq, max_freq]
    // where both curve and target have measured data.
    let freq = &curve.freq;
    let mask: Vec<bool> = freq
        .iter()
        .map(|&f| f >= overlap_min && f <= overlap_max)
        .collect();
    let n_active: usize = mask.iter().filter(|m| **m).count();

    if n_active < 3 {
        return None;
    }

    // Extract active frequencies
    let active_freq: Array1<f64> = Array1::from(
        freq.iter()
            .zip(mask.iter())
            .filter(|(_, m)| **m)
            .map(|(f, _)| *f)
            .collect::<Vec<_>>(),
    );

    // Extract active SPL for channel and target
    let channel_spl: Array1<f64> = Array1::from(
        curve
            .spl
            .iter()
            .zip(mask.iter())
            .filter(|(_, m)| **m)
            .map(|(s, _)| *s)
            .collect::<Vec<_>>(),
    );

    let target_spl: Array1<f64> = Array1::from(
        aligned_target
            .spl
            .iter()
            .zip(mask.iter())
            .filter(|(_, m)| **m)
            .map(|(s, _)| *s)
            .collect::<Vec<_>>(),
    );

    // diff = channel - target (positive diff means channel is too loud)
    let diff = &channel_spl - &target_spl;

    // Compute weights
    let weights = compute_octave_weights(&active_freq);

    // Iteratively fit shelf + gain to the difference
    // Results are what the channel *has* relative to target
    let (ls_fit, hs_fit, flat_fit, residual_rms) =
        fit_shelf_gain_iterative(&diff, &active_freq, sample_rate, &weights);

    // Determine corrections (negative of fit)
    let ls_gain = (-ls_fit).clamp(-MAX_SHELF_GAIN_DB, MAX_SHELF_GAIN_DB);
    let hs_gain = (-hs_fit).clamp(-MAX_SHELF_GAIN_DB, MAX_SHELF_GAIN_DB);
    let flat_gain = (-flat_fit).clamp(-MAX_FLAT_GAIN_DB, MAX_FLAT_GAIN_DB);

    // If corrections are negligible, return None
    if ls_gain.abs() < MIN_CORRECTION_DB
        && hs_gain.abs() < MIN_CORRECTION_DB
        && flat_gain.abs() < MIN_CORRECTION_DB
    {
        return None;
    }

    Some(SpectralAlignmentResult {
        lowshelf_gain_db: ls_gain,
        highshelf_gain_db: hs_gain,
        flat_gain_db: flat_gain,
        residual_rms_db: residual_rms,
    })
}

/// Compute the pointwise-average reference curve across all channels (masked).
fn compute_reference_curve(
    curves: &HashMap<String, Curve>,
    mask: &[bool],
    n_active: usize,
) -> Array1<f64> {
    let n_channels = curves.len() as f64;
    let mut sum = Array1::zeros(n_active);

    for curve in curves.values() {
        let active_spl: Vec<f64> = curve
            .spl
            .iter()
            .zip(mask.iter())
            .filter(|(_, m)| **m)
            .map(|(s, _)| *s)
            .collect();
        sum += &Array1::from(active_spl);
    }

    sum / n_channels
}

/// Compute octave-spaced weights for log-frequency weighting.
///
/// Weight_i = log2(f_{i+1}) - log2(f_{i-1}), normalized so Σw = n.
/// This gives equal weight per octave of frequency range.
pub(super) fn compute_octave_weights(freq: &Array1<f64>) -> Array1<f64> {
    let n = freq.len();
    let mut weights = Array1::zeros(n);

    let log2_freq: Vec<f64> = freq.iter().map(|&f| f.log2()).collect();

    // Interior points: half the span between neighbors
    for i in 1..n - 1 {
        weights[i] = (log2_freq[i + 1] - log2_freq[i - 1]) / 2.0;
    }
    // Boundary points: half the single-sided span, matching the interior convention
    if n >= 2 {
        weights[0] = (log2_freq[1] - log2_freq[0]) / 2.0;
        weights[n - 1] = (log2_freq[n - 1] - log2_freq[n - 2]) / 2.0;
    }

    // Normalize so sum = n (preserves scale of the residual)
    let total: f64 = weights.sum();
    if total > 0.0 {
        weights *= n as f64 / total;
    }

    weights
}
