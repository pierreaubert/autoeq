
use super::interpolate::interpolate_log_space;
use super::helpers::NORMALIZE_HIGH_FREQ;
use super::helpers::NORMALIZE_LOW_FREQ;
use super::helpers::mean_over_log_frequency;
use crate::Curve;
use ndarray::Array1;

/// Subtract the log-frequency-weighted mean over the requested band.
pub fn normalize_response(
    curve: &Curve,
    minimum_frequency: f64,
    maximum_frequency: f64,
) -> Array1<f64> {
    mean_over_log_frequency(
        &curve.freq,
        &curve.spl,
        minimum_frequency,
        maximum_frequency,
    )
    .map_or_else(|| curve.spl.clone(), |mean| curve.spl.clone() - mean)
}

/// Interpolate and normalize over the standard 1–2 kHz band.
pub fn normalize_and_interpolate_response(
    output_frequencies: &Array1<f64>,
    curve: &Curve,
) -> Curve {
    normalize_and_interpolate_response_with_range(
        output_frequencies,
        curve,
        NORMALIZE_LOW_FREQ,
        NORMALIZE_HIGH_FREQ,
    )
}

/// Resolve an active normalization band restricted to the curve's actual measured
/// support and the target output span, plus whether the band had to fall back
/// outside `[minimum_frequency, maximum_frequency]` for a band-limited curve.
fn effective_normalization_band(
    output_frequencies: &Array1<f64>,
    curve: &Curve,
    minimum_frequency: f64,
    maximum_frequency: f64,
) -> Option<((f64, f64), bool)> {
    let curve_lo = curve.freq.first().copied().unwrap_or(0.0);
    let curve_hi = curve.freq.last().copied().unwrap_or(0.0);
    let grid_lo = output_frequencies.first().copied().unwrap_or(0.0);
    let grid_hi = output_frequencies.last().copied().unwrap_or(0.0);
    let overlap_lo = curve_lo.max(grid_lo);
    let overlap_hi = curve_hi.min(grid_hi);
    let req_lo = minimum_frequency.max(overlap_lo);
    let req_hi = maximum_frequency.min(overlap_hi);
    if req_lo > 0.0 && req_hi >= req_lo * 1.05 {
        Some(((req_lo, req_hi), false))
    } else if overlap_lo > 0.0 && overlap_hi > overlap_lo {
        Some(((overlap_lo, overlap_hi), true))
    } else {
        None
    }
}

/// Interpolate and normalize over a caller-selected frequency band.
pub fn normalize_and_interpolate_response_with_range(
    output_frequencies: &Array1<f64>,
    curve: &Curve,
    minimum_frequency: f64,
    maximum_frequency: f64,
) -> Curve {
    let mut interpolated = interpolate_log_space(output_frequencies, curve);
    if let Some(((norm_lo, norm_hi), is_fallback)) = effective_normalization_band(
        output_frequencies,
        curve,
        minimum_frequency,
        maximum_frequency,
    ) && let Some(mean) =
        mean_over_log_frequency(&interpolated.freq, &interpolated.spl, norm_lo, norm_hi)
            .filter(|m| m.is_finite() && (!is_fallback || m.abs() > 1.0))
    {
        interpolated.spl -= mean;
        if let Some(noise_floor) = interpolated.noise_floor_db.as_mut() {
            *noise_floor -= mean;
        }
    }
    interpolated
}
