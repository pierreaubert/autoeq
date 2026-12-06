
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

/// Interpolate and normalize over a caller-selected frequency band.
pub fn normalize_and_interpolate_response_with_range(
    output_frequencies: &Array1<f64>,
    curve: &Curve,
    minimum_frequency: f64,
    maximum_frequency: f64,
) -> Curve {
    let mut interpolated = interpolate_log_space(output_frequencies, curve);
    interpolated.spl = normalize_response(&interpolated, minimum_frequency, maximum_frequency);
    interpolated
}
