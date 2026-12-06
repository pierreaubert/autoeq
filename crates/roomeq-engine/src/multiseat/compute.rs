use super::consts::SFM_EPS;
use super::consts::spl_from_complex_responses;
use super::interpolate::interpolate_all_measurements;
use super::helpers::allpass_complex_response;
use super::multi_seat_measurements::MultiSeatMeasurements;
use super::multi_seat_measurements::create_eval_frequency_grid;
use super::types::MultiSeatOptimizationResult;
use crate::Curve;
use crate::error::{AutoeqError, Result};
use math_audio_iir_fir::{Biquad, BiquadFilterType};
use ndarray::Array1;
use num_complex::Complex64;
use std::f64::consts::PI;

/// Compute the per-seat combined subwoofer responses for an optimized
/// multi-seat solution.
///
/// The returned curves share the same log-spaced evaluation grid used by the
/// MSO optimizer and include the optimized per-sub gain, delay, polarity, and
/// all-pass filters. SPL is derived from complex summation; phase is retained
/// for downstream diagnostics and future phase-aware processing.
pub fn compute_multiseat_combined_curves(
    measurements: &MultiSeatMeasurements,
    result: &MultiSeatOptimizationResult,
    freq_range: (f64, f64),
    sample_rate: f64,
) -> Result<Vec<Curve>> {
    let (min_freq, max_freq) = freq_range;
    let Some((common_min, common_max)) = crate::analysis::frequency_grid::common_frequency_range(
        measurements.measurements.iter().flat_map(|sub| sub.iter()),
    ) else {
        return Err(AutoeqError::InvalidMeasurement {
            message: "MSO measurements do not share a valid overlapping frequency range"
                .to_string(),
        });
    };
    let eval_min = min_freq.max(common_min);
    let eval_max = max_freq.min(common_max);
    if eval_min >= eval_max {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "MSO frequency range [{:.1}, {:.1}] Hz does not overlap all measurements [{:.1}, {:.1}] Hz",
                min_freq, max_freq, common_min, common_max
            ),
        });
    }

    let freqs = create_eval_frequency_grid(measurements, eval_min, eval_max);
    let interpolated = interpolate_all_measurements(measurements, &freqs)?;
    let complex = compute_combined_complex_responses(
        &interpolated,
        &freqs,
        &result.gains,
        &result.delays,
        &result.polarities,
        &result.allpass_filters,
        sample_rate,
        eval_min,
        eval_max,
    );

    let eval_freqs: Vec<f64> = freqs
        .iter()
        .copied()
        .filter(|f| *f >= eval_min && *f <= eval_max)
        .collect();

    Ok(complex
        .into_iter()
        .map(|seat| {
            let spl: Vec<f64> = seat
                .iter()
                .map(|response| 20.0 * response.norm().max(SFM_EPS).log10())
                .collect();
            let phase: Vec<f64> = seat
                .iter()
                .map(|response| response.arg().to_degrees())
                .collect();
            Curve {
                freq: Array1::from(eval_freqs.clone()),
                spl: Array1::from(spl),
                phase: Some(Array1::from(phase)),
                ..Default::default()
            }
        })
        .collect())
}

/// Compute combined SPL response at each seat for given gains/delays.
/// Returns `responses[seat_idx][freq_idx]` in dB SPL, only for frequencies
/// within `[min_freq, max_freq]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_combined_responses(
    interpolated: &[Vec<Vec<Complex64>>], // [sub][seat][freq]
    freqs: &Array1<f64>,
    gains: &[f64],
    delays: &[f64],
    polarities: &[bool],
    allpass_filters: &[Vec<(f64, f64)>],
    sample_rate: f64,
    min_freq: f64,
    max_freq: f64,
) -> Vec<Vec<f64>> {
    let complex = compute_combined_complex_responses(
        interpolated,
        freqs,
        gains,
        delays,
        polarities,
        allpass_filters,
        sample_rate,
        min_freq,
        max_freq,
    );
    spl_from_complex_responses(&complex)
}
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_combined_complex_responses(
    interpolated: &[Vec<Vec<Complex64>>], // [sub][seat][freq]
    freqs: &Array1<f64>,
    gains: &[f64],
    delays: &[f64],
    polarities: &[bool],
    allpass_filters: &[Vec<(f64, f64)>],
    sample_rate: f64,
    min_freq: f64,
    max_freq: f64,
) -> Vec<Vec<Complex64>> {
    let num_subs = interpolated.len();
    let num_seats = interpolated[0].len();
    let in_band: Vec<(usize, f64)> = freqs
        .iter()
        .enumerate()
        .filter_map(|(idx, &f)| (f >= min_freq && f <= max_freq).then_some((idx, f)))
        .collect();
    let n_band = in_band.len();

    // Hoist per-sub gain, polarity, delay phasor, and allpass transfer out of
    // the seat loop: these depend only on `(sub_idx, freq)` and are identical
    // across all listening seats.
    let mut sub_transfers = vec![Complex64::new(0.0, 0.0); num_subs * n_band];
    for sub_idx in 0..num_subs {
        let gain_linear = 10.0_f64.powf(gains[sub_idx] / 20.0);
        let polarity = if polarities.get(sub_idx).copied().unwrap_or(false) {
            -1.0
        } else {
            1.0
        };
        let gain_signed = gain_linear * polarity;
        let delay_s = delays[sub_idx] / 1000.0;
        let allpasses: Vec<Biquad> = allpass_filters
            .get(sub_idx)
            .map(|filters| {
                filters
                    .iter()
                    .map(|&(freq, q)| {
                        Biquad::new(BiquadFilterType::AllPass, freq, sample_rate, q, 0.0)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let row = &mut sub_transfers[sub_idx * n_band..(sub_idx + 1) * n_band];
        for (dst, &(_, f)) in row.iter_mut().zip(&in_band) {
            let delay_phase = Complex64::from_polar(gain_signed, -2.0 * PI * f * delay_s);
            let mut transfer = delay_phase;
            for allpass in &allpasses {
                transfer *= allpass_complex_response(allpass, f);
            }
            *dst = transfer;
        }
    }

    let mut seat_responses: Vec<Vec<Complex64>> = Vec::with_capacity(num_seats);
    for seat_idx in 0..num_seats {
        let mut combined_response = vec![Complex64::new(0.0, 0.0); n_band];
        for (sub_idx, sub_data) in interpolated.iter().enumerate() {
            let seat_curve = &sub_data[seat_idx];
            let row = &sub_transfers[sub_idx * n_band..(sub_idx + 1) * n_band];
            for ((dst, &(freq_idx, _)), &transfer) in combined_response
                .iter_mut()
                .zip(&in_band)
                .zip(row.iter())
            {
                *dst += seat_curve[freq_idx] * transfer;
            }
        }
        seat_responses.push(combined_response);
    }

    seat_responses
}
