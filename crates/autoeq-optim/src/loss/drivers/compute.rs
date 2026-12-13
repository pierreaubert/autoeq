use super::super::flat::flat_loss;
use super::build::build_crossover_filters_for_driver;
use super::build::build_fir_crossover_coefficients_for_driver;
use super::crossover_type::CrossoverType;
use super::drivers_loss_data::DriversLossData;
use super::helpers::biquad_complex_response;
use super::helpers::fir_complex_response;
use crate::Curve;
use ndarray::Array1;
use num_complex::Complex64;
use std::f64::consts::PI;

/// Interpolate and prepare driver curves on a common frequency grid
///
/// For every topology, including crossovers, the measured absolute
/// and relative SPL is preserved: each driver is only resampled to the common
/// grid. Normalizing each driver separately would erase the calibrated level
/// relationship between subs before interference is computed (a flat 80 dB
/// sub and a flat 70 dB sub must still sum to ~82.4 dB in phase, not 6 dB).
/// Flatness normalization belongs to the combined-sum loss, not the inputs.
fn prepare_driver_curves(data: &DriversLossData, _crossover_freqs: &[f64]) -> Vec<Curve> {
    data.drivers
        .iter()
        .map(|driver| {
            let curve = Curve {
                freq: driver.freq.clone(),
                spl: driver.spl.clone(),
                phase: driver.phase.clone(),
                ..Default::default()
            };
            // Crossover DSP acts on calibrated measurements. Independent passband
            // normalization changes relative source levels without exporting those
            // hidden trims, so the predicted response no longer matches playback.
            //
            // Edges hold instead of slope-extrapolating: a band-limited driver
            // (e.g. a subwoofer measured to 200 Hz on a grid spanning to 20 kHz)
            // must not invent hundreds of dB from one noisy edge bin. The held
            // level is then shaped by that driver's crossover low-pass, which
            // attenuates it to negligibility outside its passband.
            autoeq_core::interpolate_log_space_hold_edges(&data.freq_grid, &curve)
        })
        .collect()
}

/// Validate driver arguments (shared by combined and per-driver functions)
fn validate_driver_args(
    data: &DriversLossData,
    gains: &[f64],
    crossover_freqs: &[f64],
    delays: Option<&[f64]>,
) {
    let n_drivers = data.drivers.len();
    assert_eq!(gains.len(), n_drivers);
    if !matches!(data.crossover_type, CrossoverType::None) {
        assert_eq!(crossover_freqs.len(), n_drivers - 1);
    }
    if let Some(d) = delays {
        assert_eq!(d.len(), n_drivers);
    }
}

/// Compute the complex response of a single driver at all frequency points
/// from a precomputed static driver complex vector `z_base`.
#[allow(clippy::too_many_arguments)]
fn accumulate_single_driver_complex_into(
    freq_grid: &Array1<f64>,
    z_base: &Array1<Complex64>,
    gain: f64,
    delay_s: f64,
    filters: &[(f64, crate::iir::Biquad)],
    fir_filters: &[Vec<f64>],
    sample_rate: f64,
    accum: &mut Array1<Complex64>,
) {
    let mag_factor = 10.0_f64.powf(gain / 20.0);
    let has_delay = delay_s != 0.0;
    let has_filters = !filters.is_empty() || !fir_filters.is_empty();

    for j in 0..freq_grid.len() {
        let f = freq_grid[j];
        let mut z = z_base[j] * mag_factor;

        if has_delay {
            let (s, c) = (-2.0 * PI * f * delay_s).sin_cos();
            z *= Complex64::new(c, s);
        }
        if has_filters {
            for (_, biquad) in filters {
                z *= biquad_complex_response(biquad, f);
            }
            for coeffs in fir_filters {
                z *= fir_complex_response(coeffs, f, sample_rate);
            }
        }

        accum[j] += z;
    }
}

fn build_fallback_driver_complex(
    data: &DriversLossData,
    crossover_freqs: &[f64],
) -> Vec<Array1<Complex64>> {
    prepare_driver_curves(data, crossover_freqs)
        .into_iter()
        .map(|curve| {
            Array1::from_iter((0..data.freq_grid.len()).map(|j| {
                let m = 10.0_f64.powf(curve.spl[j] / 20.0);
                if let Some(ref phase) = curve.phase {
                    Complex64::from_polar(m, phase[j].to_radians())
                } else {
                    Complex64::new(m, 0.0)
                }
            }))
        })
        .collect()
}

/// Compute the combined frequency response of multiple drivers with crossovers, gains, and delays
///
/// # Arguments
/// * `data` - DriversLossData containing driver measurements and crossover type
/// * `gains` - Gain in dB for each driver
/// * `crossover_freqs` - Crossover frequencies between successive driver pairs
/// * `delays` - Optional delay in ms for each driver
/// * `sample_rate` - Sample rate for filter design
///
/// # Returns
/// * Combined frequency response in dB on the common frequency grid
pub fn compute_drivers_combined_response(
    data: &DriversLossData,
    gains: &[f64],
    crossover_freqs: &[f64],
    delays: Option<&[f64]>,
    sample_rate: f64,
) -> Array1<f64> {
    let combined_complex = compute_drivers_combined_response_complex(
        data,
        gains,
        crossover_freqs,
        delays,
        sample_rate,
    );
    combined_complex.mapv(|z| 20.0 * z.norm().max(1e-12).log10())
}

/// Compute the combined complex response of all drivers.
///
/// Same logic as `compute_drivers_combined_response()` but returns the raw
/// complex sum so that both magnitude (SPL) and phase can be extracted.
pub fn compute_drivers_combined_response_complex(
    data: &DriversLossData,
    gains: &[f64],
    crossover_freqs: &[f64],
    delays: Option<&[f64]>,
    sample_rate: f64,
) -> Array1<Complex64> {
    validate_driver_args(data, gains, crossover_freqs, delays);

    let n_drivers = data.drivers.len();
    let fallback;
    let base_complex: &[Array1<Complex64>] = match data.valid_cached_driver_complex() {
        Some(cached) => cached,
        None => {
            fallback = build_fallback_driver_complex(data, crossover_freqs);
            &fallback
        }
    };

    let mut combined_complex = Array1::<Complex64>::zeros(data.freq_grid.len());

    for i in 0..n_drivers {
        let delay_s = delays.map(|d| d[i]).unwrap_or(0.0) / 1000.0;
        let filters = build_crossover_filters_for_driver(
            i,
            n_drivers,
            data.crossover_type,
            crossover_freqs,
            sample_rate,
        );
        let fir_filters = build_fir_crossover_coefficients_for_driver(
            i,
            n_drivers,
            data.crossover_type,
            crossover_freqs,
            sample_rate,
        );
        accumulate_single_driver_complex_into(
            &data.freq_grid,
            &base_complex[i],
            gains[i],
            delay_s,
            &filters,
            &fir_filters,
            sample_rate,
            &mut combined_complex,
        );
    }

    combined_complex
}

/// Compute per-driver frequency responses with crossovers, gains, and delays applied
///
/// Same logic as `compute_drivers_combined_response()` but returns individual
/// driver responses instead of summing them into a single combined response.
///
/// # Arguments
/// * `data` - DriversLossData containing driver measurements and crossover type
/// * `gains` - Gain in dB for each driver
/// * `crossover_freqs` - Crossover frequencies between successive driver pairs
/// * `delays` - Optional delay in ms for each driver
/// * `sample_rate` - Sample rate for filter design
///
/// # Returns
/// * Vec of per-driver frequency responses in dB on the common frequency grid
pub fn compute_per_driver_responses(
    data: &DriversLossData,
    gains: &[f64],
    crossover_freqs: &[f64],
    delays: Option<&[f64]>,
    sample_rate: f64,
) -> Vec<Array1<f64>> {
    validate_driver_args(data, gains, crossover_freqs, delays);

    let n_drivers = data.drivers.len();
    let fallback;
    let base_complex: &[Array1<Complex64>] = match data.valid_cached_driver_complex() {
        Some(cached) => cached,
        None => {
            fallback = build_fallback_driver_complex(data, crossover_freqs);
            &fallback
        }
    };

    let mut results = Vec::with_capacity(n_drivers);
    for i in 0..n_drivers {
        let delay_s = delays.map(|d| d[i]).unwrap_or(0.0) / 1000.0;
        let filters = build_crossover_filters_for_driver(
            i,
            n_drivers,
            data.crossover_type,
            crossover_freqs,
            sample_rate,
        );
        let fir_filters = build_fir_crossover_coefficients_for_driver(
            i,
            n_drivers,
            data.crossover_type,
            crossover_freqs,
            sample_rate,
        );
        let mut driver_complex = Array1::<Complex64>::zeros(data.freq_grid.len());
        accumulate_single_driver_complex_into(
            &data.freq_grid,
            &base_complex[i],
            gains[i],
            delay_s,
            &filters,
            &fir_filters,
            sample_rate,
            &mut driver_complex,
        );
        results.push(driver_complex.mapv(|z| 20.0 * z.norm().max(1e-12).log10()));
    }

    results
}

pub(crate) fn drivers_flat_loss_from_response(
    data: &DriversLossData,
    combined_response: &Array1<f64>,
    min_freq: f64,
    max_freq: f64,
) -> f64 {
    let mut sum = 0.0;
    let mut count = 0;
    for i in 0..data.freq_grid.len() {
        let freq = data.freq_grid[i];
        if freq >= min_freq && freq <= max_freq {
            sum += combined_response[i];
            count += 1;
        }
    }
    let mean = if count > 0 { sum / count as f64 } else { 0.0 };
    let normalized = combined_response - mean;
    flat_loss(&data.freq_grid, &normalized, min_freq, max_freq)
}

/// Compute the loss for multi-driver crossover optimization
///
/// # Arguments
/// * `data` - DriversLossData containing driver measurements
/// * `gains` - Gain in dB for each driver
/// * `crossover_freqs` - Crossover frequencies between successive driver pairs
/// * `sample_rate` - Sample rate for filter design
/// * `min_freq` - Minimum frequency for loss evaluation
/// * `max_freq` - Maximum frequency for loss evaluation
///
/// # Returns
/// * Loss value (lower is better)
pub fn drivers_flat_loss(
    data: &DriversLossData,
    gains: &[f64],
    crossover_freqs: &[f64],
    delays: Option<&[f64]>,
    sample_rate: f64,
    min_freq: f64,
    max_freq: f64,
) -> f64 {
    let combined_response =
        compute_drivers_combined_response(data, gains, crossover_freqs, delays, sample_rate);
    drivers_flat_loss_from_response(data, &combined_response, min_freq, max_freq)
}
