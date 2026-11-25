//! FIR-versus-IIR realized cost comparison (latency, pre-main energy,
//! target error) at a stated sample rate and tap budget.

use super::{
    Curve, FirDesignError, generate_kirkeby_correction_checked,
    resolve_target_db_on_measurement_grid,
};

/// Realized cost of one correction realization on a named playback path.
#[derive(Debug, Clone, PartialEq)]
pub struct RealizationCost {
    /// RMS corrected-response error against the target inside the
    /// comparison band, in dB (plain mean over measurement-grid bins).
    pub target_error_rms_db: f64,
    /// 95th-percentile absolute corrected-response error in the band.
    pub target_error_p95_db: f64,
    /// Delay of the impulse-response main tap, in samples and ms.
    pub main_tap_latency_samples: usize,
    pub main_tap_latency_ms: f64,
    /// Fraction of impulse energy arriving before the main tap.
    pub pre_main_energy_ratio: f64,
    /// Largest pre-main sample relative to the main tap, in dB
    /// (`f64::NEG_INFINITY` when there is no pre-main sample).
    pub pre_main_peak_db: f64,
}

/// FIR-versus-IIR cost comparison at one sample rate and tap budget.
#[derive(Debug, Clone, PartialEq)]
pub struct FirIirCostReport {
    pub sample_rate_hz: f64,
    pub n_taps: usize,
    pub band_hz: [f64; 2],
    pub fir: RealizationCost,
    pub iir: RealizationCost,
}

fn realization_cost(
    impulse: &[f64],
    gain_db: &[f64],
    measurement: &Curve,
    target_db: &[f64],
    band: [f64; 2],
    sample_rate: f64,
) -> RealizationCost {
    let errors: Vec<f64> = measurement
        .freq
        .iter()
        .zip(measurement.spl.iter())
        .zip(gain_db)
        .zip(target_db)
        .filter(|(((freq, _), _), _)| **freq >= band[0] && **freq <= band[1])
        .map(|(((_, spl), gain), target)| spl + gain - target)
        .collect();
    let rms = (errors.iter().map(|e| e * e).sum::<f64>() / errors.len().max(1) as f64).sqrt();
    let mut absolute: Vec<f64> = errors.iter().map(|e| e.abs()).collect();
    absolute.sort_by(f64::total_cmp);
    let p95 = absolute
        .get(((absolute.len() as f64 * 0.95) as usize).min(absolute.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0.0);
    let main_index = impulse
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map_or(0, |(index, _)| index);
    let total_energy: f64 = impulse.iter().map(|v| v * v).sum();
    let pre_energy: f64 = impulse[..main_index].iter().map(|v| v * v).sum();
    let main = impulse.get(main_index).copied().unwrap_or(0.0).abs();
    let pre_peak = impulse[..main_index]
        .iter()
        .map(|v| v.abs())
        .fold(0.0, f64::max);
    RealizationCost {
        target_error_rms_db: rms,
        target_error_p95_db: p95,
        main_tap_latency_samples: main_index,
        main_tap_latency_ms: main_index as f64 * 1000.0 / sample_rate,
        pre_main_energy_ratio: if total_energy > 0.0 {
            pre_energy / total_energy
        } else {
            0.0
        },
        pre_main_peak_db: if main > 0.0 && pre_peak > 0.0 {
            20.0 * (pre_peak / main).log10()
        } else {
            f64::NEG_INFINITY
        },
    }
}

/// Compare a Kirkeby FIR correction against an IIR biquad cascade on the
/// same measurement, target, band, sample rate, and tap budget.
///
/// The FIR side is designed with the checked Kirkeby variant; the IIR
/// side is the caller's cascade as designed (zero initial state). Both
/// realized responses are measured on the measurement grid inside
/// `[min_freq, max_freq]`, and both impulse responses are truncated to
/// `n_taps` so latency and pre-main energy describe the same budget a
/// playback target would spend. This is an offline electrical
/// comparison; a device claim still needs that device's measured
/// impulse at its actual rate.
///
/// # Errors
/// Propagates the checked FIR design validation errors.
#[allow(clippy::too_many_arguments)]
pub fn compare_fir_iir_cost(
    measurement: &Curve,
    target: &Curve,
    iir: &[math_audio_iir_fir::Biquad],
    sample_rate: f64,
    n_taps: usize,
    min_freq: f64,
    max_freq: f64,
) -> Result<FirIirCostReport, FirDesignError> {
    let fir_coeffs = generate_kirkeby_correction_checked(
        measurement,
        target,
        sample_rate,
        n_taps,
        min_freq,
        max_freq,
    )?;
    let target_db = resolve_target_db_on_measurement_grid(measurement.freq.clone(), target);
    let band = [min_freq, max_freq];

    let fir_gain_db: Vec<f64> = measurement
        .freq
        .iter()
        .map(|&freq| {
            let omega = std::f64::consts::TAU * freq / sample_rate;
            let response: num_complex::Complex64 = fir_coeffs
                .iter()
                .enumerate()
                .map(|(n, coeff)| num_complex::Complex64::from_polar(*coeff, -omega * n as f64))
                .sum();
            20.0 * response.norm().log10()
        })
        .collect();

    let mut cascade: Vec<math_audio_iir_fir::Biquad> = iir.to_vec();
    let mut iir_impulse = vec![0.0; n_taps];
    for (n, sample) in iir_impulse.iter_mut().enumerate() {
        let mut value = if n == 0 { 1.0 } else { 0.0 };
        for biquad in &mut cascade {
            value = biquad.process(value);
        }
        *sample = value;
    }
    let iir_gain_db: Vec<f64> = measurement
        .freq
        .iter()
        .map(|&freq| {
            let response = iir
                .iter()
                .fold(num_complex::Complex64::new(1.0, 0.0), |acc, biquad| {
                    acc * biquad.complex_response(freq)
                });
            20.0 * response.norm().log10()
        })
        .collect();

    Ok(FirIirCostReport {
        sample_rate_hz: sample_rate,
        n_taps,
        band_hz: band,
        fir: realization_cost(
            &fir_coeffs,
            &fir_gain_db,
            measurement,
            &target_db,
            band,
            sample_rate,
        ),
        iir: realization_cost(
            &iir_impulse,
            &iir_gain_db,
            measurement,
            &target_db,
            band,
            sample_rate,
        ),
    })
}
