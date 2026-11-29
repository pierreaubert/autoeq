use crate::Curve;
use autoeq_optim::loss::DriversLossData;
use math_audio_iir_fir::{Biquad, BiquadFilterType};
use ndarray::Array1;
use num_complex::Complex64;
use roomeq_model::OptimizerConfig;
use std::error::Error;
use std::f64::consts::PI;

pub(super) fn allpass_frequency_bounds(
    config: &OptimizerConfig,
) -> Result<(f64, f64), Box<dyn Error>> {
    let [active_min_freq, active_max_freq] = config.active_correction_band();
    let min_freq = active_min_freq.max(20.0);
    let max_freq = active_max_freq.min(200.0);
    if max_freq <= min_freq {
        return Err(format!(
            "Multi-sub all-pass optimization requires a non-zero frequency range after clamping to 20-200 Hz, got [{min_freq:.1}, {max_freq:.1}] Hz"
        )
        .into());
    }
    Ok((min_freq, max_freq))
}

/// Conservative common RBJ pole-bandwidth bounds over the complete AP band.
/// This numerical sampling/smoothing bound does not qualify capture timing.
pub(super) fn allpass_q_bounds(
    measurements: &[Curve],
    config: &OptimizerConfig,
    sample_rate: f64,
    band: (f64, f64),
) -> Option<(f64, f64)> {
    if !config.min_q.is_finite()
        || !config.max_q.is_finite()
        || config.min_q <= 0.0
        || config.max_q < config.min_q
    {
        return None;
    }
    let support = autoeq_core::resolution::MeasurementResolution::combine(
        measurements.iter().map(|c| c.retained_resolution()),
    )?;
    let width = support
        .max_width_octaves([band.0, band.1])?
        .max(1.0 / config.smooth_n.max(1) as f64);
    // Bilinear warping is greatest at the upper endpoint below Nyquist.
    // A common cap keeps every searched center bounded without changing the
    // candidate between objective evaluation and emission.
    let cap = support.max_peak_q(band.1, sample_rate, width)?;
    let minimum = config.min_q.max(0.3);
    let maximum = config.max_q.min(5.0).min(cap);
    (minimum <= maximum).then_some((minimum, maximum))
}

/// Compute combined multi-sub response with per-sub all-pass filters.
pub(super) fn compute_combined_with_allpass(
    data: &DriversLossData,
    gains: &[f64],
    delays: &[f64],
    allpass_filters: &[(f64, f64)],
    sample_rate: f64,
) -> Array1<f64> {
    compute_combined_with_allpass_complex(data, gains, delays, allpass_filters, sample_rate)
        .mapv(|z| 20.0 * z.norm().max(1e-12).log10())
}

/// Compute the complex multi-sub response with per-sub all-pass filters.
pub(super) fn compute_combined_with_allpass_complex(
    data: &DriversLossData,
    gains: &[f64],
    delays: &[f64],
    allpass_filters: &[(f64, f64)],
    sample_rate: f64,
) -> Array1<Complex64> {
    let n_drivers = data.drivers.len();

    // Prepare driver curves on the common grid while preserving measured
    // absolute/relative SPL (same contract as the MSO loss path): resample
    // only, never normalize per driver.
    let driver_curves: Vec<Curve> = data
        .drivers
        .iter()
        .map(|d| {
            autoeq_core::interpolate_response(
                &data.freq_grid,
                &Curve {
                    freq: d.freq.clone(),
                    spl: d.spl.clone(),
                    phase: d.phase.clone(),
                    ..Default::default()
                },
            )
        })
        .collect();

    // Sum complex responses
    let mut combined_complex = Array1::<Complex64>::zeros(data.freq_grid.len());

    for i in 0..n_drivers {
        let mag_factor = 10.0_f64.powf(gains[i] / 20.0);
        let delay_s = delays[i] / 1000.0;
        let (ap_freq, ap_q) = allpass_filters[i];
        let ap_biquad = Biquad::new(BiquadFilterType::AllPass, ap_freq, sample_rate, ap_q, 0.0);

        for j in 0..data.freq_grid.len() {
            let f = data.freq_grid[j];
            let spl = driver_curves[i].spl[j];

            // Driver complex response
            let z_driver = if let Some(phase) = &driver_curves[i].phase {
                let phi = phase[j].to_radians();
                let m = 10.0_f64.powf(spl / 20.0);
                Complex64::from_polar(m, phi)
            } else {
                let m = 10.0_f64.powf(spl / 20.0);
                Complex64::new(m, 0.0)
            };

            // Delay phase
            let phi_delay = -2.0 * PI * f * delay_s;
            let z_delay = Complex64::from_polar(1.0, phi_delay);

            // All-pass complex response
            let z_allpass = allpass_complex_response(&ap_biquad, f);

            combined_complex[j] += z_driver * mag_factor * z_delay * z_allpass;
        }
    }

    combined_complex
}

/// Compute complex frequency response of an all-pass biquad at frequency f.
pub(super) fn allpass_complex_response(biquad: &Biquad, f: f64) -> Complex64 {
    let (a1, a2, b0, b1, b2) = biquad.constants();
    let omega = 2.0 * PI * f / biquad.srate;
    let z_inv = Complex64::from_polar(1.0, -omega);
    let z_inv2 = z_inv * z_inv;

    let num = b0 + b1 * z_inv + b2 * z_inv2;
    let den = 1.0 + a1 * z_inv + a2 * z_inv2;

    num / den
}

#[cfg(test)]
mod resolution_tests {
    use super::*;

    #[test]
    fn resampling_cannot_raise_the_allpass_q_ceiling() {
        let original = Curve {
            freq: Array1::from_vec(vec![20.0, 40.0, 80.0, 160.0, 200.0]),
            spl: Array1::zeros(5),
            phase: Some(Array1::zeros(5)),
            ..Default::default()
        };
        let grid = Array1::from_iter((0..1000).map(|i| 20.0 * 10.0_f64.powf(i as f64 / 999.0)));
        let dense = autoeq_core::interpolate_response(&grid, &original);
        let config = OptimizerConfig::default();
        let sparse = allpass_q_bounds(&[original], &config, 48_000.0, (20.0, 200.0)).unwrap();
        let densified = allpass_q_bounds(&[dense], &config, 48_000.0, (20.0, 200.0)).unwrap();
        assert_eq!(sparse, densified);
        assert!(sparse.1 < 0.67);
    }
}
