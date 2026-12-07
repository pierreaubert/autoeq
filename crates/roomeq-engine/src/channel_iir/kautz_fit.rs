//! Fixed-pole fitting of the dry-plus-bank Kautz playback transfer.
//!
//! Linear basis coefficients are searched against a logarithmic magnitude
//! objective. Bounds apply to the sampled composite transfer, not coefficients.
//! The guard grid includes DC, Nyquist, measurement bins, and pole neighborhoods;
//! it is a numerical guard, not a continuous-frequency extremum certificate.

use std::ops::RangeInclusive;

use autoeq_core::{AutoeqError, Curve, Result};
use math_audio_iir_fir::KautzFilter;
use num_complex::Complex64;
use roomeq_model::OptimizerConfig;

fn invalid(message: &str) -> AutoeqError {
    AutoeqError::OptimizationFailed {
        message: format!("Kautz playback fit: {message}"),
    }
}

/// Fit real coefficients using the same complex response as playback.
pub(super) fn fit_playback_gains(
    bank: &mut KautzFilter,
    correction: &Curve,
    band: RangeInclusive<f64>,
    config: &OptimizerConfig,
) -> Result<()> {
    if bank.sections.is_empty()
        || !bank.srate.is_finite()
        || bank.srate <= 0.0
        || correction.freq.len() < 2
        || correction.freq.len() != correction.spl.len()
        || correction
            .freq
            .iter()
            .any(|f| !f.is_finite() || *f <= 0.0 || *f >= bank.srate / 2.0)
        || correction
            .freq
            .windows(2)
            .into_iter()
            .any(|pair| pair[0] >= pair[1])
        || correction.spl.iter().any(|value| !value.is_finite())
        || !config.min_db.is_finite()
        || !config.max_db.is_finite()
        || config.min_db > 0.0
        || config.max_db < 0.0
        || config.max_iter == 0
    {
        return Err(invalid(
            "requires finite ordered data, gain bounds containing unity, and a nonzero search budget",
        ));
    }
    let min_power = 10.0_f64.powf(config.min_db / 10.0);
    let max_power = 10.0_f64.powf(config.max_db / 10.0);
    if min_power <= 0.0 || !max_power.is_finite() {
        return Err(invalid("gain bounds exceed the numerical power range"));
    }

    let mut frequencies = correction.freq.to_vec();
    let measured_count = frequencies.len();
    let mut targets = correction.spl.to_vec();
    let mut weights = Vec::with_capacity(measured_count);
    for i in 0..measured_count {
        let left = if i == 0 {
            frequencies[i]
        } else {
            frequencies[i - 1]
        };
        let right = if i + 1 == measured_count {
            frequencies[i]
        } else {
            frequencies[i + 1]
        };
        weights.push(0.5 * (right.ln() - left.ln()));
        // Outside active correction support, penalize departure from unity,
        // not the loudspeaker's natural rolloff. No response is extrapolated.
        if !band.contains(&frequencies[i]) {
            targets[i] = 0.0;
        }
    }
    let total_weight: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= total_weight;
    }

    // Logarithmic guards cover the digital band including both endpoints.
    // Pole-local guards resolve narrow modes even on sparse measurement grids.
    const GUARD_INTERVALS: usize = 4096;
    frequencies.push(0.0);
    let nyquist = bank.srate / 2.0;
    let guard_low = correction.freq[0].min(1.0).min(nyquist / 2.0);
    for i in 0..=GUARD_INTERVALS {
        frequencies.push(guard_low * (nyquist / guard_low).powf(i as f64 / GUARD_INTERVALS as f64));
    }
    for section in &bank.sections {
        let bandwidth = -section.pole_radius.ln() * bank.srate / std::f64::consts::PI;
        for offset in -128..=128 {
            let frequency = section.pole_freq + offset as f64 * bandwidth / 16.0;
            if (0.0..=nyquist).contains(&frequency) {
                frequencies.push(frequency);
            }
        }
    }
    let mut columns = vec![Vec::with_capacity(frequencies.len()); bank.sections.len()];
    for frequency in frequencies {
        let mut chain = Complex64::new(1.0, 0.0);
        for (section, column) in bank.sections.iter().zip(&mut columns) {
            column.push(section.basis_response(frequency, bank.srate, chain));
            chain *= section.allpass_response(frequency, bank.srate);
        }
    }
    if columns
        .iter()
        .flatten()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        return Err(invalid("nonfinite basis response"));
    }
    let scales: Vec<f64> = columns
        .iter()
        .map(|column| {
            column
                .iter()
                .map(|value| value.norm())
                .fold(0.0_f64, f64::max)
        })
        .collect();
    if scales
        .iter()
        .any(|scale| !scale.is_finite() || *scale <= 0.0)
    {
        return Err(invalid("nonfinite or degenerate basis"));
    }
    for (column, scale) in columns.iter_mut().zip(&scales) {
        for value in column {
            *value /= *scale;
        }
    }
    let mut response = vec![Complex64::new(1.0, 0.0); columns[0].len()];
    let mut coefficients = vec![0.0; columns.len()];
    let k = columns.len();
    let total_bins = response.len();

    let eval_response = |resp: &[Complex64]| -> f64 {
        let mut sum = 0.0;
        for (i, current) in resp.iter().enumerate() {
            let power = current.norm_sqr();
            if !power.is_finite() || power < min_power || power > max_power {
                return f64::INFINITY;
            }
            if i < measured_count {
                let err = 10.0 * power.log10() - targets[i];
                sum += weights[i] * err * err;
            }
        }
        sum
    };

    let mut best_loss = eval_response(&response);
    if !best_loss.is_finite() {
        return Err(invalid("nonfinite baseline objective"));
    }

    // Analytical damped Gauss-Newton (Levenberg-Marquardt) on the affine
    // Kautz transfer `H(c) = 1 + B * c`, converging in ~10-25 iterations
    // instead of 50,000 coordinate step-halving probes.
    let db_scale = 20.0 / std::f64::consts::LN_10;
    let mut lambda = 1e-3_f64;
    let mut trial_response = vec![Complex64::default(); total_bins];
    let mut j_row = vec![0.0_f64; k];
    let max_gn_iters = config.max_iter.min(80);

    for _ in 0..max_gn_iters {
        let mut h_mat = nalgebra::DMatrix::<f64>::zeros(k, k);
        let mut grad = nalgebra::DVector::<f64>::zeros(k);

        for i in 0..measured_count {
            let cur = response[i];
            let power = cur.norm_sqr().max(1e-30);
            let w = weights[i];
            let res = 10.0 * power.log10() - targets[i];
            let coeff = db_scale / power;
            for c in 0..k {
                let b = columns[c][i];
                j_row[c] = coeff * (cur.re * b.re + cur.im * b.im);
            }
            for r in 0..k {
                let wr = w * j_row[r];
                grad[r] += wr * res;
                for c in r..k {
                    h_mat[(r, c)] += wr * j_row[c];
                }
            }
        }
        for r in 0..k {
            for c in (r + 1)..k {
                h_mat[(c, r)] = h_mat[(r, c)];
            }
        }
        if grad.amax() < 1e-10 {
            break;
        }

        let mut accepted = false;
        for _ in 0..12 {
            let mut damped = h_mat.clone();
            for r in 0..k {
                let diag = damped[(r, r)].abs().max(1e-8);
                damped[(r, r)] += lambda * diag;
            }
            let step_vec = damped
                .clone()
                .cholesky()
                .map(|chol| chol.solve(&(-&grad)))
                .or_else(|| damped.lu().solve(&(-&grad)));
            let Some(delta_c) = step_vec else {
                lambda = (lambda * 10.0).min(1e10);
                continue;
            };
            if !delta_c.iter().all(|v| v.is_finite()) {
                lambda = (lambda * 10.0).min(1e10);
                continue;
            }
            // Backtracking line search enforcing guard-grid power bounds.
            let mut alpha = 1.0_f64;
            for _ in 0..12 {
                trial_response.copy_from_slice(&response);
                for (c, &dc) in delta_c.iter().enumerate() {
                    let scaled = alpha * dc;
                    if scaled != 0.0 {
                        for (dst, basis) in trial_response.iter_mut().zip(&columns[c]) {
                            *dst += *basis * scaled;
                        }
                    }
                }
                let candidate_loss = eval_response(&trial_response);
                if candidate_loss < best_loss {
                    let rel_improvement = (best_loss - candidate_loss) / best_loss.max(1e-12);
                    best_loss = candidate_loss;
                    std::mem::swap(&mut response, &mut trial_response);
                    for (coeff, &dc) in coefficients.iter_mut().zip(delta_c.iter()) {
                        *coeff += alpha * dc;
                    }
                    lambda = (lambda * 0.3).max(1e-10);
                    accepted = true;
                    if rel_improvement < 1e-10 && (alpha * delta_c.amax()) < 1e-7 {
                        lambda = f64::INFINITY; // signal convergence
                    }
                    break;
                }
                alpha *= 0.5;
            }
            if accepted {
                break;
            }
            lambda = (lambda * 10.0).min(1e10);
        }
        if !accepted || !lambda.is_finite() {
            break;
        }
    }

    for ((section, coefficient), scale) in bank.sections.iter_mut().zip(coefficients).zip(scales) {
        section.gain = coefficient / scale;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    fn curve_from_bank(bank: &KautzFilter) -> Curve {
        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 601);
        let spl = freq.mapv(|f| {
            20.0 * (Complex64::new(1.0, 0.0) + bank.complex_response(f))
                .norm()
                .log10()
        });
        Curve {
            freq,
            spl,
            ..Curve::default()
        }
    }

    #[test]
    fn kautz_playback_fit_recovers_representable_complex_bank_across_rates() {
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            let modes = [(75.0, 8.0), (135.0, 10.0)];
            let mut oracle = KautzFilter::from_room_modes(&modes, rate);
            oracle.sections[0].gain = -0.025;
            oracle.sections[1].gain = 0.018;
            let correction = curve_from_bank(&oracle);
            let mut fitted = KautzFilter::from_room_modes(&modes, rate);
            let config = OptimizerConfig {
                min_db: -3.0,
                max_db: 3.0,
                max_iter: 800,
                ..OptimizerConfig::default()
            };
            fit_playback_gains(&mut fitted, &correction, 20.0..=20_000.0, &config).unwrap();
            // The validation grid differs from both the data and guard grids.
            let mut max_error = 0.0_f64;
            for i in 0..=3000 {
                let f = 20.0 * 1000.0_f64.powf(i as f64 / 3000.0);
                let expected = Complex64::new(1.0, 0.0) + oracle.complex_response(f);
                let actual = Complex64::new(1.0, 0.0) + fitted.complex_response(f);
                max_error = max_error.max((actual - expected).norm());
            }
            assert!(max_error < 1e-5, "{rate}: complex error {max_error}");
        }
    }

    #[test]
    fn kautz_playback_fit_enforces_realized_limits_on_independent_dense_grid() {
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            let mut bank = KautzFilter::from_room_modes(&[(70.0, 20.0), (103.0, 12.0)], rate);
            let mut correction = curve_from_bank(&bank);
            correction.spl.fill(12.0);
            let config = OptimizerConfig {
                min_db: -0.5,
                max_db: 0.2,
                max_iter: 300,
                ..OptimizerConfig::default()
            };
            fit_playback_gains(&mut bank, &correction, 20.0..=20_000.0, &config).unwrap();
            for i in 0..=32768 {
                let f = if i == 0 {
                    0.0
                } else {
                    (rate / 2.0).powf(i as f64 / 32768.0)
                };
                let gain = 20.0
                    * (Complex64::new(1.0, 0.0) + bank.complex_response(f))
                        .norm()
                        .log10();
                assert!(
                    (-0.501..=0.201).contains(&gain),
                    "{rate} Hz at {f} Hz: {gain} dB"
                );
            }
        }
    }

    #[test]
    fn kautz_playback_fit_preserves_identity_and_ignores_out_of_band_target() {
        let mut bank = KautzFilter::from_room_modes(&[(100.0, 8.0)], 48_000.0);
        let mut correction = curve_from_bank(&bank);
        for (&frequency, target) in correction.freq.iter().zip(&mut correction.spl) {
            if !(50.0..=200.0).contains(&frequency) {
                *target = 15.0;
            }
        }
        bank.sections[0].gain = 99.0;
        fit_playback_gains(
            &mut bank,
            &correction,
            50.0..=200.0,
            &OptimizerConfig::default(),
        )
        .unwrap();
        assert_eq!(bank.sections[0].gain, 0.0);
    }

    #[test]
    fn kautz_playback_fit_rejects_invalid_power_or_data() {
        let mut bank = KautzFilter::from_room_modes(&[(100.0, 8.0)], 48_000.0);
        let correction = curve_from_bank(&bank);
        for config in [
            OptimizerConfig {
                min_db: 1.0,
                ..OptimizerConfig::default()
            },
            OptimizerConfig {
                max_db: -1.0,
                ..OptimizerConfig::default()
            },
            OptimizerConfig {
                max_db: f64::NAN,
                ..OptimizerConfig::default()
            },
            OptimizerConfig {
                max_iter: 0,
                ..OptimizerConfig::default()
            },
        ] {
            assert!(fit_playback_gains(&mut bank, &correction, 20.0..=20_000.0, &config).is_err());
        }
        let mut invalid_curve = correction.clone();
        invalid_curve.freq[1] = invalid_curve.freq[0];
        assert!(
            fit_playback_gains(
                &mut bank,
                &invalid_curve,
                20.0..=20_000.0,
                &OptimizerConfig::default()
            )
            .is_err()
        );
    }
}
