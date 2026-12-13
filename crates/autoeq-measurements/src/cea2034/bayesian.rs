//! Spinorama-informed Bayesian Speaker vs. Room decomposition (§5.2).
//!
//! Given CEA-2034 anechoic radiation data (`ON`, `LW`, `ER`, `SP`, `PIR`):
//! 1. [`compute_directivity_coherence`] extracts directional coherence
//!    $\rho_{\text{dir}}(f) \in [0, 1]$ across angles so shared-angle transducer
//!    errors can be inverted safely while directivity mismatches / crossover
//!    flares cap EQ authority.
//! 2. [`post_eq_pir_target`] computes the intrinsic in-room steady-state target
//!    $T_{\text{room}}(f) = \text{PIR}_{\text{anechoic}}(f) + C_1(f)$ after
//!    Pass-1 speaker pre-correction.
//! 3. [`bayesian_room_residual`] separates pure boundary loading and modal
//!    coloration from loudspeaker directivity, returning the residual curve and
//!    $\text{DI}(f)$-scaled Pass-2 per-bin precision weights.

use autoeq_core::iir::Biquad;
use autoeq_core::{Curve, SpinoramaBundle, interpolate_log_space, mean_over_log_frequency};
use ndarray::Array1;

/// Type alias matching the Pillar 5 Spinorama data contract.
pub type SpinoramaData = SpinoramaBundle;

/// Default directivity-step scale $\sigma_{\text{DI}}$ in dB for
/// [`compute_directivity_coherence`].
pub const DEFAULT_DIRECTIVITY_SIGMA_DB: f64 = 1.5;

/// Fit a 1st-order linear trend $a + b \ln(f)$ over `[min_hz, max_hz]` (falling
/// back to all positive finite frequencies when fewer than 2 points lie in the
/// reference band) so smooth natural monopole-to-beaming directivity slope is
/// separated from localized directivity steps and crossover flares.
fn fit_log_freq_trend(
    freq: &Array1<f64>,
    values: &Array1<f64>,
    min_hz: f64,
    max_hz: f64,
) -> (f64, f64) {
    let collect = |use_band: bool| -> (usize, f64, f64, f64, f64) {
        let mut n = 0usize;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for (&f, &y) in freq.iter().zip(values.iter()) {
            if !f.is_finite() || f <= 0.0 || !y.is_finite() {
                continue;
            }
            if use_band && !(min_hz..=max_hz).contains(&f) {
                continue;
            }
            let x = f.ln();
            n += 1;
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        (n, sx, sy, sxx, sxy)
    };

    let mut stats = collect(true);
    if stats.0 < 2 {
        stats = collect(false);
    }
    let (n, sx, sy, sxx, sxy) = stats;
    if n == 0 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let mean_y = sy / nf;
    if n < 2 {
        return (mean_y, 0.0);
    }
    let denom = nf * sxx - sx * sx;
    if denom.abs() <= 1e-12 {
        return (mean_y, 0.0);
    }
    let b = (nf * sxy - sx * sy) / denom;
    let a = (sy - b * sx) / nf;
    (a, b)
}

/// Compute directional coherence $\rho_{\text{dir}}(f) \in [0, 1]$ across
/// `On Axis`, `Listening Window`, and `Sound Power` on `spinorama.on_axis.freq`
/// using [`DEFAULT_DIRECTIVITY_SIGMA_DB`].
///
/// $$\rho_{\text{dir}}(f) = \exp\!\left(-\frac{\operatorname{Var}(\tilde{\text{ON}}(f), \tilde{\text{LW}}(f), \tilde{\text{SP}}(f))}{\sigma_{\text{DI}}^2}\right)$$
///
/// Where `ON`, `LW`, and `SP` co-vary (shared-angle transducer errors),
/// $\rho_{\text{dir}}(f) \approx 1$. Where directivity flares or mismatches across
/// radiation angles, $\rho_{\text{dir}}(f) \to 0$.
pub fn compute_directivity_coherence(spinorama: &SpinoramaData) -> Array1<f64> {
    compute_directivity_coherence_with_sigma(spinorama, DEFAULT_DIRECTIVITY_SIGMA_DB)
}

/// Compute directional coherence $\rho_{\text{dir}}(f) \in [0, 1]$ with an
/// explicit directivity-variance scale $\sigma_{\text{DI}}$ (dB).
pub fn compute_directivity_coherence_with_sigma(
    spinorama: &SpinoramaData,
    sigma_di_db: f64,
) -> Array1<f64> {
    let freq = &spinorama.on_axis.freq;
    let n = freq.len();
    if n == 0 {
        return Array1::zeros(0);
    }
    let sigma_sq = sigma_di_db.max(0.1).powi(2);

    let lw =
        if spinorama.listening_window.freq.len() == n && spinorama.listening_window.freq == *freq {
            spinorama.listening_window.spl.clone()
        } else {
            interpolate_log_space(freq, &spinorama.listening_window).spl
        };
    let sp = if spinorama.sound_power.freq.len() == n && spinorama.sound_power.freq == *freq {
        spinorama.sound_power.spl.clone()
    } else {
        interpolate_log_space(freq, &spinorama.sound_power).spl
    };
    let on = &spinorama.on_axis.spl;

    // Detrend smooth directivity tilt (ON - LW) and (SP - LW) so smooth beaming
    // retains high coherence while localized directivity steps / crossover flares
    // exhibit full inter-angle variance.
    let on_minus_lw = on - &lw;
    let sp_minus_lw = &sp - &lw;
    let (a_on, b_on) = fit_log_freq_trend(freq, &on_minus_lw, 200.0, 16_000.0);
    let (a_sp, b_sp) = fit_log_freq_trend(freq, &sp_minus_lw, 200.0, 16_000.0);

    let mut coherence = Array1::zeros(n);
    for i in 0..n {
        let f = freq[i];
        if !f.is_finite() || f <= 0.0 {
            coherence[i] = 0.0;
            continue;
        }
        let lnf = f.ln();
        let d_on = on_minus_lw[i] - (a_on + b_on * lnf);
        let d_lw = 0.0_f64;
        let d_sp = sp_minus_lw[i] - (a_sp + b_sp * lnf);
        let mean = (d_on + d_lw + d_sp) / 3.0;
        let var = ((d_on - mean).powi(2) + (d_lw - mean).powi(2) + (d_sp - mean).powi(2)) / 3.0;
        coherence[i] = if var.is_finite() {
            (-var / sigma_sq).exp().clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
    coherence
}

/// Compute the expected post-Pass-1 in-room steady-state target curve:
/// $$T_{\text{room}}(f) = \text{PIR}_{\text{anechoic}}(f) + C_1(f)$$
/// evaluated on `spinorama.estimated_in_room.freq`.
pub fn post_eq_pir_target(spinorama: &SpinoramaData, pass1_filters: &[Biquad]) -> Curve {
    let pir = &spinorama.estimated_in_room;
    let mut spl = pir.spl.clone();
    for filter in pass1_filters {
        spl += &filter.np_log_result(&pir.freq);
    }
    Curve {
        freq: pir.freq.clone(),
        spl,
        phase: None,
        resolution: Some(pir.retained_resolution()),
        ..Default::default()
    }
}

/// Separate pure room boundary loading & modal coloration from the speaker's
/// post-Pass-1 predicted in-room response $T_{\text{room}}(f)$, returning:
/// 1. `residual_room_curve`: `in_room_curve.spl - aligned(T_room(f))`
/// 2. `bayesian_weights`: per-bin Pass-2 weights in `[0, 1]` combining full
///    modal authority below `schroeder_hz` with $\rho_{\text{dir}}(f)$ and
///    $\text{DI}(f)$-scaled prior precision above `schroeder_hz`.
pub fn bayesian_room_residual(
    in_room_curve: &Curve,
    post_eq_pir: &Curve,
    spinorama: &SpinoramaData,
    schroeder_hz: f64,
) -> (Curve, Array1<f64>) {
    let grid = &in_room_curve.freq;
    let pir_on_grid = interpolate_log_space(grid, post_eq_pir);
    let room_ref = mean_over_log_frequency(grid, &in_room_curve.spl, 500.0, 2_000.0)
        .or_else(|| mean_over_log_frequency(grid, &in_room_curve.spl, 100.0, 10_000.0))
        .unwrap_or(0.0);
    let pir_ref = mean_over_log_frequency(grid, &pir_on_grid.spl, 500.0, 2_000.0)
        .or_else(|| mean_over_log_frequency(grid, &pir_on_grid.spl, 100.0, 10_000.0))
        .unwrap_or(0.0);
    let aligned_pir = &pir_on_grid.spl + (room_ref - pir_ref);
    let residual = Curve {
        freq: grid.clone(),
        spl: &in_room_curve.spl - &aligned_pir,
        phase: None,
        resolution: Some(in_room_curve.retained_resolution()),
        ..Default::default()
    };

    // Interpolate directional coherence and SP DI onto `in_room_curve.freq`.
    let coh_native = compute_directivity_coherence(spinorama);
    let coh_curve = Curve {
        freq: spinorama.on_axis.freq.clone(),
        spl: coh_native,
        ..Default::default()
    };
    let coh_grid = interpolate_log_space(grid, &coh_curve).spl;
    let sp_di_grid = interpolate_log_space(grid, &spinorama.sp_di).spl;

    let fs = schroeder_hz.max(40.0);
    let mut weights = Array1::ones(grid.len());
    for i in 0..grid.len() {
        let f = grid[i];
        let rho = coh_grid[i].clamp(0.0, 1.0);
        // Higher directivity index (beaming speaker) implies higher confidence in
        // direct-vs-room prior prediction and stronger protection against room-comb
        // inversion above Schroeder.
        let di_db = sp_di_grid[i].max(0.0);
        let di_precision = 1.0 / (1.0 + 0.15 * di_db);
        // Above Schroeder, Pass-1 already corrected shared-angle transducer
        // errors; Pass-2 weights scale down by rho^3 * di_precision (down to
        // 0 at directivity-mismatch flares) so directivity steps and early-
        // reflection combs are never boosted.
        let upper_w = (rho * rho * rho * di_precision).clamp(0.0, 0.65);
        if f <= fs * 0.8 {
            weights[i] = 1.0;
        } else if f < fs * 1.4 {
            // Continuous linear transition across Schroeder boundary into `upper_w`.
            let alpha = ((f - fs * 0.8) / (fs * 0.6)).clamp(0.0, 1.0);
            weights[i] = (1.0 - alpha) + alpha * upper_w;
        } else {
            weights[i] = upper_w;
        }
    }

    (residual, weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SpinoramaBundleBuilder;
    use autoeq_core::iir::BiquadFilterType;

    #[test]
    fn directivity_coherence_distinguishes_transducer_error_from_directivity_mismatch() {
        let n = 128;
        let freq = Array1::logspace(10.0, 50.0_f64.log10(), 16_000.0_f64.log10(), n);

        // Smooth natural DI slope: LW = 85 dB, ON = 85.5 dB, SP tilts -1 dB/oct above 200 Hz.
        // Plus:
        // - Shared-angle transducer error at 900 Hz (-4 dB on ON, LW, ER, and SP alike)
        // - Directivity mismatch at 2,200 Hz (ON/LW dip -2.5 dB while SP flares +3.5 dB)
        let mut on_spl = Array1::zeros(n);
        let mut lw_spl = Array1::zeros(n);
        let mut er_spl = Array1::zeros(n);
        let mut sp_spl = Array1::zeros(n);

        for (i, &f) in freq.iter().enumerate() {
            let shared_err = -4.0 * (-0.5 * ((f / 900.0).ln() / 0.12).powi(2)).exp();
            let dir_mismatch_front = -2.5 * (-0.5 * ((f / 2_200.0).ln() / 0.12).powi(2)).exp();
            let dir_mismatch_power = 3.5 * (-0.5 * ((f / 2_200.0).ln() / 0.12).powi(2)).exp();
            let smooth_di = -1.2 * (f / 200.0).max(1.0).log2();

            on_spl[i] = 85.5 + shared_err + dir_mismatch_front;
            lw_spl[i] = 85.0 + shared_err + dir_mismatch_front;
            er_spl[i] = 83.0 + 0.5 * smooth_di + shared_err + 0.3 * dir_mismatch_power;
            sp_spl[i] = 81.5 + smooth_di + shared_err + dir_mismatch_power;
        }

        let mk = |spl: Array1<f64>| Curve {
            freq: freq.clone(),
            spl,
            ..Default::default()
        };
        let bundle = SpinoramaBundleBuilder::new()
            .on_axis(mk(on_spl))
            .listening_window(mk(lw_spl))
            .early_reflections(mk(er_spl))
            .sound_power(mk(sp_spl))
            .build()
            .unwrap();

        let rho = compute_directivity_coherence(&bundle);
        assert_eq!(rho.len(), n);
        let idx_900 = freq
            .iter()
            .enumerate()
            .min_by(|a, b| (*a.1 - 900.0).abs().total_cmp(&(*b.1 - 900.0).abs()))
            .unwrap()
            .0;
        let idx_2200 = freq
            .iter()
            .enumerate()
            .min_by(|a, b| (*a.1 - 2_200.0).abs().total_cmp(&(*b.1 - 2_200.0).abs()))
            .unwrap()
            .0;

        assert!(
            rho[idx_900] > 0.90,
            "shared-angle transducer error at 900 Hz should have high coherence, got {:.3}",
            rho[idx_900]
        );
        assert!(
            rho[idx_2200] < 0.25,
            "directivity mismatch at 2.2 kHz should have low coherence, got {:.3}",
            rho[idx_2200]
        );

        // Verify post_eq_pir_target adds Pass-1 filter response C1(f) to PIR.
        let fix_900 = Biquad::new(BiquadFilterType::Peak, 900.0, 48_000.0, 4.0, 4.0);
        let pir_target = post_eq_pir_target(&bundle, &[fix_900]);
        assert!(
            (pir_target.spl[idx_900] - (bundle.estimated_in_room.spl[idx_900] + 4.0)).abs() < 0.15,
            "post_eq_pir_target should reflect +4 dB Pass-1 correction at 900 Hz"
        );
    }
}
