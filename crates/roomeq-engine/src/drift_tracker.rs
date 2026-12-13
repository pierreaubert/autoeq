//! Low-rank differentiable sound-speed ($c(T)$) drift tracker (`math-autodiff`, §5.6).
//!
//! Room temperature shifts of $\pm 3\text{–}5^\circ\text{C}$ alter the speed of sound
//! $c(T) \approx 331.3 + 0.606\,T_{^\circ\text{C}}$, stretching all standing-wave modal
//! frequencies below the Schroeder frequency $f_S$ by a single scalar factor
//! $\gamma_c(t) = c(T_{\text{live}}) / c(T_{\text{cal}}) \in [0.97, 1.03]$.
//!
//! Using stack-allocated forward-mode dual numbers ([`math_audio_autodiff::dual::Dual`]),
//! [`SoundSpeedDriftTracker`] jointly estimates $(\gamma_c, g_{\text{dB}}, \tau_0)$
//! from live monitor-microphone spectra without overfitting programme music spectra,
//! and [`retune_modal_biquads`] shifts calibrated modal biquads below $f_S$ to track
//! the live room modes.

use math_audio_autodiff::dual::Dual;
use math_audio_iir_fir::Biquad;

/// Speed of sound in dry air (m/s) at temperature `temp_c` (°C):
/// $c(T) \approx 331.3 + 0.606\,T_{^\circ\text{C}}$.
#[inline]
#[must_use]
pub fn sound_speed_m_per_s(temp_c: f64) -> f64 {
    331.3 + 0.606 * temp_c
}

/// Convert a sound-speed stretch factor $\gamma_c = c(T) / c(T_{\text{ref}})$ back into
/// an estimated room temperature in °C.
#[inline]
#[must_use]
pub fn temperature_from_gamma_c(gamma_c: f64, reference_temp_c: f64) -> f64 {
    let c_live = gamma_c * sound_speed_m_per_s(reference_temp_c);
    (c_live - 331.3) / 0.606
}

/// Configuration for [`SoundSpeedDriftTracker`].
#[derive(Debug, Clone)]
pub struct SoundSpeedDriftConfig {
    /// Lower physical bound on sound-speed stretch factor $\gamma_c$ (default `0.97`, `~-17 °C`).
    pub min_gamma: f64,
    /// Upper physical bound on sound-speed stretch factor $\gamma_c$ (default `1.03`, `~+17 °C`).
    pub max_gamma: f64,
    /// Lower modal tracking band edge in Hz (default `25.0`).
    pub min_freq_hz: f64,
    /// Schroeder transition frequency $f_S$ in Hz; only modes `< schroeder_hz` are tracked.
    pub schroeder_hz: f64,
    /// Calibrated reference room temperature in °C (default `20.0`).
    pub reference_temp_c: f64,
    /// Minimum per-bin magnitude-squared coherence required to admit live music frames.
    pub min_coherence: f64,
    /// Minimum number of excited modal bins required to update $\gamma_c$.
    pub min_active_bins: usize,
    /// Exponential moving-average smoothing factor $\alpha \in (0, 1]$ on $\gamma_c$ updates.
    pub smoothing_alpha: f64,
    /// Maximum differentiable optimization steps per frame (default `28`).
    pub max_steps: usize,
}

impl Default for SoundSpeedDriftConfig {
    fn default() -> Self {
        Self {
            min_gamma: 0.97,
            max_gamma: 1.03,
            min_freq_hz: 25.0,
            schroeder_hz: 250.0,
            reference_temp_c: 20.0,
            min_coherence: 0.55,
            min_active_bins: 8,
            smoothing_alpha: 1.0,
            max_steps: 28,
        }
    }
}

/// Output of one sound-speed drift estimation update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoundSpeedDriftEstimate {
    /// Estimated scalar sound-speed stretch factor $\gamma_c(t) \in [\text{min\_gamma}, \text{max\_gamma}]$.
    pub gamma_c: f64,
    /// Estimated live room temperature in °C.
    pub estimated_temp_c: f64,
    /// Temperature delta $T_{\text{live}} - T_{\text{ref}}$ in °C.
    pub delta_temp_c: f64,
    /// Estimated bulk broadband level offset in dB.
    pub bulk_gain_db: f64,
    /// Estimated bulk propagation time shift in milliseconds.
    pub bulk_delay_ms: f64,
    /// Post-fit weighted RMS magnitude residual in dB across active modal bins.
    pub residual_rms_db: f64,
    /// Number of high-coherence bins below $f_S$ used in this update.
    pub active_bins: usize,
    /// True if live evidence passed the coherence gate and updated $\gamma_c$.
    pub updated: bool,
}

/// Stateful low-rank sound-speed drift tracker backed by `math-autodiff`.
#[derive(Debug, Clone)]
pub struct SoundSpeedDriftTracker {
    cal_freqs_hz: Vec<f64>,
    cal_spl_db: Vec<f64>,
    cal_phase_rad: Option<Vec<f64>>,
    config: SoundSpeedDriftConfig,
    current_gamma_c: f64,
    current_gain_db: f64,
    current_delay_ms: f64,
}

impl SoundSpeedDriftTracker {
    /// Create a new tracker from a calibrated baseline monitor-mic response
    /// `(cal_freqs_hz, cal_spl_db)` and optional unwrapped phase in degrees `cal_phase_deg`.
    #[must_use]
    pub fn new(
        cal_freqs_hz: Vec<f64>,
        cal_spl_db: Vec<f64>,
        cal_phase_deg: Option<Vec<f64>>,
        config: SoundSpeedDriftConfig,
    ) -> Self {
        let n = cal_freqs_hz.len().min(cal_spl_db.len());
        let cal_phase_rad = cal_phase_deg
            .filter(|p| p.len() >= n)
            .map(|p| p[..n].iter().map(|deg| deg.to_radians()).collect());
        Self {
            cal_freqs_hz: cal_freqs_hz[..n].to_vec(),
            cal_spl_db: cal_spl_db[..n].to_vec(),
            cal_phase_rad,
            config,
            current_gamma_c: 1.0,
            current_gain_db: 0.0,
            current_delay_ms: 0.0,
        }
    }

    /// Current smoothed sound-speed stretch factor $\gamma_c$.
    #[inline]
    #[must_use]
    pub fn current_gamma_c(&self) -> f64 {
        self.current_gamma_c
    }

    /// Update the tracker from a live monitor-microphone transfer measurement
    /// `(live_freqs_hz, live_spl_db, live_phase_deg, coherence)`.
    pub fn update(
        &mut self,
        live_freqs_hz: &[f64],
        live_spl_db: &[f64],
        live_phase_deg: Option<&[f64]>,
        coherence: Option<&[f64]>,
    ) -> SoundSpeedDriftEstimate {
        let n_live = live_freqs_hz.len().min(live_spl_db.len());
        if self.cal_freqs_hz.len() < 4 || n_live < 4 {
            return self.unchanged_estimate(0);
        }
        let f_cal_min = self.cal_freqs_hz[0] * 1.04;
        let f_cal_max = self.cal_freqs_hz[self.cal_freqs_hz.len() - 1] * 0.96;
        let band_lo = self.config.min_freq_hz.max(f_cal_min);
        let band_hi = self.config.schroeder_hz.min(f_cal_max);
        if band_hi <= band_lo {
            return self.unchanged_estimate(0);
        }

        // Select high-coherence active bins inside `[band_lo, band_hi]`.
        let mut obs_freqs = Vec::new();
        let mut obs_spl = Vec::new();
        let mut obs_phase_rad = Vec::new();
        let mut obs_weights = Vec::new();
        let has_phase =
            self.cal_phase_rad.is_some() && live_phase_deg.is_some_and(|lp| lp.len() >= n_live);

        for i in 0..n_live {
            let f = live_freqs_hz[i];
            let spl = live_spl_db[i];
            if !f.is_finite() || !spl.is_finite() || f < band_lo || f > band_hi {
                continue;
            }
            let coh = coherence.and_then(|c| c.get(i)).copied().unwrap_or(1.0);
            if !coh.is_finite() || coh < self.config.min_coherence {
                continue;
            }
            obs_freqs.push(f);
            obs_spl.push(spl);
            obs_weights.push(coh.clamp(0.0, 1.0));
            if has_phase && let Some(lp) = live_phase_deg {
                obs_phase_rad.push(lp[i].to_radians());
            }
        }

        let active_bins = obs_freqs.len();
        if active_bins < self.config.min_active_bins {
            return self.unchanged_estimate(active_bins);
        }

        // Optimize `(gamma_c, bulk_gain_db, bulk_delay_ms)` using `Dual<f64, 3>`
        // analytical gradients + Gauss-Newton / Levenberg-Marquardt diagonal preconditioning.
        let mut gamma = self
            .current_gamma_c
            .clamp(self.config.min_gamma, self.config.max_gamma);
        // Initialize bulk gain from weighted mean difference at current `gamma`.
        let mut gain_db = {
            let mut num = 0.0;
            let mut den = 0.0;
            for ((&f, &y), &w) in obs_freqs.iter().zip(obs_spl.iter()).zip(obs_weights.iter()) {
                let cal = eval_cubic_hermite_dual(
                    &self.cal_freqs_hz,
                    &self.cal_spl_db,
                    Dual::<f64, 3>::constant(f / gamma),
                )
                .val;
                num += w * (y - cal);
                den += w;
            }
            if den > 0.0 { num / den } else { 0.0 }
        };
        let mut delay_ms = self.current_delay_ms;

        let weight_sum = obs_weights.iter().sum::<f64>().max(1e-12);
        let max_steps = self.config.max_steps.max(1);

        // Multi-start coarse probe across 5 candidate gammas inside `[min_gamma, max_gamma]`
        // so sharp narrow modal notches cannot trap local gradient descent in a sidelobe!
        let mut best_init_gamma = gamma;
        let mut best_init_loss = f64::INFINITY;
        for step in 0..=8 {
            let frac = step as f64 / 8.0;
            let cand_g =
                self.config.min_gamma + frac * (self.config.max_gamma - self.config.min_gamma);
            let loss = self
                .evaluate_loss_dual(
                    cand_g,
                    gain_db,
                    delay_ms,
                    &obs_freqs,
                    &obs_spl,
                    if has_phase {
                        Some(&obs_phase_rad)
                    } else {
                        None
                    },
                    &obs_weights,
                    weight_sum,
                )
                .0
                .val;
            if loss < best_init_loss {
                best_init_loss = loss;
                best_init_gamma = cand_g;
            }
        }
        gamma = best_init_gamma;

        for _ in 0..max_steps {
            let (loss_dual, diag_hess) = self.evaluate_loss_dual(
                gamma,
                gain_db,
                delay_ms,
                &obs_freqs,
                &obs_spl,
                if has_phase {
                    Some(&obs_phase_rad)
                } else {
                    None
                },
                &obs_weights,
                weight_sum,
            );

            // Damped Newton / Gauss-Newton update along analytical Dual derivatives `loss_dual.eps`.
            let step_gamma = (loss_dual.eps[0] / (diag_hess[0] + 5.0)).clamp(-0.005, 0.005);
            let step_gain = (loss_dual.eps[1] / (diag_hess[1] + 1e-3)).clamp(-3.0, 3.0);
            let step_delay = if has_phase {
                (loss_dual.eps[2] / (diag_hess[2] + 1e-2)).clamp(-0.25, 0.25)
            } else {
                0.0
            };

            let next_gamma =
                (gamma - step_gamma).clamp(self.config.min_gamma, self.config.max_gamma);
            let next_gain = (gain_db - step_gain).clamp(-36.0, 36.0);
            let next_delay = (delay_ms - step_delay).clamp(-5.0, 5.0);

            if (next_gamma - gamma).abs() < 1e-7
                && (next_gain - gain_db).abs() < 1e-5
                && (next_delay - delay_ms).abs() < 1e-6
            {
                gamma = next_gamma;
                gain_db = next_gain;
                delay_ms = next_delay;
                break;
            }
            gamma = next_gamma;
            gain_db = next_gain;
            delay_ms = next_delay;
        }

        let (final_loss, _) = self.evaluate_loss_dual(
            gamma,
            gain_db,
            delay_ms,
            &obs_freqs,
            &obs_spl,
            if has_phase {
                Some(&obs_phase_rad)
            } else {
                None
            },
            &obs_weights,
            weight_sum,
        );

        let alpha = self.config.smoothing_alpha.clamp(0.01, 1.0);
        self.current_gamma_c = ((1.0 - alpha) * self.current_gamma_c + alpha * gamma)
            .clamp(self.config.min_gamma, self.config.max_gamma);
        self.current_gain_db = (1.0 - alpha) * self.current_gain_db + alpha * gain_db;
        self.current_delay_ms = (1.0 - alpha) * self.current_delay_ms + alpha * delay_ms;

        let est_temp = temperature_from_gamma_c(self.current_gamma_c, self.config.reference_temp_c);
        SoundSpeedDriftEstimate {
            gamma_c: self.current_gamma_c,
            estimated_temp_c: est_temp,
            delta_temp_c: est_temp - self.config.reference_temp_c,
            bulk_gain_db: self.current_gain_db,
            bulk_delay_ms: self.current_delay_ms,
            residual_rms_db: final_loss.val.max(0.0).sqrt(),
            active_bins,
            updated: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_loss_dual(
        &self,
        gamma_val: f64,
        gain_val: f64,
        delay_ms_val: f64,
        obs_freqs: &[f64],
        obs_spl: &[f64],
        obs_phase_rad: Option<&[f64]>,
        obs_weights: &[f64],
        weight_sum: f64,
    ) -> (Dual<f64, 3>, [f64; 3]) {
        let gamma = Dual::<f64, 3>::variable(gamma_val, 0);
        let gain = Dual::<f64, 3>::variable(gain_val, 1);
        let delay_ms = Dual::<f64, 3>::variable(delay_ms_val, 2);

        let mut total_loss = Dual::<f64, 3>::zero();
        let mut gauss_newton_diag = [0.0_f64; 3];

        // Gentle physical prior `(gamma - 1.0)^2` preventing drift when spectrum is completely flat!
        let prior_diff = gamma - Dual::one();
        let prior_weight = 2.0_f64;
        total_loss = total_loss + (prior_diff * prior_diff).scale(prior_weight);
        gauss_newton_diag[0] += 2.0 * prior_weight;

        for (idx, (&f, &y_spl)) in obs_freqs.iter().zip(obs_spl.iter()).enumerate() {
            let w = obs_weights[idx] / weight_sum;
            let warped_f = Dual::constant(f) / gamma;
            let pred_spl =
                eval_cubic_hermite_dual(&self.cal_freqs_hz, &self.cal_spl_db, warped_f) + gain;
            let res = pred_spl - Dual::constant(y_spl);
            total_loss = total_loss + (res * res).scale(w);
            for p in 0..3 {
                gauss_newton_diag[p] += 2.0 * w * res.eps[p] * res.eps[p];
            }

            if let (Some(cal_ph), Some(live_ph)) = (&self.cal_phase_rad, obs_phase_rad) {
                // Phase residual: `phi_cal(f / gamma) - 2 * pi * f * (delay_ms / 1000) - phi_live(f)`
                let pred_ph = eval_cubic_hermite_dual(&self.cal_freqs_hz, cal_ph, warped_f)
                    - delay_ms.scale(2.0 * std::f64::consts::PI * f * 0.001);
                let ph_err = pred_ph - Dual::constant(live_ph[idx]);
                // Wrap-safe sinusoidal phase discrepancy `2 * (1 - cos(ph_err)) ≈ ph_err^2`.
                let phase_w = 0.35 * w;
                let term = (Dual::one() - ph_err.cos()).scale(2.0 * phase_w);
                total_loss = total_loss + term;
                for p in 0..3 {
                    gauss_newton_diag[p] += 2.0 * phase_w * ph_err.eps[p] * ph_err.eps[p];
                }
            }
        }
        (total_loss, gauss_newton_diag)
    }

    fn unchanged_estimate(&self, active_bins: usize) -> SoundSpeedDriftEstimate {
        let est_temp = temperature_from_gamma_c(self.current_gamma_c, self.config.reference_temp_c);
        SoundSpeedDriftEstimate {
            gamma_c: self.current_gamma_c,
            estimated_temp_c: est_temp,
            delta_temp_c: est_temp - self.config.reference_temp_c,
            bulk_gain_db: self.current_gain_db,
            bulk_delay_ms: self.current_delay_ms,
            residual_rms_db: 0.0,
            active_bins,
            updated: false,
        }
    }
}

/// Retune all calibrated modal biquad filters below `schroeder_hz` by the estimated
/// sound-speed stretch factor $\gamma_c \in [0.97, 1.03]$ (§5.6.2):
///
/// $$f_{k,\text{live}}(t) = \gamma_c(t) \cdot f_{k,\text{calibrated}} \quad (\forall k: f_{k,\text{calibrated}} < f_S)$$
#[must_use]
pub fn retune_modal_biquads(filters: &[Biquad], gamma_c: f64, schroeder_hz: f64) -> Vec<Biquad> {
    let g = if gamma_c.is_finite() {
        gamma_c.clamp(0.97, 1.03)
    } else {
        1.0
    };
    let nyquist_guard = 0.49;
    filters
        .iter()
        .map(|b| {
            if b.freq < schroeder_hz && b.freq > 0.0 {
                let new_freq = (b.freq * g).clamp(10.0, nyquist_guard * b.srate);
                Biquad::new(b.filter_type, new_freq, b.srate, b.q, b.db_gain)
            } else {
                b.clone()
            }
        })
        .collect()
}

/// Differentiable Catmull-Rom / cubic-Hermite interpolation of `(xs, ys)` at Dual query `xq`.
fn eval_cubic_hermite_dual<const P: usize>(
    xs: &[f64],
    ys: &[f64],
    xq: Dual<f64, P>,
) -> Dual<f64, P> {
    let n = xs.len().min(ys.len());
    if n == 0 {
        return Dual::zero();
    }
    if n == 1 || xq.val <= xs[0] {
        return Dual::constant(ys[0]);
    }
    if xq.val >= xs[n - 1] {
        return Dual::constant(ys[n - 1]);
    }

    let idx = xs[..n].partition_point(|&x| x < xq.val);
    let i1 = idx.min(n - 1);
    let i0 = i1.saturating_sub(1);
    let h = (xs[i1] - xs[i0]).max(1e-12);
    let t = (xq - Dual::constant(xs[i0])).scale(1.0 / h);

    // Finite-difference secant slopes m0, m1 for C1-smooth derivatives across grid knots!
    let slope = |a: usize, b: usize| -> f64 { (ys[b] - ys[a]) / (xs[b] - xs[a]).max(1e-12) };
    let m0 = if i0 == 0 {
        slope(0, 1)
    } else {
        0.5 * (slope(i0 - 1, i0) + slope(i0, i1))
    };
    let m1 = if i1 + 1 >= n {
        slope(i0, i1)
    } else {
        0.5 * (slope(i0, i1) + slope(i1, i1 + 1))
    };

    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = t3.scale(2.0) - t2.scale(3.0) + Dual::one();
    let h10 = t3 - t2.scale(2.0) + t;
    let h01 = t2.scale(3.0) - t3.scale(2.0);
    let h11 = t3 - t2;

    h00.scale(ys[i0]) + h10.scale(h * m0) + h01.scale(ys[i1]) + h11.scale(h * m1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use math_audio_iir_fir::BiquadFilterType;

    /// Synthetic 3-mode room response below 250 Hz scaled by sound-speed stretch `gamma`.
    fn modal_room_spl_and_phase(
        freqs_hz: &[f64],
        gamma: f64,
        gain_db: f64,
        delay_ms: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let base_modes = [(46.0, 14.0, 11.0), (78.5, 16.0, 9.5), (132.0, 12.0, -8.0)];
        let mut spl = Vec::with_capacity(freqs_hz.len());
        let mut phase_deg = Vec::with_capacity(freqs_hz.len());
        for &f in freqs_hz {
            let mut db = 75.0 + gain_db;
            for &(f0, q, amp_db) in &base_modes {
                let fm = f0 * gamma;
                let x = (f - fm) / (fm / (2.0 * q));
                db += amp_db / (1.0 + x * x);
            }
            let ph = -360.0 * f * (delay_ms * 0.001) - 45.0 * ((f / (46.0 * gamma)).atan());
            spl.push(db);
            phase_deg.push(ph);
        }
        (spl, phase_deg)
    }

    #[test]
    fn drift_tracker_recovers_plus_4c_temperature_shift_and_retunes_modal_biquads() {
        let freqs: Vec<f64> = (0..360).map(|i| 22.0 + i as f64 * 0.65).collect();
        let (cal_spl, cal_phase) = modal_room_spl_and_phase(&freqs, 1.0, 0.0, 0.0);

        let cfg = SoundSpeedDriftConfig::default();
        let mut tracker =
            SoundSpeedDriftTracker::new(freqs.clone(), cal_spl, Some(cal_phase), cfg.clone());

        // Simulate +4 °C room temperature rise (`20 °C -> 24 °C`, gamma_true ≈ 1.007058)
        // plus +2.3 dB music volume change and +0.18 ms air-path delay shift.
        let gamma_true = sound_speed_m_per_s(24.0) / sound_speed_m_per_s(20.0);
        let (live_spl, live_phase) = modal_room_spl_and_phase(&freqs, gamma_true, 2.3, 0.18);
        let coherence = vec![0.92; freqs.len()];

        let est = tracker.update(&freqs, &live_spl, Some(&live_phase), Some(&coherence));
        assert!(est.updated);
        assert!(
            (est.gamma_c - gamma_true).abs() < 6e-4,
            "expected gamma_c within 6e-4 of {gamma_true:.6}, got {:.6}",
            est.gamma_c
        );
        assert!(
            (est.delta_temp_c - 4.0).abs() < 0.35,
            "expected +4.0 °C temperature estimate, got {:+.2} °C",
            est.delta_temp_c
        );

        // Verify `retune_modal_biquads` shifts LF modal notches (< 250 Hz) while leaving >= 250 Hz untouched.
        let calibrated_filters = vec![
            Biquad::new(BiquadFilterType::Peak, 46.0, 48_000.0, 14.0, -11.0),
            Biquad::new(BiquadFilterType::Peak, 78.5, 48_000.0, 16.0, -9.5),
            Biquad::new(BiquadFilterType::Peak, 1_200.0, 48_000.0, 2.0, -2.5),
        ];
        let retuned = retune_modal_biquads(&calibrated_filters, est.gamma_c, 250.0);
        assert!((retuned[0].freq - 46.0 * est.gamma_c).abs() < 1e-6);
        assert!((retuned[1].freq - 78.5 * est.gamma_c).abs() < 1e-6);
        assert_eq!(
            retuned[2].freq, 1_200.0,
            "above-Schroeder EQ must not shift"
        );
    }

    #[test]
    fn drift_tracker_holds_safe_bounds_on_low_coherence_or_colored_music_spectra() {
        let freqs: Vec<f64> = (0..200).map(|i| 25.0 + i as f64 * 1.1).collect();
        let (cal_spl, _) = modal_room_spl_and_phase(&freqs, 1.0, 0.0, 0.0);
        let mut tracker = SoundSpeedDriftTracker::new(
            freqs.clone(),
            cal_spl,
            None,
            SoundSpeedDriftConfig::default(),
        );

        // 1. Low-coherence silent/sparse passage must not update gamma_c.
        let low_coh = vec![0.15; freqs.len()];
        let wild_spl: Vec<f64> = freqs
            .iter()
            .map(|f| 95.0 - 15.0 * (f * 0.2).sin())
            .collect();
        let held = tracker.update(&freqs, &wild_spl, None, Some(&low_coh));
        assert!(!held.updated);
        assert_eq!(held.gamma_c, 1.0);

        // 2. Extreme unphysical perturbation with high coherence stays strictly clamped in [0.97, 1.03].
        let high_coh = vec![0.95; freqs.len()];
        let (extreme_spl, _) = modal_room_spl_and_phase(&freqs, 1.12, -8.0, 0.0);
        let bounded = tracker.update(&freqs, &extreme_spl, None, Some(&high_coh));
        assert!((0.97..=1.03).contains(&bounded.gamma_c));
    }
}
