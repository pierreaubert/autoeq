use crate::Curve;
use crate::PeqModel;
use crate::config_adapter::{OptimizerConfigExt, apply_tilt_stage};
use autoeq_optim::loss::LossType;
use roomeq_model::OptimizerConfig;

/// Reference speed of sound in m/s at 20 °C: $c(20) = 331.3 + 0.606 \times 20 = 343.42$.
pub const ROOM_REFERENCE_SOUND_SPEED_M_S: f64 = 331.3 + 0.606 * 20.0;

/// Linearized temperature derivative $dc/dT$ in m/(s·°C).
pub const SOUND_SPEED_TEMP_SLOPE_M_S_PER_C: f64 = 0.606;

/// Temperature-margin robust static modal Q ceiling (§5.6):
///
/// Keeping modal frequency drift $\Delta f / f_0 = \Delta c / c_0$ within 10%
/// of the biquad half-power bandwidth ($\Delta f_{-3\text{dB}} / f_0 = 1/Q$, i.e.
/// $2 Q\,\Delta c / c_0 \le 0.10$) bounds peak-dip doublet degradation below
/// `~0.6 dB`:
/// $$Q_{\text{robust}}(\Delta T) = \frac{c_0}{20\,\Delta c} \approx \frac{1}{0.0353\,\Delta T}$$
/// (`~9.4` for `±3 °C`, `~5.7` for `±5 °C`).
/// Returns `None` when `delta_t_c` is non-positive or non-finite.
#[must_use]
pub fn temperature_robust_q_cap(delta_t_c: f64) -> Option<f64> {
    if !delta_t_c.is_finite() || delta_t_c <= 0.0 {
        return None;
    }
    let delta_c = SOUND_SPEED_TEMP_SLOPE_M_S_PER_C * delta_t_c;
    Some(ROOM_REFERENCE_SOUND_SPEED_M_S / (20.0 * delta_c))
}

/// Relative sound-speed perturbation $\epsilon = \Delta c / c_0$ for $\pm \Delta T$ (°C).
#[must_use]
pub fn temperature_sound_speed_epsilon(delta_t_c: f64) -> Option<f64> {
    if !delta_t_c.is_finite() || delta_t_c <= 0.0 {
        return None;
    }
    Some((SOUND_SPEED_TEMP_SLOPE_M_S_PER_C * delta_t_c) / ROOM_REFERENCE_SOUND_SPEED_M_S)
}

pub(super) fn apply_resolution_guard(
    objective: &mut autoeq_optim::ObjectiveData,
    curve: &Curve,
    config: &OptimizerConfig,
) {
    let schroeder_hz = roomeq_model::auto_tune::resolved_schroeder_hz(config).unwrap_or(250.0);
    let low_freq_max_q = config
        .temperature_margin_c
        .and_then(temperature_robust_q_cap)
        .map(|q_robust| (schroeder_hz, q_robust.max(config.min_q)));
    objective.peak_resolution_guard = Some(autoeq_optim::optim::PeakResolutionGuard {
        support: curve.retained_resolution(),
        minimum_q: config.min_q,
        maximum_q: config.max_q,
        boost_max_q: Some(1.8_f64.min(config.max_q).max(config.min_q)),
        low_freq_max_q,
        smoothing_octaves: if objective.smooth {
            1.0 / objective.smooth_n.max(1) as f64
        } else {
            0.0
        },
    });
    if config.temperature_quadrature {
        objective.temperature_warp_epsilon = config
            .temperature_margin_c
            .and_then(temperature_sound_speed_epsilon);
    }
}

/// Whether any evaluated frequency can host a peak whose broadest
/// permitted shape the retained support warrants. Mirrors the combined
/// cap and minimum the resolution projection applies across the primary
/// objective and its sub-objectives.
fn resolution_supports_any_placement(objective: &autoeq_optim::ObjectiveData) -> bool {
    fn collect<'a>(
        objective: &'a autoeq_optim::ObjectiveData,
        guards: &mut Vec<(&'a autoeq_optim::optim::PeakResolutionGuard, f64)>,
    ) {
        if let Some(guard) = &objective.peak_resolution_guard {
            guards.push((guard, objective.srate));
        }
        if let Some(multi) = &objective.multi_objective {
            for sub_objective in &multi.objectives {
                collect(sub_objective, guards);
            }
        }
    }
    let mut guards = Vec::new();
    collect(objective, &mut guards);
    if guards.is_empty() {
        return true;
    }
    objective.freqs.iter().any(|&frequency| {
        let mut cap = f64::INFINITY;
        let mut minimum = 0.0_f64;
        for (guard, srate) in &guards {
            let Some(local_cap) =
                guard
                    .support
                    .max_peak_q(frequency, *srate, guard.smoothing_octaves)
            else {
                return false;
            };
            let mut guard_max_q = guard.maximum_q;
            if let Some((cutoff_hz, q_robust)) = guard.low_freq_max_q
                && frequency <= cutoff_hz
            {
                guard_max_q = guard_max_q.min(q_robust.max(guard.minimum_q.max(0.1)));
            }
            cap = cap.min(local_cap.min(guard_max_q));
            minimum = minimum.max(guard.minimum_q.max(0.1));
        }
        cap >= minimum
    })
}

pub(super) fn resolution_refusal_identity_loss(
    objective: &autoeq_optim::ObjectiveData,
    evidence: &autoeq_optim::optim::OptimizerRunEvidence,
) -> Option<f64> {
    // Keep the failed optimizer receipt intact. Only a native bandwidth
    // refusal can take this path; cancellation and malformed configuration
    // continue through their existing typed error handling.
    if evidence.converged
        || evidence.best_effort
        || (objective.peak_resolution_guard.is_none() && objective.multi_objective.is_none())
    {
        return None;
    }
    // Error-aborting backends surface the refusal in their status, while
    // population backends absorb refused candidates as infinite fitness
    // and finish with a generic non-convergence status. Detect the total
    // refusal structurally there: no evaluated frequency can host the
    // broadest permitted peak within the retained support.
    if !evidence.status.contains("measurement resolution")
        && resolution_supports_any_placement(objective)
    {
        return None;
    }
    let loss = autoeq_optim::optim::compute_fitness_penalties_ref(&[], objective);
    if !loss.is_finite() {
        return None;
    }
    log::warn!(
        "  Measurement bandwidth refused PEQ correction; retaining uncorrected response: {}",
        evidence.status
    );
    Some(loss)
}

pub(super) fn apply_q_rail_penalty(
    objective: &mut autoeq_optim::ObjectiveData,
    config: &OptimizerConfig,
) {
    // A rail filter pays two percent of its absolute gain in the dB-scaled
    // flat objective. Fourth-power decay leaves broad corrections nearly
    // unaffected; this is complexity regularization, not listener evidence.
    const RELATIVE_GAIN_COST: f64 = 0.02;
    objective.q_rail_penalty = matches!(
        objective.loss_type,
        LossType::SpeakerFlat
            | LossType::SpeakerFlatAsymmetric
            | LossType::HeadphoneFlat
            | LossType::Epa
    )
    .then_some((config.max_q, RELATIVE_GAIN_COST));
    // A dB of supported EPA spectral regression pays one dB-scaled objective
    // unit on non-EPA flat losses. This is a soft model cost, not a listener-preference guarantee.
    objective.epa_flatness_regression_weight = if matches!(
        objective.loss_type,
        LossType::SpeakerFlat | LossType::SpeakerFlatAsymmetric | LossType::HeadphoneFlat
    ) {
        1.0
    } else {
        0.0
    };
}

/// Find the length (in samples) at which to truncate an impulse
/// response so the Schroeder backward integration sees clean decay
/// without post-decay noise contamination.
///
/// Late microphone self-noise, HVAC rumble, or ambient pickup that
/// sits below the direct sound but above `-∞ dB` flattens the
/// Schroeder decay slope once the actual room decay has reached
/// the noise floor: the curve stops falling and levels off,
/// pulling the T20 slope fit shallower and inflating the measured
/// RT60. Truncating the IR at (or just past) the noise-floor
/// crossing removes that contamination cleanly — the backward
/// integral then sees `energy = 0` at the end of the buffer and
/// the slope stays true to the room's actual decay.
///
/// Single-pass variant of Lundeby's method:
/// 1. Window the IR into short 10 ms segments and compute each
///    segment's mean-squared energy.
/// 2. Estimate the noise floor as the mean energy of the last 10 %
///    of segments (assumed to be post-decay noise only).
/// 3. Walk backward and find the latest segment whose energy still
///    exceeds the noise floor by +10 dB (factor of 10) — this is
///    the last point where signal is cleanly above noise.
/// 4. Keep a few segments of headroom past that point (~30 ms) so
///    the T20 fit still has some decay curvature immediately
///    before the noise crossover, then return that length.
///
/// Returns the full IR length unchanged when:
/// - The buffer is shorter than `MIN_IR_LENGTH_FOR_TRIM_MS` (100 ms),
///   i.e. too short to have a meaningful tail region.
/// - Fewer than 20 windows fit in the buffer (tail fraction would
///   be a single window, not statistically meaningful).
/// - The noise-floor estimate is zero (a synthetic / perfectly
///   clean IR with digital silence tail — nothing to trim).
/// - No segment exceeds the +10 dB threshold (looks like pure
///   noise or a dead channel — don't mangle it).
pub(super) fn trim_ir_length_to_noise_floor(ir: &[f32], sr: f32) -> usize {
    /// Segment duration in ms — short enough to resolve the decay
    /// crossover but long enough to smooth out individual sample
    /// noise.
    const WINDOW_MS: f32 = 10.0;
    /// Fraction of the buffer used to estimate the noise floor.
    const TAIL_FRACTION: f32 = 0.10;
    /// Signal-to-noise threshold above which a segment still
    /// counts as "signal" (linear, +10 dB).
    const SNR_THRESHOLD: f32 = 10.0;
    /// Extra segments kept past the last signal window so the
    /// T20 slope fit has some decay data immediately before the
    /// noise crossover.
    const HEADROOM_WINDOWS: usize = 3;
    /// Minimum IR length for any trimming to be attempted. Below
    /// this we can't build a meaningful tail-noise estimate.
    const MIN_IR_LENGTH_FOR_TRIM_MS: f32 = 100.0;

    let window_samples = (sr * WINDOW_MS / 1000.0) as usize;
    let min_samples = (sr * MIN_IR_LENGTH_FOR_TRIM_MS / 1000.0) as usize;
    if window_samples == 0 || ir.len() < min_samples {
        return ir.len();
    }
    let num_windows = ir.len() / window_samples;
    if num_windows < 20 {
        return ir.len();
    }

    // Mean squared energy per window.
    let energies: Vec<f32> = (0..num_windows)
        .map(|w| {
            let start = w * window_samples;
            let end = start + window_samples;
            let sum: f32 = ir[start..end].iter().map(|s| s * s).sum();
            sum / window_samples as f32
        })
        .collect();

    // Noise floor = mean of last TAIL_FRACTION of windows.
    let tail_count = ((num_windows as f32 * TAIL_FRACTION).ceil() as usize).max(1);
    let tail_start = num_windows - tail_count;
    let tail = &energies[tail_start..];
    let noise_floor: f32 = tail.iter().sum::<f32>() / tail.len() as f32;
    if noise_floor <= 0.0 {
        // Perfectly silent tail — nothing to gain from trimming.
        return ir.len();
    }

    let signal_threshold = noise_floor * SNR_THRESHOLD;
    let Some(last_signal_window) = energies
        .iter()
        .enumerate()
        .rev()
        .find(|(_, e)| **e > signal_threshold)
        .map(|(idx, _)| idx)
    else {
        // No segment exceeds the threshold — pure noise / dead
        // channel. Leave the buffer alone; downstream DSP will
        // return a zero RT60 and the helper falls back to config.
        return ir.len();
    };

    let keep_windows = (last_signal_window + 1 + HEADROOM_WINDOWS).min(num_windows);
    let keep_samples = (keep_windows * window_samples).min(ir.len());
    if keep_samples >= ir.len() {
        return ir.len();
    }

    log::debug!(
        "  IR noise-floor trim: {} → {} samples ({:.0} → {:.0} ms, \
         noise_floor={:.2e}, last_signal_window={}/{})",
        ir.len(),
        keep_samples,
        ir.len() as f32 * 1000.0 / sr,
        keep_samples as f32 * 1000.0 / sr,
        noise_floor,
        last_signal_window,
        num_windows,
    );
    keep_samples
}

pub(super) fn adaptive_budget_for_step(
    max_iter: usize,
    max_filters: usize,
    filter_count: usize,
) -> usize {
    let base_budget = (max_iter / max_filters.max(1)).max(5000);
    base_budget * filter_count.max(1)
}

/// Total evaluations the existing per-step schedule offers across
/// `feasible_max_filters` adaptive passes. Used as the root run-control
/// cap so the schedule sum is a hard cross-count bound; the per-step
/// formula (and its 5000 floor) is unchanged.
pub(super) fn adaptive_total_budget(
    max_iter: usize,
    max_filters: usize,
    feasible_max_filters: usize,
) -> usize {
    (1..=feasible_max_filters).fold(0usize, |total, k| {
        total.saturating_add(adaptive_budget_for_step(max_iter, max_filters, k))
    })
}

pub(super) fn interpolate_spl_at_frequency(curve: &Curve, freq: f64) -> f64 {
    if curve.freq.is_empty() || curve.spl.is_empty() {
        return 0.0;
    }

    if freq <= curve.freq[0] {
        return curve.spl[0];
    }

    let last = curve.freq.len().min(curve.spl.len()) - 1;
    if freq >= curve.freq[last] {
        return curve.spl[last];
    }

    for i in 0..last {
        let f0 = curve.freq[i];
        let f1 = curve.freq[i + 1];
        if freq >= f0 && freq <= f1 {
            let denom = f1.ln() - f0.ln();
            if denom.abs() <= f64::EPSILON {
                return curve.spl[i];
            }
            let t = (freq.ln() - f0.ln()) / denom;
            return curve.spl[i] + t * (curve.spl[i + 1] - curve.spl[i]);
        }
    }

    curve.spl[last]
}

/// Helper to build OptimParams from OptimizerConfig for optimization
pub(super) fn build_optim_params(
    config: &OptimizerConfig,
    effective_min_freq: f64,
    effective_max_freq: f64,
    sample_rate: f64,
    loss_type: LossType,
    peq_model: PeqModel,
) -> autoeq_optim::OptimParams {
    let mut params = config.to_optim_params(sample_rate);
    let runtime_max_boost_db = roomeq_model::RuntimeAcceptancePolicy::for_output_class(
        roomeq_model::RuntimeOutputClass::LowLatencyIir,
    )
    .max_boost_db;
    params.max_db = params.max_db.min(runtime_max_boost_db);
    params.min_freq = effective_min_freq;
    params.max_freq = effective_max_freq;
    params.loss = loss_type;
    // Re-apply the tilt mapping deterministically from base values: the model
    // override above would otherwise clobber the adapter's PkLsHs mapping
    // while keeping its num_filters + 2 count.
    let (peq_model, num_filters, tilt_bands_hz) =
        apply_tilt_stage(peq_model, config.num_filters, config.tilt_stage);
    params.peq_model = peq_model;
    params.num_filters = num_filters;
    params.tilt_bands_hz = tilt_bands_hz;
    params
}

/// Apply blended psychoacoustic modal smoothing (<= 300 Hz) and asymmetric
/// Glasberg-Moore roex ERB power-mean smoothing (>= 800 Hz), aligning the ERB
/// DC offset over the 300–800 Hz splice band (or active correction band).
pub(crate) fn apply_psychoacoustic_erb_smoothing(
    curve: &Curve,
    smoothing_config: &autoeq_core::PsychoacousticSmoothingConfig,
    shared_erb_filterbank: Option<&autoeq_core::erb_roex::ErbRoexFilterbank>,
    effective_min_freq: f64,
    effective_max_freq: f64,
) -> Curve {
    let modal_smoothed = autoeq_optim::read::smooth_psychoacoustic(curve, smoothing_config);
    let mut erb_smoothed = match shared_erb_filterbank {
        Some(fb) => autoeq_core::erb_roex::smooth_erb_power_curve_with_filterbank(
            curve,
            fb,
            autoeq_core::erb_roex::DEFAULT_ERB_POWER_ALPHA,
        ),
        None => autoeq_core::erb_roex::smooth_erb_power_curve(
            curve,
            autoeq_core::erb_roex::DEFAULT_ERB_POWER_ALPHA,
        ),
    };
    let splice_lo = 300.0_f64.max(effective_min_freq);
    let splice_hi = 800.0_f64.min(effective_max_freq);
    let (align_lo, align_hi) = if splice_hi > splice_lo * 1.05 {
        (splice_lo, splice_hi)
    } else {
        (effective_min_freq, effective_max_freq)
    };
    let (mut diff_val_sum, mut diff_w_sum) = (0.0_f64, 0.0_f64);
    let nf = modal_smoothed.freq.len();
    for i in 0..nf {
        let f = modal_smoothed.freq[i];
        if f >= align_lo && f <= align_hi && f > 0.0 {
            let d = erb_smoothed.spl[i] - modal_smoothed.spl[i];
            if d.is_finite() {
                let w = if nf <= 1 {
                    1.0
                } else if i == 0 {
                    (modal_smoothed.freq[1].max(1e-9) / f).ln().max(1e-6)
                } else if i + 1 == nf {
                    (f / modal_smoothed.freq[nf - 2].max(1e-9)).ln().max(1e-6)
                } else {
                    (0.5 * (modal_smoothed.freq[i + 1].max(1e-9)
                        / modal_smoothed.freq[i - 1].max(1e-9))
                    .ln())
                    .max(1e-6)
                };
                diff_val_sum += w * d;
                diff_w_sum += w;
            }
        }
    }
    if diff_w_sum > 0.0 {
        erb_smoothed.spl -= diff_val_sum / diff_w_sum;
    }
    let mut blended = modal_smoothed.clone();
    let mut blended_widths = Vec::with_capacity(blended.freq.len());
    for i in 0..blended.freq.len() {
        let f = blended.freq[i];
        let alpha = if f <= 300.0 {
            0.0
        } else if f >= 800.0 {
            1.0
        } else {
            (f.ln() - 300.0_f64.ln()) / (800.0_f64.ln() - 300.0_f64.ln())
        };
        blended.spl[i] = (1.0 - alpha) * modal_smoothed.spl[i] + alpha * erb_smoothed.spl[i];
        if f.is_finite() && f > 0.0 {
            let modal_w =
                1.0 / autoeq_core::curve_transforms::calculate_variable_n(f, smoothing_config);
            let erb_w = autoeq_core::erb_roex::erb_width_octaves(f);
            blended_widths.push((f, (1.0 - alpha) * modal_w + alpha * erb_w));
        }
    }
    blended.resolution = Some(
        curve
            .retained_resolution()
            .with_smoothing(blended_widths)
            .unwrap_or_else(|| {
                std::sync::Arc::new(autoeq_core::resolution::MeasurementResolution::unsupported())
            }),
    );
    blended
}

#[cfg(test)]
mod temp_q_tests {
    use super::*;
    use math_audio_iir_fir::{Biquad, BiquadFilterType};
    use ndarray::Array1;

    #[test]
    fn temperature_robust_q_cap_bounds_plus_4c_modal_drift_degradation() {
        // §5.6.4 verification gate:
        // Simulated +4 °C temperature shift (+0.7% modal frequency drift).
        // Compare temperature-robust Q-capped notch vs uncapped Q = 15 surgical notch
        // on a +10 dB axial room mode at 60 Hz.
        let sr = 48_000.0;
        let f_mode_20c = 60.0_f64;
        let drift_ratio = 1.0 + temperature_sound_speed_epsilon(4.0).unwrap(); // ~1.00706 (+0.7%)
        let f_mode_24c = f_mode_20c * drift_ratio;

        let freqs = Array1::linspace(45.0, 75.0, 601);

        // Uncapped surgical Q_mode = 15 modal peak (+14 dB) matched at 20 °C by an
        // exact inverse notch (RBJ Peak cut with `q_rbj = q_pole * 10^(G/40)`):
        let peak_db = 14.0;
        let q_surgical = 15.0;
        let q_rbj_surgical = q_surgical * 10.0_f64.powf(peak_db / 40.0);
        let room_surgical_20c = -Biquad::new(
            BiquadFilterType::Peak,
            f_mode_20c,
            sr,
            q_rbj_surgical,
            -peak_db,
        )
        .np_log_result(&freqs);
        let room_surgical_24c = -Biquad::new(
            BiquadFilterType::Peak,
            f_mode_24c,
            sr,
            q_rbj_surgical,
            -peak_db,
        )
        .np_log_result(&freqs);
        let eq_uncapped = Biquad::new(
            BiquadFilterType::Peak,
            f_mode_20c,
            sr,
            q_rbj_surgical,
            -peak_db,
        )
        .np_log_result(&freqs);
        let resid_uncapped_20c = &room_surgical_20c + &eq_uncapped;
        let resid_uncapped_24c = &room_surgical_24c + &eq_uncapped;
        let max_pos = resid_uncapped_24c
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let min_neg = resid_uncapped_24c
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let doublet_degradation_uncapped = max_pos - min_neg;
        let single_sided_uncapped = resid_uncapped_24c
            .iter()
            .zip(resid_uncapped_20c.iter())
            .map(|(r24, r20)| r24.abs() - r20.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            single_sided_uncapped > 3.5,
            "uncapped Q=15 single-sided drift error should exceed 3.5 dB, got {single_sided_uncapped:.2} dB"
        );

        // Temperature-robust Q-capped EQ (ΔT = ±5 °C -> Q_robust ≈ 5.67) on a room
        // mode where PeakResolutionGuard clamps Q <= Q_robust:
        let q_rob = temperature_robust_q_cap(5.0).unwrap();
        assert!(q_rob > 5.0 && q_rob < 6.0, "Q_robust(5°C)={q_rob}");
        let room_20c =
            Biquad::new(BiquadFilterType::Peak, f_mode_20c, sr, q_rob, 5.5).np_log_result(&freqs);
        let room_24c =
            Biquad::new(BiquadFilterType::Peak, f_mode_24c, sr, q_rob, 5.5).np_log_result(&freqs);
        let eq_robust =
            Biquad::new(BiquadFilterType::Peak, f_mode_20c, sr, q_rob, -5.5).np_log_result(&freqs);
        let resid_rob_20c = &room_20c + &eq_robust;
        let resid_rob_24c = &room_24c + &eq_robust;
        let max_err_rob_24c = resid_rob_24c
            .iter()
            .zip(resid_rob_20c.iter())
            .map(|(r24, r20)| (r24.abs() - r20.abs()).max(0.0))
            .fold(0.0_f64, f64::max);

        assert!(
            doublet_degradation_uncapped > 3.5,
            "uncapped Q=15 notch should suffer > 3.5 dB peak-dip doublet error at +4 °C, got {doublet_degradation_uncapped:.2} dB"
        );
        assert!(
            max_err_rob_24c < 0.6,
            "temperature-robust Q-capped EQ should degrade by < 0.6 dB at +4 °C, got {max_err_rob_24c:.2} dB"
        );
    }
}
