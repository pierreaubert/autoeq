use crate::Curve;
use crate::PeqModel;
use crate::config_adapter::{OptimizerConfigExt, apply_tilt_stage};
use autoeq_optim::loss::LossType;
use roomeq_model::OptimizerConfig;

pub(super) fn apply_resolution_guard(
    objective: &mut autoeq_optim::ObjectiveData,
    curve: &Curve,
    config: &OptimizerConfig,
) {
    objective.peak_resolution_guard = Some(autoeq_optim::optim::PeakResolutionGuard {
        support: curve.retained_resolution(),
        minimum_q: config.min_q,
        maximum_q: config.max_q,
        boost_max_q: Some(1.8_f64.min(config.max_q).max(config.min_q)),
        smoothing_octaves: if objective.smooth {
            1.0 / objective.smooth_n.max(1) as f64
        } else {
            0.0
        },
    });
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
            cap = cap.min(local_cap.min(guard.maximum_q));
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
