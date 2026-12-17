//! Hardware discrete coordinate-descent polish for quantized PEQ targets.
//!
//! Continuous optimizers (DE, hybrid-LM, COBYLA) find a continuous solution
//! inside exact per-band hardware box bounds. Rounding overlapping filters
//! independently to coarse steps (such as RME ADI-2 DAC's 0.5 dB gain / 0.1 Q)
//! introduces avoidable cumulative ripple. [`polish_quantized_candidate`] snaps
//! the candidate onto the exact hardware grid and runs coordinate-descent sweeps
//! (including pairwise adjacent-band gain swaps) against the exact objective.

use super::ObjectiveData;
use super::compute::compute_base_fitness;
use super::constraint_envelope::project_gains_onto_envelopes;
use autoeq_core::hardware_eq::{HardwareBandSpec, HardwareEqProfile};
use autoeq_core::iir::BiquadFilterType;
use autoeq_core::param_utils::{PeqLayout, freq_from_log10, freq_to_log10};

const MAX_POLISH_SWEEPS: usize = 8;
const MIN_IMPROVEMENT: f64 = 1e-9;

fn clamp_and_quantize(
    x: &[f64],
    lower: &[f64],
    upper: &[f64],
    profile: &HardwareEqProfile,
    objective_data: &ObjectiveData,
) -> Vec<f64> {
    let mut snapped = profile.quantize_x(x);
    let model = profile.peq_model;
    let ppf = model.params_per_filter();
    let n = model.num_filters(&snapped).min(profile.bands.len());
    for (i, band) in profile.bands.iter().enumerate().take(n) {
        let off = i * ppf;
        let mut p = model.get_filter_params(&snapped, i);
        let l = model.layout();

        let f_lo = freq_from_log10(lower[off + l.freq_idx]).max(band.freq_min_hz);
        let f_hi = freq_from_log10(upper[off + l.freq_idx]).min(band.freq_max_hz);
        let mut f_hz = band.quantize_freq_hz(freq_from_log10(p.freq).clamp(f_lo, f_hi));
        // If clamping+quantization pushed slightly outside [f_lo, f_hi], nudge inward by 1 step.
        if f_hz < f_lo - 1e-6 {
            let up = band.step_freq_hz(f_hz, 1);
            if up <= f_hi + 1e-6 {
                f_hz = up;
            }
        } else if f_hz > f_hi + 1e-6 {
            let down = band.step_freq_hz(f_hz, -1);
            if down >= f_lo - 1e-6 {
                f_hz = down;
            }
        }
        p.freq = freq_to_log10(f_hz);

        let q_lo = lower[off + l.q_idx].max(band.q_min);
        let q_hi = upper[off + l.q_idx].min(band.q_max);
        p.q = quantize_within(p.q, band.q_step, q_lo, q_hi);

        let ftype = model.determine_filter_type(i, n, p.filter_type);
        if matches!(
            ftype,
            BiquadFilterType::Highpass
                | BiquadFilterType::HighpassVariableQ
                | BiquadFilterType::Lowpass
        ) {
            p.gain = 0.0;
        } else {
            let g_lo = lower[off + l.gain_idx].max(band.gain_min_db);
            let g_hi = upper[off + l.gain_idx].min(band.gain_max_db);
            p.gain = quantize_within(p.gain, band.gain_step_db, g_lo, g_hi);
        }
        model.set_filter_params(&mut snapped, i, &p);
    }

    if objective_data.max_boost_envelope.is_some() || objective_data.min_cut_envelope.is_some() {
        let (projected, _) = project_gains_onto_envelopes(
            &snapped,
            model,
            objective_data.loss_type,
            objective_data.max_boost_envelope.as_deref(),
            objective_data.min_cut_envelope.as_deref(),
        );
        // Re-snap gains inward (toward 0) if envelope projection landed off-grid.
        for (i, band) in profile.bands.iter().enumerate().take(n) {
            let mut p = model.get_filter_params(&projected, i);
            if let Some(step) = band.gain_step_db
                && step > 0.0
            {
                let inv = (1.0 / step).round();
                p.gain = if p.gain >= 0.0 {
                    (p.gain * inv).floor() / inv
                } else {
                    (p.gain * inv).ceil() / inv
                };
            }
            model.set_filter_params(&mut snapped, i, &p);
        }
    }
    snapped
}

fn quantize_within(val: f64, step: Option<f64>, lo: f64, hi: f64) -> f64 {
    let clamped = val.clamp(lo, hi);
    let Some(s) = step.filter(|&s| s.is_finite() && s > 0.0) else {
        return clamped;
    };
    let inv = (1.0 / s).round();
    let round_grid = |v: f64| {
        if (inv * s - 1.0).abs() < 1e-9 {
            (v * inv).round() / inv
        } else {
            (v / s).round() * s
        }
    };
    let mut q = round_grid(clamped);
    if q < lo - 1e-9 {
        q = round_grid(q + s);
    } else if q > hi + 1e-9 {
        q = round_grid(q - s);
    }
    q.clamp(lo, hi)
}

fn step_param_within(cur: f64, delta_steps: i32, step: Option<f64>, lo: f64, hi: f64) -> Option<f64> {
    let s = step.filter(|&s| s.is_finite() && s > 0.0)?;
    let target = cur + f64::from(delta_steps) * s;
    if target < lo - 1e-9 || target > hi + 1e-9 {
        return None;
    }
    let snapped = quantize_within(target, Some(s), lo, hi);
    if (snapped - cur).abs() < 1e-9 {
        None
    } else {
        Some(snapped)
    }
}

fn band_bounds(
    band: &HardwareBandSpec,
    lower: &[f64],
    upper: &[f64],
    offset: usize,
    model: autoeq_core::PeqModel,
) -> ((f64, f64), (f64, f64), (f64, f64)) {
    let l = model.layout();
    let f_lo = freq_from_log10(lower[offset + l.freq_idx]).max(band.freq_min_hz);
    let f_hi = freq_from_log10(upper[offset + l.freq_idx]).min(band.freq_max_hz);
    let q_lo = lower[offset + l.q_idx].max(band.q_min);
    let q_hi = upper[offset + l.q_idx].min(band.q_max);
    let g_lo = lower[offset + l.gain_idx].max(band.gain_min_db);
    let g_hi = upper[offset + l.gain_idx].min(band.gain_max_db);
    ((f_lo, f_hi), (q_lo, q_hi), (g_lo, g_hi))
}

/// Snap `x` onto `profile`'s discrete hardware grid and run coordinate-descent
/// polishing (single-parameter moves + overlapping-pair gain swaps) against `objective_data`.
pub fn polish_quantized_candidate(
    x: &[f64],
    lower: &[f64],
    upper: &[f64],
    profile: &HardwareEqProfile,
    objective_data: &ObjectiveData,
) -> (Vec<f64>, f64) {
    let model = profile.peq_model;
    let ppf = model.params_per_filter();
    let n = model.num_filters(x).min(profile.bands.len());

    let mut best = clamp_and_quantize(x, lower, upper, profile, objective_data);
    let mut best_loss = compute_base_fitness(&best, objective_data);
    if !best_loss.is_finite() || n == 0 {
        return (best, best_loss);
    }

    let mut trial = best.clone();

    for _sweep in 0..MAX_POLISH_SWEEPS {
        let mut improved = false;

        // 1. Single-band coordinate descent (gain -> Q -> frequency).
        for (i, band) in profile.bands.iter().enumerate().take(n) {
            let off = i * ppf;
            let ((f_lo, f_hi), (q_lo, q_hi), (g_lo, g_hi)) =
                band_bounds(band, lower, upper, off, model);
            let cur = model.get_filter_params(&best, i);
            let ftype = model.determine_filter_type(i, n, cur.filter_type);
            let is_pass = matches!(
                ftype,
                BiquadFilterType::Highpass
                    | BiquadFilterType::HighpassVariableQ
                    | BiquadFilterType::Lowpass
            );

            // Gain steps (±1, ±2)
            if !is_pass {
                for delta in [-1, 1, -2, 2] {
                    let cur_p = model.get_filter_params(&best, i);
                    if let Some(new_g) =
                        step_param_within(cur_p.gain, delta, band.gain_step_db, g_lo, g_hi)
                    {
                        let mut p = cur_p;
                        p.gain = new_g;
                        trial.copy_from_slice(&best);
                        model.set_filter_params(&mut trial, i, &p);
                        let loss = compute_base_fitness(&trial, objective_data);
                        if loss.is_finite() && loss + MIN_IMPROVEMENT < best_loss {
                            best.copy_from_slice(&trial);
                            best_loss = loss;
                            improved = true;
                        }
                    }
                }
            }

            // Q steps (±1, ±2)
            for delta in [-1, 1, -2, 2] {
                let cur_p = model.get_filter_params(&best, i);
                if !is_pass && cur_p.gain.abs() < 1e-9 {
                    break;
                }
                if let Some(new_q) = step_param_within(cur_p.q, delta, band.q_step, q_lo, q_hi) {
                    let mut p = cur_p;
                    p.q = new_q;
                    trial.copy_from_slice(&best);
                    model.set_filter_params(&mut trial, i, &p);
                    let loss = compute_base_fitness(&trial, objective_data);
                    if loss.is_finite() && loss + MIN_IMPROVEMENT < best_loss {
                        best.copy_from_slice(&trial);
                        best_loss = loss;
                        improved = true;
                    }
                }
            }

            // Frequency steps (±1, ±2, ±5)
            for delta in [-1, 1, -2, 2, -5, 5] {
                let cur_p = model.get_filter_params(&best, i);
                if !is_pass && cur_p.gain.abs() < 1e-9 {
                    break;
                }
                let cur_hz = freq_from_log10(cur_p.freq);
                let cand_hz = band.step_freq_hz(cur_hz, delta);
                if cand_hz < f_lo - 1e-6 || cand_hz > f_hi + 1e-6 || (cand_hz - cur_hz).abs() < 1e-6
                {
                    continue;
                }
                let mut p = cur_p;
                p.freq = freq_to_log10(cand_hz);
                trial.copy_from_slice(&best);
                model.set_filter_params(&mut trial, i, &p);
                let loss = compute_base_fitness(&trial, objective_data);
                if loss.is_finite() && loss + MIN_IMPROVEMENT < best_loss {
                    best.copy_from_slice(&trial);
                    best_loss = loss;
                    improved = true;
                }
            }
        }

        // 2. Pairwise adjacent-band gain swaps (+step/-step) for overlapping filters.
        for i in 0..n {
            let fi = freq_from_log10(model.get_filter_params(&best, i).freq);
            let (_, _, (gi_lo, gi_hi)) = band_bounds(&profile.bands[i], lower, upper, i * ppf, model);
            for j in (i + 1)..n {
                let fj = freq_from_log10(model.get_filter_params(&best, j).freq);
                let ratio = (fi.max(fj)) / (fi.min(fj).max(1.0));
                if ratio > 2.83 {
                    // > 1.5 octaves apart: negligible overlap
                    continue;
                }
                let (_, _, (gj_lo, gj_hi)) =
                    band_bounds(&profile.bands[j], lower, upper, j * ppf, model);
                for (di, dj) in [(1, -1), (-1, 1)] {
                    let pi = model.get_filter_params(&best, i);
                    let pj = model.get_filter_params(&best, j);
                    let (Some(new_gi), Some(new_gj)) = (
                        step_param_within(pi.gain, di, profile.bands[i].gain_step_db, gi_lo, gi_hi),
                        step_param_within(pj.gain, dj, profile.bands[j].gain_step_db, gj_lo, gj_hi),
                    ) else {
                        continue;
                    };
                    trial.copy_from_slice(&best);
                    let mut pi_new = pi;
                    pi_new.gain = new_gi;
                    let mut pj_new = pj;
                    pj_new.gain = new_gj;
                    model.set_filter_params(&mut trial, i, &pi_new);
                    model.set_filter_params(&mut trial, j, &pj_new);
                    let loss = compute_base_fitness(&trial, objective_data);
                    if loss.is_finite() && loss + MIN_IMPROVEMENT < best_loss {
                        best.copy_from_slice(&trial);
                        best_loss = loss;
                        improved = true;
                    }
                }
            }
        }

        if !improved {
            break;
        }
    }

    (best, best_loss)
}
