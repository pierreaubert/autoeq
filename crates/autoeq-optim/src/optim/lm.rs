//! Pure-Rust Bounded Levenberg-Marquardt backend (`autoeq:lm`).
//!
//! Exploits the additive separability of cascaded biquad responses in dB:
//! each parameter only affects a single biquad, so computing the full
//! $N \times d$ response Jacobian costs $O(N \cdot d)$ single-biquad
//! evaluations on [`PrecomputedFreqGrid`] rather than $O(K \cdot N \cdot d)$.
//! Every accepted step is verified against the exact canonical penalized
//! objective (`try_compute_fitness_penalties_ref`), so bounds, envelopes,
//! resolution guards, and ceiling/spacing/Q-rail penalties are honored
//! identically to every other backend.

use super::backend::{
    AlgorithmType, ConstraintCapabilities, FilterOptimizer, FilterOptimizerOutput,
    OptimizerBackendCompletion,
};
use super::cobyla::AutoeqCobylaBackend;
use super::constraints_install::install_constraints;
use super::params::OptimParams;
use super::run_control::OptimizerBudgetProfile;
use super::{
    ObjectiveData, OptimProgressCallback, PenaltyMode, is_peq_layout_loss,
    try_compute_fitness_penalties_ref,
};
use crate::PeqModel;
use crate::iir::{Biquad, BiquadFilterType};
use crate::initial_guess::{SmartInitConfig, create_smart_initial_guesses};
use crate::loss::LossType;
use crate::param_utils::{self, PeqLayout};
use crate::roomeq::MultiMeasurementStrategy;
use crate::x2peq::{PrecomputedFreqGrid, biquad_mag_sq_coeffs, x2spl_into_precomputed};
use ndarray::Array1;

const DB_PER_LN: f64 = 10.0 / std::f64::consts::LN_10;

type LmOptimizationCompletion = (
    Result<(String, f64), (String, f64)>,
    Option<OptimizerBackendCompletion>,
);

/// Pure-Rust analytical-structure bounded Levenberg-Marquardt optimizer.
#[derive(Debug)]
pub struct AutoeqLmBackend {
    name: &'static str,
}

impl AutoeqLmBackend {
    pub fn new(name: &'static str) -> Self {
        Self { name }
    }

    fn supports_fast_lm(objective: &ObjectiveData) -> bool {
        if !is_peq_layout_loss(objective.loss_type) {
            return false;
        }
        let supported_loss = matches!(
            objective.loss_type,
            LossType::SpeakerFlat
                | LossType::HeadphoneFlat
                | LossType::SpeakerFlatAsymmetric
                | LossType::Epa
        );
        if !supported_loss {
            return false;
        }
        if let Some(ref mo) = objective.multi_objective {
            if !matches!(
                mo.strategy,
                MultiMeasurementStrategy::Average
                    | MultiMeasurementStrategy::WeightedSum
                    | MultiMeasurementStrategy::VariancePenalized
                    | MultiMeasurementStrategy::SpatialRobustness
            ) {
                return false;
            }
            if mo.objectives.is_empty()
                || !mo
                    .objectives
                    .iter()
                    .all(|o| o.freqs.len() == objective.freqs.len())
            {
                return false;
            }
        }
        if objective.freqs.len() < 16 {
            return false;
        }
        if let Some(freqs) = objective.freqs.as_slice() {
            for pair in freqs.windows(2) {
                if pair[0] > 0.0 && pair[1] / pair[0] > 2.0 {
                    return false;
                }
            }
        }
        true
    }

    fn optimize_with_completion(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        callback: Option<&mut OptimProgressCallback>,
    ) -> LmOptimizationCompletion {
        self.optimize_with_evals(x, lower, upper, objective, params, callback)
            .0
    }

    fn optimize_with_evals(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        mut objective: ObjectiveData,
        params: &OptimParams,
        mut callback: Option<&mut OptimProgressCallback>,
    ) -> (LmOptimizationCompletion, usize) {
        if lower.len() != x.len() || upper.len() != x.len() {
            return (
                (
                    Err((
                        format!(
                            "bounds dimension mismatch: x={}, lower={}, upper={}",
                            x.len(),
                            lower.len(),
                            upper.len(),
                        ),
                        f64::INFINITY,
                    )),
                    None,
                ),
                0,
            );
        }

        // Delegate non-flat / non-PEQ / minimax objectives to COBYLA so every
        // loss type works transparently under `autoeq:lm`.
        if !Self::supports_fast_lm(&objective) {
            let fallback = AutoeqCobylaBackend::new("autoeq:cobyla");
            let (out, completion) =
                fallback.optimize_with_typed_completion(x, lower, upper, objective, params, None);
            return (
                (out.into_legacy_result(), completion),
                params.maxeval.max(1),
            );
        }

        let _ = install_constraints(self.capabilities(), &mut objective);
        for ((xi, &lo), &hi) in x.iter_mut().zip(lower.iter()).zip(upper.iter()) {
            *xi = xi.clamp(lo, hi);
        }

        let max_evals = params.maxeval.max(1);
        let mut evals = 0usize;

        let Ok(mut best_loss) = try_compute_fitness_penalties_ref(x, &objective) else {
            return (
                (
                    Ok((
                        "AutoEQ LM: stopped by run control before initial evaluation".to_string(),
                        f64::INFINITY,
                    )),
                    Some(OptimizerBackendCompletion::EvaluationLimit),
                ),
                0,
            );
        };
        evals += 1;
        let mut best_x = x.to_vec();

        if !best_loss.is_finite() || evals >= max_evals || x.is_empty() {
            x.copy_from_slice(&best_x);
            return (
                (
                    Ok((
                        format!("AutoEQ LM: initial evaluation only (nfev={evals})"),
                        best_loss,
                    )),
                    Some(OptimizerBackendCompletion::EvaluationLimit),
                ),
                evals,
            );
        }

        let freqs_slice = objective.freqs.as_slice().unwrap_or(&[]);
        let n_freqs = freqs_slice.len();
        let grid = objective.prepared().freq_grid().clone();
        let base_weights = compute_frequency_weights(&objective);

        // Identify continuous active dimensions (skip fixed dims and discrete filter types).
        let peq_model = objective.peq_model;
        let ppf = param_utils::params_per_filter(peq_model);
        let n_filters = param_utils::num_filters(&best_x, peq_model);
        let layout = peq_model.layout();
        let mut active_dims: Vec<(usize, usize, ParamKind)> = Vec::with_capacity(best_x.len());
        for k in 0..n_filters {
            let base = k * ppf;
            let entries = [
                (base + layout.freq_idx, ParamKind::Freq),
                (base + layout.q_idx, ParamKind::Q),
                (base + layout.gain_idx, ParamKind::Gain),
            ];
            for (dim, kind) in entries {
                if dim < best_x.len() && upper[dim] > lower[dim] + 1e-12 {
                    active_dims.push((dim, k, kind));
                }
            }
        }

        let d = active_dims.len();
        if d == 0 {
            x.copy_from_slice(&best_x);
            return (
                (
                    Ok((
                        format!("AutoEQ LM: no free dimensions (nfev={evals})"),
                        best_loss,
                    )),
                    Some(OptimizerBackendCompletion::Converged),
                ),
                evals,
            );
        }

        let deriv_ctx = DerivativeContext {
            n_filters,
            srate: objective.srate,
            peq_model,
            grid: &grid,
        };
        let mut peq_scratch = crate::iir::Peq::new();
        let mut response = Array1::zeros(n_freqs);
        let mut g_bin = vec![0.0_f64; n_freqs];
        let mut h_bin = vec![0.0_f64; n_freqs];
        let mut jac = vec![0.0_f64; d * n_freqs];
        let mut jtj = vec![0.0_f64; d * d];
        let mut jtr = vec![0.0_f64; d];
        let mut delta = vec![0.0_f64; d];
        let mut trial = best_x.clone();

        let mut lambda = 1e-2_f64;
        let mut converged = false;
        let mut stop_msg = "evaluation limit reached";
        let max_outer_iters = max_evals.min(200);

        'outer: for iter in 0..max_outer_iters {
            if evals >= max_evals || objective.terminal_stop_requested() {
                break;
            }
            if let Some(cb) = callback.as_deref_mut()
                && !matches!(
                    cb(iter, best_loss, None),
                    crate::de::CallbackAction::Continue
                )
            {
                stop_msg = "stopped by progress callback";
                break;
            }

            // 1. Evaluate current PEQ response on precomputed grid.
            x2spl_into_precomputed(
                &grid,
                &best_x,
                objective.srate,
                peq_model,
                &mut peq_scratch,
                &mut response,
            );
            let resp_slice = response.as_slice().unwrap_or(&[]);

            // 2. Accumulate per-bin gradient and Hessian weights across seats.
            accumulate_bin_residuals(
                resp_slice,
                &objective,
                &base_weights,
                &mut g_bin,
                &mut h_bin,
            );

            // 3. Build separable single-biquad Jacobian columns.
            for (col, &(dim, filter_idx, kind)) in active_dims.iter().enumerate() {
                let col_slice = &mut jac[col * n_freqs..(col + 1) * n_freqs];
                compute_single_biquad_derivative(
                    &best_x,
                    filter_idx,
                    dim,
                    kind,
                    (lower[dim], upper[dim]),
                    &deriv_ctx,
                    col_slice,
                );
            }

            // 4. Form normal equations A = J^T diag(h_bin) J and b = -J^T g_bin.
            jtj.fill(0.0);
            jtr.fill(0.0);
            let mut max_grad = 0.0_f64;
            for p in 0..d {
                let jp = &jac[p * n_freqs..(p + 1) * n_freqs];
                let mut gp = 0.0_f64;
                for i in 0..n_freqs {
                    gp += jp[i] * g_bin[i];
                }
                jtr[p] = -gp;
                max_grad = max_grad.max(gp.abs());

                for q in 0..=p {
                    let jq = &jac[q * n_freqs..(q + 1) * n_freqs];
                    let mut sum = 0.0_f64;
                    for i in 0..n_freqs {
                        sum += h_bin[i] * jp[i] * jq[i];
                    }
                    jtj[p * d + q] = sum;
                    jtj[q * d + p] = sum;
                }
            }

            if max_grad < 1e-8 {
                converged = true;
                stop_msg = "gradient tolerance reached";
                break;
            }

            // 5. Damped trust-region trial loop with exact objective verification.
            let mut accepted = false;
            for _retry in 0..8 {
                if evals >= max_evals || objective.terminal_stop_requested() {
                    break 'outer;
                }
                if !solve_damped_cholesky(&jtj, &jtr, d, lambda, &mut delta) {
                    lambda = (lambda * 10.0).min(1e9);
                    continue;
                }

                trial.copy_from_slice(&best_x);
                let mut max_step = 0.0_f64;
                for (col, &(dim, _, _)) in active_dims.iter().enumerate() {
                    let next = (best_x[dim] + delta[col]).clamp(lower[dim], upper[dim]);
                    max_step = max_step.max((next - best_x[dim]).abs());
                    trial[dim] = next;
                }
                if max_step < 1e-7 {
                    converged = true;
                    stop_msg = "parameter tolerance reached";
                    break 'outer;
                }

                let Ok(trial_loss) = try_compute_fitness_penalties_ref(&trial, &objective) else {
                    stop_msg = "run control stopped";
                    break 'outer;
                };
                evals += 1;

                if trial_loss.is_finite() && trial_loss < best_loss {
                    let rel_improv = (best_loss - trial_loss) / best_loss.abs().max(1e-12);
                    best_x.copy_from_slice(&trial);
                    best_loss = trial_loss;
                    lambda = (lambda / 3.0).max(1e-7);
                    accepted = true;
                    if rel_improv < 1e-7 {
                        converged = true;
                        stop_msg = "function tolerance reached";
                        break 'outer;
                    }
                    break;
                } else {
                    lambda = (lambda * 5.0).min(1e9);
                }
            }

            if !accepted {
                converged = true;
                stop_msg = "trust region stalled at local optimum";
                break;
            }
        }

        x.copy_from_slice(&best_x);
        let completion = if converged {
            OptimizerBackendCompletion::Converged
        } else {
            OptimizerBackendCompletion::EvaluationLimit
        };
        let label = format!("AutoEQ LM: {stop_msg} (nfev={evals})");
        ((Ok((label, best_loss)), Some(completion)), evals)
    }
}

#[derive(Debug, Clone, Copy)]
enum ParamKind {
    Freq,
    Q,
    Gain,
}

fn compute_frequency_weights(objective: &ObjectiveData) -> Vec<f64> {
    let freqs = objective.freqs.as_slice().unwrap_or(&[]);
    let n = freqs.len();
    let mut weights = vec![0.0_f64; n];
    if n == 0 {
        return weights;
    }
    let active: Vec<usize> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| (f >= objective.min_freq && f <= objective.max_freq).then_some(i))
        .collect();
    if active.is_empty() {
        return weights;
    }
    if active.len() == 1 {
        weights[active[0]] = 1.0;
        return weights;
    }
    let logs: Vec<f64> = active.iter().map(|&i| freqs[i].max(1e-12).ln()).collect();
    let erbs: Vec<f64> = active
        .iter()
        .map(|&i| 21.4 * (0.00437 * freqs[i].max(1e-6) + 1.0).log10())
        .collect();
    let mut total_log = 0.0_f64;
    let mut total_erb = 0.0_f64;
    let mut w_log = vec![0.0_f64; active.len()];
    let mut w_erb = vec![0.0_f64; active.len()];
    for k in 0..active.len() {
        let dl = if k == 0 {
            0.5 * (logs[1] - logs[0])
        } else if k + 1 == active.len() {
            0.5 * (logs[k] - logs[k - 1])
        } else {
            0.5 * (logs[k + 1] - logs[k - 1])
        }
        .max(0.0);
        let de = if k == 0 {
            0.5 * (erbs[1] - erbs[0])
        } else if k + 1 == active.len() {
            0.5 * (erbs[k] - erbs[k - 1])
        } else {
            0.5 * (erbs[k + 1] - erbs[k - 1])
        }
        .max(0.0);
        w_log[k] = dl;
        w_erb[k] = de;
        total_log += dl;
        total_erb += de;
    }
    let (erb_mix, band_mix, bands_opt) = if objective.loss_type == LossType::Epa {
        let cfg = objective.epa_config.clone().unwrap_or_default();
        (
            cfg.flatness_erb_weight,
            cfg.flatness_band_weight,
            Some(cfg.flatness_band_weights),
        )
    } else {
        (0.7, 0.3, None)
    };
    let mix_sum = (erb_mix + band_mix).max(1e-12);
    let erb_mix = erb_mix / mix_sum;
    let band_mix = band_mix / mix_sum;

    if let Some(bands) = bands_opt {
        let mut band_totals = [0.0_f64; 3];
        let mut band_idx = vec![3u8; active.len()];
        for (k, &idx) in active.iter().enumerate() {
            let f = freqs[idx];
            let b = if f >= bands.bass_min && f <= bands.bass_max {
                0
            } else if f >= bands.mid_min && f <= bands.mid_max {
                1
            } else if f >= bands.treble_min && f <= bands.treble_max {
                2
            } else {
                3
            };
            band_idx[k] = b;
            if b < 3 {
                band_totals[b as usize] += w_log[k];
            }
        }
        let bw_arr = [bands.bass_weight, bands.mid_weight, bands.treble_weight];
        let mut active_bw_sum = 0.0_f64;
        for b in 0..3 {
            if band_totals[b] > 0.0 {
                active_bw_sum += bw_arr[b].max(0.0);
            }
        }
        for k in 0..active.len() {
            let ne = if total_erb > 0.0 {
                w_erb[k] / total_erb
            } else {
                0.0
            };
            let b = band_idx[k] as usize;
            let nb = if b < 3 && band_totals[b] > 0.0 && active_bw_sum > 0.0 {
                (bw_arr[b].max(0.0) / active_bw_sum) * (w_log[k] / band_totals[b])
            } else {
                0.0
            };
            weights[active[k]] = erb_mix * ne + band_mix * nb;
        }
    } else {
        for k in 0..active.len() {
            let nl = if total_log > 0.0 {
                w_log[k] / total_log
            } else {
                0.0
            };
            let ne = if total_erb > 0.0 {
                w_erb[k] / total_erb
            } else {
                0.0
            };
            // Match PreparedFlatLoss / PreparedAsymmetricLoss: 0.7 ERB + 0.3 log-band.
            weights[active[k]] = erb_mix * ne + band_mix * nl;
        }
    }
    weights
}

fn accumulate_single_seat_residuals(
    resp: &[f64],
    seat: &ObjectiveData,
    base_weights: &[f64],
    seat_weight: f64,
    g_bin: &mut [f64],
    h_bin: &mut [f64],
) {
    let dev = seat.deviation.as_slice().unwrap_or(&[]);
    let freqs = seat.freqs.as_slice().unwrap_or(&[]);
    let null_mask = seat.null_suppression.as_ref().and_then(|m| m.as_slice());
    let per_bin = seat.per_bin_weights.as_ref().and_then(|w| w.as_slice());
    let deadband = seat.audibility_deadband.as_ref().filter(|c| c.enabled);
    let is_asym = matches!(seat.loss_type, LossType::SpeakerFlatAsymmetric);
    let asym = seat.asymmetric_loss_config;

    for i in 0..resp.len().min(dev.len()) {
        let bw = base_weights[i];
        if bw <= 0.0 {
            continue;
        }
        let apply_deadband = |v: f64| {
            if let Some(cfg) = deadband
                && !(cfg.disable_below_schroeder && freqs[i] < cfg.schroeder_hz)
            {
                let thresh = super::helpers::audibility_deadband_threshold(freqs[i], cfg);
                if thresh > 0.0 {
                    let mag = v.abs();
                    if mag <= thresh {
                        return 0.0;
                    }
                    return v.signum() * (mag - thresh);
                }
            }
            v
        };
        let err = apply_deadband(resp[i] - dev[i]);
        let mut w = seat_weight * bw;
        if let Some(pb) = per_bin
            && i < pb.len()
        {
            w *= pb[i].max(0.0);
        }
        if is_asym {
            let is_bass = freqs[i] <= asym.transition_freq;
            let peak_factor = if is_bass {
                asym.bass_peak_weight
            } else {
                asym.peak_weight
            }
            .max(0.0);
            let dip_base = if is_bass {
                asym.bass_dip_weight
            } else {
                asym.dip_weight
            }
            .max(0.0);
            let null_m = null_mask.map_or(1.0, |mask| mask[i].clamp(0.0, 1.0));
            let dip_factor = dip_base * null_m;
            let dip_floor = apply_deadband(-dev[i]).min(0.0);
            if err >= 0.0 {
                if err != 0.0 {
                    let eff_w = w * peak_factor;
                    g_bin[i] += eff_w * err;
                    h_bin[i] += eff_w;
                }
            } else if err >= dip_floor {
                let eff_w = w * dip_factor;
                g_bin[i] += eff_w * err;
                h_bin[i] += eff_w;
            } else {
                let sp = peak_factor.sqrt();
                let sd = dip_factor.sqrt();
                let eff = dip_floor * sd + (err - dip_floor) * sp;
                g_bin[i] += w * eff * sp;
                h_bin[i] += w * peak_factor;
            }
        } else {
            if err < 0.0
                && let Some(mask) = null_mask
            {
                w *= mask[i].clamp(0.0, 1.0);
            }
            if err != 0.0 {
                g_bin[i] += w * err;
                h_bin[i] += w;
            }
        }
        // Include null-boost spill penalty gradient inside detected nulls.
        if resp[i] > 0.0
            && let Some(mask) = null_mask
        {
            let spill = (1.0 - mask[i].clamp(0.0, 1.0)) * seat_weight * bw;
            if spill > 0.0 {
                g_bin[i] += spill * resp[i];
                h_bin[i] += spill;
            }
        }
    }
}

fn accumulate_bin_residuals(
    resp: &[f64],
    objective: &ObjectiveData,
    base_weights: &[f64],
    g_bin: &mut [f64],
    h_bin: &mut [f64],
) {
    g_bin.fill(0.0);
    h_bin.fill(0.0);

    if let Some(ref mo) = objective.multi_objective {
        let count = mo.objectives.len().max(1) as f64;
        for (idx, seat) in mo.objectives.iter().enumerate() {
            let sw = match mo.strategy {
                MultiMeasurementStrategy::Average => 1.0 / count,
                _ => mo.weights.get(idx).copied().unwrap_or(1.0 / count),
            };
            if sw > 0.0 {
                accumulate_single_seat_residuals(resp, seat, base_weights, sw, g_bin, h_bin);
            }
        }
    } else {
        accumulate_single_seat_residuals(resp, objective, base_weights, 1.0, g_bin, h_bin);
    }

    // Add smooth quadratic ceiling penalty gradient/Hessian when active.
    if objective.penalty_w_ceiling > 0.0 {
        let pw = objective.penalty_w_ceiling;
        let max_db = objective.max_db;
        for i in 0..resp.len() {
            let excess = resp[i] - max_db;
            if excess > 0.0 {
                g_bin[i] += pw * excess;
                h_bin[i] += pw;
            }
        }
    }
}

struct DerivativeContext<'a> {
    n_filters: usize,
    srate: f64,
    peq_model: PeqModel,
    grid: &'a PrecomputedFreqGrid,
}

/// Forward-mode dual number `(val, deriv)` for exact analytical biquad
/// coefficient differentiation without finite-difference truncation error.
#[derive(Copy, Clone)]
struct Dual {
    v: f64,
    d: f64,
}

impl Dual {
    #[inline]
    fn constant(v: f64) -> Self {
        Self { v, d: 0.0 }
    }
    #[inline]
    fn var(v: f64) -> Self {
        Self { v, d: 1.0 }
    }
    #[inline]
    fn sin(self) -> Self {
        Self {
            v: self.v.sin(),
            d: self.v.cos() * self.d,
        }
    }
    #[inline]
    fn cos(self) -> Self {
        Self {
            v: self.v.cos(),
            d: -self.v.sin() * self.d,
        }
    }
    #[inline]
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        Self {
            v: s,
            d: if s > 0.0 { 0.5 * self.d / s } else { 0.0 },
        }
    }
    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            d: e * self.d,
        }
    }
    #[inline]
    fn pow10(self) -> Self {
        let p = 10.0_f64.powf(self.v);
        Self {
            v: p,
            d: p * std::f64::consts::LN_10 * self.d,
        }
    }
}

impl std::ops::Add for Dual {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d: self.d + rhs.d,
        }
    }
}
impl std::ops::Sub for Dual {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d: self.d - rhs.d,
        }
    }
}
impl std::ops::Neg for Dual {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: -self.d,
        }
    }
}
impl std::ops::Mul for Dual {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d: self.d * rhs.v + self.v * rhs.d,
        }
    }
}
impl std::ops::Div for Dual {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = 1.0 / rhs.v;
        Self {
            v: self.v * inv,
            d: (self.d * rhs.v - self.v * rhs.d) * inv * inv,
        }
    }
}

/// Exact analytical `(c[0..6], dc[0..6])` for `|H(f)|^2 = N(phi)/D(phi)`.
/// Returns `None` only for filter types whose analytical branch is delegated
/// to the central coefficient-difference fallback (e.g. `LowshelfOrf`/`HighshelfOrf`).
fn analytical_biquad_mag_sq_deriv(
    ftype: BiquadFilterType,
    f_log: Dual,
    q_in: Dual,
    gain_db: Dual,
    srate: f64,
) -> Option<([f64; 6], [f64; 6])> {
    let one = Dual::constant(1.0);
    let two = Dual::constant(2.0);
    let four = Dual::constant(4.0);
    let sixteen = Dual::constant(16.0);
    let zero = Dual::constant(0.0);

    // Match Biquad::new Q floor/default handling.
    let q = if q_in.v == 0.0 {
        match ftype {
            BiquadFilterType::Notch => Dual::constant(30.0),
            BiquadFilterType::Bandpass | BiquadFilterType::Highpass | BiquadFilterType::Lowpass => {
                Dual::constant(crate::iir::DEFAULT_Q_HIGH_LOW_PASS)
            }
            BiquadFilterType::Lowshelf
            | BiquadFilterType::Highshelf
            | BiquadFilterType::LowshelfOrf
            | BiquadFilterType::HighshelfOrf => {
                Dual::constant(crate::iir::DEFAULT_Q_HIGH_LOW_SHELF)
            }
            _ => Dual::constant(1.0e-2),
        }
    } else if !q_in.v.is_finite() || q_in.v <= 0.0 {
        Dual::constant(1.0e-2)
    } else {
        q_in
    };
    let freq = f_log.pow10();
    let omega = freq * Dual::constant(2.0 * std::f64::consts::PI / srate);
    let sn = omega.sin();
    let cs = omega.cos();
    let alpha = sn / (two * q);
    let a = (gain_db * Dual::constant(1.0 / 40.0)).pow10();
    let shelf = two * a.sqrt() * alpha;

    let (b0, b1, b2, a0, a1, a2) = match ftype {
        BiquadFilterType::Lowpass => (
            (one - cs) / two,
            one - cs,
            (one - cs) / two,
            one + alpha,
            -two * cs,
            one - alpha,
        ),
        BiquadFilterType::Highpass | BiquadFilterType::HighpassVariableQ => (
            (one + cs) / two,
            -(one + cs),
            (one + cs) / two,
            one + alpha,
            -two * cs,
            one - alpha,
        ),
        BiquadFilterType::Bandpass => (alpha, zero, -alpha, one + alpha, -two * cs, one - alpha),
        BiquadFilterType::Notch => (one, -two * cs, one, one + alpha, -two * cs, one - alpha),
        BiquadFilterType::Peak => (
            one + alpha * a,
            -two * cs,
            one - alpha * a,
            one + alpha / a,
            -two * cs,
            one - alpha / a,
        ),
        BiquadFilterType::Lowshelf => (
            a * ((a + one) - (a - one) * cs + shelf),
            two * a * ((a - one) - (a + one) * cs),
            a * ((a + one) - (a - one) * cs - shelf),
            (a + one) + (a - one) * cs + shelf,
            -two * ((a - one) + (a + one) * cs),
            (a + one) + (a - one) * cs - shelf,
        ),
        BiquadFilterType::Highshelf => (
            a * ((a + one) + (a - one) * cs + shelf),
            -two * a * ((a - one) + (a + one) * cs),
            a * ((a + one) + (a - one) * cs - shelf),
            (a + one) - (a - one) * cs + shelf,
            two * ((a - one) - (a + one) * cs),
            (a + one) - (a - one) * cs - shelf,
        ),
        BiquadFilterType::AllPass => (
            one - alpha,
            -two * cs,
            one + alpha,
            one + alpha,
            -two * cs,
            one - alpha,
        ),
        BiquadFilterType::PeakMatched => {
            if gain_db.v.abs() < 1e-9 || sn.v.abs() < 1e-12 {
                return None;
            }
            let sign = if gain_db.v < 0.0 { -1.0 } else { 1.0 };
            let abs_gain = Dual {
                v: gain_db.v.abs(),
                d: sign * gain_db.d,
            };
            let g = (abs_gain * Dual::constant(1.0 / 20.0)).pow10();
            let g_sq = g * g;
            let sigma = omega / (two * q);
            let r = (-sigma).exp();
            let one_minus_r = one - r;
            let one_minus_r_sq = one_minus_r * (one + r);
            let p = one + r * r;
            let pole_b1 = -two * r * cs;
            let real_over_sin = one_minus_r * one_minus_r * cs / sn;
            let rad = g_sq * one_minus_r_sq * one_minus_r_sq
                + (g_sq - one) * real_over_sin * real_over_sin;
            if rad.v <= 1e-30 {
                return None;
            }
            let d_val = rad.sqrt();
            let boost_b0 = (p + d_val) / two;
            let boost_b2 = (p - d_val) / two;
            if gain_db.v < 0.0 {
                (one, pole_b1, r * r, boost_b0, pole_b1, boost_b2)
            } else {
                (boost_b0, pole_b1, boost_b2, one, pole_b1, r * r)
            }
        }
        BiquadFilterType::LowshelfOrf | BiquadFilterType::HighshelfOrf => return None,
    };

    if a0.v.abs() < 1e-15 {
        return None;
    }
    let nb0 = b0 / a0;
    let nb1 = b1 / a0;
    let nb2 = b2 / a0;
    let na1 = a1 / a0;
    let na2 = a2 / a0;

    let sb = nb0 + nb1 + nb2;
    let r_up0 = sb * sb;
    let r_up1 = -four * (nb0 * nb1 + four * nb0 * nb2 + nb1 * nb2);
    let r_up2 = sixteen * nb0 * nb2;
    let sa = one + na1 + na2;
    let r_dw0 = sa * sa;
    let r_dw1 = -four * (na1 + four * na2 + na1 * na2);
    let r_dw2 = sixteen * na2;

    Some((
        [r_up0.v, r_up1.v, r_up2.v, r_dw0.v, r_dw1.v, r_dw2.v],
        [r_up0.d, r_up1.d, r_up2.d, r_dw0.d, r_dw1.d, r_dw2.d],
    ))
}

fn compute_single_biquad_derivative(
    x: &[f64],
    filter_idx: usize,
    dim: usize,
    kind: ParamKind,
    bounds: (f64, f64),
    ctx: &DerivativeContext<'_>,
    out: &mut [f64],
) {
    let params = param_utils::get_filter_params(x, filter_idx, ctx.peq_model);
    let ftype = param_utils::determine_filter_type(
        filter_idx,
        ctx.n_filters,
        ctx.peq_model,
        params.filter_type,
    );

    let (f_dual, q_dual, g_dual) = match kind {
        ParamKind::Freq => (
            Dual::var(params.freq),
            Dual::constant(params.q),
            Dual::constant(params.gain),
        ),
        ParamKind::Q => (
            Dual::constant(params.freq),
            Dual::var(params.q),
            Dual::constant(params.gain),
        ),
        ParamKind::Gain => (
            Dual::constant(params.freq),
            Dual::constant(params.q),
            Dual::var(params.gain),
        ),
    };

    let (c, dc) = if let Some(exact) =
        analytical_biquad_mag_sq_deriv(ftype, f_dual, q_dual, g_dual, ctx.srate)
    {
        exact
    } else {
        // Fallback for Orfanidis shelf / gain==0 PeakMatched: centered coefficient
        // difference computed ONCE per parameter, still avoiding any `ln()` inside
        // the frequency loop!
        let (lo, hi) = bounds;
        let val = x[dim];
        let step = match kind {
            ParamKind::Freq => 1e-4,
            ParamKind::Q => (1e-4 * val.abs()).max(1e-5),
            ParamKind::Gain => 1e-4,
        };
        let v_plus = (val + step).min(hi);
        let v_minus = (val - step).max(lo);
        let span = v_plus - v_minus;
        if span <= 1e-12 {
            out.fill(0.0);
            return;
        }
        let make_biquad = |v: f64| {
            let (f_log, q, gain) = match kind {
                ParamKind::Freq => (v, params.q, params.gain),
                ParamKind::Q => (params.freq, v, params.gain),
                ParamKind::Gain => (params.freq, params.q, v),
            };
            Biquad::new(ftype, 10.0_f64.powf(f_log), ctx.srate, q, gain)
        };
        let c0 = biquad_mag_sq_coeffs(&make_biquad(val));
        let cp = biquad_mag_sq_coeffs(&make_biquad(v_plus));
        let cm = biquad_mag_sq_coeffs(&make_biquad(v_minus));
        let inv_span = 1.0 / span;
        let mut dc0 = [0.0; 6];
        for i in 0..6 {
            dc0[i] = (cp[i] - cm[i]) * inv_span;
        }
        (c0, dc0)
    };

    // Exact rational derivative of H_dB = (10/ln 10) * ln(N(phi)/D(phi)):
    //   dH/dtheta = (10/ln 10) * (N'(phi)/N(phi) - D'(phi)/D(phi))
    // Zero transcendental calls inside the frequency loop!
    let phi = &ctx.grid.phi;
    let phi2 = &ctx.grid.phi2;
    for ((dst, &p), &p2) in out.iter_mut().zip(phi.iter()).zip(phi2.iter()) {
        let n = (c[0] + c[1] * p + c[2] * p2).max(1e-30);
        let dn = dc[0] + dc[1] * p + dc[2] * p2;
        let d = (c[3] + c[4] * p + c[5] * p2).max(1e-30);
        let dd = dc[3] + dc[4] * p + dc[5] * p2;
        let deriv = DB_PER_LN * (dn / n - dd / d);
        *dst = if deriv.is_finite() { deriv } else { 0.0 };
    }
}

/// Solve $(A + \lambda\,\mathrm{diag}(\max(A_{ii}, 10^{-6}))) x = b$ via
/// in-place Cholesky factorization $L L^T$.
fn solve_damped_cholesky(a: &[f64], b: &[f64], n: usize, lambda: f64, out: &mut [f64]) -> bool {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            if i == j {
                let diag = sum.abs().max(1e-6);
                sum += lambda * diag;
            }
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return false;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    // Forward substitution: L y = b
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * out[k];
        }
        out[i] = sum / l[i * n + i];
    }

    // Backward substitution: L^T x = y
    for i in (0..n).rev() {
        let mut sum = out[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * out[k];
        }
        let val = sum / l[i * n + i];
        if !val.is_finite() {
            return false;
        }
        out[i] = val;
    }
    true
}

impl FilterOptimizer for AutoeqLmBackend {
    fn name(&self) -> &'static str {
        self.name
    }

    fn supports_initial_candidate(&self) -> bool {
        true
    }

    fn evaluation_budget_profile(
        &self,
        lower_bounds: &[f64],
        upper_bounds: &[f64],
        params: &OptimParams,
    ) -> Option<OptimizerBudgetProfile> {
        (lower_bounds.len() == upper_bounds.len()).then(|| {
            OptimizerBudgetProfile::new(
                params.maxeval,
                Some(params.maxeval.max(1)),
                1,
                1,
                None,
                None,
                None,
            )
        })
    }

    fn library(&self) -> &'static str {
        "AutoEQ"
    }

    fn algorithm_type(&self) -> AlgorithmType {
        AlgorithmType::Local
    }

    fn supports_iteration_callback(
        &self,
        _params: &OptimParams,
        objective: &ObjectiveData,
    ) -> bool {
        Self::supports_fast_lm(objective)
    }

    fn capabilities(&self) -> ConstraintCapabilities {
        ConstraintCapabilities {
            nonlinear_ineq: false,
            nonlinear_eq: false,
            linear: true,
            iteration_callback: true,
            fallback_penalty_mode: PenaltyMode::Standard,
        }
    }

    fn optimize(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        mut callback: Option<OptimProgressCallback>,
    ) -> Result<(String, f64), (String, f64)> {
        self.optimize_with_completion(x, lower, upper, objective, params, callback.as_mut())
            .0
    }

    fn optimize_with_report(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        callback: Option<OptimProgressCallback>,
    ) -> FilterOptimizerOutput {
        self.optimize_with_typed_completion(x, lower, upper, objective, params, callback)
            .0
    }

    fn optimize_with_typed_completion(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        mut callback: Option<OptimProgressCallback>,
    ) -> (
        FilterOptimizerOutput,
        Option<super::OptimizerBackendCompletion>,
    ) {
        let (result, completion) =
            self.optimize_with_completion(x, lower, upper, objective, params, callback.as_mut());
        (
            FilterOptimizerOutput::Completed {
                result,
                pareto_report: None,
            },
            completion,
        )
    }
}

/// Greedy residual-peak seeded multi-start analytical Levenberg-Marquardt
/// global backend (`autoeq:hybrid-lm`), with bounded warm-started DE escape
/// when residual error remains above tolerance.
#[derive(Debug)]
pub struct AutoeqHybridLmBackend {
    name: &'static str,
}

impl AutoeqHybridLmBackend {
    pub fn new(name: &'static str) -> Self {
        Self { name }
    }

    fn optimize_with_completion(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        mut callback: Option<OptimProgressCallback>,
    ) -> LmOptimizationCompletion {
        if !AutoeqLmBackend::supports_fast_lm(&objective) {
            let cmaes = super::cmaes::AutoeqCmaEsBackend::new("autoeq:cmaes");
            let (out, completion) =
                cmaes.optimize_with_typed_completion(x, lower, upper, objective, params, callback);
            return (out.into_legacy_result(), completion);
        }

        let lm = AutoeqLmBackend::new("autoeq:lm");
        let total_budget = params.maxeval.max(1);
        let mut spent = 0usize;
        let mut callback_stopped = false;
        let mut cb_iter = 0usize;

        let mut best_x = x.to_vec();
        for ((xi, &lo), &hi) in best_x.iter_mut().zip(lower.iter()).zip(upper.iter()) {
            *xi = xi.clamp(lo, hi);
        }
        let n_filters = param_utils::num_filters(&best_x, objective.peq_model);
        let caller_has_nonzero_gain = (0..n_filters).any(|k| {
            let p = param_utils::get_filter_params(&best_x, k, objective.peq_model);
            p.gain.abs() >= 0.25
        });

        let mut lm_params = params.clone();
        lm_params.algo = "autoeq:lm".to_string();
        let mut best_loss = f64::INFINITY;
        let mut best_completion: Option<OptimizerBackendCompletion> = None;

        // Stage 1: When caller passed a warm-started (non-zero gain) vector,
        // polish it first with at most a third of the budget so Stage 2 still runs
        // under tight budgets. When caller passed a zero-gain placeholder,
        // skip polishing it here because dH/df = dH/dQ = 0 at gain = 0 traps
        // LM at placeholder center frequencies; evaluate it only as baseline.
        if caller_has_nonzero_gain || n_filters == 0 {
            let stage1_budget = if n_filters > 0 && total_budget >= 4 {
                (total_budget / 3).clamp(1, 60)
            } else {
                total_budget.min(60)
            };
            lm_params.maxeval = stage1_budget;
            let ((stage1_res, comp), used_evals) = lm.optimize_with_evals(
                &mut best_x,
                lower,
                upper,
                objective.clone(),
                &lm_params,
                None,
            );
            best_loss = match stage1_res {
                Ok((_, loss)) | Err((_, loss)) => loss,
            };
            best_completion = comp;
            spent += used_evals;
            if let Some(cb) = callback.as_mut() {
                cb_iter += 1;
                if !matches!(
                    cb(cb_iter, best_loss, None),
                    crate::de::CallbackAction::Continue
                ) {
                    callback_stopped = true;
                }
            }
        } else if let Ok(init_loss) = try_compute_fitness_penalties_ref(&best_x, &objective) {
            best_loss = init_loss;
            spent += 1;
        }

        // Stage 2: Diverse residual-peak seeded analytical LM restarts (3 seeds).
        if !callback_stopped
            && n_filters > 0
            && spent < total_budget
            && !objective.terminal_stop_requested()
        {
            let bounds_pairs: Vec<(f64, f64)> =
                lower.iter().copied().zip(upper.iter().copied()).collect();
            let smart_cfg = SmartInitConfig {
                num_guesses: 3,
                seed: Some(params.seed.unwrap_or(crate::DEFAULT_SEED)),
                pre_detected_problems: objective.detected_problems.clone(),
                ..SmartInitConfig::default()
            };
            let seeds = create_smart_initial_guesses(
                &objective.deviation,
                &objective.freqs,
                n_filters,
                &bounds_pairs,
                &smart_cfg,
                objective.peq_model,
            );
            let base_w_cached = (objective.peq_model == PeqModel::Pk
                && !objective.freqs.is_empty()
                && objective.freqs.len() == objective.deviation.len())
            .then(|| compute_frequency_weights(&objective));
            for (seed_idx, mut seed) in seeds.into_iter().enumerate() {
                if callback_stopped || spent >= total_budget || objective.terminal_stop_requested()
                {
                    break;
                }
                if seed.len() != x.len() {
                    continue;
                }
                // Variable Projection (VarPro): solve optimal bounded gains for
                // the seed's fixed (freq, Q) poles before running LM, avoiding
                // the gain = 0 => dH/df = dH/dQ = 0 saddle trap.
                if let Some(ref base_w) = base_w_cached
                    && spent + 2 < total_budget
                {
                    let poles: Vec<(f64, f64)> = (0..n_filters)
                        .map(|k| {
                            let p = param_utils::get_filter_params(&seed, k, objective.peq_model);
                            (10.0_f64.powf(p.freq), p.q)
                        })
                        .collect();
                    let min_cut_bound = (0..n_filters)
                        .filter_map(|k| lower.get(k * 3 + 2).copied())
                        .fold(f64::INFINITY, f64::min);
                    let max_boost_bound = (0..n_filters)
                        .filter_map(|k| upper.get(k * 3 + 2).copied())
                        .fold(f64::NEG_INFINITY, f64::max);
                    let varpro_min_db = if min_cut_bound.is_finite() {
                        min_cut_bound
                    } else if objective.min_db < 0.0 {
                        objective.min_db
                    } else {
                        -3.0 * objective.max_db
                    };
                    let varpro_max_db = if max_boost_bound.is_finite() {
                        max_boost_bound
                    } else {
                        objective.max_db
                    };
                    let varpro_gains = super::varpro::varpro_optimal_gains_precomputed(
                        objective.prepared().freq_grid(),
                        objective.deviation.as_slice().unwrap_or(&[]),
                        base_w,
                        &poles,
                        objective.srate,
                        varpro_min_db,
                        varpro_max_db,
                    );
                    let mut projected = seed.clone();
                    for (k, &g) in varpro_gains.iter().enumerate() {
                        let base = k * 3;
                        if base + 2 < projected.len() {
                            projected[base + 2] = g.clamp(lower[base + 2], upper[base + 2]);
                        }
                    }
                    let raw_res = try_compute_fitness_penalties_ref(&seed, &objective);
                    if raw_res.is_ok() {
                        spent += 1;
                    }
                    let proj_res = try_compute_fitness_penalties_ref(&projected, &objective);
                    if proj_res.is_ok() {
                        spent += 1;
                    }
                    if let (Ok(raw_loss), Ok(proj_loss)) = (raw_res, proj_res)
                        && proj_loss < raw_loss
                    {
                        seed = projected;
                    }
                }
                let rem = total_budget.saturating_sub(spent);
                let restart_budget = if seed_idx == 0 && !caller_has_nonzero_gain {
                    rem.min(60)
                } else {
                    rem.min(45)
                };
                if restart_budget < 3 {
                    break;
                }
                lm_params.maxeval = restart_budget;
                let ((res, comp), used_evals) = lm.optimize_with_evals(
                    &mut seed,
                    lower,
                    upper,
                    objective.clone(),
                    &lm_params,
                    None,
                );
                spent += used_evals;
                let loss = match res {
                    Ok((_, l)) | Err((_, l)) => l,
                };
                if loss.is_finite() && loss < best_loss {
                    best_loss = loss;
                    best_x = seed;
                    best_completion = comp;
                }
                if let Some(cb) = callback.as_mut() {
                    cb_iter += 1;
                    if !matches!(
                        cb(cb_iter, best_loss, None),
                        crate::de::CallbackAction::Continue
                    ) {
                        callback_stopped = true;
                    }
                }
            }
        }

        // Stage 3: Optional bounded warm-started DE escape if residual error
        // stays noticeable and budget permits, followed by final analytical LM polish.
        if !callback_stopped
            && n_filters > 0
            && best_loss > 0.15
            && spent + 400 <= total_budget
            && !objective.terminal_stop_requested()
        {
            let rem = total_budget - spent;
            let polish_reserve = rem.min(45);
            let de_budget = (rem - polish_reserve).min(2000);
            if de_budget >= 200 {
                let mut de_x = best_x.clone();
                let mut de_params = params.clone();
                de_params.maxeval = de_budget;
                de_params.population = params.population.clamp(12, 40);
                de_params.algo = "autoeq:de".to_string();
                let de = super::de::AutoeqDeBackend::new("autoeq:de");
                let (de_out, de_comp) = de.optimize_with_typed_completion(
                    &mut de_x,
                    lower,
                    upper,
                    objective.clone(),
                    &de_params,
                    callback,
                );
                if let Ok((_, de_loss)) = de_out.into_legacy_result()
                    && de_loss.is_finite()
                    && de_loss < best_loss
                {
                    best_loss = de_loss;
                    best_x = de_x;
                    best_completion = de_comp;
                }
                if polish_reserve >= 5 && !objective.terminal_stop_requested() {
                    lm_params.maxeval = polish_reserve;
                    let (pol_res, pol_comp) = lm.optimize_with_completion(
                        &mut best_x,
                        lower,
                        upper,
                        objective,
                        &lm_params,
                        None,
                    );
                    if let Ok((_, pol_loss)) = pol_res
                        && pol_loss.is_finite()
                        && pol_loss < best_loss
                    {
                        best_loss = pol_loss;
                        best_completion = pol_comp;
                    }
                }
            }
        }

        x.copy_from_slice(&best_x);
        (
            Ok((
                format!("AutoEQ Hybrid-LM: converged (loss={best_loss:.6})"),
                best_loss,
            )),
            best_completion.or(Some(OptimizerBackendCompletion::Converged)),
        )
    }
}

impl FilterOptimizer for AutoeqHybridLmBackend {
    fn name(&self) -> &'static str {
        self.name
    }

    fn supports_initial_candidate(&self) -> bool {
        true
    }

    fn evaluation_budget_profile(
        &self,
        lower_bounds: &[f64],
        upper_bounds: &[f64],
        params: &OptimParams,
    ) -> Option<OptimizerBudgetProfile> {
        (lower_bounds.len() == upper_bounds.len()).then(|| {
            OptimizerBudgetProfile::new(
                params.maxeval,
                Some(params.maxeval.max(1)),
                1,
                1,
                None,
                None,
                None,
            )
        })
    }

    fn library(&self) -> &'static str {
        "AutoEQ"
    }

    fn algorithm_type(&self) -> AlgorithmType {
        AlgorithmType::Global
    }

    fn capabilities(&self) -> ConstraintCapabilities {
        ConstraintCapabilities {
            nonlinear_ineq: false,
            nonlinear_eq: false,
            linear: true,
            iteration_callback: true,
            fallback_penalty_mode: PenaltyMode::Standard,
        }
    }

    fn optimize(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        callback: Option<OptimProgressCallback>,
    ) -> Result<(String, f64), (String, f64)> {
        self.optimize_with_completion(x, lower, upper, objective, params, callback)
            .0
    }

    fn optimize_with_report(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        callback: Option<OptimProgressCallback>,
    ) -> FilterOptimizerOutput {
        self.optimize_with_typed_completion(x, lower, upper, objective, params, callback)
            .0
    }

    fn optimize_with_typed_completion(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        callback: Option<OptimProgressCallback>,
    ) -> (
        FilterOptimizerOutput,
        Option<super::OptimizerBackendCompletion>,
    ) {
        let (result, completion) =
            self.optimize_with_completion(x, lower, upper, objective, params, callback);
        (
            FilterOptimizerOutput::Completed {
                result,
                pareto_report: None,
            },
            completion,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::ObjectiveDataBuilder;
    use crate::x2peq::x2spl;

    #[test]
    fn lm_converges_rapidly_on_synthetic_multi_peak_curve() {
        let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 200);
        let srate = 48_000.0;
        let truth = [
            100.0_f64.log10(),
            3.0,
            -6.0,
            800.0_f64.log10(),
            2.2,
            4.5,
            4000.0_f64.log10(),
            1.8,
            -3.5,
        ];
        // Deviation equals the truth PEQ response so optimal PEQ matches `truth`.
        let deviation = x2spl(&freqs, &truth, srate, PeqModel::Pk);
        let objective = ObjectiveDataBuilder::speaker_flat(
            freqs.clone(),
            Array1::zeros(freqs.len()),
            deviation,
            srate,
            PeqModel::Pk,
        )
        .max_db(9.0)
        .freq_range(20.0, 20_000.0)
        .build()
        .expect("objective");

        let lower = [
            20.0_f64.log10(),
            0.5,
            -12.0,
            20.0_f64.log10(),
            0.5,
            -12.0,
            20.0_f64.log10(),
            0.5,
            -12.0,
        ];
        let upper = [
            20_000.0_f64.log10(),
            10.0,
            9.0,
            20_000.0_f64.log10(),
            10.0,
            9.0,
            20_000.0_f64.log10(),
            10.0,
            9.0,
        ];
        // Perturbed initial guess near the peaks (simulating post-global refinement).
        let mut x = [
            115.0_f64.log10(),
            2.0,
            -3.5,
            720.0_f64.log10(),
            1.5,
            2.5,
            3500.0_f64.log10(),
            1.2,
            -2.0,
        ];

        let mut params = OptimParams::from(&crate::OptimizationConfig::default());
        params.maxeval = 100;
        params.algo = "autoeq:lm".to_string();

        let backend = AutoeqLmBackend::new("autoeq:lm");
        let initial_loss = try_compute_fitness_penalties_ref(&x, &objective).unwrap();
        let (msg, final_loss) = backend
            .optimize(&mut x, &lower, &upper, objective, &params, None)
            .expect("LM should succeed");

        assert!(
            final_loss < 0.05 && final_loss < initial_loss * 0.05,
            "expected LM convergence < 0.05 dB, got {final_loss:.6} (init {initial_loss:.6}, {msg})"
        );
        for ((&xi, &lo), &hi) in x.iter().zip(lower.iter()).zip(upper.iter()) {
            assert!(xi >= lo - 1e-12 && xi <= hi + 1e-12, "bound violated: {xi}");
        }
    }

    #[test]
    fn registry_resolves_lm_and_aliases() {
        for name in [
            "autoeq:lm",
            "lm",
            "levenberg-marquardt",
            "levenberg_marquardt",
        ] {
            let backend = crate::optim::registry::resolve(name).expect("resolve LM");
            assert_eq!(backend.name(), "autoeq:lm");
            assert_eq!(backend.algorithm_type(), AlgorithmType::Local);
        }
        for name in ["autoeq:hybrid-lm", "hybrid-lm", "hybrid_lm"] {
            let backend = crate::optim::registry::resolve(name).expect("resolve hybrid-lm");
            assert_eq!(backend.name(), "autoeq:hybrid-lm");
            assert_eq!(backend.algorithm_type(), AlgorithmType::Global);
        }
    }

    #[test]
    fn analytical_biquad_derivatives_match_central_differences() {
        let freqs = Array1::logspace(10.0, 25.0_f64.log10(), 18_000.0_f64.log10(), 80);
        let srate = 48_000.0;
        let grid = PrecomputedFreqGrid::new(freqs.as_slice().unwrap(), srate);
        let test_cases = [
            (BiquadFilterType::Peak, 1000.0_f64.log10(), 2.5, -5.5),
            (
                BiquadFilterType::PeakMatched,
                12_000.0_f64.log10(),
                1.8,
                4.0,
            ),
            (
                BiquadFilterType::PeakMatched,
                12_000.0_f64.log10(),
                1.8,
                -4.0,
            ),
            (BiquadFilterType::Lowshelf, 120.0_f64.log10(), 0.707, 3.5),
            (BiquadFilterType::Lowshelf, 180.0_f64.log10(), 1.35, -4.0),
            (BiquadFilterType::Highshelf, 6000.0_f64.log10(), 0.55, -3.0),
            (BiquadFilterType::Highshelf, 8000.0_f64.log10(), 1.6, 4.5),
        ];
        for (ftype, f_log, q, gain) in test_cases {
            for kind in [ParamKind::Freq, ParamKind::Q, ParamKind::Gain] {
                let (fd, qd, gd) = match kind {
                    ParamKind::Freq => (Dual::var(f_log), Dual::constant(q), Dual::constant(gain)),
                    ParamKind::Q => (Dual::constant(f_log), Dual::var(q), Dual::constant(gain)),
                    ParamKind::Gain => (Dual::constant(f_log), Dual::constant(q), Dual::var(gain)),
                };
                let (c, dc) = analytical_biquad_mag_sq_deriv(ftype, fd, qd, gd, srate)
                    .expect("analytical deriv");
                let h = 1e-6;
                let eval_db = |fl: f64, qq: f64, gg: f64, idx: usize| -> f64 {
                    let b = Biquad::new(ftype, 10.0_f64.powf(fl), srate, qq, gg);
                    let cc = biquad_mag_sq_coeffs(&b);
                    let p = grid.phi[idx];
                    let p2 = grid.phi2[idx];
                    let n = (cc[0] + cc[1] * p + cc[2] * p2).max(1e-30);
                    let d = (cc[3] + cc[4] * p + cc[5] * p2).max(1e-30);
                    10.0 * (n / d).log10()
                };
                for idx in 0..freqs.len() {
                    let p = grid.phi[idx];
                    let p2 = grid.phi2[idx];
                    let n = (c[0] + c[1] * p + c[2] * p2).max(1e-30);
                    let dn = dc[0] + dc[1] * p + dc[2] * p2;
                    let d = (c[3] + c[4] * p + c[5] * p2).max(1e-30);
                    let dd = dc[3] + dc[4] * p + dc[5] * p2;
                    let analytic = DB_PER_LN * (dn / n - dd / d);
                    let numeric = match kind {
                        ParamKind::Freq => {
                            (eval_db(f_log + h, q, gain, idx) - eval_db(f_log - h, q, gain, idx))
                                / (2.0 * h)
                        }
                        ParamKind::Q => {
                            (eval_db(f_log, q + h, gain, idx) - eval_db(f_log, q - h, gain, idx))
                                / (2.0 * h)
                        }
                        ParamKind::Gain => {
                            (eval_db(f_log, q, gain + h, idx) - eval_db(f_log, q, gain - h, idx))
                                / (2.0 * h)
                        }
                    };
                    let err = (analytic - numeric).abs();
                    assert!(
                        err < 1e-5 * (1.0 + numeric.abs()),
                        "mismatch for {ftype:?} {kind:?} at bin {idx}: analytic={analytic} numeric={numeric} err={err}"
                    );
                }
            }
        }
    }

    #[test]
    fn hybrid_lm_converges_from_cold_guess_on_multi_peak_curve() {
        let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 200);
        let srate = 48_000.0;
        let truth = [
            80.0_f64.log10(),
            3.2,
            -7.0,
            600.0_f64.log10(),
            2.0,
            4.0,
            3500.0_f64.log10(),
            2.2,
            -4.5,
        ];
        let deviation = x2spl(&freqs, &truth, srate, PeqModel::Pk);
        let objective = ObjectiveDataBuilder::speaker_flat(
            freqs.clone(),
            Array1::zeros(freqs.len()),
            deviation,
            srate,
            PeqModel::Pk,
        )
        .max_db(9.0)
        .freq_range(20.0, 20_000.0)
        .build()
        .expect("objective");
        let lower = [
            20.0_f64.log10(),
            0.5,
            -12.0,
            20.0_f64.log10(),
            0.5,
            -12.0,
            20.0_f64.log10(),
            0.5,
            -12.0,
        ];
        let upper = [
            20_000.0_f64.log10(),
            10.0,
            9.0,
            20_000.0_f64.log10(),
            10.0,
            9.0,
            20_000.0_f64.log10(),
            10.0,
            9.0,
        ];
        // Completely cold uniform initial guess!
        let mut x = [
            200.0_f64.log10(),
            1.0,
            0.0,
            1000.0_f64.log10(),
            1.0,
            0.0,
            5000.0_f64.log10(),
            1.0,
            0.0,
        ];
        let mut params = OptimParams::from(&crate::OptimizationConfig::default());
        params.maxeval = 250;
        params.algo = "autoeq:hybrid-lm".to_string();
        let backend = AutoeqHybridLmBackend::new("autoeq:hybrid-lm");
        let (_, final_loss) = backend
            .optimize(&mut x, &lower, &upper, objective, &params, None)
            .expect("hybrid-lm should succeed");
        assert!(
            final_loss < 0.08,
            "expected hybrid-lm convergence < 0.08 dB from cold start, got {final_loss:.6}"
        );
    }
}
