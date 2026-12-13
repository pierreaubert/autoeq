use super::super::constraints::viol_ceiling_from_spl;
use super::super::loss::LossType;
use super::super::x2peq::x2spl_into_precomputed;
use super::clamp::{clamp_cuts_to_envelope, clamp_envelopes_into, clamp_gains_to_envelope};
use super::evaluation::{
    FeasibilityAssessment, ObjectiveComponents, ObjectiveEvaluation, SeatResidual,
    physical_residual_with_target,
};
pub use super::helpers::compute_smoothness_penalty;
use super::loss::ObjectiveContext;
use super::objective_data::{ObjectiveData, SeatRegressionHinge};
use super::types::MultiObjectiveData;
use crate::PeqModel;
use ndarray::Array1;
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    static EVALUATION_SCRATCH: RefCell<EvaluationScratch> = RefCell::new(EvaluationScratch::new());
}

#[path = "compute/evaluation_scratch.rs"]
mod evaluation_scratch;
#[path = "compute/helpers.rs"]
mod helpers;
#[path = "compute/penalty.rs"]
mod penalty;
#[cfg(test)]
#[path = "compute/tests.rs"]
mod tests;
#[path = "compute/try_.rs"]
mod try_;
#[path = "compute/types.rs"]
mod types;

pub use try_::*;
pub use types::*;

use evaluation_scratch::EvaluationScratch;
use helpers::evaluate_prepared_flat_response;
use helpers::feasibility;
use helpers::invalid_evaluation;
use helpers::objective_context;
use helpers::penalties_assessed;
use helpers::record_response_computation;
use helpers::scalarise_losses;
use penalty::penalty_breakdown;
use penalty::penalty_terms;

fn compute_multi_objective_fitness(
    x: &[f64],
    mo: &MultiObjectiveData,
    hinge: Option<&SeatRegressionHinge>,
) -> f64 {
    let mut losses =
        EVALUATION_SCRATCH.with(|slot| std::mem::take(&mut slot.borrow_mut().multi_losses));
    losses.clear();
    losses.extend(
        mo.objectives
            .iter()
            .map(|objective| compute_base_fitness_single_unguarded(x, objective)),
    );
    let result = scalarise_losses(&losses, mo, hinge);
    EVALUATION_SCRATCH.with(|slot| {
        slot.borrow_mut().multi_losses = losses;
    });
    result
}

/// Base objective for a complete realized correction on each objective's grid.
/// Responses are dB magnitudes in objective order, not corrected measurements.
/// Uses the same per-seat losses and scalarisation as the PEQ optimizer, but
/// does not apply PEQ parameter constraints: the caller owns delivered-chain
/// gain, support, temporal and resource validation. `None` means the objective
/// needs a richer physical transfer than this scalar response interface.
pub fn compute_response_fitness(responses: &[Array1<f64>], data: &ObjectiveData) -> Option<f64> {
    let evaluate = |response: &Array1<f64>, objective_data: &ObjectiveData| {
        if matches!(
            objective_data.loss_type,
            LossType::SpeakerFlat | LossType::HeadphoneFlat | LossType::SpeakerFlatAsymmetric
        ) || (objective_data.loss_type == LossType::Epa && objective_data.objective.is_none())
        {
            if response.len() != objective_data.freqs.len()
                || response.len() != objective_data.deviation.len()
                || response.iter().any(|value| !value.is_finite())
            {
                return Some(f64::INFINITY);
            }
            let mut error = response - &*objective_data.deviation;
            return Some(evaluate_prepared_flat_response(
                response,
                &mut error,
                objective_data,
            ));
        }
        let objective = objective_data
            .objective
            .clone()
            .unwrap_or_else(|| objective_data.build_objective());
        let ctx = ObjectiveContext {
            freqs: &objective_data.freqs,
            target: &objective_data.target,
            deviation: &objective_data.deviation,
            srate: objective_data.srate,
            peq_model: objective_data.peq_model,
            min_freq: objective_data.min_freq,
            max_freq: objective_data.max_freq,
            smooth: objective_data.smooth,
            smooth_n: objective_data.smooth_n,
            audibility_deadband: objective_data.audibility_deadband.as_ref(),
            smoothness_penalty: objective_data.smoothness_penalty.as_ref(),
        };
        objective.compute_response(response, &ctx)
    };
    if let Some(multi) = &data.multi_objective {
        if responses.len() != multi.objectives.len() || responses.is_empty() {
            return Some(f64::INFINITY);
        }
        let losses: Option<Vec<f64>> = responses
            .iter()
            .zip(&multi.objectives)
            .map(|(response, objective)| evaluate(response, objective))
            .collect();
        losses.map(|losses| {
            if losses.iter().any(|loss| !loss.is_finite()) {
                f64::INFINITY
            } else {
                scalarise_losses(&losses, multi, data.seat_regression_hinge.as_ref())
            }
        })
    } else if responses.len() == 1 {
        evaluate(&responses[0], data)
    } else {
        Some(f64::INFINITY)
    }
}

/// Compute the objective vector used by Pareto optimizers.
///
/// For multi-measurement data this returns the per-measurement losses before
/// scalarisation, with any shared AutoEQ penalty added to each component. For
/// ordinary scalar objectives it returns a one-element vector containing the
/// penalised scalar loss.
pub fn compute_pareto_objectives(x: &[f64], data: &ObjectiveData) -> Vec<f64> {
    try_compute_pareto_objectives(x, data).unwrap_or_else(|_| {
        let objective_count = data
            .multi_objective
            .as_ref()
            .map_or(1, |multi| multi.objectives.len().max(1));
        vec![f64::INFINITY; objective_count]
    })
}

fn compute_pareto_objectives_uncontrolled(x: &[f64], data: &ObjectiveData) -> Vec<f64> {
    let Ok(projected) = super::resolution_guard::guarded_parameters(x, data, |_| {}) else {
        return vec![
            f64::INFINITY;
            data.multi_objective
                .as_ref()
                .map_or(1, |multi| multi.objectives.len())
        ];
    };
    let x = projected.as_ref();
    if let Some(ref mo) = data.multi_objective {
        // Evaluate each per-measurement loss once; the scalarisation and the
        // shared penalty are pure reductions over those values, so no
        // objective is ever evaluated twice for the same `x`.
        let losses: Vec<f64> = mo
            .objectives
            .iter()
            .map(|obj| compute_base_fitness_single_unguarded(x, obj))
            .collect();
        let base_scalar = scalarise_losses(&losses, mo, data.seat_regression_hinge.as_ref());
        let mut penalized_scalar = base_scalar;
        for term in penalty_terms(x, data) {
            penalized_scalar += term;
        }
        let shared_penalty = (penalized_scalar - base_scalar).max(0.0);
        return losses
            .into_iter()
            .map(|loss| loss + shared_penalty)
            .collect();
    }

    vec![compute_fitness_penalties_uncontrolled(x, data)]
}

/// Compute the base fitness for a single ObjectiveData (no multi-objective delegation).
/// This is the inner implementation that does not check `multi_objective`.
#[cfg(test)]
fn compute_base_fitness_single(x: &[f64], data: &ObjectiveData) -> f64 {
    let Ok(projected) = super::resolution_guard::guarded_parameters(x, data, |_| {}) else {
        return f64::INFINITY;
    };
    compute_base_fitness_single_unguarded(projected.as_ref(), data)
}

/// Inner single-objective evaluator assuming the caller has already projected
/// `x` through [`super::resolution_guard::guarded_parameters`] for the enclosing
/// objective tree.
fn compute_base_fitness_single_unguarded(x: &[f64], data: &ObjectiveData) -> f64 {
    if matches!(
        data.loss_type,
        LossType::SpeakerFlat | LossType::HeadphoneFlat | LossType::SpeakerFlatAsymmetric
    ) || (data.loss_type == LossType::Epa && data.objective.is_none())
    {
        return compute_prepared_flat_fitness(x, data);
    }

    let clamped_boost;
    let clamped_cut;
    let x = {
        let skip = matches!(
            data.loss_type,
            LossType::DriversFlat | LossType::MultiSubFlat
        );
        let x = if !skip && let Some(ref envelope) = data.max_boost_envelope {
            clamped_boost = clamp_gains_to_envelope(x, envelope, data.peq_model);
            &clamped_boost
        } else {
            x
        };
        if !skip && let Some(ref envelope) = data.min_cut_envelope {
            clamped_cut = clamp_cuts_to_envelope(x, envelope, data.peq_model);
            &clamped_cut
        } else {
            x
        }
    };

    let objective = data
        .objective
        .clone()
        .unwrap_or_else(|| data.build_objective());

    let ctx = ObjectiveContext {
        freqs: &data.freqs,
        target: &data.target,
        deviation: &data.deviation,
        srate: data.srate,
        peq_model: data.peq_model,
        min_freq: data.min_freq,
        max_freq: data.max_freq,
        smooth: data.smooth,
        smooth_n: data.smooth_n,
        audibility_deadband: data.audibility_deadband.as_ref(),
        smoothness_penalty: data.smoothness_penalty.as_ref(),
    };

    objective.compute(x, &ctx)
}

fn compute_prepared_flat_fitness(x: &[f64], data: &ObjectiveData) -> f64 {
    use autoeq_core::param_utils::PeqLayout;

    EVALUATION_SCRATCH.with(|slot| {
        let mut scratch = slot.borrow_mut();
        scratch.ensure_frequency_len(data.freqs.len());
        let EvaluationScratch {
            parameters,
            warped_parameters,
            response_parameters,
            response_freqs,
            response_srate,
            response_peq_model,
            peq,
            response,
            error,
            ..
        } = &mut *scratch;
        let x = clamp_envelopes_into(
            x,
            parameters,
            data.max_boost_envelope.as_deref(),
            data.min_cut_envelope.as_deref(),
            data.peq_model,
        );

        let mut warped_quad_loss = 0.0_f64;
        let has_quad = if let Some(eps) = data.temperature_warp_epsilon
            && eps.is_finite()
            && eps > 0.0
            && is_peq_warpable(data.peq_model, x)
        {
            // 3-point Gauss-Legendre quadrature over δ ∈ [-ε, +ε] (§5.6):
            // δ_± = ±√(3/5) * ε, weights (5/18, 8/18, 5/18).
            // Evaluate the two perturbed points first so the nominal δ = 0
            // evaluation runs last and populates the thread-local response cache.
            const SQRT_3_5: f64 = 0.774_596_669_241_483_4;
            const W_SIDE: f64 = 5.0 / 18.0;
            let width = data.peq_model.params_per_filter();
            let freq_idx = data.peq_model.layout().freq_idx;
            let log10_250 = 250.0_f64.log10();

            for sign in [-1.0_f64, 1.0_f64] {
                let delta = (sign * SQRT_3_5 * eps).clamp(-0.25, 0.25);
                let shift_log10 = -(1.0 + delta).log10();
                warped_parameters.clear();
                warped_parameters.extend_from_slice(x);
                for chunk in warped_parameters.chunks_exact_mut(width) {
                    if chunk[freq_idx] <= log10_250 {
                        chunk[freq_idx] += shift_log10;
                    }
                }
                x2spl_into_precomputed(
                    data.prepared().freq_grid(),
                    warped_parameters,
                    data.srate,
                    data.peq_model,
                    peq,
                    response,
                );
                record_response_computation();
                for ((value, &correction), &deviation) in error
                    .iter_mut()
                    .zip(response.iter())
                    .zip(data.deviation.iter())
                {
                    *value = correction - deviation;
                }
                warped_quad_loss += W_SIDE * evaluate_prepared_flat_response(response, error, data);
            }
            // Force recomputation of nominal δ = 0 response below.
            response_parameters.clear();
            true
        } else {
            false
        };

        let response_is_cached = response_parameters.as_slice() == x
            && response_freqs
                .as_ref()
                .is_some_and(|freqs| Arc::ptr_eq(freqs, &data.freqs))
            && *response_srate == data.srate
            && *response_peq_model == Some(data.peq_model);
        if !response_is_cached {
            x2spl_into_precomputed(
                data.prepared().freq_grid(),
                x,
                data.srate,
                data.peq_model,
                peq,
                response,
            );
            record_response_computation();
            response_parameters.clear();
            response_parameters.extend_from_slice(x);
            *response_freqs = Some(data.freqs.clone());
            *response_srate = data.srate;
            *response_peq_model = Some(data.peq_model);
        }
        for ((value, &correction), &deviation) in error
            .iter_mut()
            .zip(response.iter())
            .zip(data.deviation.iter())
        {
            *value = correction - deviation;
        }
        let nominal_loss = evaluate_prepared_flat_response(response, error, data);
        if has_quad {
            warped_quad_loss + (8.0 / 18.0) * nominal_loss
        } else {
            nominal_loss
        }
    })
}

fn is_peq_warpable(peq_model: PeqModel, x: &[f64]) -> bool {
    use autoeq_core::param_utils::PeqLayout;
    let width = peq_model.params_per_filter();
    width > 0 && !x.is_empty() && x.len().is_multiple_of(width)
}

/// Evaluate a PEQ ceiling constraint using the response left by the objective
/// on this worker, or the same reusable buffers on a cache miss.
pub fn compute_ceiling_violation_into(
    freqs: &Arc<Array1<f64>>,
    x: &[f64],
    srate: f64,
    peq_model: PeqModel,
    max_db: f64,
) -> f64 {
    compute_ceiling_violation_clamped_into(freqs, x, None, None, srate, peq_model, max_db)
}

pub(super) fn compute_ceiling_violation_clamped_into(
    freqs: &Arc<Array1<f64>>,
    x: &[f64],
    max_boost_envelope: Option<&[(f64, f64)]>,
    min_cut_envelope: Option<&[(f64, f64)]>,
    srate: f64,
    peq_model: PeqModel,
    max_db: f64,
) -> f64 {
    EVALUATION_SCRATCH.with(|slot| {
        let mut scratch = slot.borrow_mut();
        scratch.ensure_frequency_len(freqs.len());
        scratch.ensure_grid(freqs, srate);
        let EvaluationScratch {
            parameters,
            grid,
            peq,
            response,
            response_parameters,
            response_freqs,
            response_srate,
            response_peq_model,
            ..
        } = &mut *scratch;
        let x = clamp_envelopes_into(
            x,
            parameters,
            max_boost_envelope,
            min_cut_envelope,
            peq_model,
        );
        let response_is_cached = response_parameters.as_slice() == x
            && response_freqs
                .as_ref()
                .is_some_and(|cached| Arc::ptr_eq(cached, freqs))
            && *response_srate == srate
            && *response_peq_model == Some(peq_model);
        if !response_is_cached {
            x2spl_into_precomputed(
                grid.as_ref().expect("precomputed ceiling grid"),
                x,
                srate,
                peq_model,
                peq,
                response,
            );
            record_response_computation();
            response_parameters.clear();
            response_parameters.extend_from_slice(x);
            *response_freqs = Some(freqs.clone());
            *response_srate = srate;
            *response_peq_model = Some(peq_model);
        }
        viol_ceiling_from_spl(response, max_db, peq_model)
    })
}

/// Compute the base fitness value (without penalties) for given parameters
///
/// This is the unified fitness function used by both NLOPT and metaheuristics optimizers.
/// If `multi_objective` is set, delegates to multi-objective fitness computation.
pub fn compute_base_fitness(x: &[f64], data: &ObjectiveData) -> f64 {
    let Ok(projected) = super::resolution_guard::guarded_parameters(x, data, |_| {}) else {
        return f64::INFINITY;
    };
    compute_base_fitness_unguarded(projected.as_ref(), data)
}

fn compute_base_fitness_unguarded(x: &[f64], data: &ObjectiveData) -> f64 {
    // If multi-objective data is present, delegate to multi-objective fitness
    if let Some(ref mo) = data.multi_objective {
        return compute_multi_objective_fitness(x, mo, data.seat_regression_hinge.as_ref());
    }

    compute_base_fitness_single_unguarded(x, data)
}

pub fn compute_penalty_total(x: &[f64], data: &ObjectiveData) -> f64 {
    penalty_terms(x, data).into_iter().sum()
}

pub fn compute_fitness_penalties_ref(x: &[f64], data: &ObjectiveData) -> f64 {
    try_compute_fitness_penalties_ref(x, data).unwrap_or(f64::INFINITY)
}

fn compute_fitness_penalties_uncontrolled(x: &[f64], data: &ObjectiveData) -> f64 {
    let Ok(projected) = super::resolution_guard::guarded_parameters(x, data, |_| {}) else {
        return f64::INFINITY;
    };
    let x = projected.as_ref();
    let fit = compute_base_fitness_unguarded(x, data);

    // When penalties are enabled (weights > 0), add them to the base fit so that
    // optimizers without nonlinear constraints can still respect our limits.
    let mut penalized = fit;
    for term in penalty_terms(x, data) {
        penalized += term;
    }

    penalized
}

/// Compute objective function value including penalty terms for constraints
///
/// NLOPT-compatible wrapper that takes `&mut ObjectiveData` (required by NLOPT's callback
/// signature). Delegates to `compute_fitness_penalties_ref`.
///
/// # Arguments
/// * `x` - Parameter vector
/// * `_gradient` - Gradient vector (unused, for NLOPT compatibility)
/// * `data` - Objective data containing penalty weights and parameters
///
/// # Returns
/// Base fitness value plus weighted penalty terms
pub fn compute_fitness_penalties(
    x: &[f64],
    _gradient: Option<&mut [f64]>,
    data: &mut ObjectiveData,
) -> f64 {
    compute_fitness_penalties_ref(x, data)
}

/// Detailed evaluation of one single-curve objective: returns the
/// evaluation plus its unpenalised base total (the scalarised input for
/// multi-objective parents).
fn compute_detailed_single(x: &[f64], data: &ObjectiveData) -> (ObjectiveEvaluation, f64) {
    let Ok(projected) = super::resolution_guard::guarded_parameters(x, data, |_| {}) else {
        return (invalid_evaluation(), f64::INFINITY);
    };
    compute_detailed_single_unguarded(projected.as_ref(), data)
}

fn compute_detailed_single_unguarded(
    x: &[f64],
    data: &ObjectiveData,
) -> (ObjectiveEvaluation, f64) {
    let penalty = penalty_breakdown(x, data);
    let assessed = penalties_assessed(data);
    let mut components = ObjectiveComponents {
        penalty,
        ..Default::default()
    };
    let (base_total, physical) = if matches!(
        data.loss_type,
        LossType::SpeakerFlat | LossType::HeadphoneFlat | LossType::SpeakerFlatAsymmetric
    ) || (data.loss_type == LossType::Epa
        && data.objective.is_none())
    {
        let mut parameters = Vec::new();
        let clamped = clamp_envelopes_into(
            x,
            &mut parameters,
            data.max_boost_envelope.as_deref(),
            data.min_cut_envelope.as_deref(),
            data.peq_model,
        );
        let response = super::super::x2peq::x2spl(&data.freqs, clamped, data.srate, data.peq_model);
        let mut error = &response - &*data.deviation;
        let physical = physical_residual_with_target(
            &data.freqs,
            &error,
            data.min_freq,
            data.max_freq,
            Some(&data.target),
        );
        let summands =
            data.prepared()
                .evaluate_flat_response_detailed(&response, &mut error, data.loss_type);
        if let Some(eps) = data.temperature_warp_epsilon
            && eps.is_finite()
            && eps > 0.0
            && is_peq_warpable(data.peq_model, clamped)
        {
            use autoeq_core::PeqLayout;
            const SQRT_3_5: f64 = 0.774_596_669_241_483_4;
            const W_SIDE: f64 = 5.0 / 18.0;
            const W_MID: f64 = 8.0 / 18.0;
            let width = data.peq_model.params_per_filter();
            let freq_idx = data.peq_model.layout().freq_idx;
            let log10_250 = 250.0_f64.log10();

            let mut base_acc = W_MID * summands.base;
            let mut epa_acc = W_MID * summands.epa_regression;
            let mut null_acc = W_MID * summands.null_boost_penalty;
            let mut smooth_acc = W_MID * summands.smoothness_penalty;
            let mut warped = Vec::with_capacity(clamped.len());
            for sign in [-1.0_f64, 1.0_f64] {
                let delta = (sign * SQRT_3_5 * eps).clamp(-0.25, 0.25);
                let shift_log10 = -(1.0 + delta).log10();
                warped.clear();
                warped.extend_from_slice(clamped);
                for chunk in warped.chunks_exact_mut(width) {
                    if chunk[freq_idx] <= log10_250 {
                        chunk[freq_idx] += shift_log10;
                    }
                }
                let w_resp =
                    super::super::x2peq::x2spl(&data.freqs, &warped, data.srate, data.peq_model);
                let mut w_err = &w_resp - &*data.deviation;
                let w_sum = data.prepared().evaluate_flat_response_detailed(
                    &w_resp,
                    &mut w_err,
                    data.loss_type,
                );
                base_acc += W_SIDE * w_sum.base;
                epa_acc += W_SIDE * w_sum.epa_regression;
                null_acc += W_SIDE * w_sum.null_boost_penalty;
                smooth_acc += W_SIDE * w_sum.smoothness_penalty;
            }
            components.base_loss = base_acc;
            components.epa_regression = epa_acc;
            components.null_boost_penalty = null_acc;
            components.smoothness_penalty = smooth_acc;
            (base_acc + epa_acc + null_acc + smooth_acc, physical)
        } else {
            components.base_loss = summands.base;
            components.epa_regression = summands.epa_regression;
            components.null_boost_penalty = summands.null_boost_penalty;
            components.smoothness_penalty = summands.smoothness_penalty;
            (summands.total(), physical)
        }
    } else if matches!(
        data.loss_type,
        LossType::DriversFlat | LossType::MultiSubFlat
    ) {
        (compute_base_fitness_single_unguarded(x, data), None)
    } else {
        let base = compute_base_fitness_single_unguarded(x, data);
        let clamped_boost;
        let clamped_cut;
        let clamped = {
            let after_boost = if let Some(envelope) = &data.max_boost_envelope {
                clamped_boost = clamp_gains_to_envelope(x, envelope, data.peq_model);
                &clamped_boost
            } else {
                x
            };
            if let Some(envelope) = &data.min_cut_envelope {
                clamped_cut = clamp_cuts_to_envelope(after_boost, envelope, data.peq_model);
                &clamped_cut
            } else {
                after_boost
            }
        };
        let ctx = objective_context(data);
        let response = ctx.peq_spl(clamped);
        let error = &response - &*data.deviation;
        let physical = physical_residual_with_target(
            &data.freqs,
            &error,
            data.min_freq,
            data.max_freq,
            Some(&data.target),
        );
        let objective = data
            .objective
            .clone()
            .unwrap_or_else(|| data.build_objective());
        components.preference_score = objective.preference_score(&response, &ctx);
        components.base_loss = base;
        (base, physical)
    };
    if !(matches!(
        data.loss_type,
        LossType::SpeakerFlat | LossType::HeadphoneFlat | LossType::SpeakerFlatAsymmetric
    ) || (data.loss_type == LossType::Epa && data.objective.is_none()))
        && components.base_loss == 0.0
    {
        components.base_loss = base_total;
    }
    let scalar = base_total + penalty.ceiling + penalty.spacing + penalty.min_gain + penalty.q_rail;
    (
        ObjectiveEvaluation {
            scalar_fitness: scalar,
            physical,
            seats: Vec::new(),
            worst_seat_index: None,
            feasibility: feasibility(scalar, &penalty, assessed),
            components,
        },
        base_total,
    )
}

fn compute_detailed_uncontrolled(x: &[f64], data: &ObjectiveData) -> ObjectiveEvaluation {
    let Some(multi) = &data.multi_objective else {
        return compute_detailed_single(x, data).0;
    };
    let Ok(projected) = super::resolution_guard::guarded_parameters(x, data, |_| {}) else {
        return invalid_evaluation();
    };
    let x = projected.as_ref();
    let penalty = penalty_breakdown(x, data);
    let assessed = penalties_assessed(data);
    let mut seats = Vec::with_capacity(multi.objectives.len());
    let mut base_losses = Vec::with_capacity(multi.objectives.len());
    let mut worst_seat_index: Option<usize> = None;
    let mut worst_rms = f64::NEG_INFINITY;
    for (index, objective) in multi.objectives.iter().enumerate() {
        let (evaluation, base_total) = compute_detailed_single_unguarded(x, objective);
        base_losses.push(base_total);
        if let Some(physical) = evaluation.physical {
            if physical.target_weighted_rms_db > worst_rms {
                worst_rms = physical.target_weighted_rms_db;
                worst_seat_index = Some(index);
            }
            seats.push(SeatResidual {
                objective_index: index,
                physical,
            });
        }
    }
    let base_loss = scalarise_losses(&base_losses, multi, data.seat_regression_hinge.as_ref());
    let scalar = base_loss + penalty.ceiling + penalty.spacing + penalty.min_gain + penalty.q_rail;
    // Top-level physical mirrors the worst seat so single-number
    // consumers see the binding constraint, matching `worst_seat_index`.
    let physical = worst_seat_index.and_then(|index| {
        seats
            .iter()
            .find(|seat| seat.objective_index == index)
            .map(|seat| seat.physical.clone())
    });
    ObjectiveEvaluation {
        scalar_fitness: scalar,
        physical,
        seats,
        worst_seat_index,
        feasibility: feasibility(scalar, &penalty, assessed),
        components: ObjectiveComponents {
            base_loss,
            penalty,
            ..Default::default()
        },
    }
}

/// Detailed counterpart of [`compute_fitness_penalties_ref`]: same scalar
/// fitness, plus named physical components for sparse checkpoints and
/// reporting. Evaluates the objective more than once; not a hot path.
pub fn compute_detailed_fitness(x: &[f64], data: &ObjectiveData) -> ObjectiveEvaluation {
    try_compute_detailed_fitness(x, data).unwrap_or_else(|_| invalid_evaluation())
}

/// Detailed counterpart of [`compute_response_fitness`] for realized
/// corrections. Feasibility is `NotAssessed`: this path applies no PEQ
/// parameter constraints (the caller owns delivered-chain validation).
pub fn compute_detailed_response_fitness(
    responses: &[Array1<f64>],
    data: &ObjectiveData,
) -> Option<ObjectiveEvaluation> {
    let scalar = compute_response_fitness(responses, data)?;
    let singles: Vec<(&Array1<f64>, &ObjectiveData)> = if let Some(multi) = &data.multi_objective {
        if responses.len() != multi.objectives.len() {
            return Some(invalid_evaluation());
        }
        responses.iter().zip(&multi.objectives).collect()
    } else {
        vec![(&responses[0], data)]
    };
    let mut seats = Vec::new();
    let mut worst_seat_index: Option<usize> = None;
    let mut worst_rms = f64::NEG_INFINITY;
    let mut preference_score = None;
    for (index, (response, objective_data)) in singles.iter().enumerate() {
        if response.len() == objective_data.deviation.len()
            && response.iter().all(|value| value.is_finite())
        {
            let error = *response - &*objective_data.deviation;
            if let Some(physical) = physical_residual_with_target(
                &objective_data.freqs,
                &error,
                objective_data.min_freq,
                objective_data.max_freq,
                Some(&objective_data.target),
            ) {
                if physical.target_weighted_rms_db > worst_rms {
                    worst_rms = physical.target_weighted_rms_db;
                    worst_seat_index = Some(index);
                }
                seats.push(SeatResidual {
                    objective_index: index,
                    physical,
                });
            }
        }
        if preference_score.is_none()
            && !matches!(
                objective_data.loss_type,
                LossType::SpeakerFlat | LossType::HeadphoneFlat | LossType::SpeakerFlatAsymmetric
            )
        {
            let objective = objective_data
                .objective
                .clone()
                .unwrap_or_else(|| objective_data.build_objective());
            preference_score =
                objective.preference_score(response, &objective_context(objective_data));
        }
    }
    let physical = worst_seat_index.and_then(|index| {
        seats
            .iter()
            .find(|seat| seat.objective_index == index)
            .map(|seat| seat.physical.clone())
    });
    Some(ObjectiveEvaluation {
        scalar_fitness: scalar,
        physical,
        seats: if data.multi_objective.is_some() {
            seats
        } else {
            Vec::new()
        },
        worst_seat_index: if data.multi_objective.is_some() {
            worst_seat_index
        } else {
            None
        },
        feasibility: if scalar.is_finite() {
            FeasibilityAssessment::NotAssessed
        } else {
            FeasibilityAssessment::Invalid
        },
        components: ObjectiveComponents {
            base_loss: scalar,
            preference_score,
            ..Default::default()
        },
    })
}

/// Extract sorted center frequencies from parameter vector and compute adjacent spacings in octaves.
pub fn compute_sorted_freqs_and_adjacent_octave_spacings(
    x: &[f64],
    peq_model: PeqModel,
) -> (Vec<f64>, Vec<f64>) {
    let n = crate::param_utils::num_filters(x, peq_model);
    let mut freqs: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        let params = crate::param_utils::get_filter_params(x, i, peq_model);
        freqs.push(10f64.powf(params.freq));
    }
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let spacings: Vec<f64> = if freqs.len() < 2 {
        Vec::new()
    } else {
        freqs
            .windows(2)
            .map(|w| (w[1].max(1e-9) / w[0].max(1e-9)).log2().abs())
            .collect()
    };
    (freqs, spacings)
}

#[cfg(test)]
mod spacing_diag_tests {

    use super::super::compute_sorted_freqs_and_adjacent_octave_spacings;

    #[test]
    fn adjacent_octave_spacings_basic() {
        // x: [f,q,g, f,q,g, f,q,g]
        let x = [
            100f64.log10(),
            1.0,
            0.0,
            200f64.log10(),
            1.0,
            0.0,
            400f64.log10(),
            1.0,
            0.0,
        ];
        use crate::PeqModel;
        let (_freqs, spacings) =
            compute_sorted_freqs_and_adjacent_octave_spacings(&x, PeqModel::Pk);
        assert!((spacings[0] - 1.0).abs() < 1e-12);
        assert!((spacings[1] - 1.0).abs() < 1e-12);
    }
}
