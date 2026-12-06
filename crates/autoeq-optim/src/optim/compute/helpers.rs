
use super::super::evaluation::{
    FeasibilityAssessment, ObjectiveComponents, ObjectiveEvaluation, PenaltyBreakdown,
};
use super::super::loss::ObjectiveContext;
use super::super::objective_data::ObjectiveData;
use super::super::types::MultiObjectiveData;
use super::EVALUATION_SCRATCH;
#[cfg(test)]
use super::tests::RESPONSE_COMPUTATIONS;
use ndarray::Array1;

#[inline]
pub(super) fn record_response_computation() {
    #[cfg(test)]
    RESPONSE_COMPUTATIONS.with(|count| count.set(count.get() + 1));
}

/// Compute multi-objective fitness across multiple measurement curves.
///
/// Each objective shares the same filter parameters `x` but evaluates against
/// a different measurement curve. The per-curve losses are combined according
/// to the configured strategy.
pub(super) fn variance_penalized_loss(
    weighted_losses: impl IntoIterator<Item = (f64, f64)>,
    variance_lambda: f64,
) -> f64 {
    let mut total_weight = 0.0;
    let mut mean = 0.0;
    let mut sum_squared_deviation = 0.0;
    for (loss, weight) in weighted_losses {
        if weight <= 0.0 {
            continue;
        }
        total_weight += weight;
        let delta = loss - mean;
        mean += (weight / total_weight) * delta;
        sum_squared_deviation += weight * delta * (loss - mean);
    }
    if total_weight <= 0.0 {
        return f64::INFINITY;
    }
    let variance = sum_squared_deviation / total_weight;
    mean + variance_lambda * variance
}

/// Equal-mass empirical upper-tail CVaR over per-sample losses.
///
/// Sorts `losses` worst-first in place, then averages the worst `alpha`
/// fraction of the empirical mass, splitting one sample fractionally when
/// `alpha * N` is not an integer (e.g. losses `[10, 0, 0]` with
/// `alpha = 0.5` cover mass `1.5`, giving `10 / 1.5 ≈ 6.6667`). This matches
/// the fractional-weight definition used by the continuous-area CVaR
/// scalarisation. Ties need no special handling: any fractional split of
/// equal values yields the same mean. Endpoints fall out naturally:
/// `alpha >= 1` is the mean, and `alpha -> 0` approaches the max.
/// An empty input yields `+inf`; a `NaN` sample inside the tail surfaces as
/// `+inf` worst-case instead of propagating `NaN` through the optimiser.
pub(super) fn fractional_tail_cvar_into(losses: &mut [f64], alpha: f64) -> f64 {
    if losses.is_empty() {
        return f64::INFINITY;
    }
    // Worst losses first. `total_cmp` pins NaN at the head (worst) so a
    // corrupted sample poisons the tail instead of hiding inside it.
    losses.sort_by(|a, b| b.total_cmp(a));
    if alpha.is_nan() || alpha <= 0.0 {
        return losses[0];
    }
    if alpha >= 1.0 {
        return losses.iter().sum::<f64>() / losses.len() as f64;
    }
    let mass = alpha * losses.len() as f64;
    let mut acc = 0.0;
    let mut taken = 0.0;
    for &loss in losses.iter() {
        if taken >= mass {
            break;
        }
        let take = (mass - taken).min(1.0);
        acc += take * if loss.is_nan() { f64::INFINITY } else { loss };
        taken += take;
    }
    acc / mass
}

/// Smooth quadratic penalty when any seat regresses beyond `baseline + tolerance`.
pub(super) fn seat_regression_hinge_penalty(
    losses: &[f64],
    hinge: Option<&super::super::objective_data::SeatRegressionHinge>,
) -> f64 {
    let Some(hinge) = hinge else {
        return 0.0;
    };
    if hinge.weight <= 0.0 || !hinge.weight.is_finite() {
        return 0.0;
    }
    let tolerance = hinge.tolerance.max(0.0);
    let mut penalty = 0.0;
    for (&loss, &baseline) in losses.iter().zip(&hinge.baselines) {
        if !loss.is_finite() || !baseline.is_finite() {
            continue;
        }
        let excess = loss - (baseline + tolerance);
        if excess > 0.0 {
            penalty += hinge.weight * excess * excess;
        }
    }
    penalty
}

/// Scalarise already-evaluated per-objective losses without re-evaluating.
///
/// Centralises every [`MultiMeasurementStrategy`] reduction so the fitness
/// and Pareto paths share one definition (in particular the fractional-tail
/// bootstrap CVaR).
pub(super) fn scalarise_losses(
    losses: &[f64],
    mo: &MultiObjectiveData,
    hinge: Option<&super::super::objective_data::SeatRegressionHinge>,
) -> f64 {
    use crate::roomeq::MultiMeasurementStrategy;

    let base = match mo.strategy {
        MultiMeasurementStrategy::Average => losses.iter().sum::<f64>() / losses.len() as f64,
        MultiMeasurementStrategy::WeightedSum => losses
            .iter()
            .zip(&mo.weights)
            .map(|(loss, weight)| loss * weight)
            .sum(),
        MultiMeasurementStrategy::Minimax => losses
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| f64::max(a, b)),
        MultiMeasurementStrategy::VariancePenalized => variance_penalized_loss(
            losses
                .iter()
                .zip(&mo.weights)
                .map(|(loss, weight)| (*loss, *weight)),
            mo.variance_lambda,
        ),
        MultiMeasurementStrategy::SpatialRobustness => {
            // Engine adapters map SpatialRobustness to direct per-seat
            // VariancePenalized risk before constructing this optimizer payload.
            unreachable!("unadapted SpatialRobustness strategy reached optimizer")
        }
        MultiMeasurementStrategy::MinimaxUncertainty => {
            // The bootstrap-resampled objectives have already been materialised
            // into `mo.objectives` at setup time. Either take the max (pure
            // worst-case) or the fractional-tail mean (CVaR).
            match mo.uncertainty_cvar_alpha {
                None => losses
                    .iter()
                    .fold(f64::NEG_INFINITY, |a, &b| f64::max(a, b)),
                Some(alpha) => {
                    let alpha = alpha.clamp(f64::MIN_POSITIVE, 1.0);
                    // Dedicated sort buffer: the caller
                    // (`compute_multi_objective_fitness`) already holds the
                    // shared `multi_losses` scratch as `losses`, so reusing
                    // it here would take an empty stand-in, allocate on
                    // every call, and lose the retained capacity on restore.
                    let mut sorted = EVALUATION_SCRATCH
                        .with(|slot| std::mem::take(&mut slot.borrow_mut().multi_losses_sorted));
                    sorted.clear();
                    sorted.extend_from_slice(losses);
                    let result = fractional_tail_cvar_into(&mut sorted, alpha);
                    EVALUATION_SCRATCH.with(|slot| {
                        slot.borrow_mut().multi_losses_sorted = sorted;
                    });
                    result
                }
            }
        }
    };
    base + seat_regression_hinge_penalty(losses, hinge)
}

pub(super) fn evaluate_prepared_flat_response(
    response: &Array1<f64>,
    error: &mut Array1<f64>,
    data: &ObjectiveData,
) -> f64 {
    data.prepared()
        .evaluate_flat_response_detailed(response, error, data.loss_type)
        .total()
}

pub(super) fn begin_controlled_evaluation(
    data: &ObjectiveData,
) -> Result<Option<super::super::run_control::ObjectiveEvaluationGuard>, ()> {
    let component_count = data
        .multi_objective
        .as_ref()
        .map_or(1, |multi| multi.objectives.len().max(1));
    data.prepared().begin_controlled_evaluation(component_count)
}

pub(super) fn penalties_assessed(data: &ObjectiveData) -> bool {
    data.penalty_w_ceiling > 0.0
        || data.penalty_w_spacing > 0.0
        || data.penalty_w_mingain > 0.0
        || data.q_rail_penalty.is_some_and(|(_, weight)| weight > 0.0)
}

pub(super) fn feasibility(
    scalar: f64,
    penalty: &PenaltyBreakdown,
    assessed: bool,
) -> FeasibilityAssessment {
    if !scalar.is_finite() {
        FeasibilityAssessment::Invalid
    } else if !assessed {
        FeasibilityAssessment::NotAssessed
    } else if penalty.total() > 0.0 {
        FeasibilityAssessment::Penalized
    } else {
        FeasibilityAssessment::Feasible
    }
}

pub(super) fn invalid_evaluation() -> ObjectiveEvaluation {
    ObjectiveEvaluation {
        scalar_fitness: f64::INFINITY,
        physical: None,
        seats: Vec::new(),
        worst_seat_index: None,
        feasibility: FeasibilityAssessment::Invalid,
        components: ObjectiveComponents {
            base_loss: f64::INFINITY,
            ..Default::default()
        },
    }
}

pub(super) fn objective_context(data: &ObjectiveData) -> ObjectiveContext<'_> {
    ObjectiveContext {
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
    }
}

#[cfg(test)]
pub(super) mod fractional_tail_cvar_tests {
    use super::super::helpers::fractional_tail_cvar_into;

    fn cvar(losses: &[f64], alpha: f64) -> f64 {
        fractional_tail_cvar_into(losses.to_vec().as_mut_slice(), alpha)
    }

    #[test]
    fn noninteger_mass_splits_one_sample_fractionally() {
        // Descending [10, 0, 0], alpha=0.5 covers mass 1.5: one full sample
        // plus half of the next, normalised by 1.5.
        let got = cvar(&[10.0, 0.0, 0.0], 0.5);
        assert!((got - 20.0 / 3.0).abs() < 1e-12, "got {got}");
    }

    #[test]
    fn input_order_does_not_matter() {
        assert!((cvar(&[0.0, 10.0, 0.0], 0.5) - 20.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn ties_are_split_invariant() {
        // Any fractional split of equal values yields the same mean.
        assert!((cvar(&[5.0, 5.0, 5.0, 1.0], 0.5) - 5.0).abs() < 1e-12);
        assert!((cvar(&[7.0, 7.0, 7.0], 1.0 / 3.0) - 7.0).abs() < 1e-12);
    }

    #[test]
    fn alpha_endpoints_are_mean_and_max() {
        assert!((cvar(&[10.0, 0.0, 0.0], 1.0) - 10.0 / 3.0).abs() < 1e-12);
        assert!((cvar(&[10.0, 4.0, 0.0], f64::MIN_POSITIVE) - 10.0).abs() < 1e-12);
        assert!((cvar(&[10.0, 4.0, 0.0], 0.0) - 10.0).abs() < 1e-12);
    }

    #[test]
    fn integer_mass_matches_whole_sample_mean() {
        // alpha*N = 2 exactly: mean of the two worst.
        assert!((cvar(&[9.0, 7.0, 1.0, 0.0], 0.5) - 8.0).abs() < 1e-12);
    }

    #[test]
    fn degenerate_inputs_stay_worst_case() {
        assert_eq!(cvar(&[], 0.5), f64::INFINITY);
        assert_eq!(cvar(&[f64::INFINITY, 1.0], 0.5), f64::INFINITY);
        // NaN in the tail surfaces as worst-case, never as NaN.
        let got = cvar(&[f64::NAN, 1.0, 0.0], 0.5);
        assert!(got.is_infinite() && got > 0.0, "got {got}");
    }
}
