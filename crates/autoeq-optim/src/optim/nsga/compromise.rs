
use super::super::ObjectiveData;
use super::misc_mod::pareto_weights;
use super::objective::objective_vectors_are_finite;
use super::types::CompromiseFrame;
use math_audio_optimisation::ParetoSolution;

pub(super) fn compromise_frame(
    front: &[ParetoSolution],
    objective: &ObjectiveData,
    m: usize,
) -> CompromiseFrame {
    let weights = pareto_weights(objective, m);
    let mut ideal = vec![f64::INFINITY; m];
    let mut nadir = vec![f64::NEG_INFINITY; m];
    for sol in front {
        for j in 0..m {
            ideal[j] = ideal[j].min(sol.objectives[j]);
            nadir[j] = nadir[j].max(sol.objectives[j]);
        }
    }
    CompromiseFrame {
        weights,
        ideal,
        nadir,
    }
}

pub(super) fn compromise_distances(front: &[ParetoSolution], frame: &CompromiseFrame) -> Vec<f64> {
    front
        .iter()
        .map(|sol| {
            super::super::helpers::compromise_distance(
                &sol.objectives,
                &frame.ideal,
                &frame.nadir,
                &frame.weights,
            )
        })
        .collect()
}

/// Normalised-compromise selection: the front point closest to the ideal
/// point after per-axis ideal/nadir normalisation.
///
/// This is deliberately *not* the configured scalar objective (minimax /
/// variance-penalised / CVaR): the scalar collapses the front to one number
/// before choosing, while the compromise policy picks the balanced tradeoff
/// inside the Pareto geometry. [`build_nsga_front_report`] records both
/// choices side by side so callers can compare their quality.
///
/// Callers must pass the judged (feasible, repaired, re-evaluated) front
/// from [`judge_front_members`], never the raw search front.
pub(super) fn choose_compromise<'a>(
    front: &'a [ParetoSolution],
    objective: &ObjectiveData,
) -> Option<&'a ParetoSolution> {
    if !objective_vectors_are_finite(front) {
        return None;
    }
    let m = front[0].objectives.len();
    let frame = compromise_frame(front, objective, m);
    let distances = compromise_distances(front, &frame);
    front
        .iter()
        .zip(distances.iter())
        .min_by(|(_, da), (_, db)| da.total_cmp(db))
        .map(|(sol, _)| sol)
}
