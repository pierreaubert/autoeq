
use super::super::evaluation::ObjectiveEvaluation;
use super::super::objective_data::ObjectiveData;
use super::compute_detailed_uncontrolled;
use super::compute_fitness_penalties_uncontrolled;
use super::compute_pareto_objectives_uncontrolled;
use super::helpers::begin_controlled_evaluation;
use super::types::ValidationScoreRefusal;

/// Compute Pareto objectives while preserving the validation gate's typed stop refusal.
pub fn try_compute_pareto_objectives(
    x: &[f64],
    data: &ObjectiveData,
) -> Result<Vec<f64>, ValidationScoreRefusal> {
    let _evaluation_guard = begin_controlled_evaluation(data).map_err(|()| {
        if data.terminal_stop_requested() {
            ValidationScoreRefusal::TerminalStop
        } else {
            ValidationScoreRefusal::NonTerminal
        }
    })?;
    Ok(compute_pareto_objectives_uncontrolled(x, data))
}

/// Compute a scalar validation score while retaining a typed stop refusal.
pub fn try_compute_fitness_penalties_ref(
    x: &[f64],
    data: &ObjectiveData,
) -> Result<f64, ValidationScoreRefusal> {
    let _evaluation_guard = begin_controlled_evaluation(data).map_err(|()| {
        if data.terminal_stop_requested() {
            ValidationScoreRefusal::TerminalStop
        } else {
            ValidationScoreRefusal::NonTerminal
        }
    })?;
    Ok(compute_fitness_penalties_uncontrolled(x, data))
}

/// Detailed evaluation retaining a typed stop refusal, mirroring
/// [`try_compute_fitness_penalties_ref`] budget accounting (exactly one
/// gated candidate evaluation, seats counted as components).
pub fn try_compute_detailed_fitness(
    x: &[f64],
    data: &ObjectiveData,
) -> Result<ObjectiveEvaluation, ValidationScoreRefusal> {
    let _evaluation_guard = begin_controlled_evaluation(data).map_err(|()| {
        if data.terminal_stop_requested() {
            ValidationScoreRefusal::TerminalStop
        } else {
            ValidationScoreRefusal::NonTerminal
        }
    })?;
    Ok(compute_detailed_uncontrolled(x, data))
}
