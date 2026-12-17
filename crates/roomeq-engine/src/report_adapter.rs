//! Projection from rich internal optimizer evidence to the stable RoomEQ report contract.

pub fn to_optimizer_run_evidence(
    value: &autoeq_optim::optim::OptimizerRunEvidence,
) -> roomeq_model::OptimizerRunEvidence {
    roomeq_model::OptimizerRunEvidence {
        input_normalization: value.input_normalization.clone(),
        multi_input_normalization: value.multi_input_normalization.clone(),
        algorithm: value.algorithm.clone(),
        termination: value.termination,
        converged: value.converged,
        best_effort: value.best_effort,
        status: value.status.clone(),
        objective: value.objective,
        evaluation_count: value.evaluation_count,
        evaluation_limit: value.evaluation_limit,
        seed: value.seed,
        max_constraint_violation: value.max_constraint_violation,
        confidence: value.confidence,
        selected_for_output: value.selected_for_output,
        restart_history: value.restart_history.clone(),
        pareto_report: value.pareto_report.clone(),
    }
}
