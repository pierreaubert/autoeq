
use super::super::helpers::NORMALIZATION_REFERENCE_HZ;
use super::super::types::worst_metric;
use super::consts::CELL_RESULT_SCHEMA;
use super::helpers::median;
use super::types::ControlledCellOutcome;
use super::types::ControlledCellResult;
use super::types::ControlledDistribution;
use super::types::InvalidCandidateResultInput;
use super::types::RealizedCandidateRecord;
use autoeq_optim::optim::OptimizerTermination;

/// Summarize controlled cell results without merging unlike cells:
/// grouping keeps budget and filter count apart so budget sweeps at a
/// fixed count and count sweeps at a fixed budget stay comparable.
pub fn summarize_controlled_results(
    results: &[ControlledCellResult],
) -> Vec<ControlledDistribution> {
    use std::collections::BTreeMap;
    let mut groups: BTreeMap<(String, String, String, usize, usize), Vec<&ControlledCellResult>> =
        BTreeMap::new();
    for result in results {
        groups
            .entry((
                result.spec.case_id.clone(),
                result.spec.backend.clone(),
                format!("{:?}", result.spec.purpose),
                result.spec.root_search_budget,
                result.spec.filter_count,
            ))
            .or_default()
            .push(result);
    }
    groups
        .into_iter()
        .map(
            |((case_id, backend, purpose, root_search_budget, filter_count), rows)| {
                let count = |decisions: &[super::super::DeliveredDecision]| {
                    rows.iter()
                        .filter(|row| decisions.contains(&row.delivered_decision))
                        .count()
                };
                let outcome_count = |outcome: ControlledCellOutcome| {
                    rows.iter().filter(|row| row.outcome == outcome).count()
                };
                let completed = outcome_count(ControlledCellOutcome::Completed);
                let budget_refused = outcome_count(ControlledCellOutcome::BudgetRefused);
                let timed_out = outcome_count(ControlledCellOutcome::TimedOut);
                let invalid = outcome_count(ControlledCellOutcome::InvalidCandidate);
                let mut losses: Vec<f64> = rows
                    .iter()
                    .filter(|row| row.outcome == ControlledCellOutcome::Completed)
                    .filter_map(|row| row.comparison_loss)
                    .filter(|loss| loss.is_finite())
                    .collect();
                let mut validations: Vec<f64> = rows
                    .iter()
                    .map(|row| row.root_counters.validation_evaluations_completed as f64)
                    .collect();
                let mut refused: Vec<f64> = rows
                    .iter()
                    .map(|row| row.root_counters.evaluations_refused as f64)
                    .collect();
                let realized_max = |pick: fn(&RealizedCandidateRecord) -> f64| {
                    rows.iter()
                        .filter_map(|row| row.realized.as_ref().map(pick))
                        .filter(|value| value.is_finite())
                        .fold(None, |acc: Option<f64>, value| {
                            Some(acc.map_or(value, |current| current.max(value)))
                        })
                };
                ControlledDistribution {
                    case_id,
                    backend,
                    purpose,
                    root_search_budget,
                    filter_count,
                    cell_count: rows.len(),
                    completed_count: completed,
                    budget_refused_count: budget_refused,
                    timed_out_count: timed_out,
                    invalid_candidate_count: invalid,
                    other_outcome_count: rows.len()
                        - completed
                        - budget_refused
                        - timed_out
                        - invalid,
                    delivered_improvement_count: count(&[
                        super::super::DeliveredDecision::AcceptedImprovement,
                    ]),
                    delivered_no_improvement_count: count(&[
                        super::super::DeliveredDecision::AcceptedNoImprovement,
                        super::super::DeliveredDecision::AcceptedComparisonUnavailable,
                    ]),
                    timed_out_with_incumbent_count: count(&[
                        super::super::DeliveredDecision::TimedOutWithIncumbent,
                    ]),
                    not_delivered_count: count(&[
                        super::super::DeliveredDecision::TimedOutNoCandidate,
                        super::super::DeliveredDecision::Cancelled,
                        super::super::DeliveredDecision::Refused,
                        super::super::DeliveredDecision::Infeasible,
                    ]),
                    median_comparison_loss: median(&mut losses),
                    median_validation_evaluations: median(&mut validations),
                    median_evaluations_refused: median(&mut refused),
                    max_abs_gain_db: realized_max(|record| record.max_abs_gain_db),
                    max_q: realized_max(|record| record.max_q),
                    max_bound_violation: realized_max(|record| record.maximum_bound_violation),
                }
            },
        )
        .collect()
}

pub(super) fn build_invalid_candidate_result(
    input: InvalidCandidateResultInput,
) -> Result<ControlledCellResult, String> {
    let comparison_metrics = if input.held_out.is_empty() {
        &input.training
    } else {
        &input.held_out
    };
    let comparison_measurements_expected = comparison_metrics.len();
    let available = comparison_metrics
        .iter()
        .filter(|metric| metric.final_loss.is_some_and(f64::is_finite))
        .count();
    let comparison_loss = (available == comparison_metrics.len() && available > 0)
        .then(|| worst_metric(comparison_metrics, |metric| metric.final_loss))
        .flatten();
    let status = format!(
        "engine result failed independent emitted-filter validation: {}",
        input.reason
    );
    Ok(ControlledCellResult {
        schema: CELL_RESULT_SCHEMA,
        matrix_expected_cell_count: input.expected_cell_count,
        matrix_spec_inventory_sha256: input.spec_inventory_sha256,
        cell_id: input.spec.cell_id.clone(),
        spec_sha256: input.spec.hash()?,
        spec: input.spec,
        executable_path: input.executable_path,
        executable_sha256: input.executable_sha256,
        runtime_os: std::env::consts::OS,
        runtime_arch: std::env::consts::ARCH,
        outcome: ControlledCellOutcome::InvalidCandidate,
        delivered_decision: super::super::DeliveredDecision::Refused,
        status,
        refusal: Some(input.reason),
        optimizer_loss_after_engine_normalization: None,
        parameters_log10_hz_q_gain_db: None,
        active_filter_count: None,
        training_source_metrics: input.training,
        held_out_source_metrics: input.held_out,
        comparison_loss,
        comparison_measurements_expected,
        comparison_measurements_available: available,
        realized: None,
        stage_evidence: input.stages,
        root_counters: input.snapshot.into(),
        input_source_hashes: input.provenance.source_sha256,
        source_normalization_reference_hz: NORMALIZATION_REFERENCE_HZ,
        source_metric_score_calls: input.score_calls,
        callback_invocations: input.callback_invocations,
        engine_elapsed_millis: input.engine_elapsed_millis,
        elapsed_millis: input.started.elapsed().as_millis().min(u64::MAX as u128) as u64,
    })
}

pub(super) fn classify_failed_pipeline(
    terminations: impl IntoIterator<Item = OptimizerTermination>,
    deadline_reached: bool,
    budget_refusal: bool,
) -> ControlledCellOutcome {
    let mut invalid_result = false;
    let mut backend_failure = false;
    let mut timed_out = deadline_reached;
    for termination in terminations {
        match termination {
            OptimizerTermination::InvalidResult => invalid_result = true,
            OptimizerTermination::BackendFailure => backend_failure = true,
            OptimizerTermination::TimedOut => timed_out = true,
            OptimizerTermination::Converged
            | OptimizerTermination::EvaluationLimit
            | OptimizerTermination::NonConverged
            | OptimizerTermination::UserStopped => {}
        }
    }
    if invalid_result {
        ControlledCellOutcome::InvalidCandidate
    } else if backend_failure {
        ControlledCellOutcome::BackendFailure
    } else if timed_out {
        ControlledCellOutcome::TimedOut
    } else if budget_refusal {
        ControlledCellOutcome::BudgetRefused
    } else {
        ControlledCellOutcome::BackendFailure
    }
}
