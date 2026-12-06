
use super::benchmark_cancellation::BenchmarkCancellation;
use super::benchmark_manifest::BenchmarkManifest;
use super::benchmark_manifest::benchmark_manifest;
use super::budget_profile_record::BudgetProfileRecord;
use super::ensure::ensure_unique_seeds;
use super::load::load_case;
use super::loaded_case::aggregate_objective;
use super::loaded_case::realized_filter_summary;
use super::measurement_objective::pair_metrics;
use super::measurement_objective::score_components;
use super::helpers::FIXED_MANIFEST;
use super::helpers::refresh_evidence_from_final_control;
use super::helpers::repository_root;
use super::helpers::sha256_hex;
use super::types::BenchmarkCell;
use super::types::BenchmarkReport;
use super::types::BenchmarkRunOptions;
use super::types::EvaluationCountsRecord;
use super::types::LoadedCase;
use super::types::SearchConfigRecord;
use super::types::delivered_decision;
use super::types::fixture_provenance;
use super::types::summarize_distributions;
use super::types::worst_metric;
use crate::optimizer_benchmark_sources::snapshot_declared_sources;
use autoeq_optim::optim::run_control::OptimizerRunControl;
use autoeq_optim::optim::setup::{initial_guess, setup_bounds};
use autoeq_optim::optim::{
    OptimizerDispatchOutcome, OptimizerTermination, optimize_filters_with_run_control_detailed,
};
use autoeq_optim::{LossType, OptimParams};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

/// Run all registered backends across every fixed case and seed.
pub fn run_optimizer_benchmark(
    options: BenchmarkRunOptions,
    cancellation: BenchmarkCancellation,
) -> Result<BenchmarkReport, String> {
    let manifest = benchmark_manifest()?;
    let budgets: Vec<usize> = match (&options.evaluation_budgets, options.evaluation_budget) {
        (Some(axis), _) if !axis.is_empty() => axis.clone(),
        (_, Some(single)) => vec![single],
        _ if !manifest.evaluation_budgets.is_empty() => manifest.evaluation_budgets.clone(),
        _ => vec![manifest.default_evaluation_budget],
    };
    if budgets.contains(&0) {
        return Err("evaluation budget must be positive".into());
    }
    ensure_unique_seeds(&budgets.iter().map(|b| *b as u64).collect::<Vec<_>>())
        .map_err(|_| "evaluation budgets has duplicates".to_string())?;
    let filter_counts: Vec<usize> = match &options.filter_counts {
        Some(axis) if !axis.is_empty() => axis.clone(),
        _ if !manifest.filter_counts.is_empty() => manifest.filter_counts.clone(),
        _ => vec![manifest.filter_count],
    };
    if filter_counts.contains(&0) {
        return Err("filter count must be positive".into());
    }
    let time_budget_millis = options
        .time_budget_millis
        .unwrap_or(manifest.default_time_budget_millis);
    if time_budget_millis == 0 {
        return Err("time budget must be positive".into());
    }
    let seeds = options.seeds.unwrap_or_else(|| manifest.seed_set.clone());
    if seeds.is_empty() {
        return Err("at least one seed is required".into());
    }
    ensure_unique_seeds(&seeds)?;

    let root = repository_root();
    let source_snapshots = manifest
        .cases
        .iter()
        .map(|case| snapshot_declared_sources(&root, &case.source_paths))
        .collect::<Result<Vec<_>, _>>()?;
    let loaded = manifest
        .cases
        .iter()
        .zip(&source_snapshots)
        .map(|(declaration, sources)| {
            load_case(declaration, &manifest, sources, manifest.sample_rate_hz)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let fixtures = manifest
        .cases
        .iter()
        .zip(&source_snapshots)
        .map(|(case, sources)| fixture_provenance(case, sources))
        .collect::<Result<Vec<_>, _>>()?;
    let backend_names = autoeq_optim::optim::registry::all_algorithms()
        .into_iter()
        .map(|backend| backend.name().to_string())
        .collect::<Vec<_>>();

    let requested_cell_count = loaded
        .len()
        .saturating_mul(backend_names.len())
        .saturating_mul(seeds.len())
        .saturating_mul(budgets.len())
        .saturating_mul(filter_counts.len());
    let run_cell_limit = options
        .limit_cells
        .unwrap_or(requested_cell_count)
        .min(requested_cell_count);
    let mut cells = Vec::with_capacity(run_cell_limit);
    let mut cancellation_seen = false;

    'matrix: for case in &loaded {
        for &budget in &budgets {
            for &filter_count in &filter_counts {
                for backend_name in &backend_names {
                    for &seed in &seeds {
                        if cancellation.is_requested() || cells.len() >= run_cell_limit {
                            cancellation_seen = cancellation.is_requested();
                            break 'matrix;
                        }
                        let control = OptimizerRunControl::new(
                            std::num::NonZeroUsize::new(budget).expect("positive budget checked"),
                        );
                        if !cancellation.install(control.clone()) {
                            cancellation_seen = true;
                            break 'matrix;
                        }
                        let cell = run_cell(
                            case,
                            backend_name,
                            seed,
                            budget,
                            filter_count,
                            time_budget_millis,
                            &manifest,
                            &control,
                        );
                        cancellation.clear();
                        if cell.user_cancelled {
                            cancellation_seen = true;
                            cells.push(cell);
                            break 'matrix;
                        }
                        cells.push(cell);
                    }
                }
            }
        }
    }

    let complete_matrix = !cancellation_seen && cells.len() == requested_cell_count;
    let distributions = summarize_distributions(&cells);
    let manifest_sha256 = sha256_hex(FIXED_MANIFEST.as_bytes());
    Ok(BenchmarkReport {
        schema: "autoeq.optimizer_benchmark/v1",
        manifest_sha256,
        optimizer_version: autoeq_optim::optim::OPTIMIZER_IMPLEMENTATION_VERSION,
        declared_evaluation_budget: budgets[0],
        declared_evaluation_budgets: budgets,
        filter_counts,
        declared_time_budget_millis: time_budget_millis,
        seeds,
        complete_matrix,
        cancelled: cancellation_seen,
        fixtures,
        cells,
        distributions,
    })
}

/// Run one backend/seed cell. Public to permit a bounded behavioral QA probe.
pub fn run_optimizer_benchmark_cell(
    case_id: &str,
    backend_name: &str,
    seed: u64,
    budget: usize,
) -> Result<BenchmarkCell, String> {
    let manifest = benchmark_manifest()?;
    run_optimizer_benchmark_cell_with_time_budget(
        case_id,
        backend_name,
        seed,
        budget,
        manifest.default_time_budget_millis,
    )
}

/// Run one cell with an explicit cooperative wall-clock cutoff.
pub fn run_optimizer_benchmark_cell_with_time_budget(
    case_id: &str,
    backend_name: &str,
    seed: u64,
    budget: usize,
    time_budget_millis: u64,
) -> Result<BenchmarkCell, String> {
    if time_budget_millis == 0 {
        return Err("time budget must be positive".into());
    }
    let manifest = benchmark_manifest()?;
    let declaration = manifest
        .cases
        .iter()
        .find(|case| case.id == case_id)
        .ok_or_else(|| format!("unknown benchmark case '{case_id}'"))?;
    let root = repository_root();
    let source_snapshot = snapshot_declared_sources(&root, &declaration.source_paths)?;
    let case = load_case(
        declaration,
        &manifest,
        &source_snapshot,
        manifest.sample_rate_hz,
    )?;
    let control = OptimizerRunControl::new(
        std::num::NonZeroUsize::new(budget)
            .ok_or_else(|| "evaluation budget must be positive".to_string())?,
    );
    Ok(run_cell(
        &case,
        backend_name,
        seed,
        budget,
        manifest.filter_count,
        time_budget_millis,
        &manifest,
        &control,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_cell(
    case: &LoadedCase,
    backend_name: &str,
    seed: u64,
    budget: usize,
    filter_count: usize,
    time_budget_millis: u64,
    manifest: &BenchmarkManifest,
    control: &OptimizerRunControl,
) -> BenchmarkCell {
    let started = Instant::now();
    let args = autoeq_optim::OptimizationConfig {
        algo: backend_name.to_string(),
        num_filters: filter_count,
        sample_rate: manifest.sample_rate_hz,
        min_freq: case.declaration.frequency_min_hz,
        max_freq: case.declaration.frequency_max_hz,
        min_q: manifest.filter_limits.min_q,
        max_q: manifest.filter_limits.max_q,
        min_db: manifest.filter_limits.min_gain_db,
        max_db: manifest.filter_limits.max_gain_db,
        population: manifest.population_size,
        maxeval: budget,
        seed: Some(seed),
        refine: false,
        no_parallel: true,
        parallel_threads: 1,
        bo_batch_size: 1,
        bo_initial_samples: 0,
        loss: match case.declaration.domain.as_str() {
            "headphone" => LossType::HeadphoneFlat,
            _ => LossType::SpeakerFlat,
        },
        ..autoeq_optim::OptimizationConfig::default()
    };
    let params = OptimParams::from(&args);
    let (lower, upper) = setup_bounds(&params);
    let initial = initial_guess(&params, &lower, &upper);
    let mut parameters = initial.clone();
    let aggregate = aggregate_objective(case);
    let resolved_backend = autoeq_optim::optim::registry::resolve(backend_name)
        .map(|backend| backend.name().to_string())
        .unwrap_or_else(|| backend_name.to_string());
    let profile = autoeq_optim::optim::registry::resolve(backend_name)
        .and_then(|backend| backend.evaluation_budget_profile(&lower, &upper, &params));
    let profile_record = profile.map(BudgetProfileRecord::from);

    // Baseline scores are validation-stage work, outside the common search cap.
    let baseline = score_components(&case.training, &initial);
    let held_out_baseline = score_components(&case.held_out, &initial);
    let optimizer_started = Instant::now();
    let timer_control = control.clone();
    let (finished_sender, finished_receiver) = mpsc::sync_channel(0);
    let timer = thread::spawn(move || {
        match finished_receiver.recv_timeout(Duration::from_millis(time_budget_millis)) {
            Ok(()) | Err(RecvTimeoutError::Disconnected) => {}
            Err(RecvTimeoutError::Timeout) => {
                // Closing the gate prevents later candidate evaluations.
                // The optimizer call returns after active scoring and its
                // finalization path have drained.
                timer_control.request_deadline();
            }
        }
    });
    let controlled = optimize_filters_with_run_control_detailed(
        &mut parameters,
        &lower,
        &upper,
        aggregate,
        &params,
        control,
    );
    let _ = finished_sender.send(());
    let _ = timer.join();
    let optimizer_elapsed_millis = optimizer_started
        .elapsed()
        .as_millis()
        .min(u64::MAX as u128) as u64;
    let result = controlled.result.clone();
    let dispatch = controlled.dispatch;
    let accepted = result.is_ok();
    let mut evidence = controlled.evidence;
    let status = result
        .as_ref()
        .map(|(status, _)| status.clone())
        .unwrap_or_else(|(reason, _)| reason.clone());
    // A timer or cancellation request can arrive after the optimizer returns
    // but before the cell report is assembled. Capture the final state only
    // after the timer has stopped, then reapply any late stop cause.
    let snapshot = refresh_evidence_from_final_control(&mut evidence, control);
    let timed_out = snapshot.deadline_reached;
    let user_cancelled = snapshot.cancellation_requested;

    let (training, held_out, realized, parameters_record, candidate_valid, metric_calls) =
        if accepted
            && parameters.len() == lower.len()
            && parameters.iter().all(|value| value.is_finite())
            && evidence.max_constraint_violation.is_finite()
            && evidence.max_constraint_violation <= 1e-9
        {
            let training = score_components(&case.training, &parameters);
            let held_out = score_components(&case.held_out, &parameters);
            let realized = realized_filter_summary(case, &parameters, &params);
            let metric_calls =
                baseline.len() + held_out_baseline.len() + training.len() + held_out.len();
            (
                pair_metrics(&case.training, baseline, training),
                pair_metrics(&case.held_out, held_out_baseline, held_out),
                Some(realized),
                Some(parameters.clone()),
                true,
                metric_calls,
            )
        } else {
            let metric_calls = baseline.len() + held_out_baseline.len();
            (
                pair_metrics(&case.training, baseline, vec![None; case.training.len()]),
                pair_metrics(
                    &case.held_out,
                    held_out_baseline,
                    vec![None; case.held_out.len()],
                ),
                None,
                None,
                false,
                metric_calls,
            )
        };

    let feasible = accepted && candidate_valid;
    let comparison_metrics = if !held_out.is_empty() {
        &held_out
    } else {
        &training
    };
    let comparison_measurements_expected = comparison_metrics.len();
    let comparison_measurements_available = comparison_metrics
        .iter()
        .filter(|metric| metric.final_loss.is_some_and(f64::is_finite))
        .count();
    let comparison_available = comparison_measurements_expected > 0
        && comparison_measurements_available == comparison_measurements_expected;
    let comparison_loss = comparison_available
        .then(|| worst_metric(comparison_metrics, |metric| metric.final_loss))
        .flatten();
    let mut evaluation_counts = EvaluationCountsRecord {
        search_started: snapshot.evaluations_started,
        search_completed: snapshot.evaluations_completed,
        search_failed: snapshot.evaluations_failed,
        search_components_started: snapshot.component_evaluations_started,
        search_components_completed: snapshot.component_evaluations_completed,
        search_refused: snapshot.evaluations_refused,
        finalization_started: snapshot.validation_evaluations_started,
        finalization_completed: snapshot.validation_evaluations_completed,
        finalization_failed: snapshot.validation_evaluations_failed,
        finalization_components_started: snapshot.validation_component_evaluations_started,
        finalization_components_completed: snapshot.validation_component_evaluations_completed,
        ..EvaluationCountsRecord::default()
    };
    // Include explicit initial/final/held-out report calls. These are outside
    // the solver cap and are kept separate from search and finalizer accounting.
    evaluation_counts.metric_candidate_evaluations = metric_calls;
    evaluation_counts.metric_components_completed = metric_calls;
    evaluation_counts.total_completed_candidate_evaluations = evaluation_counts
        .search_completed
        .saturating_add(evaluation_counts.finalization_completed)
        .saturating_add(evaluation_counts.metric_candidate_evaluations);
    evaluation_counts.total_failed_candidate_evaluations = evaluation_counts
        .search_failed
        .saturating_add(evaluation_counts.finalization_failed);

    let refusal = match evidence.termination {
        OptimizerTermination::BackendFailure => Some(status.clone()),
        OptimizerTermination::InvalidResult => Some(format!(
            "optimizer returned an invalid candidate or objective; backend status: {status}"
        )),
        OptimizerTermination::UserStopped => {
            Some("explicit benchmark cancellation closed search scoring; worker was awaited".into())
        }
        OptimizerTermination::TimedOut => Some(format!(
            "optimizer invocation exceeded cooperative time budget of {time_budget_millis} ms; search scoring was closed and active work was awaited"
        )),
        OptimizerTermination::EvaluationLimit
            if matches!(dispatch, OptimizerDispatchOutcome::NotStartedBudgetRefusal(_)) =>
        {
            Some(status.clone())
        }
        OptimizerTermination::EvaluationLimit if snapshot.evaluations_refused > 0 => Some(
            "backend requested candidate scores after the hard evaluation cap; those scores were refused"
                .into(),
        ),
        OptimizerTermination::Converged
        | OptimizerTermination::EvaluationLimit
        | OptimizerTermination::NonConverged => None,
    };
    let termination = Some(evidence.termination);
    let delivered = delivered_decision(
        feasible,
        timed_out,
        user_cancelled,
        refusal.is_some(),
        comparison_available,
        worst_metric(comparison_metrics, |metric| metric.baseline_loss),
        comparison_loss,
    );

    BenchmarkCell {
        case_id: case.declaration.id.clone(),
        domain: case.declaration.domain.clone(),
        requested_backend: backend_name.to_string(),
        resolved_backend,
        optimizer_version: autoeq_optim::optim::OPTIMIZER_IMPLEMENTATION_VERSION,
        seed,
        declared_evaluation_budget: budget,
        time_budget_millis,
        timed_out,
        user_cancelled,
        budget_profile: profile_record,
        search_config: SearchConfigRecord {
            filter_count: params.num_filters,
            parameter_dimension: lower.len(),
            population_size: params.population,
            de_strategy: params.strategy.clone(),
            bo_acquisition: params.bo_acquisition.clone(),
            bo_initial_samples: params.bo_initial_samples,
            bo_batch_size: params.bo_batch_size,
            deterministic_single_thread: params.no_parallel && params.parallel_threads == 1,
            peq_model: format!("{:?}", params.peq_model),
            sample_rate_hz: params.sample_rate,
            frequency_bounds_hz: [params.min_freq, params.max_freq],
            q_bounds: [params.min_q, params.max_q],
            gain_bounds_db: [params.min_db, params.max_db],
        },
        elapsed_millis: started.elapsed().as_millis().min(u64::MAX as u128) as u64,
        optimizer_elapsed_millis,
        evaluation_counts,
        termination,
        status,
        refusal,
        feasible,
        delivered_decision: delivered,
        parameters: parameters_record,
        training,
        held_out,
        comparison_loss,
        comparison_measurements_expected,
        comparison_measurements_available,
        comparison_available,
        realized,
        maximum_bound_violation: evidence
            .max_constraint_violation
            .is_finite()
            .then_some(evidence.max_constraint_violation),
    }
}
