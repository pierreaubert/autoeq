
pub use super::backend::OptimizerBackendCompletion;
use super::de::run_autoeq_de_with_epa_callback;
use super::objective_data::ObjectiveData;
use super::run_control::OptimizerRunControl;
use super::types::OptimProgressCallback;

#[path = "optimize/classified_outcome.rs"]
mod classified_outcome;
#[path = "optimize/helpers.rs"]
mod helpers;
#[path = "optimize/normalize.rs"]
mod normalize;
#[path = "optimize/optimizer_run_evidence.rs"]
mod optimizer_run_evidence;
#[cfg(test)]
#[path = "optimize/tests.rs"]
mod tests;
#[path = "optimize/types.rs"]
mod types;

pub use classified_outcome::*;
pub use optimizer_run_evidence::*;
pub use types::*;

use helpers::budget_with_stop_units;
use helpers::finalize_dispatch_winner;
use helpers::validation_refusal_caused_by_stop;
use normalize::normalize_backend_output_with_completion;
use types::ControlledOptimizationDispatch;
use types::NormalizedBackendOutput;
use types::RunControlDispatchOptions;

/// Optimize filter parameters using global optimization algorithms
///
/// # Arguments
/// * `x` - Initial parameter vector to optimize (modified in place)
/// * `lower_bounds` - Lower bounds for each parameter
/// * `upper_bounds` - Upper bounds for each parameter
/// * `objective_data` - Data structure containing optimization parameters
/// * `cli_args` - CLI arguments containing algorithm, population, maxeval, and other parameters
///
/// # Returns
/// * Result containing (status, optimal value) or (error, value)
///
/// # Details
/// Dispatches to appropriate library-specific optimizer based on algorithm name.
/// The parameter vector is organized as [freq, Q, gain] triplets for each filter.
pub fn optimize_filters(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
) -> crate::optim::OptimizerOutcome {
    optimize_filters_with_algo_override(x, lower_bounds, upper_bounds, objective_data, params, None)
}

/// Preserve the actual DE completion counters when the ordinary production
/// path selects AutoEQ DE. Other backends retain their legacy result.
pub fn optimize_filters_with_de_completion(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
) -> OptimizerBackendDeCompletion {
    let Some(backend) = super::registry::resolve(&params.algo) else {
        return (
            optimize_filters(x, lower_bounds, upper_bounds, objective_data, params),
            None,
        );
    };
    if !backend.name().eq_ignore_ascii_case("autoeq:de") {
        return (
            optimize_filters(x, lower_bounds, upper_bounds, objective_data, params),
            None,
        );
    }
    let snapshot = objective_data.post_search_validation_view();
    let (result, completion) = super::de::optimize_filters_autoeq_with_completion(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        backend.name(),
        params,
    );
    (
        finalize_dispatch_winner(
            backend.name(),
            x,
            lower_bounds,
            upper_bounds,
            &snapshot,
            params,
            result,
        ),
        completion,
    )
}

/// Preserve DE and search diagnostics from one ordinary dispatch.
pub fn optimize_filters_with_completion_evidence(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
) -> OptimizerBackendCompletionEvidence {
    let (result, de_completion, search_evidence, _) =
        optimize_filters_with_typed_completion_evidence(
            x,
            lower_bounds,
            upper_bounds,
            objective_data,
            params,
        );
    (result, de_completion, search_evidence)
}

/// Preserve typed completion and search diagnostics from one ordinary dispatch.
///
/// Completion is taken directly from the backend's typed report and is never
/// inferred from status text. Search diagnostics cannot override a budget stop.
pub fn optimize_filters_with_typed_completion_evidence(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
) -> OptimizerBackendTypedCompletionEvidence {
    if let Some(backend) = super::registry::resolve(&params.algo)
        && (backend.name().starts_with("mh:")
            || backend.name().eq_ignore_ascii_case("autoeq:cobyla")
            || backend.name().eq_ignore_ascii_case("autoeq:cmaes")
            || backend.name().eq_ignore_ascii_case("autoeq:isres")
            || backend.name().eq_ignore_ascii_case("autoeq:lm")
            || backend.name().eq_ignore_ascii_case("autoeq:hybrid-lm"))
    {
        let snapshot = objective_data.clone();
        let (output, backend_completion) = backend.optimize_with_typed_completion(
            x,
            lower_bounds,
            upper_bounds,
            objective_data,
            params,
            None,
        );
        let normalized =
            normalize_backend_output_with_completion(output, backend_completion, backend.name(), x);
        let result = finalize_dispatch_winner(
            &params.algo,
            x,
            lower_bounds,
            upper_bounds,
            &snapshot,
            params,
            normalized.result,
        );
        let completion = normalized.backend_completion.filter(|_| result.is_ok());
        return (result, None, normalized.search_evidence, completion);
    }
    let (result, de_completion) =
        optimize_filters_with_de_completion(x, lower_bounds, upper_bounds, objective_data, params);
    (result, de_completion, None, None)
}

/// Optimize filters and return structured termination/convergence evidence.
pub fn optimize_filters_detailed(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
) -> OptimizerRunEvidence {
    ordinary_dispatch_evidence(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        params,
        None,
        None,
    )
}

/// Optimize with a hard candidate-evaluation budget and cooperative cancellation.
///
/// The control gate applies to search-time candidate scores across all
/// registered built-in backends. Final constraint realization uses an
/// uncontrolled snapshot so an exhausted search budget cannot invalidate its
/// best candidate. `params.maxeval` is set to the control's budget for the
/// backend invocation.
///
/// # Errors
///
/// Returns an error when the algorithm is unknown, has no budget profile, or
/// the budget cannot fill its minimum complete solver search unit.
pub fn optimize_filters_with_run_control(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
    run_control: &OptimizerRunControl,
) -> crate::optim::OptimizerOutcome {
    optimize_filters_with_run_control_dispatch(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        params,
        RunControlDispatchOptions {
            algo_override: None,
            callback: None,
            run_control,
        },
    )
    .result
}

fn optimize_filters_with_run_control_dispatch(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
    options: RunControlDispatchOptions<'_>,
) -> ControlledOptimizationDispatch {
    let RunControlDispatchOptions {
        algo_override,
        mut callback,
        run_control,
    } = options;
    let evaluation_limit = run_control.effective_evaluation_limit();
    let not_started = |message: String, dispatch| ControlledOptimizationDispatch {
        result: Err((message, f64::INFINITY)),
        dispatch,
        evaluation_limit,
        validation_stop_refusal: false,
        pareto_report: None,
        search_evidence: None,
        backend_completion: None,
    };
    let algorithm = algo_override.unwrap_or(&params.algo);
    let Some(backend) = super::registry::resolve(algorithm) else {
        return not_started(
            format!("Unknown algorithm: {algorithm}"),
            OptimizerDispatchOutcome::NotStartedDispatchFailure,
        );
    };
    let mut controlled_params = params.clone();
    controlled_params.algo = algorithm.to_owned();
    // Some backend profiles clamp the configured value to a positive solver
    // minimum. A zero effective cap is still refused below, before scoring.
    controlled_params.maxeval = evaluation_limit.max(1);
    let supports_callback =
        backend.supports_iteration_callback(&controlled_params, &objective_data);
    if callback.is_some() && !supports_callback {
        return not_started(
            format!(
                "{} cannot provide requested optimizer progress callbacks",
                backend.name()
            ),
            OptimizerDispatchOutcome::NotStartedCallbackUnsupported,
        );
    }
    // Explicit search-budget policy: refuse unsupported combinations
    // before launch, and apply its separate validation allowance to this
    // dispatch when the caller's control does not already carry one.
    let validation_wrapped;
    let run_control = if let Some(resolved) = &params.search_budget {
        if let Err(error) = resolved.policy.validate() {
            return not_started(
                format!("invalid search budget policy: {error}"),
                OptimizerDispatchOutcome::NotStartedDispatchFailure,
            );
        }
        if (resolved.policy.plateau.is_some() || resolved.policy.latency_budget_ms.is_some())
            && !supports_callback
        {
            return not_started(
                format!(
                    "{} cannot honor the search budget plateau/latency terms without iteration callbacks",
                    backend.name()
                ),
                OptimizerDispatchOutcome::NotStartedCallbackUnsupported,
            );
        }
        match resolved.policy.validation_evaluations {
            Some(cap) if run_control.validation_evaluation_budget().is_none() => {
                validation_wrapped = run_control.clone().with_validation_budget(cap);
                &validation_wrapped
            }
            _ => run_control,
        }
    } else {
        run_control
    };
    let root_before_dispatch = run_control.snapshot();
    if root_before_dispatch.cancellation_requested || root_before_dispatch.deadline_reached {
        return not_started(
            "optimizer stop was requested before backend dispatch".to_owned(),
            OptimizerDispatchOutcome::NotStartedRunStopped,
        );
    }
    let Some(profile) =
        backend.evaluation_budget_profile(lower_bounds, upper_bounds, &controlled_params)
    else {
        return not_started(
            format!(
                "{} does not report a matched objective-evaluation budget profile",
                backend.name()
            ),
            OptimizerDispatchOutcome::NotStartedDispatchFailure,
        );
    };
    if profile.requested_evaluations != controlled_params.maxeval {
        return not_started(
            format!(
                "{} budget profile reports {} evaluations for a control cap of {}",
                backend.name(),
                profile.requested_evaluations,
                controlled_params.maxeval
            ),
            OptimizerDispatchOutcome::NotStartedDispatchFailure,
        );
    }
    if evaluation_limit < profile.minimum_complete_batch {
        let refusal = OptimizerBudgetPreflightRefusal {
            requested_evaluations: evaluation_limit,
            required_evaluations: profile.minimum_complete_batch,
        };
        return ControlledOptimizationDispatch {
            result: Err((
                format!(
                    "{} requires at least {} objective evaluations for one complete search unit; requested budget is {}",
                    backend.name(),
                    refusal.required_evaluations,
                    refusal.requested_evaluations
                ),
                f64::INFINITY,
            )),
            dispatch: OptimizerDispatchOutcome::NotStartedBudgetRefusal(refusal),
            evaluation_limit,
            validation_stop_refusal: false,
            pareto_report: None,
            search_evidence: None,
            backend_completion: None,
        };
    }

    let validation_snapshot = objective_data.with_validation_tracking(run_control.clone());
    let controlled_objective = objective_data.with_run_control(run_control.clone());
    let control_for_callback = run_control.clone();
    let backend_callback: Option<OptimProgressCallback> = if supports_callback {
        Some(Box::new(move |iteration, loss, preference| {
            if control_for_callback.stop_requested() {
                return crate::de::CallbackAction::Stop;
            }
            if let Some(observer) = callback.as_mut() {
                let action = observer(iteration, loss, preference);
                match action {
                    crate::de::CallbackAction::Continue => {}
                    crate::de::CallbackAction::Stop => {
                        control_for_callback.request_cancel();
                        return crate::de::CallbackAction::Stop;
                    }
                    // Budget stop: end this backend's search but keep
                    // the best-so-far result; it is not a cancellation
                    // of the surrounding run.
                    crate::de::CallbackAction::StopAcceptBest => {
                        return crate::de::CallbackAction::StopAcceptBest;
                    }
                }
            }
            if control_for_callback.stop_requested() {
                crate::de::CallbackAction::Stop
            } else {
                crate::de::CallbackAction::Continue
            }
        }))
    } else {
        None
    };
    let (backend_output, backend_completion) = backend.optimize_with_typed_completion(
        x,
        lower_bounds,
        upper_bounds,
        controlled_objective,
        &controlled_params,
        backend_callback,
    );
    let NormalizedBackendOutput {
        result: backend_result,
        pareto_report,
        validation_stop_refusal: typed_validation_stop,
        search_evidence,
        backend_completion,
    } = normalize_backend_output_with_completion(
        backend_output,
        backend_completion,
        backend.name(),
        x,
    );
    let snapshot = run_control.snapshot();
    let stage_snapshot_before_finalization = run_control.stage_snapshot();
    let stop_before_finalization = snapshot.cancellation_requested
        || snapshot.deadline_reached
        || typed_validation_stop
        || stage_snapshot_before_finalization
            .as_ref()
            .is_some_and(|stage| stage.cancellation_requested || stage.deadline_reached);
    let (finalized, validation_stop_refusal) = if stop_before_finalization {
        (backend_result, typed_validation_stop)
    } else {
        let finalized = finalize_dispatch_winner(
            backend.name(),
            x,
            lower_bounds,
            upper_bounds,
            &validation_snapshot,
            &controlled_params,
            backend_result.clone(),
        );
        let snapshot_after_finalization = run_control.snapshot();
        let stage_snapshot_after_finalization = run_control.stage_snapshot();
        let validation_stop_refusal = validation_refusal_caused_by_stop(
            &backend_result,
            &finalized,
            x,
            (lower_bounds, upper_bounds),
            (&snapshot, &snapshot_after_finalization),
            (
                stage_snapshot_before_finalization.as_ref(),
                stage_snapshot_after_finalization.as_ref(),
            ),
        );
        (finalized, validation_stop_refusal)
    };
    let pareto_report = pareto_report.filter(|report| {
        finalized.is_ok()
            && !snapshot.cancellation_requested
            && !snapshot.deadline_reached
            && report.returned_parameters == x
    });
    let backend_completion = if finalized.is_ok() {
        backend_completion
    } else {
        None
    };
    ControlledOptimizationDispatch {
        result: finalized,
        dispatch: OptimizerDispatchOutcome::BackendInvoked,
        evaluation_limit,
        validation_stop_refusal,
        pareto_report,
        search_evidence,
        backend_completion,
    }
}

/// Optimize under run control and return both the backend tuple and typed evidence.
///
/// The evidence preserves the backend's raw status and applies explicit user,
/// deadline and admitted-score stop causes from the control snapshot. A
/// minimum-budget refusal is returned as a typed not-started outcome rather
/// than inferred from the legacy error string. Legacy backend strings alone
/// never imply convergence.
pub fn optimize_filters_with_run_control_detailed(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
    run_control: &OptimizerRunControl,
) -> ControlledOptimizerRun {
    optimize_filters_with_run_control_and_algo_override_detailed(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        params,
        None,
        None,
        run_control,
    )
}

/// Optimize under shared run control with an optional algorithm override and progress observer.
///
/// The override is resolved through the same registry and budget profile as
/// the configured algorithm. A requested observer is refused before scoring
/// when the selected backend cannot report iteration progress. The root
/// snapshot remains cumulative; stage-local counts are attached separately.
///
/// # Errors
///
/// The returned tuple is an error when resolution, budget profiling, callback
/// support, or backend execution fails. The typed `dispatch` field identifies
/// preflight failures without parsing the legacy error string.
#[expect(
    clippy::too_many_arguments,
    reason = "the public dispatch keeps objective, bounds, algorithm override, observer, and shared run-control explicit"
)]
pub fn optimize_filters_with_run_control_and_algo_override_detailed(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
    algo_override: Option<&str>,
    callback: Option<OptimProgressCallback>,
    run_control: &OptimizerRunControl,
) -> ControlledOptimizerRun {
    let dispatch_result = optimize_filters_with_run_control_dispatch(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        params,
        RunControlDispatchOptions {
            algo_override,
            callback,
            run_control,
        },
    );
    let result = dispatch_result.result;
    let dispatch = dispatch_result.dispatch;
    let evaluation_limit = dispatch_result.evaluation_limit;
    let validation_stop_refusal = dispatch_result.validation_stop_refusal;
    let pareto_report = dispatch_result.pareto_report;
    let search_evidence = dispatch_result.search_evidence;
    let backend_completion = dispatch_result.backend_completion;
    let snapshot = run_control.snapshot();
    let stage_snapshot = run_control.stage_snapshot();
    let algorithm = algo_override.unwrap_or(&params.algo);
    let mut evidence = OptimizerRunEvidence::from_backend_result(
        algorithm,
        result.clone(),
        x,
        lower_bounds,
        upper_bounds,
        evaluation_limit,
        params.seed,
    );
    evidence.evaluation_count = Some(
        stage_snapshot.map_or(snapshot.evaluations_started, |stage| {
            stage.evaluations_started
        }),
    );
    evidence.effective_search_budget = budget_with_stop_units(params, &evidence.algorithm.clone());
    if let Some(search) = search_evidence {
        evidence.backend_evaluation_count = Some(search.evaluations);
        evidence.backend_denied_evaluation_count = Some(search.denied_evaluations);
        evidence.backend_stop_cause = Some(search.stop_cause);
        evidence.generation_count = Some(search.generations);
        evidence.generation_limit = Some(search.generation_limit);
        evidence.task_callback_count = Some(search.task_callbacks);
        evidence.population_fitness_mean = search.population_mean;
        evidence.population_fitness_stddev = search.population_stddev;
        if result.is_ok() {
            evidence.apply_backend_completion(search.completion);
        }
    }
    if result.is_ok()
        && let Some(completion) = backend_completion
    {
        evidence.apply_backend_completion(completion);
    }
    if matches!(
        dispatch,
        OptimizerDispatchOutcome::NotStartedBudgetRefusal(_)
    ) {
        evidence.apply_budget_preflight_refusal();
    }
    if let Some(stage_snapshot) = &stage_snapshot {
        evidence.apply_run_control_with_refusals(&snapshot, false);
        evidence.apply_stage_run_control(stage_snapshot);
    } else {
        evidence.apply_run_control(&snapshot);
    }
    if dispatch == OptimizerDispatchOutcome::NotStartedRunStopped {
        evidence.apply_not_started_stop(&snapshot);
    }
    if validation_stop_refusal {
        evidence.apply_validation_refusal_stop(&snapshot, true);
    }
    evidence.pareto_report = if result.is_ok()
        && evidence.termination != OptimizerTermination::UserStopped
        && evidence.termination != OptimizerTermination::TimedOut
    {
        pareto_report.filter(|report| report.returned_parameters == x)
    } else {
        None
    };
    ControlledOptimizerRun {
        result,
        evidence,
        snapshot,
        stage_snapshot,
        dispatch,
    }
}

/// Optimize filter parameters with optional algorithm override.
///
/// `algo_override` is used by the local-refine step in
/// [`setup::perform_optimization`] to switch from the global algorithm
/// (`params.algo`) to a local one (`params.local_algo`) without rebuilding
/// the params struct.
pub fn optimize_filters_with_algo_override(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
    algo_override: Option<&str>,
) -> crate::optim::OptimizerOutcome {
    let algo = algo_override.unwrap_or(&params.algo);
    let backend = super::registry::resolve(algo)
        .ok_or_else(|| (format!("Unknown algorithm: {}", algo), f64::INFINITY))?;
    let snapshot = objective_data.clone();
    let result = backend.optimize(x, lower_bounds, upper_bounds, objective_data, params, None);
    finalize_dispatch_winner(
        algo,
        x,
        lower_bounds,
        upper_bounds,
        &snapshot,
        params,
        result,
    )
}

/// Optimize filter parameters with a progress callback for per-iteration updates.
///
/// Backends that report iteration progress (`autoeq:*`, `mh:*`) invoke the
/// callback; NLopt silently drops it. The `autoeq:*` path is specialised
/// here to compute the EPA preference score every 10 iterations and pass
/// it as the third argument of `OptimProgressCallback` — that bookkeeping
/// is loss-specific, so it stays in this dispatcher rather than the
/// generic trait. All other backends go through [`registry::resolve`].
pub fn optimize_filters_with_callback(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
    callback: OptimProgressCallback,
) -> crate::optim::OptimizerOutcome {
    let backend = super::registry::resolve(&params.algo)
        .ok_or_else(|| (format!("Unknown algorithm: {}", params.algo), f64::INFINITY))?;

    // Specialised EPA-aware path: only meaningful for the AutoEQ DE
    // backend (the only backend that exposes per-iteration `DEIntermediate`
    // states the EPA wrapper consumes).
    //
    // Match by exact name — earlier this checked `library() == "AutoEQ"`,
    // which now also matches `autoeq:cobyla` and `autoeq:isres` and would
    // silently route them through DE instead of the chosen backend.
    if backend.name().eq_ignore_ascii_case("autoeq:de") {
        let snapshot = objective_data.post_search_validation_view();
        let (result, _) = run_autoeq_de_with_epa_callback(
            x,
            lower_bounds,
            upper_bounds,
            objective_data,
            params,
            backend.name(),
            callback,
        );
        return finalize_dispatch_winner(
            backend.name(),
            x,
            lower_bounds,
            upper_bounds,
            &snapshot,
            params,
            result,
        );
    }

    if backend.capabilities().iteration_callback
        && !backend.supports_iteration_callback(params, &objective_data)
    {
        return Err((
            format!(
                "{} cannot provide requested optimizer progress callbacks in this mode",
                backend.name()
            ),
            f64::INFINITY,
        ));
    }

    // Generic path: delegate to the trait. Backends without callback
    // capability (NLopt) silently drop the callback inside `optimize`.
    let cb_for_backend: Option<OptimProgressCallback> = if backend.capabilities().iteration_callback
    {
        Some(callback)
    } else {
        None
    };
    let snapshot = objective_data.clone();
    let result = backend.optimize(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        params,
        cb_for_backend,
    );
    finalize_dispatch_winner(
        backend.name(),
        x,
        lower_bounds,
        upper_bounds,
        &snapshot,
        params,
        result,
    )
}

/// Callback variant of [`optimize_filters_detailed`].
pub fn optimize_filters_with_callback_detailed(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
    callback: OptimProgressCallback,
) -> OptimizerRunEvidence {
    ordinary_dispatch_evidence(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        params,
        None,
        Some(callback),
    )
}
