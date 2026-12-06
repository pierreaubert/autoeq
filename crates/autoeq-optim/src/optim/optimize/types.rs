
pub use super::super::backend::OptimizerBackendCompletion;
use super::super::de::run_autoeq_de_with_epa_callback;
use super::super::objective_data::ObjectiveData;
use super::super::run_control::{OptimizerRunControl, OptimizerStageSnapshot};
use super::super::types::OptimProgressCallback;
use super::helpers::budget_with_stop_units;
use super::helpers::finalize_dispatch_winner;
use super::normalize::normalize_backend_output_with_completion;
use super::optimize_filters_with_de_completion;
use super::optimizer_run_evidence::OptimizerRunEvidence;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OptimizerTermination {
    Converged,
    /// The backend reached its configured evaluation or generation limit.
    /// Actual evaluation and generation counts are reported separately.
    EvaluationLimit,
    NonConverged,
    UserStopped,
    TimedOut,
    BackendFailure,
    InvalidResult,
}

/// Legacy backend result paired with its optional DE completion counters.
pub type OptimizerBackendDeCompletion = (
    Result<(String, f64), (String, f64)>,
    Option<super::super::de::DECompletion>,
);

/// Legacy backend result paired with its optional DE and search evidence.
pub type OptimizerBackendCompletionEvidence = (
    Result<(String, f64), (String, f64)>,
    Option<super::super::de::DECompletion>,
    Option<super::super::backend::BackendSearchEvidence>,
);

/// Backend result and all same-run typed completion evidence.
pub type OptimizerBackendTypedCompletionEvidence = (
    Result<(String, f64), (String, f64)>,
    Option<super::super::de::DECompletion>,
    Option<super::super::backend::BackendSearchEvidence>,
    Option<OptimizerBackendCompletion>,
);

/// A budget refusal detected before the optimizer backend is invoked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimizerBudgetPreflightRefusal {
    /// Requested hard evaluation cap.
    pub requested_evaluations: usize,
    /// Minimum required for one complete backend search unit.
    pub required_evaluations: usize,
}

/// Whether a controlled optimizer invocation entered backend execution.
///
/// Preflight failures are structurally distinct from solver failures. The
/// legacy tuple API still returns its historical error message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizerDispatchOutcome {
    /// The registered backend was invoked, whether it succeeded or failed.
    BackendInvoked,
    /// The configured score cap could not admit the backend's minimum complete unit.
    NotStartedBudgetRefusal(OptimizerBudgetPreflightRefusal),
    /// A progress observer was requested but this backend cannot invoke it.
    NotStartedCallbackUnsupported,
    /// An explicit user stop or deadline was already latched before dispatch.
    NotStartedRunStopped,
    /// Resolution or budget-profile validation failed before the backend was invoked.
    NotStartedDispatchFailure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OptimizerConfidence {
    High,
    Low,
    Unusable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OptimizerRestartEvidence {
    pub attempt: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub termination: OptimizerTermination,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
}

/// Result of a controlled optimizer call with its stop and scoring evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlledOptimizerRun {
    /// Legacy backend result, including its unchanged raw status text.
    pub result: crate::optim::OptimizerOutcome,
    /// Structured evidence after applying the final run-control snapshot.
    pub evidence: OptimizerRunEvidence,
    /// Counters and stop causes captured after finalization completed.
    pub snapshot: super::super::run_control::OptimizerRunSnapshot,
    /// Per-stage counters, when this call used a staged run-control view.
    pub stage_snapshot: Option<OptimizerStageSnapshot>,
    /// Structural dispatch outcome, independent of the legacy error string.
    pub dispatch: OptimizerDispatchOutcome,
}

/// Outcome of one bounded optimization run.
///
/// `NoFeasibleCandidate` means no candidate satisfied the envelopes; it is
/// an optimizer-side statement about the search, never a verdict that the
/// room is physically uncorrectable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OptimizationOutcomeKind {
    /// A feasible candidate within all envelopes.
    BoundedSuccess,
    /// No feasible candidate found under the envelopes.
    NoFeasibleCandidate,
    /// The evaluation budget ran out before convergence.
    BudgetExhausted,
    /// The optimizer stopped without converging.
    ConvergenceFailure,
}

/// Optimize filters and return structured termination/convergence evidence.
pub(in super::super) fn ordinary_dispatch_evidence(
    x: &mut [f64],
    lower: &[f64],
    upper: &[f64],
    objective: ObjectiveData,
    params: &crate::OptimParams,
    algo_override: Option<&str>,
    callback: Option<OptimProgressCallback>,
) -> OptimizerRunEvidence {
    let mut params = params.clone();
    if let Some(algorithm) = algo_override {
        params.algo = algorithm.to_owned();
    }
    // Observe ordinary native iteration limits without imposing a new score
    // cap. Strict shared-budget requests use the controlled API separately.
    let control = OptimizerRunControl::new(std::num::NonZeroUsize::MAX);
    let counted = objective.with_run_control(control.clone());
    let validation = counted.post_search_validation_view();
    // Some native solvers report success for a callback stop. Retain the
    // user's stop action independently so it cannot become convergence.
    let callback_stopped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let callback = callback.map(|mut callback| {
        let stopped = callback_stopped.clone();
        Box::new(move |iteration, loss, epa| {
            let action = callback(iteration, loss, epa);
            if matches!(action, crate::de::CallbackAction::Stop) {
                stopped.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            action
        }) as OptimProgressCallback
    });
    let mut completion = None;
    let mut de_report = None;
    let mut search = None;
    let mut pareto = None;
    let result = match super::super::registry::resolve(&params.algo) {
        None => Err((format!("Unknown algorithm: {}", params.algo), f64::INFINITY)),
        Some(backend) if backend.name().eq_ignore_ascii_case("autoeq:de") => {
            // Preserve the existing EPA-aware DE callback wrapper.
            let (result, de) = if let Some(callback) = callback {
                let (result, de) = run_autoeq_de_with_epa_callback(
                    x,
                    lower,
                    upper,
                    counted,
                    &params,
                    backend.name(),
                    callback,
                );
                let result = finalize_dispatch_winner(
                    backend.name(),
                    x,
                    lower,
                    upper,
                    &validation,
                    &params,
                    result,
                );
                (result, de)
            } else {
                optimize_filters_with_de_completion(x, lower, upper, counted, &params)
            };
            if let Some(de) = de {
                completion = Some(if de.success {
                    OptimizerBackendCompletion::Converged
                } else if de.generations >= de.generation_limit {
                    OptimizerBackendCompletion::EvaluationLimit
                } else {
                    OptimizerBackendCompletion::NonConverged
                });
                de_report = Some(de);
            }
            result
        }
        Some(backend)
            if callback.is_some()
                && backend.capabilities().iteration_callback
                && !backend.supports_iteration_callback(&params, &counted) =>
        {
            Err((
                format!(
                    "{} cannot provide requested optimizer progress callbacks in this mode",
                    backend.name()
                ),
                f64::INFINITY,
            ))
        }
        Some(backend) => {
            let callback = callback.filter(|_| backend.capabilities().iteration_callback);
            let (output, typed) =
                backend.optimize_with_typed_completion(x, lower, upper, counted, &params, callback);
            let normalized =
                normalize_backend_output_with_completion(output, typed, backend.name(), x);
            let result = finalize_dispatch_winner(
                backend.name(),
                x,
                lower,
                upper,
                &validation,
                &params,
                normalized.result,
            );
            completion = normalized.backend_completion;
            search = normalized.search_evidence;
            pareto = normalized
                .pareto_report
                .filter(|report| result.is_ok() && report.returned_parameters == x);
            result
        }
    };
    let accepted = result.is_ok();
    let mut evidence = OptimizerRunEvidence::from_backend_result(
        &params.algo,
        result,
        x,
        lower,
        upper,
        params.maxeval,
        params.seed,
    );
    evidence.evaluation_count = Some(control.snapshot().evaluations_started);
    if let Some(de) = de_report {
        evidence.backend_evaluation_count = Some(de.evaluations);
        evidence.generation_count = Some(de.generations);
        evidence.generation_limit = Some(de.generation_limit);
    }
    if let Some(search) = search {
        evidence.backend_evaluation_count = Some(search.evaluations);
        evidence.backend_denied_evaluation_count = Some(search.denied_evaluations);
        evidence.backend_stop_cause = Some(search.stop_cause);
        evidence.generation_count = Some(search.generations);
        evidence.generation_limit = Some(search.generation_limit);
        evidence.task_callback_count = Some(search.task_callbacks);
        evidence.population_fitness_mean = search.population_mean;
        evidence.population_fitness_stddev = search.population_stddev;
        if accepted {
            evidence.apply_backend_completion(search.completion);
        }
    }
    if accepted && let Some(completion) = completion {
        evidence.apply_backend_completion(completion);
    }
    if callback_stopped.load(std::sync::atomic::Ordering::Relaxed) {
        evidence.termination = OptimizerTermination::UserStopped;
        evidence.converged = false;
        evidence.best_effort = evidence.has_valid_candidate();
        evidence.confidence = OptimizerConfidence::Low;
    }
    evidence.pareto_report = pareto;
    evidence.effective_search_budget = budget_with_stop_units(&params, &evidence.algorithm.clone());
    evidence
}

pub(super) struct ControlledOptimizationDispatch {
    pub(super) result: crate::optim::OptimizerOutcome,
    pub(super) dispatch: OptimizerDispatchOutcome,
    pub(super) evaluation_limit: usize,
    pub(super) validation_stop_refusal: bool,
    pub(super) pareto_report: Option<autoeq_core::optim_types::ParetoDispatchReport>,
    pub(super) search_evidence: Option<super::super::backend::BackendSearchEvidence>,
    pub(super) backend_completion: Option<OptimizerBackendCompletion>,
}

pub(super) struct NormalizedBackendOutput {
    pub(super) result: crate::optim::OptimizerOutcome,
    pub(super) pareto_report: Option<autoeq_core::optim_types::ParetoDispatchReport>,
    pub(super) validation_stop_refusal: bool,
    pub(super) search_evidence: Option<super::super::backend::BackendSearchEvidence>,
    pub(super) backend_completion: Option<OptimizerBackendCompletion>,
}

pub(super) struct RunControlDispatchOptions<'a> {
    pub(super) algo_override: Option<&'a str>,
    pub(super) callback: Option<OptimProgressCallback>,
    pub(super) run_control: &'a OptimizerRunControl,
}
