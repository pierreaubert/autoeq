pub use super::super::backend::OptimizerBackendCompletion;
use super::super::run_control::OptimizerStageSnapshot;
use super::helpers::contains_status_word;
use super::helpers::default_true;
use super::helpers::max_bound_violation;
use super::helpers::parse_evaluation_count;
use super::types::OptimizerConfidence;
use super::types::OptimizerRestartEvidence;
use super::types::OptimizerTermination;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Structured evidence for one optimizer invocation.
///
/// Backends retain their historical tuple API, but callers should use this
/// type for production acceptance. In particular, an `Ok` tuple containing
/// "not converged" is classified as best-effort rather than success.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OptimizerRunEvidence {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_input_normalization:
        Option<autoeq_core::optim_types::MultiInputNormalizationEvidence>,
    /// Analysis conditioning recorded by the owning preparation path, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_normalization: Option<autoeq_core::optim_types::InputNormalizationEvidence>,
    pub algorithm: String,
    pub termination: OptimizerTermination,
    pub converged: bool,
    pub best_effort: bool,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    /// Search evaluations from backend status, when available.
    /// Detailed controlled calls replace this with the authoritative run-control
    /// counter; validation/finalization scores remain in the run snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation_count: Option<usize>,
    /// Fitness calls counted by the backend before finalization.
    /// Ordinary native DE uses a generation limit derived from `maxeval`;
    /// controlled calls impose the separate strict evaluation budget.
    /// Selected-candidate validation and rescoring are not included here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_evaluation_count: Option<usize>,
    /// Fitness attempts the backend refused before computing the objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_denied_evaluation_count: Option<usize>,
    /// Solver task stop cause, distinct from the run-control verdict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_stop_cause: Option<super::super::backend::BackendSearchStopCause>,
    /// Completed solver generations reported by the backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_count: Option<usize>,
    /// Configured solver generation or task-callback limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_limit: Option<usize>,
    /// Solver task callbacks, including the initial population callback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_callback_count: Option<usize>,
    /// Final finite population fitness mean and standard deviation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_fitness_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_fitness_stddev: Option<f64>,
    pub evaluation_limit: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub max_constraint_violation: f64,
    pub confidence: OptimizerConfidence,
    /// Whether this invocation supplied the parameters used in the emitted
    /// result. Attempts superseded by a better pass/refinement remain in the
    /// report but are not production-acceptance inputs.
    #[serde(default = "default_true")]
    pub selected_for_output: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub restart_history: Vec<OptimizerRestartEvidence>,
    /// Pareto selection evidence emitted by this exact optimizer invocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto_report: Option<autoeq_core::optim_types::ParetoDispatchReport>,
    /// Envelope finalization report for the emitted parameters, when the
    /// emitter ran the shared choke-point. Dispatchers finalize before
    /// returning; engine emission re-checks and attaches the diagnostics
    /// here so refusal evidence survives with the result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint_report: Option<super::super::constraint_envelope::ConstrainedCandidate>,
    /// Effective resolved search budget for this invocation, when the
    /// dispatch path published one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_search_budget: Option<autoeq_core::optim_types::ResolvedSearchBudget>,
}

impl OptimizerRunEvidence {
    #[allow(clippy::too_many_arguments)]
    pub fn from_backend_result(
        algorithm: &str,
        result: crate::optim::OptimizerOutcome,
        parameters: &[f64],
        lower_bounds: &[f64],
        upper_bounds: &[f64],
        evaluation_limit: usize,
        seed: Option<u64>,
    ) -> Self {
        let backend_accepted = result.is_ok();
        let (status, raw_objective) = match result {
            Ok(value) | Err(value) => value,
        };
        let objective = raw_objective.is_finite().then_some(raw_objective);
        let max_constraint_violation = max_bound_violation(parameters, lower_bounds, upper_bounds);
        let lower_status = status.to_ascii_lowercase();
        let invalid_parameters =
            !max_constraint_violation.is_finite() || max_constraint_violation > 1e-9;
        let invalid_success_objective = backend_accepted && objective.is_none();
        let termination = if invalid_parameters || invalid_success_objective {
            OptimizerTermination::InvalidResult
        } else if !backend_accepted {
            OptimizerTermination::BackendFailure
        } else if lower_status.contains("maxevalreached")
            || lower_status.contains("maximum evaluations reached")
            || lower_status.contains("maximum iterations reached")
            || lower_status.contains("evaluation budget exhausted")
            || (lower_status.contains("not converged")
                && (lower_status.contains("maximum")
                    || lower_status.contains("maxeval")
                    || contains_status_word(&lower_status, "limit")
                    || lower_status.contains("budget")))
        {
            OptimizerTermination::EvaluationLimit
        } else {
            // A successful legacy tuple is not structured evidence of
            // convergence, even if its status happens to contain that word.
            OptimizerTermination::NonConverged
        };
        let mut evidence = Self {
            algorithm: algorithm.to_string(),
            input_normalization: None,
            multi_input_normalization: None,
            termination,
            converged: false,
            best_effort: false,
            evaluation_count: parse_evaluation_count(&status),
            backend_evaluation_count: None,
            backend_denied_evaluation_count: None,
            backend_stop_cause: None,
            generation_count: None,
            generation_limit: None,
            task_callback_count: None,
            population_fitness_mean: None,
            population_fitness_stddev: None,
            evaluation_limit,
            seed,
            status,
            objective,
            max_constraint_violation,
            confidence: OptimizerConfidence::Unusable,
            selected_for_output: true,
            restart_history: Vec::new(),
            constraint_report: None,
            pareto_report: None,
            effective_search_budget: None,
        };
        evidence.refresh_quality_flags();
        evidence
    }

    /// Apply a structured backend completion without interpreting its status text.
    pub fn apply_backend_completion(&mut self, completion: OptimizerBackendCompletion) {
        if matches!(
            self.termination,
            OptimizerTermination::BackendFailure
                | OptimizerTermination::InvalidResult
                | OptimizerTermination::EvaluationLimit
                | OptimizerTermination::UserStopped
                | OptimizerTermination::TimedOut
        ) {
            return;
        }
        self.termination = match completion {
            OptimizerBackendCompletion::Converged => OptimizerTermination::Converged,
            OptimizerBackendCompletion::EvaluationLimit => OptimizerTermination::EvaluationLimit,
            OptimizerBackendCompletion::NonConverged => OptimizerTermination::NonConverged,
        };
        self.refresh_quality_flags();
    }

    pub(super) fn apply_budget_preflight_refusal(&mut self) {
        if self.termination != OptimizerTermination::InvalidResult {
            self.termination = OptimizerTermination::EvaluationLimit;
            self.refresh_quality_flags();
        }
    }

    /// Refine the termination using typed stop causes and admitted-score counters.
    ///
    /// Backend failures and invalid successful results remain authoritative.
    /// User cancellation takes precedence over a simultaneous deadline; both
    /// flags remain visible in the snapshot. A deadline takes precedence over
    /// score-budget exhaustion, and budget exhaustion takes precedence over a
    /// backend convergence claim.
    pub fn apply_run_control(
        &mut self,
        snapshot: &super::super::run_control::OptimizerRunSnapshot,
    ) {
        self.apply_run_control_with_refusals(snapshot, true);
    }

    pub(super) fn apply_run_control_with_refusals(
        &mut self,
        snapshot: &super::super::run_control::OptimizerRunSnapshot,
        root_refusals_are_budget_stop: bool,
    ) {
        if matches!(
            self.termination,
            OptimizerTermination::InvalidResult | OptimizerTermination::BackendFailure
        ) {
            return;
        }
        if snapshot.cancellation_requested {
            self.termination = OptimizerTermination::UserStopped;
        } else if self.termination == OptimizerTermination::UserStopped {
            return;
        } else if snapshot.deadline_reached {
            self.termination = OptimizerTermination::TimedOut;
        } else if self.termination == OptimizerTermination::TimedOut {
            return;
        } else if snapshot.budget_exhausted
            || (root_refusals_are_budget_stop && snapshot.evaluations_refused > 0)
        {
            self.termination = OptimizerTermination::EvaluationLimit;
        }
        self.refresh_quality_flags();
    }

    /// Apply the current dispatch's stage-local budget result.
    pub fn apply_stage_run_control(&mut self, snapshot: &OptimizerStageSnapshot) {
        if matches!(
            self.termination,
            OptimizerTermination::InvalidResult
                | OptimizerTermination::BackendFailure
                | OptimizerTermination::UserStopped
                | OptimizerTermination::TimedOut
        ) || snapshot.cancellation_requested
            || snapshot.deadline_reached
        {
            return;
        }
        if snapshot.budget_exhausted || snapshot.evaluations_refused > 0 {
            self.termination = OptimizerTermination::EvaluationLimit;
            self.refresh_quality_flags();
        }
    }

    pub(super) fn apply_not_started_stop(
        &mut self,
        snapshot: &super::super::run_control::OptimizerRunSnapshot,
    ) {
        self.termination = if snapshot.cancellation_requested {
            OptimizerTermination::UserStopped
        } else if snapshot.deadline_reached {
            OptimizerTermination::TimedOut
        } else {
            return;
        };
        self.objective = None;
        self.refresh_quality_flags();
    }

    pub(super) fn apply_validation_refusal_stop(
        &mut self,
        snapshot: &super::super::run_control::OptimizerRunSnapshot,
        confirmed_typed_refusal: bool,
    ) {
        if !confirmed_typed_refusal || self.termination != OptimizerTermination::BackendFailure {
            return;
        }
        self.termination = if snapshot.cancellation_requested {
            OptimizerTermination::UserStopped
        } else if snapshot.deadline_reached {
            OptimizerTermination::TimedOut
        } else {
            return;
        };
        self.objective = None;
        self.refresh_quality_flags();
    }

    /// Whether the retained parameters and objective are finite and satisfy the recorded bounds.
    ///
    /// This only reports parameter validity; it does not override stop cause,
    /// confidence, or acceptance policy.
    pub fn has_valid_candidate(&self) -> bool {
        self.objective.is_some_and(f64::is_finite)
            && self.max_constraint_violation.is_finite()
            && self.max_constraint_violation <= 1e-9
    }

    pub(super) fn refresh_quality_flags(&mut self) {
        self.converged = self.termination == OptimizerTermination::Converged;
        self.best_effort = !self.converged
            && self.termination != OptimizerTermination::UserStopped
            && self.has_valid_candidate();
        self.confidence = if self.converged {
            OptimizerConfidence::High
        } else if self.best_effort {
            OptimizerConfidence::Low
        } else {
            OptimizerConfidence::Unusable
        };
    }
}
