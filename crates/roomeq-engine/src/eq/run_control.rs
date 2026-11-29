//! Shared search budgets across RoomEQ passes and local refinement.

use autoeq_optim::OptimParams;
use autoeq_optim::optim::run_control::{
    OptimizerBudgetProfile, OptimizerRunControl, OptimizerRunSnapshot, OptimizerStageSnapshot,
};
use autoeq_optim::optim::{
    ObjectiveData, OptimProgressCallback, OptimizerBackend, OptimizerDispatchOutcome,
    OptimizerRunEvidence, OptimizerTermination,
};
use math_audio_iir_fir::Biquad;
use std::cell::RefCell;
use std::error::Error;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// Evidence and counters captured when one optimizer stage returned.
#[derive(Debug, Clone)]
pub struct EqOptimizerStageRecord {
    /// Typed backend and termination evidence for this stage.
    pub evidence: OptimizerRunEvidence,
    /// Whether the backend was invoked or refused before search.
    pub dispatch: OptimizerDispatchOutcome,
    /// Shared cumulative counters at the optimizer boundary.
    pub snapshot: OptimizerRunSnapshot,
    /// Counters for this stage, including its optimizer finalization.
    pub stage_snapshot: Option<OptimizerStageSnapshot>,
    /// Backend profile computed from the exact parameters and bounds passed to
    /// this dispatch. Adaptive passes can have different vector dimensions.
    pub search_profile: EqOptimizerSearchProfile,
}

/// Effective solver plan and candidate bounds for one optimizer dispatch.
#[derive(Debug, Clone, PartialEq)]
pub struct EqOptimizerSearchProfile {
    /// Algorithm string selected for dispatch, including any local override.
    pub dispatch_algorithm: String,
    /// Canonical registered backend name when resolution succeeded.
    pub resolved_backend: Option<String>,
    /// Search cap remaining at this dispatch after applying root and stage caps.
    pub effective_evaluation_limit: usize,
    /// Fresh quota configured for this stage.
    pub stage_evaluation_budget: Option<usize>,
    /// Candidate vector dimension for this exact pass.
    pub parameter_dimension: usize,
    /// Lower bounds supplied to this exact pass.
    pub lower_bounds: Vec<f64>,
    /// Upper bounds supplied to this exact pass.
    pub upper_bounds: Vec<f64>,
    /// Native solver profile computed using this pass's actual dimension/bounds.
    pub budget_profile: Option<OptimizerBudgetProfile>,
}

/// RoomEQ output with a shared search cap and stage accounting.
#[derive(Debug, Clone)]
pub struct ControlledEqOptimizationResult {
    /// Filters, realized loss, and existing RoomEQ evidence.
    pub result: EqOptimizationResult,
    /// Final shared counters, including pipeline validation after search.
    pub snapshot: OptimizerRunSnapshot,
    /// Ordered optimizer invocations and preflight refusals.
    pub stages: Vec<EqOptimizerStageRecord>,
}

/// A controlled RoomEQ request failed without emitting a filter result.
#[derive(Debug, Clone)]
pub struct ControlledEqError {
    /// Explanation from preparation, dispatch, or result validation.
    pub reason: String,
    details: Box<ControlledEqErrorDetails>,
}

#[derive(Debug, Clone)]
struct ControlledEqErrorDetails {
    snapshot: OptimizerRunSnapshot,
    stages: Vec<EqOptimizerStageRecord>,
}

impl ControlledEqError {
    /// Return shared counters after the failed synchronous request returned.
    pub fn snapshot(&self) -> OptimizerRunSnapshot {
        self.details.snapshot
    }

    /// Return completed optimizer boundaries, including any refused stage.
    pub fn stages(&self) -> &[EqOptimizerStageRecord] {
        &self.details.stages
    }
}

impl std::fmt::Display for ControlledEqError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.reason)
    }
}
impl Error for ControlledEqError {}

pub(super) struct EqRunControl<'a> {
    pub control: &'a OptimizerRunControl,
    base_stage_budget: NonZeroUsize,
    current_stage_budget: std::cell::Cell<NonZeroUsize>,
    stages: RefCell<Vec<EqOptimizerStageRecord>>,
}

impl<'a> EqRunControl<'a> {
    pub fn new(control: &'a OptimizerRunControl, stage_budget: NonZeroUsize) -> Self {
        Self {
            control,
            base_stage_budget: stage_budget,
            current_stage_budget: std::cell::Cell::new(stage_budget),
            stages: RefCell::new(Vec::new()),
        }
    }

    /// Stage quota currently in effect for dispatches.
    pub fn stage_budget(&self) -> NonZeroUsize {
        self.current_stage_budget.get()
    }

    /// Set the stage quota for the next pass to `min(base, scheduled)`,
    /// so k-scaled adaptive passes each get their scheduled quota while
    /// explicit controlled callers keep their ceiling.
    pub fn set_stage_budget_for_pass(&self, scheduled: usize) {
        let scheduled = NonZeroUsize::new(scheduled.max(1)).expect("positive");
        self.current_stage_budget
            .set(self.base_stage_budget.min(scheduled));
    }

    pub fn check_terminal(&self) -> Result<(), Box<dyn Error>> {
        let snapshot = self.control.snapshot();
        if snapshot.cancellation_requested {
            return Err("controlled EQ cancelled before output".into());
        }
        if snapshot.deadline_reached {
            return Err("controlled EQ deadline reached before output".into());
        }
        Ok(())
    }

    pub fn validation_objective(&self, objective: &ObjectiveData) -> ObjectiveData {
        objective.with_validation_tracking(self.control.clone())
    }

    pub fn stage_count(&self) -> usize {
        self.stages.borrow().len()
    }

    /// Attach the normalization used to prepare one already-recorded stage.
    /// The indexed update keeps its dispatch and counter snapshots unchanged.
    pub fn attach_stage_normalization(
        &self,
        index: usize,
        input: Option<roomeq_model::InputNormalizationEvidence>,
        multi_input: Option<roomeq_model::MultiInputNormalizationEvidence>,
    ) {
        if let Some(stage) = self.stages.borrow_mut().get_mut(index) {
            stage.evidence.input_normalization = input;
            stage.evidence.multi_input_normalization = multi_input;
        }
    }

    pub fn finish(
        self,
        result: Result<EqOptimizationResult, Box<dyn Error>>,
    ) -> Result<ControlledEqOptimizationResult, ControlledEqError> {
        let result = result.and_then(|result| self.check_terminal().map(|()| result));
        let snapshot = self.control.snapshot();
        let stages = self.stages.into_inner();
        match result {
            Ok(result) => Ok(ControlledEqOptimizationResult {
                result,
                snapshot,
                stages,
            }),
            Err(error) => Err(ControlledEqError {
                reason: error.to_string(),
                details: Box::new(ControlledEqErrorDetails { snapshot, stages }),
            }),
        }
    }
}

/// A stage produced no usable candidate because its minimum batch did not fit.
#[derive(Debug)]
pub(super) struct EqBudgetRefusal(pub OptimizerRunEvidence);
impl std::fmt::Display for EqBudgetRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0.status)
    }
}
impl Error for EqBudgetRefusal {}

/// A pass failed because its filter count cannot satisfy minimum spacing.
/// The adaptive search may keep fewer filters; fixed-count passes propagate.
#[derive(Debug)]
pub(super) struct EqSpacingRefusal(pub OptimizerRunEvidence);
impl std::fmt::Display for EqSpacingRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0.status)
    }
}
impl Error for EqSpacingRefusal {}

pub(super) fn no_search_remaining(control: Option<&EqRunControl<'_>>) -> bool {
    control.is_some_and(|control| control.control.remaining_evaluations() == 0)
}

pub(super) fn validation_objective(
    objective: &ObjectiveData,
    control: Option<&EqRunControl<'_>>,
) -> ObjectiveData {
    control.map_or_else(
        || objective.clone(),
        |control| control.validation_objective(objective),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "preserves the optimizer boundary inputs"
)]
pub(super) fn run_optimizer(
    backend: &dyn OptimizerBackend,
    x: &mut [f64],
    lower: &[f64],
    upper: &[f64],
    objective: ObjectiveData,
    params: &OptimParams,
    algo_override: Option<&str>,
    callback: Option<OptimProgressCallback>,
    control: Option<&EqRunControl<'_>>,
) -> Result<OptimizerRunEvidence, Box<dyn Error>> {
    if let Some(control) = control {
        control.check_terminal()?;
        let stage_control = control.control.with_stage_budget(control.stage_budget());
        let dispatch_algorithm = algo_override.unwrap_or(&params.algo);
        let effective_evaluation_limit = stage_control.effective_evaluation_limit();
        let dispatch_profile = backend.evaluation_budget_profile(
            lower,
            upper,
            params,
            algo_override,
            effective_evaluation_limit,
        );
        let search_profile = EqOptimizerSearchProfile {
            dispatch_algorithm: dispatch_algorithm.to_string(),
            resolved_backend: dispatch_profile
                .as_ref()
                .map(|profile| profile.backend.clone()),
            effective_evaluation_limit,
            stage_evaluation_budget: stage_control
                .stage_snapshot()
                .map(|snapshot| snapshot.evaluation_budget),
            parameter_dimension: x.len(),
            lower_bounds: lower.to_vec(),
            upper_bounds: upper.to_vec(),
            budget_profile: dispatch_profile.and_then(|profile| profile.profile),
        };
        let run = backend.optimize_filters_controlled(
            x,
            lower,
            upper,
            objective,
            params,
            algo_override,
            callback,
            &stage_control,
        )?;
        control.stages.borrow_mut().push(EqOptimizerStageRecord {
            evidence: run.evidence.clone(),
            dispatch: run.dispatch,
            snapshot: run.snapshot,
            stage_snapshot: run.stage_snapshot,
            search_profile,
        });
        control.check_terminal()?;
        if matches!(
            run.dispatch,
            OptimizerDispatchOutcome::NotStartedBudgetRefusal(_)
        ) {
            return Err(Box::new(EqBudgetRefusal(run.evidence)));
        }
        if matches!(
            run.evidence.termination,
            OptimizerTermination::UserStopped | OptimizerTermination::TimedOut
        ) {
            return Err(run.evidence.status.into());
        }
        return Ok(run.evidence);
    }
    Ok(backend.optimize_filters_evidence(
        x,
        lower,
        upper,
        objective,
        params,
        algo_override,
        callback,
    ))
}

#[derive(Debug)]
pub(super) struct OptimizerStopped;

impl std::fmt::Display for OptimizerStopped {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("optimization stopped by progress observer")
    }
}

impl Error for OptimizerStopped {}

pub(super) type LatchedOptimizerCallback = (
    Option<autoeq_optim::optim::OptimProgressCallback>,
    Arc<AtomicBool>,
);

pub(super) fn latch_observer_stop(
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
) -> LatchedOptimizerCallback {
    let stopped = Arc::new(AtomicBool::new(false));
    let callback = callback.map(|mut observer| {
        let stopped = Arc::clone(&stopped);
        Box::new(move |iteration, loss, epa| {
            let action = observer(iteration, loss, epa);
            if !matches!(&action, autoeq_optim::de::CallbackAction::Continue) {
                stopped.store(true, std::sync::atomic::Ordering::Release);
            }
            action
        }) as autoeq_optim::optim::OptimProgressCallback
    });
    (callback, stopped)
}

#[derive(Debug, Clone)]
pub struct EqOptimizationResult {
    pub filters: Vec<Biquad>,
    pub loss: f64,
    pub optimizer_evidence: Vec<autoeq_optim::optim::OptimizerRunEvidence>,
    /// Reason-coded per-filter audibility verdicts (Phase A). Empty unless
    /// `OptimizerConfig.filter_audibility` is set. In report-only mode the
    /// verdicts are recorded without removing filters; `into_legacy`
    /// drops them along with the other structured evidence.
    pub audibility_veto: Vec<roomeq_model::FilterVetoVerdict>,
    /// Stage 1 adjudication record: F0 reference identity, removed filters
    /// with stable indices for rollback, and cumulative drift stats.
    /// `None` unless the veto post-pass ran. `into_legacy` drops it along
    /// with the other structured evidence.
    pub veto_adjudication: Option<super::audibility_veto::VetoAdjudicationSummary>,
    /// Per-search-unit observation checkpoints from the adaptive search,
    /// for would-stop counterfactual replay. Empty on non-adaptive paths.
    /// Observation only: recording them never changes live stopping.
    pub search_checkpoints: Vec<super::search_checkpoint::SearchCheckpoint>,
}

impl EqOptimizationResult {
    pub(super) fn into_legacy(self) -> (Vec<Biquad>, f64) {
        (self.filters, self.loss)
    }
}
