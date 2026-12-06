//! Unified optimizer backend trait.
//!
//! All filter-fitting algorithms (AutoEQ native backends and
//! metaheuristics_nature)
//! implement [`FilterOptimizer`]. The registry maps algorithm names with
//! library prefixes (`"autoeq:de"`, `"autoeq:cobyla"`, `"mh:pso"`, …) plus
//! their unprefixed legacy aliases to concrete optimizer implementations.
//!
//! This module replaces the old per-library `match` dispatchers in
//! [`super::optimize_filters`] and the parallel `AlgorithmInfo` table.

use super::params::OptimParams;
use super::run_control::OptimizerBudgetProfile;
use super::{ObjectiveData, OptimProgressCallback, PenaltyMode};

/// Stop condition observed by the metaheuristics solver task.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum BackendSearchStopCause {
    /// The configured number of task callbacks was reached.
    GenerationLimit,
    /// The progress callback requested an early stop.
    ProgressCallbackStop,
    /// The objective accepted its configured maximum number of fitness calls.
    ObjectiveBudgetLimit,
}

/// Typed completion reported by a backend whose API can distinguish outcomes.
///
/// Legacy backends return a status string only. Their text remains diagnostic
/// and is not treated as proof of convergence or user cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizerBackendCompletion {
    /// The solver reached its declared convergence condition.
    Converged,
    /// The solver stopped because its configured evaluation or iteration cap ran out.
    EvaluationLimit,
    /// The solver returned a usable result without claiming convergence.
    NonConverged,
}

/// Resolves an algorithm name to a backend instance.
///
/// The registry is the composition root; composite backends (BO with a
/// local refinement stage) receive this at construction instead of
/// reaching up into the registry themselves.
pub type BackendResolver = fn(&str) -> Option<Box<dyn FilterOptimizer>>;

/// Search statistics captured by the backend that performed this invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct BackendSearchEvidence {
    /// Typed stop classification, independent of a status string.
    pub completion: OptimizerBackendCompletion,
    /// Exact solver-task stop condition.
    pub stop_cause: BackendSearchStopCause,
    /// Fitness calls observed by the backend objective.
    pub evaluations: usize,
    /// Solver fitness attempts refused before objective evaluation at the budget.
    pub denied_evaluations: usize,
    /// Completed solver generations (the upstream context's zero-based `gen`).
    pub generations: usize,
    /// Configured maximum number of task callbacks.
    pub generation_limit: usize,
    /// Task callbacks, including the initial population callback.
    pub task_callbacks: usize,
    /// Mean finite population fitness at termination, when available.
    pub population_mean: Option<f64>,
    /// Population fitness standard deviation at termination, when available.
    pub population_stddev: Option<f64>,
}

/// Result shape for a backend that can retain post-search Pareto evidence.
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "the Pareto dispatch report remains attached to its legacy result"
)]
pub enum FilterOptimizerOutput {
    /// Backend completed or failed under its legacy tuple contract.
    Completed {
        /// Historical backend tuple.
        result: Result<(String, f64), (String, f64)>,
        /// Validated Pareto evidence from this invocation, when available.
        pareto_report: Option<autoeq_core::optim_types::ParetoDispatchReport>,
    },
    /// Backend completed with statistics observed during the same search.
    CompletedWithSearchEvidence {
        /// Historical backend tuple.
        result: Result<(String, f64), (String, f64)>,
        /// Search completion and counters from this invocation.
        search: BackendSearchEvidence,
    },
    /// A validation score was refused because this invocation was stopped.
    StoppedDuringValidation {
        /// Human-readable location of the refused validation step.
        reason: String,
    },
}

impl FilterOptimizerOutput {
    /// Convert the typed outcome to the historical optimizer tuple contract.
    pub fn into_legacy_result(self) -> Result<(String, f64), (String, f64)> {
        match self {
            Self::Completed { result, .. } | Self::CompletedWithSearchEvidence { result, .. } => {
                result
            }
            Self::StoppedDuringValidation { reason } => Err((reason, f64::INFINITY)),
        }
    }
}

/// Algorithm classification (mirrors the previous `AlgorithmType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlgorithmType {
    /// Global optimization algorithm — explores entire solution space.
    Global,
    /// Local optimization algorithm — refines a starting point.
    Local,
}

/// What an optimizer backend can handle natively.
///
/// The constraint-vs-penalty decision in [`super::constraints_install`] is
/// driven entirely by these flags — backends no longer need their own
/// `use_penalties` match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstraintCapabilities {
    /// Backend supports `g_i(x) <= 0` constraints registered natively.
    pub nonlinear_ineq: bool,
    /// Backend supports `h_j(x) = 0` constraints registered natively.
    pub nonlinear_eq: bool,
    /// Backend supports linear constraints `lb <= A x <= ub` natively.
    pub linear: bool,
    /// Backend invokes a user-supplied per-iteration callback.
    pub iteration_callback: bool,
    /// Penalty mode used to fold constraints into the objective when the
    /// backend lacks native support. Ignored when `nonlinear_ineq == true`.
    pub fallback_penalty_mode: PenaltyMode,
}

/// A pluggable filter-parameter optimizer.
///
/// Implementations live in [`super::de`], [`super::mh`], and [`super::nlopt`]
/// (the last is feature-gated behind `nlopt`).
pub trait FilterOptimizer: Send + Sync {
    /// Canonical algorithm name with library prefix (e.g. `"autoeq:cobyla"`).
    fn name(&self) -> &'static str;

    /// Source library label shown in the algorithm list (e.g. `"NLOPT"`).
    fn library(&self) -> &'static str;

    /// Whether this is a global or local algorithm.
    fn algorithm_type(&self) -> AlgorithmType;

    /// What this backend can handle natively.
    fn capabilities(&self) -> ConstraintCapabilities;

    /// Whether this invocation can honor progress callbacks.
    ///
    /// The default follows the backend capability. Implementations with modes
    /// that lack callbacks must override this query before controlled dispatch.
    fn supports_iteration_callback(&self, params: &OptimParams, objective: &ObjectiveData) -> bool {
        let _ = (params, objective);
        self.capabilities().iteration_callback
    }

    /// Whether the high-level optimization path supports using a saved
    /// candidate to seed this backend.
    ///
    /// Backends default to false so a saved candidate is never assumed to be
    /// used unless the implementation explicitly guarantees it.
    fn supports_initial_candidate(&self) -> bool {
        false
    }

    /// Describe the solver settings needed to compare objective-evaluation budgets.
    ///
    /// Implementations return `None` when they cannot report their configured
    /// initial batch and generation or evaluation limits. Benchmark callers
    /// should refuse matched-budget runs without this profile.
    fn evaluation_budget_profile(
        &self,
        lower_bounds: &[f64],
        upper_bounds: &[f64],
        params: &OptimParams,
    ) -> Option<OptimizerBudgetProfile> {
        let _ = (lower_bounds, upper_bounds, params);
        None
    }

    /// Optimize filter parameters.
    ///
    /// `x` is the in/out parameter vector — on success the best-found
    /// solution is written back. The return tuple is `(status_message,
    /// best_objective_value)`. The `Err` variant means the optimizer ran
    /// to completion but did not converge; an `Err` is *not* a panic or
    /// hard failure — callers should still consider `x` updated to the
    /// best point seen.
    ///
    /// Consult [`Self::supports_iteration_callback`] for the selected mode.
    /// Controlled dispatch refuses unsupported callback requests. Legacy
    /// backends without any callback capability may ignore this argument.
    fn optimize(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        callback: Option<OptimProgressCallback>,
    ) -> Result<(String, f64), (String, f64)>;

    /// Optimize and retain a report from the same Pareto validation pass.
    ///
    /// Existing backends inherit a report-free implementation that delegates
    /// to [`Self::optimize`]. Pareto backends override this method and return
    /// `StoppedDuringValidation` only when this invocation's validation score
    /// was refused by its terminal stop gate.
    ///
    /// # Errors
    ///
    /// The contained legacy result reports backend failures. A typed stop is
    /// represented separately so it cannot carry a partial Pareto report.
    fn optimize_with_report(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        callback: Option<OptimProgressCallback>,
    ) -> FilterOptimizerOutput {
        FilterOptimizerOutput::Completed {
            result: self.optimize(x, lower, upper, objective, params, callback),
            pareto_report: None,
        }
    }

    /// Retain a typed solver completion alongside the existing report output.
    ///
    /// Existing optimizer implementations inherit `None`; implementations
    /// that return a typed stop can override this method without changing the
    /// legacy [`Self::optimize_with_report`] result shape.
    fn optimize_with_typed_completion(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
        objective: ObjectiveData,
        params: &OptimParams,
        callback: Option<OptimProgressCallback>,
    ) -> (FilterOptimizerOutput, Option<OptimizerBackendCompletion>) {
        (
            self.optimize_with_report(x, lower, upper, objective, params, callback),
            None,
        )
    }
}

/// Outcome of installing constraints into the objective for a given backend.
///
/// Returned by [`super::constraints_install::install_constraints`]; consumed
/// by each backend in `optimize` to know whether to register native
/// constraints (DE, NLopt-with-support) or rely on penalty terms folded
/// into `compute_fitness_penalties_ref` (NLopt-without-support, MH).
pub enum ConstraintInstallation {
    /// Backend should register these as native nonlinear inequalities.
    Native(Vec<NativeConstraint>),
    /// Constraints are folded into the objective via penalty weights —
    /// the backend has nothing further to do.
    Penalty,
}

/// Erased constraint closure: takes the parameter vector and returns the
/// inequality `fun(x) <= 0` violation amount.
pub type ConstraintFn = Box<dyn Fn(&[f64]) -> f64 + Send + Sync>;

/// A nonlinear inequality constraint `fun(x) <= 0` paired with the data it
/// closes over. Decoupled from any specific optimizer's signature so the
/// same descriptor feeds DE's `NonlinearConstraintHelper`, NLopt's
/// `add_inequality_constraint`, and the future in-tree COBYLA/ISRES.
pub struct NativeConstraint {
    /// Human-readable name for logging (e.g. `"ceiling"`, `"min_gain"`).
    pub label: &'static str,
    /// Closure evaluating the constraint at `x`. Feasible when `<= 0`.
    pub fun: ConstraintFn,
    /// Numerical tolerance for native-constraint registration (NLopt).
    /// DE ignores this and uses its own per-helper weighting.
    pub tol: f64,
}
