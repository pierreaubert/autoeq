use crate::OptimizationRunDescriptor;
use crate::iir::Biquad;

/// Progress update sent to callback during optimization
#[derive(Debug, Clone)]
pub struct ProgressUpdate {
    /// Current DE generation (kept under the historical name; this is
    /// generations, not candidate evaluations — see `generation`).
    pub iteration: usize,
    /// Evaluation budget this update was historically compared against.
    /// Kept for compatibility; prefer `evaluation_budget`.
    pub max_iterations: usize,
    /// Current generation (same value as `iteration`, correctly named).
    pub generation: usize,
    /// Generation limit when the backend reported one.
    pub max_generations: Option<usize>,
    /// Search evaluations admitted so far, when a run control reported
    /// them. Distinct from `generation`: one generation scores a whole
    /// population.
    pub evaluations_started: Option<usize>,
    /// Advertised search evaluation budget.
    pub evaluation_budget: usize,
    /// Current loss/objective value (lower is better)
    pub loss: f64,
    /// Optional score value (higher is better, e.g., Harman speaker score)
    /// Available when speaker_score_data was provided
    pub score: Option<f64>,
    /// Convergence metric (population standard deviation)
    pub convergence: f64,
    /// Raw optimizer parameters
    pub params: Vec<f64>,
    /// Decoded biquad filters (if include_biquads=true)
    pub biquads: Vec<Biquad>,
    /// Filter response at standard frequencies (if include_filter_response=true)
    pub filter_response: Vec<f64>,
}

/// Output from optimization with progress tracking
#[derive(Debug, Clone)]
pub struct OptimizationOutput {
    /// Raw filter parameters
    pub params: Vec<f64>,
    /// Optimization history: (generation, loss)
    pub history: Vec<(usize, f64)>,
    /// Serializable optimizer settings and outcome for provenance ledgers.
    pub optimization_run: OptimizationRunDescriptor,
}
