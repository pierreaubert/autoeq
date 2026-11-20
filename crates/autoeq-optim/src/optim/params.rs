//! Shared optimization parameters used by both AutoEQ CLI and RoomEQ.
//!
//! [`OptimParams`] decouples the optimization infrastructure from the CLI
//! argument struct (`autoeq_optim_types::OptimizationConfig`), allowing roomeq to use the same
//! optimization functions without constructing fake `OptimizationConfig` values.

use crate::loss::LossType;
use crate::optim::SmoothnessPenaltyConfig;
use autoeq_optim_types::OptimizationConfig;

pub use autoeq_core::PeqModel;

/// Optional explicit hinge bands for the `PkLsHs` trailing tilt pair.
/// Each `None` band falls back to its geometric half of the correction band.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TiltBandsHz {
    /// LS hinge band `[lo, hi]` in Hz (`None` = lower half).
    pub ls: Option<[f64; 2]>,
    /// HS hinge band `[lo, hi]` in Hz (`None` = upper half).
    pub hs: Option<[f64; 2]>,
}

/// Optional frequency-dependent Q policy used by RoomEQ.
///
/// The optimizer still receives rectangular parameter bounds, therefore a
/// filter whose allowed frequency interval can reach a guarded band gets the
/// guarded (lower) Q ceiling.  This is intentionally conservative: it makes
/// the emitted candidate safe for the whole interval rather than allowing a
/// high-Q solution to move into a position-dependent upper-band feature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrequencyQPolicy {
    /// Schroeder/transition frequency.  Intervals entirely below it use
    /// `low_max_q`; intervals crossing it use the upper-band ceiling.
    pub schroeder_hz: Option<f64>,
    /// Maximum Q for intervals entirely below the transition.
    pub low_max_q: Option<f64>,
    /// Upper-band guard start in Hz.
    pub high_start_hz: Option<f64>,
    /// Maximum Q for any interval that can reach the upper-band guard.
    pub high_max_q: Option<f64>,
}

/// Optimization-relevant parameters extracted from either `autoeq_optim_types::OptimizationConfig`
/// (for the autoeq binary) or `roomeq::OptimizerConfig` (for room EQ).
///
/// The optimization functions (`setup_objective_data`, `setup_bounds`,
/// `initial_guess`, `perform_optimization`, etc.) accept this struct
/// instead of the full CLI `OptimizationConfig`.
#[derive(Debug, Clone)]
pub struct OptimParams {
    // -- Filter topology --
    pub num_filters: usize,
    pub peq_model: PeqModel,
    pub sample_rate: f64,
    /// Explicit hinge bands (Hz) for the `PkLsHs` trailing tilt pair.
    /// `None` (or a `None` band) splits the correction band geometrically:
    /// LS hinges on the lower half, HS on the upper half.
    pub tilt_bands_hz: Option<TiltBandsHz>,

    // -- Bounds --
    pub min_freq: f64,
    pub max_freq: f64,
    pub min_q: f64,
    pub max_q: f64,
    pub min_db: f64,
    pub max_db: f64,

    // -- Loss / objective --
    pub loss: LossType,
    pub smooth: bool,
    pub smooth_n: usize,
    pub min_spacing_oct: f64,
    pub spacing_weight: f64,
    pub smoothness_penalty: Option<SmoothnessPenaltyConfig>,
    pub audibility_deadband: Option<crate::roomeq::AudibilityDeadbandConfig>,
    /// Optional frequency-dependent Q ceilings. `None` preserves the CLI
    /// optimizer's legacy global bounds.
    pub frequency_q_policy: Option<FrequencyQPolicy>,

    // -- Algorithm --
    pub algo: String,
    pub population: usize,
    pub maxeval: usize,
    /// Resolved explicit search budget, when the adapter published one.
    /// Legacy scalar fields (`maxeval`, tolerances, `seed`) remain the
    /// authoritative backend inputs; this carries scope, the separate
    /// validation allowance, plateau, and latency for enforcement and
    /// resolved reporting.
    pub search_budget: Option<autoeq_optim_types::ResolvedSearchBudget>,
    /// How many deliberately constructed candidates (explicit warm
    /// start, smart guesses, Halton points) the DE seeding pool keeps.
    /// `1` preserves the legacy single-`x0` behavior; larger quotas
    /// select a diverse subset (injected as a pool once the DE backend
    /// supports seeded populations).
    pub de_seed_quota: usize,
    /// Consecutive generations meeting the population-spread tolerance
    /// before DE may accept convergence. `None` preserves today's
    /// behavior (speaker-score runs never exit on spread alone).
    pub plateau_window: Option<usize>,
    pub refine: bool,
    pub local_algo: String,
    pub bo_initial_samples: usize,
    pub bo_batch_size: usize,
    pub bo_posterior_std_threshold: f64,
    pub bo_acquisition: String,
    pub bo_ehvi: bool,

    // -- DE-specific --
    pub strategy: String,
    pub tolerance: f64,
    pub atolerance: f64,
    pub recombination: f64,
    pub adaptive_weight_f: f64,
    pub adaptive_weight_cr: f64,

    // -- Execution --
    pub no_parallel: bool,
    pub parallel_threads: usize,
    /// Stochastic seed; `None` selects [`crate::DEFAULT_SEED`].
    pub seed: Option<u64>,

    /// Suppress non-essential logging (replaces `args.qa.is_some()`).
    pub quiet: bool,
}

impl From<&OptimizationConfig> for OptimParams {
    fn from(args: &OptimizationConfig) -> Self {
        Self {
            num_filters: args.num_filters,
            peq_model: args.effective_peq_model(),
            sample_rate: args.sample_rate,
            tilt_bands_hz: None,
            min_freq: args.min_freq,
            max_freq: args.max_freq,
            min_q: args.min_q,
            max_q: args.max_q,
            min_db: args.min_db,
            max_db: args.max_db,
            loss: args.loss,
            smooth: args.smooth,
            smooth_n: args.smooth_n,
            min_spacing_oct: args.min_spacing_oct,
            spacing_weight: args.spacing_weight,
            smoothness_penalty: if args.smoothness_weight > 0.0 {
                Some(SmoothnessPenaltyConfig {
                    tv2_weight: args.smoothness_weight,
                    schroeder_hz: args.smoothness_schroeder_hz,
                    modal_weight_scale: args.smoothness_modal_scale,
                    exponent: args.smoothness_exponent,
                })
            } else {
                None
            },
            audibility_deadband: None,
            frequency_q_policy: None,
            algo: args.algo.clone(),
            population: args.population,
            maxeval: args.maxeval,
            search_budget: args
                .resolved_search_budget(autoeq_optim_types::SearchBudgetScope::Channel),
            de_seed_quota: 1,
            plateau_window: None,
            refine: args.refine,
            local_algo: args.local_algo.clone(),
            bo_initial_samples: args.bo_initial_samples,
            bo_batch_size: args.bo_batch_size,
            bo_posterior_std_threshold: args.bo_posterior_std_threshold,
            bo_acquisition: args.bo_acquisition.clone(),
            bo_ehvi: args.bo_ehvi,
            strategy: args.strategy.clone(),
            tolerance: args.tolerance,
            atolerance: args.atolerance,
            recombination: args.recombination,
            adaptive_weight_f: args.adaptive_weight_f,
            adaptive_weight_cr: args.adaptive_weight_cr,
            no_parallel: args.no_parallel,
            parallel_threads: args.parallel_threads,
            seed: args.seed,
            quiet: args.qa.is_some(),
        }
    }
}
