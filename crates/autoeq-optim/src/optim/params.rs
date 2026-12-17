//! Shared optimization parameters used by both AutoEQ CLI and RoomEQ.
//!
//! [`OptimParams`] decouples the optimization infrastructure from the CLI
//! argument struct (`autoeq_core::optim_types::OptimizationConfig`), allowing roomeq to use the same
//! optimization functions without constructing fake `OptimizationConfig` values.

use crate::loss::LossType;
use crate::optim::SmoothnessPenaltyConfig;
use autoeq_core::optim_types::OptimizationConfig;
use autoeq_core::param_utils::{PeqLayout, freq_to_log10};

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

/// Optimization-relevant parameters extracted from either `autoeq_core::optim_types::OptimizationConfig`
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
    /// Optional per-band hardware constraints and discrete grid quantization
    /// (e.g. RME ADI-2 DAC). `None` preserves continuous optimization.
    pub hardware_eq: Option<autoeq_core::HardwareEqProfile>,

    // -- Algorithm --
    pub algo: String,
    pub population: usize,
    pub maxeval: usize,
    /// Resolved explicit search budget, when the adapter published one.
    /// Legacy scalar fields (`maxeval`, tolerances, `seed`) remain the
    /// authoritative backend inputs; this carries scope, the separate
    /// validation allowance, plateau, and latency for enforcement and
    /// resolved reporting.
    pub search_budget: Option<autoeq_core::optim_types::ResolvedSearchBudget>,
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
            hardware_eq: None,
            algo: args.algo.clone(),
            population: args.population,
            maxeval: args.maxeval,
            search_budget: args
                .resolved_search_budget(autoeq_core::optim_types::SearchBudgetScope::Channel),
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

/// Resolve the `(LS, HS)` hinge bands (Hz) for the `PkLsHs` tilt pair.
///
/// Explicit bands win; each missing band falls back to its geometric half of
/// the correction band. Callers clamp the result into the band.
fn tilt_hinge_bands(params: &OptimParams) -> ([f64; 2], [f64; 2]) {
    let mid = (params.min_freq * params.max_freq).sqrt();
    let bands = params.tilt_bands_hz;
    let ls = bands.and_then(|b| b.ls).unwrap_or([params.min_freq, mid]);
    let hs = bands.and_then(|b| b.hs).unwrap_or([mid, params.max_freq]);
    (ls, hs)
}

/// Build optimization parameter bounds for the optimizer.
pub fn setup_bounds(params: &OptimParams) -> (Vec<f64>, Vec<f64>) {
    use crate::PeqModel;

    if params.num_filters == 0 {
        return (Vec::new(), Vec::new());
    }

    let model = params.peq_model;
    let ppf = crate::param_utils::params_per_filter(model);
    let num_params = params.num_filters * ppf;
    let mut lower_bounds = Vec::with_capacity(num_params);
    let mut upper_bounds = Vec::with_capacity(num_params);

    let spacing = 1.0; // Overlap factor - allows adjacent filters to overlap
    let gain_lower = if params.min_db < 0.0 {
        params.min_db
    } else {
        -3.0 * params.max_db
    };
    let q_lower = params.min_q.max(0.1);
    // PkLsHs reserves the trailing groups for the tilt pair; the progressive
    // PK banding only spans the leading groups so enabling tilt never moves
    // the main filters' bounds.
    let n_tilt = match model {
        PeqModel::PkLsHs => params.num_filters.min(2),
        _ => 0,
    };
    let n_main = params.num_filters - n_tilt;
    let range = if n_main > 0 {
        (freq_to_log10(params.max_freq) - freq_to_log10(params.min_freq)) / (n_main as f64)
    } else {
        freq_to_log10(params.max_freq) - freq_to_log10(params.min_freq)
    };

    for i in 0..n_main {
        // Center frequency for this filter in log space
        let f_center = freq_to_log10(params.min_freq) + (i as f64) * range;

        // Calculate bounds with overlap
        // Each filter can range from (center - spacing*range) to (center + spacing*range)
        let f_low = (f_center - spacing * range).max(freq_to_log10(params.min_freq));
        let f_high = (f_center + spacing * range).min(freq_to_log10(params.max_freq));

        // Ensure progressive increase: each filter's lower bound should be >= previous filter's lower bound
        let f_low_adjusted = if i > 0 {
            // Get the frequency lower bound of the previous filter
            let prev_freq_idx = if ppf == 3 {
                (i - 1) * 3
            } else {
                (i - 1) * 4 + 1
            };
            f_low.max(lower_bounds[prev_freq_idx])
        } else {
            f_low
        };

        // Ensure upper bound is also progressive (but can overlap)
        let f_high_adjusted = if i > 0 {
            let prev_freq_idx = if ppf == 3 {
                (i - 1) * 3
            } else {
                (i - 1) * 4 + 1
            };
            f_high.max(upper_bounds[prev_freq_idx])
        } else {
            f_high
        };

        // Ensure lower bound never exceeds upper bound (can happen when
        // progressive adjustment pushes f_low past f_high with many filters
        // in a narrow range).
        let f_high_adjusted = f_high_adjusted.max(f_low_adjusted);

        // Add bounds based on model type.  A frequency-dependent policy is
        // resolved for the complete rectangular frequency interval so a
        // filter cannot move into a guarded band with an unsafe Q.
        let q_upper = q_max_for_frequency_range(
            params,
            10.0_f64.powf(f_low_adjusted),
            10.0_f64.powf(f_high_adjusted),
        );
        match model {
            PeqModel::Pk
            | PeqModel::HpPk
            | PeqModel::HpPkLp
            | PeqModel::LsPk
            | PeqModel::LsPkHs
            | PeqModel::PkLsHs => {
                // Fixed filter types: [freq, Q, gain]
                lower_bounds.extend_from_slice(&[f_low_adjusted, q_lower, gain_lower]);
                upper_bounds.extend_from_slice(&[f_high_adjusted, q_upper, params.max_db]);
            }
            PeqModel::FreePkFree | PeqModel::Free => {
                // Free filter types: [type, freq, Q, gain]
                let (type_low, type_high) = if model == PeqModel::Free
                    || (model == PeqModel::FreePkFree && (i == 0 || i == params.num_filters - 1))
                {
                    crate::param_utils::filter_type_bounds()
                } else {
                    (0.0, 0.999) // Peak filter only
                };
                lower_bounds.extend_from_slice(&[type_low, f_low_adjusted, q_lower, gain_lower]);
                upper_bounds.extend_from_slice(&[
                    type_high,
                    f_high_adjusted,
                    q_upper,
                    params.max_db,
                ]);
            }
        }
    }

    // Apply model-specific constraints
    match model {
        PeqModel::HpPk | PeqModel::HpPkLp => {
            // First filter is highpass - fixed 3-param layout
            lower_bounds[0] = freq_to_log10(20.0_f64.max(params.min_freq));
            upper_bounds[0] = freq_to_log10(120.0_f64.min(params.min_freq + 20.0));
            lower_bounds[1] = 1.0_f64.max(q_lower).min(params.max_q);
            upper_bounds[1] = 1.5_f64.max(lower_bounds[1]).min(params.max_q);
            lower_bounds[2] = 0.0;
            upper_bounds[2] = 0.0;
        }
        PeqModel::LsPk | PeqModel::LsPkHs => {
            // First filter is low shelves - fixed 3-param layout
            lower_bounds[0] = freq_to_log10(20.0_f64.max(params.min_freq));
            upper_bounds[0] = freq_to_log10(120.0_f64.min(params.min_freq + 20.0));
            // Pin fixed-topology shelves to S = 1 (Q = 1/sqrt(2)) so their
            // monotonic 12 dB/oct transition matches external EQ exporters
            // without spending a resonant shelf-Q degree of freedom.
            let shelf_q = crate::iir::DEFAULT_Q_HIGH_LOW_PASS.clamp(params.min_q, params.max_q);
            lower_bounds[1] = shelf_q;
            upper_bounds[1] = shelf_q;
            lower_bounds[2] = -params.max_db;
            upper_bounds[2] = params.max_db;
        }
        _ => {}
    }

    if params.num_filters > 1 {
        if matches!(model, PeqModel::HpPkLp) {
            // Last filter is lowpass - fixed 3-param layout
            let last_idx = (params.num_filters - 1) * ppf;
            if ppf == 3 {
                lower_bounds[last_idx] = freq_to_log10((params.max_freq - 2000.0).max(5000.0));
                upper_bounds[last_idx] = freq_to_log10(params.max_freq);
                lower_bounds[last_idx + 1] = 1.0_f64.max(q_lower).min(params.max_q);
                upper_bounds[last_idx + 1] =
                    1.5_f64.max(lower_bounds[last_idx + 1]).min(params.max_q);
                lower_bounds[last_idx + 2] = 0.0;
                upper_bounds[last_idx + 2] = 0.0;
            }
        }

        if matches!(model, PeqModel::LsPkHs) {
            // Last filter is lowpass - fixed 3-param layout
            let last_idx = (params.num_filters - 1) * ppf;
            if ppf == 3 {
                lower_bounds[last_idx] = freq_to_log10((params.max_freq - 2000.0).max(5000.0));
                upper_bounds[last_idx] = freq_to_log10(params.max_freq);
                let shelf_q = crate::iir::DEFAULT_Q_HIGH_LOW_PASS.clamp(params.min_q, params.max_q);
                lower_bounds[last_idx + 1] = shelf_q;
                upper_bounds[last_idx + 1] = shelf_q;
                lower_bounds[last_idx + 2] = -params.max_db;
                upper_bounds[last_idx + 2] = params.max_db;
            }
        }
    }

    // Trailing tilt pair for PkLsHs: fixed LS/HS triplets with free hinges.
    // Gains follow the shelf convention (+/-max_db); Q is pinned to S = 1
    // (1/sqrt(2)) for monotonic broadband tilt without resonant shelf knees.
    // The clamp loop below keeps explicit hinge bands inside the correction band.
    if n_tilt > 0 {
        let shelf_q = crate::iir::DEFAULT_Q_HIGH_LOW_PASS.clamp(params.min_q, params.max_q);
        let (ls_band, hs_band) = tilt_hinge_bands(params);
        // The degenerate single-group layout keeps only the treble shelf.
        if n_tilt == 2 {
            lower_bounds.extend_from_slice(&[freq_to_log10(ls_band[0]), shelf_q, -params.max_db]);
            upper_bounds.extend_from_slice(&[freq_to_log10(ls_band[1]), shelf_q, params.max_db]);
        }
        lower_bounds.extend_from_slice(&[freq_to_log10(hs_band[0]), shelf_q, -params.max_db]);
        upper_bounds.extend_from_slice(&[freq_to_log10(hs_band[1]), shelf_q, params.max_db]);
    }

    // Model-specific fixed HP/LP/shelf anchors must not escape the measured
    // optimization band. Clamp both ends before repairing any collapsed range
    // so every candidate remains meaningful for the available data.
    let min_log_freq = freq_to_log10(params.min_freq);
    let max_log_freq = freq_to_log10(params.max_freq);
    for i in 0..params.num_filters {
        let freq_idx = if ppf == 3 { i * ppf } else { i * ppf + 1 };
        lower_bounds[freq_idx] = lower_bounds[freq_idx].clamp(min_log_freq, max_log_freq);
        upper_bounds[freq_idx] = upper_bounds[freq_idx].clamp(min_log_freq, max_log_freq);
        if lower_bounds[freq_idx] > upper_bounds[freq_idx] {
            upper_bounds[freq_idx] = lower_bounds[freq_idx];
        }
    }

    // Apply per-band hardware constraints (asymmetric frequency/Q ranges and
    // variable shelf Q, e.g. RME ADI-2 DAC Bands 1-3 vs 4-5 vs Bass/Treble).
    if let Some(profile) = params.hardware_eq.as_ref()
        && profile.bands.len() == params.num_filters
    {
        let layout = model.layout();
        for (i, band) in profile.bands.iter().enumerate() {
            let off = i * ppf;
            let f_idx = off + layout.freq_idx;
            let q_idx = off + layout.q_idx;
            let g_idx = off + layout.gain_idx;

            let hw_f_lo = freq_to_log10(band.freq_min_hz.max(params.min_freq));
            let hw_f_hi = freq_to_log10(band.freq_max_hz.min(params.max_freq));
            if band.variable_shelf_q {
                // Dedicated shelf slots (e.g. ADI-2 Bass 20..150 Hz, Treble 3..10 kHz)
                // use the full hardware shelf band intersected with [min_freq, max_freq].
                lower_bounds[f_idx] = hw_f_lo;
                upper_bounds[f_idx] = hw_f_hi.max(hw_f_lo);
            } else {
                lower_bounds[f_idx] = lower_bounds[f_idx].max(hw_f_lo);
                upper_bounds[f_idx] = upper_bounds[f_idx].min(hw_f_hi).max(lower_bounds[f_idx]);
            }

            let hw_q_lo = band.q_min.max(q_lower);
            let hw_q_hi = band.q_max.min(params.max_q).max(hw_q_lo);
            if band.variable_shelf_q {
                lower_bounds[q_idx] = hw_q_lo;
                upper_bounds[q_idx] = hw_q_hi;
            } else {
                lower_bounds[q_idx] = lower_bounds[q_idx].max(hw_q_lo);
                upper_bounds[q_idx] = upper_bounds[q_idx].min(hw_q_hi).max(lower_bounds[q_idx]);
            }

            let is_pass = band.allowed_types.len() == 1
                && matches!(
                    band.allowed_types[0],
                    crate::iir::BiquadFilterType::Highpass
                        | crate::iir::BiquadFilterType::HighpassVariableQ
                        | crate::iir::BiquadFilterType::Lowpass
                );
            if is_pass {
                lower_bounds[g_idx] = 0.0;
                upper_bounds[g_idx] = 0.0;
            } else {
                let hw_g_lo = band.gain_min_db.max(gain_lower);
                let hw_g_hi = band.gain_max_db.min(params.max_db).max(hw_g_lo);
                lower_bounds[g_idx] = lower_bounds[g_idx].max(hw_g_lo);
                upper_bounds[g_idx] = upper_bounds[g_idx].min(hw_g_hi).max(lower_bounds[g_idx]);
            }
        }
    }

    // Debug: Display bounds for each filter (unless in QA mode)
    if !params.quiet {
        log::info!("\n📏 Parameter Bounds (Model: {}):", model);
        log::info!("+----+-------------------+---------------+-----------------+--------+");
        log::info!("|  # | Freq Range (Hz)   | Q Range       | Gain Range (dB) | Type   |");
        log::info!("+----+-------------------+---------------+-----------------+--------+");
        for i in 0..params.num_filters {
            let offset = i * ppf;
            let (freq_idx, q_idx, gain_idx) = if ppf == 3 {
                (offset, offset + 1, offset + 2)
            } else {
                (offset + 1, offset + 2, offset + 3)
            };
            let freq_low_hz = 10f64.powf(lower_bounds[freq_idx]);
            let freq_high_hz = 10f64.powf(upper_bounds[freq_idx]);
            let q_low = lower_bounds[q_idx];
            let q_high = upper_bounds[q_idx];
            let gain_low = lower_bounds[gain_idx];
            let gain_high = upper_bounds[gain_idx];

            let filter_type = match model {
                PeqModel::Pk => "PK",
                PeqModel::HpPk if i == 0 => "HP",
                PeqModel::HpPk => "PK",
                PeqModel::HpPkLp if i == 0 => "HP",
                PeqModel::HpPkLp if i == params.num_filters - 1 => "LP",
                PeqModel::HpPkLp => "PK",
                PeqModel::LsPk if i == 0 => "LS",
                PeqModel::LsPk => "PK",
                PeqModel::LsPkHs if i == 0 => "LS",
                PeqModel::LsPkHs if i == params.num_filters - 1 => "HS",
                PeqModel::LsPkHs => "PK",
                PeqModel::PkLsHs if params.num_filters >= 2 && i == params.num_filters - 2 => "LS",
                PeqModel::PkLsHs if i == params.num_filters - 1 => "HS",
                PeqModel::PkLsHs => "PK",
                PeqModel::FreePkFree if i == 0 || i == params.num_filters - 1 => "??",
                PeqModel::FreePkFree => "PK",
                PeqModel::Free => "??",
            };

            log::info!(
                "| {:2} | {:7.1} - {:7.1} | {:5.2} - {:5.2} | {:+6.2} - {:+6.2} | {:6} |",
                i + 1,
                freq_low_hz,
                freq_high_hz,
                q_low,
                q_high,
                gain_low,
                gain_high,
                filter_type
            );
        }
        log::info!("+----+-------------------+---------------+-----------------+--------+\n");
    }

    (lower_bounds, upper_bounds)
}

/// Resolve the safest Q ceiling for a filter whose rectangular frequency
/// bounds are `[f_low_hz, f_high_hz]`.
///
/// A PEQ parameter vector cannot express a coupled `Q(frequency)` constraint.
/// Applying the ceiling to the whole interval is therefore deliberately
/// conservative: any candidate that remains inside the optimizer bounds is
/// safe even when its centre frequency moves to the guarded edge.  The
/// transition rule keeps high-Q modal freedom below Schroeder while using the
/// upper-band ceiling for intervals that cross the transition.
pub fn q_max_for_frequency_range(params: &OptimParams, f_low_hz: f64, f_high_hz: f64) -> f64 {
    let mut upper = params.max_q;
    let high = f_low_hz.max(f_high_hz);
    if let Some(policy) = params.frequency_q_policy {
        if let Some(transition) = policy
            .schroeder_hz
            .filter(|value| value.is_finite() && *value > 0.0)
        {
            let low_max_q = policy
                .low_max_q
                .filter(|value| value.is_finite() && *value > 0.0);
            let high_max_q = policy
                .high_max_q
                .filter(|value| value.is_finite() && *value > 0.0);

            // A rectangular PEQ bound cannot express Q as a function of
            // centre frequency. Use a log-frequency blend at the upper edge
            // of the interval instead of a discontinuous Schroeder switch.
            // The guarded upper band is reached at `high_start_hz`, or one
            // octave above transition when no explicit start is configured.
            let blend_end = policy
                .high_start_hz
                .filter(|value| value.is_finite() && *value > transition)
                .unwrap_or(transition * 2.0);
            if let (Some(low_q), Some(high_q)) = (low_max_q, high_max_q) {
                if high <= transition {
                    upper = upper.min(low_q);
                } else if high >= blend_end {
                    upper = upper.min(high_q);
                } else {
                    let t = (high / transition).log2() / (blend_end / transition).log2();
                    let t = t.clamp(0.0, 1.0);
                    // Smoothstep avoids a slope discontinuity at the modal /
                    // upper-band boundary while remaining monotone.
                    let t = t * t * (3.0 - 2.0 * t);
                    upper = upper.min(low_q + (high_q - low_q) * t);
                }
            } else if high <= transition {
                if let Some(low_q) = low_max_q {
                    upper = upper.min(low_q);
                }
            } else if let Some(high_q) = high_max_q {
                upper = upper.min(high_q);
            }
        }
        if let Some(start) = policy
            .high_start_hz
            .filter(|value| value.is_finite() && *value > 0.0)
            && high >= start
            && let Some(high_max_q) = policy
                .high_max_q
                .filter(|value| value.is_finite() && *value > 0.0)
        {
            upper = upper.min(high_max_q);
        }
    }
    upper.max(params.min_q.max(0.1))
}

/// Build an initial guess vector for each filter.
pub fn initial_guess(params: &OptimParams, lower_bounds: &[f64], upper_bounds: &[f64]) -> Vec<f64> {
    let model = params.peq_model;
    let ppf = crate::param_utils::params_per_filter(model);
    let mut x = vec![];

    for i in 0..params.num_filters {
        let group = model.initial_guess_filter(
            i,
            params.num_filters,
            &lower_bounds[i * ppf..(i + 1) * ppf],
            &upper_bounds[i * ppf..(i + 1) * ppf],
            params.min_db,
            params.max_freq,
        );
        x.extend_from_slice(&group);
    }
    x
}
