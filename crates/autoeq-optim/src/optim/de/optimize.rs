use super::super::ObjectiveData;
use super::super::compute_ceiling_violation_into;
use super::super::constraint_envelope::{
    OwnedConstraintSpec, constrain_candidate, project_gains_onto_envelopes,
};
use super::super::types::OptimProgressCallback;
use super::create::create_de_callback;
use super::create::create_de_objective;
use super::helpers::process_de_results;
use super::helpers::register_de_constraint;
use super::types::setup_de_common;
use crate::constraints::{
    CeilingConstraintData, MinGainConstraintData, SpacingConstraintData, constraint_min_gain,
    constraint_spacing,
};
use crate::de::init_sobol::init_halton;
use crate::de::{
    CallbackAction, DECheckpoint, DEConfigBuilder, DEIntermediate, DifferentialEvolution, Init,
    Mutation, ParallelConfig, Strategy, differential_evolution,
};
use crate::initial_guess::{SmartInitConfig, create_smart_initial_guesses};
use crate::x2peq::x2spl;
use ndarray::Array1;

/// AutoEQ DE result together with same-invocation completion counters.
pub type AutoeqDeCompletionResult = (Result<(String, f64), (String, f64)>, Option<DECompletion>);

/// Persistence callback used by exact DE continuation.
pub type DECheckpointSaveCallback =
    Box<dyn FnMut(&DECheckpoint) -> std::result::Result<(), String> + Send>;

/// Completion facts from the same DE report that produced the selected vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DECompletion {
    pub success: bool,
    pub message: String,
    pub generations: usize,
    pub generation_limit: usize,
    pub evaluations: usize,
    /// Typed stop reason from the solver report.
    pub termination: crate::de::DETermination,
    /// Seed candidates placed in the initial population.
    pub initial_seed_count: usize,
}

/// Exact continuation inputs and generation-barrier persistence callback.
pub struct DEExactContinuation {
    /// Previously saved DE state; None starts a new exact-checkpointed run.
    pub checkpoint: Option<DECheckpoint>,
    /// Caller identity for the objective and opaque callback semantics.
    pub run_identity: String,
    /// Saves each complete barrier state; errors stop optimization.
    pub save_callback: DECheckpointSaveCallback,
}

impl std::fmt::Debug for DEExactContinuation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DEExactContinuation")
            .field("checkpoint", &self.checkpoint)
            .field("run_identity", &self.run_identity)
            .field("save_callback", &"<generation-barrier callback>")
            .finish()
    }
}

/// Optimize filter parameters using AutoEQ custom algorithms
pub fn optimize_filters_autoeq(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    autoeq_name: &str,
    params: &crate::OptimParams,
) -> crate::optim::OptimizerOutcome {
    // Create the callback with all the logging and user feedback
    let callback = create_de_callback("autoeq::DE", params.quiet);

    // Delegate to the callback-based version
    optimize_filters_autoeq_with_callback(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        autoeq_name,
        params,
        callback,
    )
}

/// Run the ordinary AutoEQ DE path while retaining the solver's typed stop
/// and actual evaluation counters for production evidence.
pub fn optimize_filters_autoeq_with_completion(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    autoeq_name: &str,
    params: &crate::OptimParams,
) -> AutoeqDeCompletionResult {
    let callback = create_de_callback("autoeq::DE", params.quiet);
    let initial_guess =
        validated_warm_start_candidate(x, lower_bounds, upper_bounds, &objective_data, params).ok();
    let mut completion = None;
    let result = optimize_filters_autoeq_with_callback_and_initial_and_exact(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        autoeq_name,
        params,
        initial_guess.as_deref(),
        callback,
        None,
        Some(&mut completion),
    );
    (result, completion)
}

/// AutoEQ DE optimization with external progress callback
pub fn optimize_filters_autoeq_with_callback(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    autoeq_name: &str,
    params: &crate::OptimParams,
    callback: Box<dyn FnMut(&DEIntermediate) -> CallbackAction + Send>,
) -> crate::optim::OptimizerOutcome {
    optimize_filters_autoeq_with_callback_and_completion(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        autoeq_name,
        params,
        callback,
    )
    .0
}

/// Retain native DE completion while reporting external iteration progress.
pub(crate) fn optimize_filters_autoeq_with_callback_and_completion(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    autoeq_name: &str,
    params: &crate::OptimParams,
    callback: Box<dyn FnMut(&DEIntermediate) -> CallbackAction + Send>,
) -> AutoeqDeCompletionResult {
    let initial_guess =
        validated_warm_start_candidate(x, lower_bounds, upper_bounds, &objective_data, params).ok();
    let mut completion = None;
    let result = optimize_filters_autoeq_with_callback_and_initial_and_exact(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        autoeq_name,
        params,
        initial_guess.as_deref(),
        callback,
        None,
        Some(&mut completion),
    );
    (result, completion)
}

/// AutoEQ DE optimization whose first individual is an explicit candidate
/// when one is supplied. The remaining population is initialized normally.
#[expect(
    clippy::too_many_arguments,
    reason = "the explicit DE inputs keep bounds, objective, candidate, parameters, and callback visible"
)]
pub fn optimize_filters_autoeq_with_callback_and_initial(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    _autoeq_name: &str,
    params: &crate::OptimParams,
    initial_candidate: Option<&[f64]>,
    callback: Box<dyn FnMut(&DEIntermediate) -> CallbackAction + Send>,
) -> crate::optim::OptimizerOutcome {
    optimize_filters_autoeq_with_callback_and_initial_and_exact(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        _autoeq_name,
        params,
        initial_candidate,
        callback,
        None,
        None,
    )
}

/// AutoEQ DE optimization with safe-barrier exact-state persistence.
///
/// This mode is deliberately separate from candidate warm starts. It always
/// uses a deterministic seed and validates the state against the full DE
/// configuration before any objective evaluation.
///
/// # Errors
///
/// Returns an error tuple when bounds, configuration, or the saved checkpoint
/// are invalid, the exact run identity differs, or checkpoint persistence
/// fails. The error value is set to positive infinity.
#[expect(
    clippy::too_many_arguments,
    reason = "the explicit optimizer inputs and exact-continuation control stay visible at the production boundary"
)]
pub fn optimize_filters_autoeq_with_exact_checkpoint(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    autoeq_name: &str,
    params: &crate::OptimParams,
    callback: Box<dyn FnMut(&DEIntermediate) -> CallbackAction + Send>,
    continuation: DEExactContinuation,
) -> crate::optim::OptimizerOutcome {
    optimize_filters_autoeq_with_callback_and_initial_and_exact(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        autoeq_name,
        params,
        None,
        callback,
        Some(continuation),
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the legacy typed callback plus optional initial candidate are preserved while exact state is additive"
)]
fn optimize_filters_autoeq_with_callback_and_initial_and_exact(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    _autoeq_name: &str,
    params: &crate::OptimParams,
    initial_candidate: Option<&[f64]>,
    mut callback: Box<dyn FnMut(&DEIntermediate) -> CallbackAction + Send>,
    mut exact: Option<DEExactContinuation>,
    report_summary: Option<&mut Option<DECompletion>>,
) -> Result<(String, f64), (String, f64)> {
    if x.is_empty() || x.len() != lower_bounds.len() || x.len() != upper_bounds.len() {
        return Err((
            format!(
                "parameter vector has {} parameters; lower/upper bounds have {}/{}",
                x.len(),
                lower_bounds.len(),
                upper_bounds.len()
            ),
            f64::INFINITY,
        ));
    }
    let explicit_initial_candidate = if let Some(candidate) = initial_candidate {
        if candidate.is_empty()
            || candidate.len() != x.len()
            || candidate.len() != lower_bounds.len()
            || candidate.len() != upper_bounds.len()
        {
            return Err((
                format!(
                    "warm-start candidate has {} parameters; x/lower/upper dimensions are {}/{}/{}",
                    candidate.len(),
                    x.len(),
                    lower_bounds.len(),
                    upper_bounds.len()
                ),
                f64::INFINITY,
            ));
        }
        for (index, (&value, (&lower, &upper))) in candidate
            .iter()
            .zip(lower_bounds.iter().zip(upper_bounds))
            .enumerate()
        {
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err((
                    format!(
                        "warm-start bounds at parameter {index} are invalid: [{lower}, {upper}]"
                    ),
                    f64::INFINITY,
                ));
            }
            if !value.is_finite() {
                return Err((
                    format!("warm-start candidate parameter {index} is not finite"),
                    f64::INFINITY,
                ));
            }
            if value < lower || value > upper {
                return Err((
                    format!(
                        "warm-start candidate parameter {index}={value} is outside bounds [{lower}, {upper}]"
                    ),
                    f64::INFINITY,
                ));
            }
        }
        Some(
            validated_warm_start_candidate(
                candidate,
                lower_bounds,
                upper_bounds,
                &objective_data,
                params,
            )
            .map_err(|reason| (reason, f64::INFINITY))?,
        )
    } else {
        None
    };

    // Extract parameters from args
    let maxeval = params.maxeval;
    // Ordinary-path budget preflight: shrink the population to the
    // largest complete search unit the budget affords, or refuse
    // explicitly — never silently overspend via a forced generation.
    // Exact resumed checkpoints retain their persisted schedule.
    let population = if exact.is_some() {
        params.population
    } else {
        match super::helpers::affordable_population(
            lower_bounds,
            upper_bounds,
            params.population,
            maxeval,
        ) {
            Some(affordable) => {
                if affordable != params.population && !params.quiet {
                    log::warn!(
                        "DE maxeval={maxeval} cannot afford population {}; using {affordable}",
                        params.population
                    );
                }
                affordable
            }
            None => {
                return Err((
                    format!(
                        "autoeq:de requires at least {} objective evaluations for one complete search unit; requested budget is {}",
                        super::helpers::minimum_complete_unit(lower_bounds, upper_bounds),
                        maxeval
                    ),
                    f64::INFINITY,
                ));
            }
        }
    };

    // Reuse same setup as standard AutoEQ DE
    let setup = setup_de_common(
        lower_bounds,
        upper_bounds,
        objective_data.clone(),
        population,
        maxeval,
        params.quiet,
    );
    let base_objective_fn = create_de_objective(setup.penalty_data.clone());

    // Create smart initialization based on frequency response analysis
    // Skip for drivers-flat loss as it uses a different parameter layout
    let smart_guesses = if matches!(
        setup.penalty_data.loss_type,
        crate::LossType::DriversFlat | crate::LossType::MultiSubFlat
    ) {
        Vec::new()
    } else {
        let params_per_filter = crate::param_utils::params_per_filter(params.peq_model);
        let num_filters = x.len() / params_per_filter;
        // If the caller (typically roomeq's `prepare_single_channel_eq`)
        // already detected high-quality room-mode problems via SSIR /
        // decomposed correction, feed them into the smart-guess
        // generator instead of letting it run its own cruder
        // find_peaks over the smoothed deviation. Empty list → fall
        // back to the legacy auto-detection.
        let pre_detected_problems = setup.penalty_data.detected_problems.clone();
        if !pre_detected_problems.is_empty() && !params.quiet {
            log::debug!(
                "🎯 Seeding smart initial guesses with {} pre-detected problem(s) from upstream analysis",
                pre_detected_problems.len()
            );
        }
        let smart_config = SmartInitConfig {
            seed: params.seed, // Pass seed for deterministic initialization
            pre_detected_problems,
            // Generate only what the seeding pool can keep.
            num_guesses: params.de_seed_quota.clamp(1, 5),
            ..SmartInitConfig::default()
        };

        // Use the deviation curve (target - measurement) to identify problems.
        // Positive deviation = needs boost, negative = needs cut.
        let target_response = &setup.penalty_data.deviation;
        let freq_grid = &setup.penalty_data.freqs;

        if !params.quiet {
            log::debug!(
                "🧠 Generating smart initial guesses based on frequency response analysis..."
            );
        }
        let guesses = create_smart_initial_guesses(
            target_response,
            freq_grid,
            num_filters,
            &setup.bounds,
            &smart_config,
            params.peq_model,
        );

        if !params.quiet {
            log::debug!("📊 Generated {} smart initial guesses", guesses.len());
        }
        // O1: project seeds onto the configured per-filter gain envelopes.
        // Deterministic post-processing that consumes no RNG; bit-identical
        // without envelopes.
        guesses
            .into_iter()
            .map(|guess| {
                project_gains_onto_envelopes(
                    &guess,
                    params.peq_model,
                    setup.penalty_data.loss_type,
                    setup.penalty_data.max_boost_envelope.as_deref(),
                    setup.penalty_data.min_cut_envelope.as_deref(),
                )
                .0
            })
            .collect()
    };

    // Generate only the Halton candidates the seeding pool can keep;
    // the solver fills the remaining population with its own Latin
    // hypercube background. When an explicit warm start is supplied alongside
    // SmartInit candidates, ensure at least 2 seed slots so SmartInit diversity
    // is never evicted by `de_seed_quota == 1`.
    let seed_quota = if explicit_initial_candidate.is_some() && !smart_guesses.is_empty() {
        params.de_seed_quota.max(2)
    } else {
        params.de_seed_quota.max(1)
    };
    let halton_samples = init_halton(x.len(), seed_quota, &setup.bounds);

    if !params.quiet {
        log::debug!("🎯 Generated {} Halton samples", halton_samples.len());
    }

    // Diverse seed pool: explicit warm start first, then greedy
    // max-min selection over smart + Halton candidates. The pool head
    // is x0; the full pool is injected into the initial population
    // via the solver's seed_candidates.
    let mut seed_pool = select_diverse_seeds(
        explicit_initial_candidate.as_deref(),
        &smart_guesses,
        &halton_samples,
        seed_quota,
        &setup.bounds,
    );
    if explicit_initial_candidate.is_some()
        && !smart_guesses.is_empty()
        && seed_pool.len() >= 2
        && !seed_pool
            .iter()
            .any(|candidate| smart_guesses.contains(candidate))
        && let Some(smart) = smart_guesses
            .iter()
            .find(|candidate| !seed_pool.contains(candidate))
    {
        let last = seed_pool.len() - 1;
        seed_pool[last] = smart.clone();
    }
    let best_initial_guess = seed_pool
        .first()
        .map(|candidate| Array1::from(candidate.clone()))
        .unwrap_or_else(|| Array1::from(x.to_vec()));

    if !params.quiet {
        log::debug!(
            "🚀 Seeded DE with {} diverse candidate(s); head used as x0",
            seed_pool.len()
        );
    }

    // Parse strategy from CLI args
    use std::str::FromStr;
    let strategy = Strategy::from_str(&params.strategy).unwrap_or_else(|_| {
        if !params.quiet {
            log::debug!(
                "⚠️ Warning: Invalid strategy '{}', falling back to CurrentToBest1Bin",
                params.strategy
            );
        }
        Strategy::CurrentToBest1Bin
    });

    let mut lshade = crate::de::LShadeConfig::default();
    if matches!(strategy, Strategy::LShadeBin | Strategy::LShadeExp) {
        let free_dimensions = super::helpers::count_free_dimensions(lower_bounds, upper_bounds);
        let minimum_population = (4 * free_dimensions).max(10);
        let minimum_evaluations = 2 * minimum_population + 1;
        if maxeval < minimum_evaluations {
            return Err((
                format!(
                    "autoeq:de requires at least {minimum_evaluations} objective evaluations for one complete L-SHADE search unit; requested budget is {maxeval}"
                ),
                f64::INFINITY,
            ));
        }
        // Preserve the native population schedule whenever its initial unit fits.
        // The independent native cap stops later unaffordable generations.
        lshade.np_init = lshade.np_init.min((maxeval - 1) / 2 / free_dimensions);
    }

    // Set up adaptive configuration if using adaptive strategies
    let adaptive_config = if matches!(strategy, Strategy::AdaptiveBin | Strategy::AdaptiveExp) {
        Some(crate::de::AdaptiveConfig {
            adaptive_mutation: true,
            wls_enabled: false,                    // Disable WLS for stability
            w_max: 0.8,                            // Reduce max weight for more stability
            w_min: 0.2,                            // Increase min weight for more stability
            w_f: params.adaptive_weight_f * 0.5,   // Make adaptation even more conservative
            w_cr: params.adaptive_weight_cr * 0.5, // Make adaptation even more conservative
            f_m: 0.6,                              // Start with slightly higher F
            cr_m: 0.5,                             // Start with slightly lower CR
            wls_prob: 0.0,                         // Completely disable WLS
            wls_scale: 0.0,                        // Completely disable WLS
        })
    } else {
        None
    };

    // Adjust tolerance for adaptive strategies (they need much more relaxed convergence).
    // High-precision reference budgets skip the relaxation so the run
    // honors the requested tolerances verbatim.
    let high_precision = params.search_budget.as_ref().is_some_and(|resolved| {
        resolved.policy.precision
            == autoeq_core::optim_types::SearchPrecision::HighPrecisionReference
    });
    let (tolerance, atolerance) =
        if matches!(strategy, Strategy::AdaptiveBin | Strategy::AdaptiveExp) && !high_precision {
            // Use much more relaxed tolerances for adaptive strategies - they converge differently
            (params.tolerance * 10.0, params.atolerance * 10.0)
        } else {
            (params.tolerance, params.atolerance)
        };

    // Use constraint helpers for nonlinear constraints
    let mut config_builder = DEConfigBuilder::new()
        .maxiter(setup.max_iter)
        .maxeval(maxeval)
        .lshade(lshade)
        // Speaker-score searches can have a narrow population-fitness spread
        // before the scored preference has improved. Use the existing
        // generation/evaluation cap before accepting population convergence.
        .min_convergence_iter(
            // An explicit plateau window replaces the blanket
            // speaker-score floor: convergence may be accepted once the
            // window of generations has elapsed. Without one, today's
            // behavior is preserved exactly.
            if params.plateau_window.is_some() {
                0
            } else if setup.penalty_data.loss_type == crate::LossType::SpeakerScore {
                setup.max_iter
            } else {
                0
            },
        )
        .popsize(setup.pop_multiplier)
        .tol(tolerance)
        .atol(atolerance)
        .strategy(strategy)
        .mutation(Mutation::Range { min: 0.4, max: 1.2 })
        .recombination(params.recombination)
        .init(Init::LatinHypercube) // Use Latin Hypercube sampling for population
        .x0(best_initial_guess) // Use smart guess as initial best individual
        .disp(false)
        .callback(Box::new(move |intermediate| callback(intermediate)));

    // Unspecified never means nondeterministic: unseeded runs use the shared
    // default seed instead of OS entropy.
    let seed_value = params.seed.unwrap_or(crate::DEFAULT_SEED);
    config_builder = config_builder.seed(seed_value);
    if !params.quiet {
        log::debug!("🎲 Using deterministic seed: {}", seed_value);
    }

    // Seeded-population injection (fresh runs only; the solver
    // ignores seeds on exact resume): the full diverse pool enters
    // the initial population, x0 keeps its existing scored slot.
    if exact.is_none() && !seed_pool.is_empty() {
        config_builder = config_builder.seed_candidates(
            seed_pool
                .iter()
                .map(|candidate| Array1::from(candidate.clone()))
                .collect(),
        );
    }
    if let Some(window) = params.plateau_window {
        config_builder = config_builder.plateau_generations(window);
    }

    // Add adaptive configuration if present
    if let Some(adaptive_cfg) = adaptive_config {
        config_builder = config_builder.adaptive(adaptive_cfg);
    }

    // Configure parallel evaluation
    let parallel_config = ParallelConfig {
        enabled: !params.no_parallel,
        num_threads: if params.parallel_threads == 0 {
            None // Use all available cores
        } else {
            Some(params.parallel_threads)
        },
    };
    config_builder = config_builder.parallel(parallel_config);

    if !params.no_parallel && !params.quiet {
        log::debug!(
            "🚄 Parallel evaluation enabled with {} threads",
            if params.parallel_threads.eq(&0) {
                "all available".to_string()
            } else {
                params.parallel_threads.to_string()
            }
        );
    }

    // Add native nonlinear constraints
    let mut config = config_builder
        .build()
        .map_err(|e| (format!("DE config build failed: {:?}", e), f64::INFINITY))?;

    // Register nonlinear PEQ constraints only for PEQ-parameterized losses;
    // DriversFlat and MultiSubFlat encode gains/delays/crossovers, not (freq, Q, gain) triplets.
    if crate::loss::is_peq_layout_loss(setup.penalty_data.loss_type) {
        if setup.penalty_data.max_db > 0.0 {
            fn constraint_ceiling_cached(
                x: &[f64],
                _grad: Option<&mut [f64]>,
                data: &CeilingConstraintData,
            ) -> f64 {
                compute_ceiling_violation_into(
                    &data.freqs,
                    x,
                    data.srate,
                    data.peq_model,
                    data.max_db,
                )
            }
            register_de_constraint(
                &mut config,
                constraint_ceiling_cached,
                CeilingConstraintData {
                    freqs: setup.penalty_data.freqs.clone(),
                    srate: setup.penalty_data.srate,
                    max_db: setup.penalty_data.max_db,
                    peq_model: setup.penalty_data.peq_model,
                },
            );
        }

        if setup.penalty_data.min_db > 0.0 {
            register_de_constraint(
                &mut config,
                constraint_min_gain,
                MinGainConstraintData {
                    min_db: setup.penalty_data.min_db,
                    peq_model: setup.penalty_data.peq_model,
                },
            );
        }

        if setup.penalty_data.min_spacing_oct > 0.0 {
            register_de_constraint(
                &mut config,
                constraint_spacing,
                SpacingConstraintData {
                    min_spacing_oct: setup.penalty_data.min_spacing_oct,
                    peq_model: setup.penalty_data.peq_model,
                },
            );
        }
    }

    if exact.is_some() && explicit_initial_candidate.is_some() {
        return Err((
            "exact DE continuation cannot be combined with a warm-start candidate".to_owned(),
            f64::INFINITY,
        ));
    }
    let result = if let Some(continuation) = exact.as_mut() {
        let lower = Array1::from_iter(setup.bounds.iter().map(|(lower, _)| *lower));
        let upper = Array1::from_iter(setup.bounds.iter().map(|(_, upper)| *upper));
        let mut solver = DifferentialEvolution::new(&base_objective_fn, lower, upper)
            .map_err(|error| (format!("DE initialization failed: {error}"), f64::INFINITY))?;
        *solver.config_mut() = config;
        solver.solve_with_checkpoint(
            continuation.checkpoint.as_ref(),
            &continuation.run_identity,
            Some(&mut *continuation.save_callback),
        )
    } else {
        differential_evolution(&base_objective_fn, &setup.bounds, config)
    }
    .map_err(|error| (format!("DE optimization failed: {error:?}"), f64::INFINITY))?;
    if let Some(summary) = report_summary {
        *summary = Some(DECompletion {
            success: result.success,
            message: result.message.clone(),
            generations: result.nit,
            generation_limit: setup.max_iter,
            evaluations: result.nfev,
            termination: result.termination,
            initial_seed_count: result.initial_seed_count,
        });
    }
    process_de_results(x, result, "AutoDE")
}

fn validated_warm_start_candidate(
    candidate: &[f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: &ObjectiveData,
    params: &crate::OptimParams,
) -> Result<Vec<f64>, String> {
    if candidate.is_empty()
        || candidate.len() != lower_bounds.len()
        || candidate.len() != upper_bounds.len()
    {
        return Err(format!(
            "warm-start candidate has {} parameters; lower/upper dimensions are {}/{}",
            candidate.len(),
            lower_bounds.len(),
            upper_bounds.len()
        ));
    }
    for (index, (&value, (&lower, &upper))) in candidate
        .iter()
        .zip(lower_bounds.iter().zip(upper_bounds))
        .enumerate()
    {
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(format!(
                "warm-start bounds at parameter {index} are invalid: [{lower}, {upper}]"
            ));
        }
        if !value.is_finite() {
            return Err(format!(
                "warm-start candidate parameter {index} is not finite"
            ));
        }
        if value < lower || value > upper {
            return Err(format!(
                "warm-start candidate parameter {index}={value} is outside bounds [{lower}, {upper}]"
            ));
        }
    }
    let constraint_spec = OwnedConstraintSpec::from_params(params)
        .map_err(|reason| format!("current warm-start constraint spec is invalid: {reason}"))?;
    let constrained = constrain_candidate(
        "de-warm-start",
        candidate,
        objective_data,
        &constraint_spec.as_spec(),
    )
    .map_err(|reason| format!("warm-start candidate fails current constraint checks: {reason}"))?;
    if !constrained.feasible {
        return Err(
            "warm-start candidate fails current constraint checks: composite gain envelope breached"
                .to_owned(),
        );
    }
    for (index, (&value, (&lower, &upper))) in constrained
        .params
        .iter()
        .zip(lower_bounds.iter().zip(upper_bounds))
        .enumerate()
    {
        if !value.is_finite() || value < lower || value > upper {
            return Err(format!(
                "finalized warm-start parameter {index}={value} is outside bounds [{lower}, {upper}]"
            ));
        }
    }
    Ok(constrained.params)
}

/// Select up to `quota` seed candidates: the explicit warm start first
/// (when present), then greedy max-min diversification over the smart
/// and Halton pools in bound-normalized parameter space. Exact
/// duplicates collapse. With quota 1 the head preserves the legacy
/// precedence (explicit, else first smart guess, else first Halton
/// sample).
fn select_diverse_seeds(
    explicit_candidate: Option<&[f64]>,
    smart_guesses: &[Vec<f64>],
    halton_samples: &[Vec<f64>],
    quota: usize,
    bounds: &[(f64, f64)],
) -> Vec<Vec<f64>> {
    if quota == 0 {
        return Vec::new();
    }
    let mut pool: Vec<Vec<f64>> = Vec::new();
    let push_unique = |pool: &mut Vec<Vec<f64>>, candidate: &[f64]| {
        if !pool.iter().any(|kept| kept.as_slice() == candidate) {
            pool.push(candidate.to_vec());
        }
    };
    if let Some(candidate) = explicit_candidate {
        push_unique(&mut pool, candidate);
    }
    let mut rest: Vec<&Vec<f64>> = smart_guesses.iter().chain(halton_samples).collect();
    if pool.is_empty()
        && let Some(first) = rest.first()
    {
        pool.push((*first).clone());
        rest.remove(0);
    }
    let spans: Vec<f64> = bounds
        .iter()
        .map(|(lo, hi)| {
            let span = hi - lo;
            if span.is_finite() && span > 0.0 {
                span
            } else {
                1.0
            }
        })
        .collect();
    let distance = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b.iter())
            .zip(spans.iter().chain(std::iter::repeat(&1.0)))
            .map(|((av, bv), span)| {
                let d = (av - bv) / span;
                d * d
            })
            .sum::<f64>()
            .sqrt()
    };
    while pool.len() < quota && !rest.is_empty() {
        let mut best_index = 0;
        let mut best_distance = f64::NEG_INFINITY;
        for (index, candidate) in rest.iter().enumerate() {
            if pool
                .iter()
                .any(|kept| kept.as_slice() == candidate.as_slice())
            {
                continue;
            }
            let nearest = pool
                .iter()
                .map(|kept| distance(candidate, kept))
                .fold(f64::INFINITY, f64::min);
            if nearest > best_distance {
                best_distance = nearest;
                best_index = index;
            }
        }
        if best_distance == f64::NEG_INFINITY {
            break;
        }
        let chosen = rest.remove(best_index).clone();
        push_unique(&mut pool, &chosen);
    }
    pool.truncate(quota);
    pool
}

pub(super) fn epa_progress_input_spl(
    objective_data: &ObjectiveData,
    epa_freqs: &Array1<f64>,
) -> Option<Vec<f64>> {
    objective_data.input_curve.as_ref().map(|curve| {
        let aligned = if curve.freq.len() == epa_freqs.len()
            && curve
                .freq
                .iter()
                .zip(epa_freqs.iter())
                .all(|(left, right)| (left - right).abs() <= 1.0e-9 * left.abs().max(1.0))
        {
            curve.clone()
        } else {
            autoeq_core::interpolate_log_space(epa_freqs, curve)
        };
        aligned.spl.to_vec()
    })
}

/// Run the AutoEQ DE backend with an EPA-aware per-iteration callback.
///
/// EPA preference is recomputed every [`EPA_INTERVAL`] generations from the
/// current best parameter vector. This matches the previous behaviour in
/// `optimize_filters_with_callback`'s `AlgorithmCategory::AutoEQ` arm.
pub(crate) fn run_autoeq_de_with_epa_callback(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective_data: ObjectiveData,
    params: &crate::OptimParams,
    autoeq_name: &str,
    mut callback: OptimProgressCallback,
) -> AutoeqDeCompletionResult {
    const EPA_INTERVAL: usize = 10;

    let epa_config = objective_data.epa_config.clone();
    let epa_freqs =
        ndarray::Array1::from(objective_data.freqs.iter().copied().collect::<Vec<f64>>());
    let epa_normalized = epa_progress_input_spl(&objective_data, &epa_freqs);
    let epa_srate = objective_data.srate;
    let epa_model = objective_data.peq_model;
    let mut epa_gen_counter: usize = 0;

    let de_cb: Box<dyn FnMut(&crate::de::DEIntermediate) -> crate::de::CallbackAction + Send> =
        Box::new(move |intermediate| {
            epa_gen_counter += 1;
            let epa = if epa_gen_counter.is_multiple_of(EPA_INTERVAL) {
                epa_normalized.as_ref().and_then(|epa_normalized| {
                    let x_slice = intermediate.x.as_slice()?;
                    let freqs_slice = epa_freqs.as_slice()?;
                    let peq_spl = x2spl(&epa_freqs, x_slice, epa_srate, epa_model);
                    let corrected: Vec<f64> = epa_normalized
                        .iter()
                        .zip(peq_spl.iter())
                        .map(|(&n, &spl)| n + spl)
                        .collect();
                    let cfg = epa_config.clone().unwrap_or_default();
                    let score = crate::loss::epa::score::compute_epa_normalized(
                        freqs_slice,
                        &corrected,
                        &cfg,
                    );
                    Some(score.preference)
                })
            } else {
                None
            };
            callback(intermediate.iter, intermediate.fun, epa)
        });
    optimize_filters_autoeq_with_callback_and_completion(
        x,
        lower_bounds,
        upper_bounds,
        objective_data,
        autoeq_name,
        params,
        de_cb,
    )
}

#[cfg(test)]
mod warm_start_initialization_tests {
    use super::select_diverse_seeds;

    #[test]
    fn diverse_seed_selection_precedence_dedup_and_quota() {
        let bounds = vec![(0.0, 1.0), (0.0, 1.0)];
        let explicit = [0.0, 0.0];
        let smart = vec![vec![0.0, 0.0], vec![0.1, 0.1], vec![1.0, 1.0]];
        let halton = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let pool = select_diverse_seeds(Some(&explicit), &smart, &halton, 3, &bounds);
        assert_eq!(pool.len(), 3);
        assert_eq!(pool[0], explicit, "warm start stays first");
        // Duplicate of the explicit candidate collapses; farthest point next.
        assert_eq!(pool[1], vec![1.0, 1.0]);
        assert_eq!(
            pool.iter().filter(|c| c.as_slice() == explicit).count(),
            1,
            "exact duplicates collapse"
        );
        // Quota 1 preserves legacy precedence without an explicit candidate.
        let single = select_diverse_seeds(None, &smart, &halton, 1, &bounds);
        assert_eq!(single, vec![smart[0].clone()]);
        assert!(select_diverse_seeds(None, &[], &[], 4, &bounds).is_empty());
    }
}
