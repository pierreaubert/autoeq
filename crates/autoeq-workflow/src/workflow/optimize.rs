use super::build::build_target_curve;
use super::helpers::interpolate_cea2034_data;
use super::types::DriverOptimizationResult;
use super::types::HeadphoneOptResult;
use super::types::SpeakerOptResult;
use super::types::compute_visualization_curves;
use crate::Curve;
use crate::iir::Biquad;
pub use crate::optim::setup::*;
use crate::read;
use crate::workflow::resume::{
    OptimizerState, WarmStartIdentity, load_optimizer_state, save_optimizer_state,
};
use crate::x2peq;
use autoeq_measurements::{MeasurementOrigin, MeasurementRecord};
use autoeq_optim::create_driver_optimization_params as create_driver_optimization_args;
use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
pub use types::DriverOptimizationTiming;
pub use types::PreparedMultisubObjective;
pub use types::prepare_multisub_objective;

#[path = "optimize/helpers.rs"]
mod helpers;
#[path = "optimize/types.rs"]
mod types;
#[path = "optimize/workflow.rs"]
mod workflow;

use helpers::candidate_within_bounds;
use helpers::validate_workflow_sample_rate;
use helpers::with_driver_smoothness;
use types::BestCheckpoint;
use types::CheckpointIdentity;
use types::CheckpointProgressContext;
use types::SharedBestCheckpoint;
use types::checkpoint_progress_callback;
use workflow::workflow_config_identity;
use workflow::workflow_lineage;

/// Run complete speaker optimization from spinorama data
///
/// # Arguments
/// * `speaker` - Speaker name
/// * `version` - Version (e.g., "asr")
/// * `measurement` - Measurement type (e.g., "CEA2034")
/// * `args` - Optimization arguments (use `Args::speaker_defaults()` as base)
/// * `progress_config` - Optional progress callback configuration
/// * `progress_callback` - Optional progress callback
///
/// # Returns
/// Complete optimization result with all curves
pub async fn optimize_speaker<F>(
    input: &crate::workflow::InputConfig,
    params: &crate::OptimParams,
    progress_config: Option<ProgressCallbackConfig>,
    progress_callback: Option<F>,
) -> Result<SpeakerOptResult, Box<dyn Error>>
where
    F: FnMut(&ProgressUpdate) -> crate::de::CallbackAction + Send + 'static,
{
    optimize_speaker_with_grid(
        input,
        params,
        &crate::workflow::VisualizationGridConfig::default(),
        progress_config,
        progress_callback,
    )
    .await
}

/// Run speaker optimization with an explicit normalization/report grid.
pub async fn optimize_speaker_with_grid<F>(
    input: &crate::workflow::InputConfig,
    params: &crate::OptimParams,
    visualization_grid: &crate::workflow::VisualizationGridConfig,
    progress_config: Option<ProgressCallbackConfig>,
    progress_callback: Option<F>,
) -> Result<SpeakerOptResult, Box<dyn Error>>
where
    F: FnMut(&ProgressUpdate) -> crate::de::CallbackAction + Send + 'static,
{
    optimize_speaker_with_checkpoint(
        input,
        params,
        visualization_grid,
        None,
        None,
        progress_config,
        progress_callback,
    )
    .await
}

/// Optimize a speaker with optional validated warm-start loading and checkpoint saving.
///
/// A loaded checkpoint seeds a fresh optimizer run. It does not restore
/// optimizer population, adaptation state, or random-stream state.
///
/// # Errors
///
/// Returns an error when a requested checkpoint is missing, incompatible, or
/// cannot be saved.
pub async fn optimize_speaker_with_checkpoint<F>(
    input: &crate::workflow::InputConfig,
    params: &crate::OptimParams,
    visualization_grid: &crate::workflow::VisualizationGridConfig,
    resume_path: Option<&Path>,
    checkpoint_path: Option<&Path>,
    progress_config: Option<ProgressCallbackConfig>,
    progress_callback: Option<F>,
) -> Result<SpeakerOptResult, Box<dyn Error>>
where
    F: FnMut(&ProgressUpdate) -> crate::de::CallbackAction + Send + 'static,
{
    // 1. Load measurement with spin data
    let speaker = input.speaker.as_deref().unwrap_or("");
    let version = input.version.as_deref().unwrap_or("");
    let measurement = input.measurement.as_deref().unwrap_or("");
    let (input_curve, spin_data) =
        read::load_spinorama_with_spin(speaker, version, measurement, &input.curve_name).await?;
    let input_record = MeasurementRecord::from_api(
        input_curve.clone(),
        format!(
            "https://api.spinorama.org/v1/speaker/{speaker}/version/{version}/measurements/{measurement}"
        ),
    )?;

    // 2. Normalize to standard frequency grid
    let standard_freq = visualization_grid.create_frequency_grid(params)?;
    let input_normalized = read::normalize_and_interpolate_response(&standard_freq, &input_curve);

    // 3. Build target curve
    let target_curve = build_target_curve(
        &crate::workflow::TargetConfig {
            target_path: None,
            curve_name: input.curve_name.clone(),
        },
        &standard_freq,
        &input_normalized,
    )?;

    // 4. Create deviation curve
    let deviation_curve = Curve {
        freq: target_curve.freq.clone(),
        spl: &target_curve.spl - &input_normalized.spl,
        phase: None,
        ..Default::default()
    };

    // 5. Setup objective - normalize spin data to same frequency grid using one
    // shared offset anchored to Listening Window (or On Axis fallback) so true
    // inter-curve offsets (LW - SP, LW - ER, PIR, DI) remain intact.
    let spin_map = spin_data
        .as_ref()
        .map(|s| normalize_spin_curves(&standard_freq, &s.curves));
    let (objective_data, _) = setup_objective_data(
        params,
        &input_normalized,
        &target_curve,
        &deviation_curve,
        &spin_map,
    )?;

    let measurement_identity = input_curve.content_hash()?;
    let normalization_hash = input_normalized.content_hash()?;
    let config_identity = workflow_config_identity(
        params,
        &input_curve,
        &input_normalized,
        &target_curve,
        &deviation_curve,
        spin_map.as_ref(),
    )?;
    let algorithm_identity = crate::workflow::resume::canonical_optimizer_identity(&params.algo)
        .map_err(std::io::Error::other)?;
    let (lower_bounds, upper_bounds) = setup_bounds(params);
    let identity = WarmStartIdentity {
        measurement_identity: &measurement_identity,
        config_identity: &config_identity,
        normalization_hash: Some(&normalization_hash),
        sample_rate: params.sample_rate,
        lower_bounds: &lower_bounds,
        upper_bounds: &upper_bounds,
        algorithm: &algorithm_identity,
        algorithm_version: autoeq_optim::optim::OPTIMIZER_IMPLEMENTATION_VERSION,
        budget: params.maxeval,
    };
    let constraint_spec = autoeq_optim::optim::OwnedConstraintSpec::from_params(params)
        .map_err(std::io::Error::other)?;
    let warm_state = match resume_path {
        Some(path) => {
            let state = load_optimizer_state(path)?.ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!(
                        "requested warm-start checkpoint {} does not exist; run once with checkpoint saving enabled",
                        path.display()
                    ),
                )
            })?;
            state
                .check_warm_start_compatible(&identity)
                .map_err(|reason| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("warm-start checkpoint rejected: {reason}"),
                    )
                })?;
            Some(state)
        }
        None => None,
    };
    let warm_candidate = match warm_state.as_ref() {
        Some(state) => {
            let finalized = autoeq_optim::optim::finalize_candidate(
                "warm-start",
                &state.best_params,
                &objective_data,
                &constraint_spec.as_spec(),
            )
            .map_err(|reason| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("warm-start candidate failed current constraint validation: {reason}"),
                )
            })?;
            if !candidate_within_bounds(&finalized.params, &lower_bounds, &upper_bounds) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "warm-start candidate is outside current optimizer bounds after constraint validation",
                )
                .into());
            }
            Some(finalized.params)
        }
        None => None,
    };
    if warm_candidate.is_some() {
        let backend = autoeq_optim::optim::registry::resolve(&params.algo)
            .ok_or_else(|| std::io::Error::other(format!("unknown optimizer: {}", params.algo)))?;
        if !backend.supports_initial_candidate() {
            return Err(std::io::Error::other(format!(
                "warm-start reuse is unsupported for {} because this optimizer path does not use the supplied initial candidate",
                backend.name()
            ))
            .into());
        }
    }

    // 6. Save a feasible starting point before the potentially long run. Every
    // later replacement is conditional on a better feasible loss.
    let checkpoint_path = checkpoint_path.map(Path::to_path_buf);
    let best_checkpoint: SharedBestCheckpoint = Arc::new(Mutex::new(None));
    if let Some(path) = checkpoint_path.as_ref() {
        let starting_candidate = match warm_candidate.as_ref() {
            Some(candidate) => candidate.clone(),
            None => crate::workflow::initial_guess(params, &lower_bounds, &upper_bounds),
        };
        let finalized = autoeq_optim::optim::finalize_candidate(
            "checkpoint-start",
            &starting_candidate,
            &objective_data,
            &constraint_spec.as_spec(),
        )
        .map_err(|reason| {
            std::io::Error::other(format!(
                "cannot checkpoint a feasible starting candidate: {reason}"
            ))
        })?;
        if !candidate_within_bounds(&finalized.params, &lower_bounds, &upper_bounds) {
            return Err(std::io::Error::other(
                "starting checkpoint candidate is outside current optimizer bounds",
            )
            .into());
        }
        let starting_iteration = warm_state
            .as_ref()
            .map(|state| state.iteration.min(params.maxeval))
            .unwrap_or(0);
        let starting_state = OptimizerState::from_candidate(
            &finalized.params,
            finalized.loss,
            starting_iteration,
            params.maxeval,
            false,
            params.seed,
            true,
            &identity,
        );
        save_optimizer_state(&starting_state, path)?;
        *best_checkpoint
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(BestCheckpoint {
            loss: finalized.loss,
        });
    }

    // Checkpoint writes happen before the user callback so a user-requested
    // stop leaves the latest valid candidate on disk.
    let save_progress = checkpoint_path.is_some();
    let use_progress = save_progress || (progress_config.is_some() && progress_callback.is_some());
    let (opt_params, history, optimization_run) = if use_progress {
        let mut config = progress_config.unwrap_or_default();
        config.interval = config.interval.max(1);
        let checkpoint_errors = Arc::new(Mutex::new(None));
        let callback = checkpoint_progress_callback(
            progress_callback,
            CheckpointProgressContext {
                path: checkpoint_path.clone(),
                identity: CheckpointIdentity {
                    measurement_identity: measurement_identity.clone(),
                    config_identity: config_identity.clone(),
                    normalization_hash: normalization_hash.clone(),
                    sample_rate: params.sample_rate,
                    lower_bounds: lower_bounds.clone(),
                    upper_bounds: upper_bounds.clone(),
                    algorithm: algorithm_identity.clone(),
                    algorithm_version: autoeq_optim::optim::OPTIMIZER_IMPLEMENTATION_VERSION
                        .to_owned(),
                    budget: params.maxeval,
                    seed: params.seed,
                },
                objective_data: objective_data.clone(),
                constraint_spec: constraint_spec.clone(),
                errors: Arc::clone(&checkpoint_errors),
                best: Arc::clone(&best_checkpoint),
            },
        );
        let output_result = match warm_candidate.as_deref() {
            Some(candidate) => perform_optimization_with_progress_and_candidate(
                params,
                &objective_data,
                config,
                candidate,
                callback,
            ),
            None => perform_optimization_with_progress(params, &objective_data, config, callback),
        };
        if let Some(error) = checkpoint_errors
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            return Err(std::io::Error::other(error).into());
        }
        let output = output_result?;
        (output.params, output.history, output.optimization_run)
    } else if let Some(candidate) = warm_candidate.as_deref() {
        let output = perform_optimization_with_run_descriptor_and_candidate(
            params,
            &objective_data,
            candidate,
            Box::new(|_| crate::de::CallbackAction::Continue),
        )?;
        (output.parameters, Vec::new(), output.descriptor)
    } else {
        let output = perform_optimization_with_run_descriptor(
            params,
            &objective_data,
            Box::new(|_| crate::de::CallbackAction::Continue),
        )?;
        (output.parameters, Vec::new(), output.descriptor)
    };

    if let Some(path) = checkpoint_path.as_ref() {
        let finalized = autoeq_optim::optim::finalize_candidate(
            "checkpoint-final",
            &opt_params,
            &objective_data,
            &constraint_spec.as_spec(),
        )
        .map_err(|reason| {
            std::io::Error::other(format!(
                "final checkpoint candidate is infeasible: {reason}"
            ))
        })?;
        let final_identity = WarmStartIdentity {
            measurement_identity: &measurement_identity,
            config_identity: &config_identity,
            normalization_hash: Some(&normalization_hash),
            sample_rate: params.sample_rate,
            lower_bounds: &lower_bounds,
            upper_bounds: &upper_bounds,
            algorithm: &algorithm_identity,
            algorithm_version: autoeq_optim::optim::OPTIMIZER_IMPLEMENTATION_VERSION,
            budget: params.maxeval,
        };
        if !candidate_within_bounds(&finalized.params, &lower_bounds, &upper_bounds) {
            return Err(std::io::Error::other(
                "final checkpoint candidate is outside current optimizer bounds",
            )
            .into());
        }
        let final_iteration = history
            .last()
            .map(|(iteration, _)| *iteration)
            .unwrap_or(0)
            .min(params.maxeval);
        let final_is_better = {
            let mut best = best_checkpoint
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if best.as_ref().is_none_or(|best| finalized.loss < best.loss) {
                *best = Some(BestCheckpoint {
                    loss: finalized.loss,
                });
                true
            } else {
                false
            }
        };
        if final_is_better {
            let final_state = OptimizerState::from_candidate(
                &finalized.params,
                finalized.loss,
                final_iteration,
                params.maxeval,
                false,
                params.seed,
                true,
                &final_identity,
            );
            save_optimizer_state(&final_state, path)?;
        }
    }

    // 7. Convert to biquads
    let biquads: Vec<Biquad> = x2peq(&opt_params, params.sample_rate, params.peq_model)
        .into_iter()
        .map(|(_, b)| b)
        .collect();

    // 8. Compute visualization curves
    let frequencies: Vec<f64> = standard_freq.iter().copied().collect();
    let curves =
        compute_visualization_curves(&frequencies, &input_normalized, &target_curve, &biquads)?;
    let corrected_curve = Curve {
        freq: standard_freq.clone(),
        spl: ndarray::Array1::from_vec(curves.corrected_curve.clone()),
        ..Default::default()
    };
    let lineage = workflow_lineage(
        input_record,
        input_normalized.clone(),
        corrected_curve,
        &target_curve,
        &optimization_run,
    )?;

    let initial_loss = history.first().map(|x| x.1).unwrap_or(0.0);
    let final_loss = history.last().map(|x| x.1).unwrap_or(0.0);

    // Interpolate spin_data to standard frequency grid for consistent visualization
    // Note: Does NOT normalize - preserves original dB levels
    let interpolated_spin_data = spin_data.map(|s| interpolate_cea2034_data(&s, &standard_freq));

    Ok(SpeakerOptResult {
        biquads,
        curves,
        spin_data: interpolated_spin_data,
        history,
        initial_loss,
        final_loss,
        optimization_run,
        lineage,
    })
}

/// Run complete headphone optimization from CSV measurement
///
/// # Arguments
/// * `curve_path` - Path to headphone measurement CSV
/// * `target_curve` - Target curve (use bundled Harman curves or custom)
/// * `args` - Optimization arguments (use `Args::headphone_defaults()` as base)
/// * `progress_config` - Optional progress callback configuration
/// * `progress_callback` - Optional progress callback
///
/// # Returns
/// Complete optimization result with all curves
pub fn optimize_headphone<F>(
    curve_path: &PathBuf,
    target_curve: &Curve,
    params: &crate::OptimParams,
    progress_config: Option<ProgressCallbackConfig>,
    progress_callback: Option<F>,
) -> Result<HeadphoneOptResult, Box<dyn Error>>
where
    F: FnMut(&ProgressUpdate) -> crate::de::CallbackAction + Send + 'static,
{
    optimize_headphone_with_grid(
        curve_path,
        target_curve,
        params,
        &crate::workflow::VisualizationGridConfig::default(),
        progress_config,
        progress_callback,
    )
}

/// Run headphone optimization with an explicit normalization/report grid.
pub fn optimize_headphone_with_grid<F>(
    curve_path: &PathBuf,
    target_curve: &Curve,
    params: &crate::OptimParams,
    visualization_grid: &crate::workflow::VisualizationGridConfig,
    progress_config: Option<ProgressCallbackConfig>,
    progress_callback: Option<F>,
) -> Result<HeadphoneOptResult, Box<dyn Error>>
where
    F: FnMut(&ProgressUpdate) -> crate::de::CallbackAction + Send + 'static,
{
    // 1. Load measurement
    let input_record = MeasurementRecord::from_source_path(
        read::read_curve_from_csv(curve_path)?,
        MeasurementOrigin::Csv,
        curve_path,
    )?;
    let input_curve = input_record.curve.clone();

    // 2. Normalize to standard frequency grid
    let standard_freq = visualization_grid.create_frequency_grid(params)?;
    let input_normalized = read::normalize_and_interpolate_response(&standard_freq, &input_curve);
    let target_normalized = read::normalize_and_interpolate_response(&standard_freq, target_curve);

    // 3. Create deviation curve
    let deviation_curve = Curve {
        freq: target_normalized.freq.clone(),
        spl: &target_normalized.spl - &input_normalized.spl,
        phase: None,
        ..Default::default()
    };

    // 4. Setup objective
    let (objective_data, _) = setup_objective_data(
        params,
        &input_normalized,
        &target_normalized,
        &deviation_curve,
        &None,
    )?;

    // 5. Run optimization
    let (opt_params, history, optimization_run) = if let (Some(config), Some(callback)) =
        (progress_config, progress_callback)
    {
        let output = perform_optimization_with_progress(params, &objective_data, config, callback)?;
        (output.params, output.history, output.optimization_run)
    } else {
        let output = perform_optimization_with_run_descriptor(
            params,
            &objective_data,
            Box::new(|_| crate::de::CallbackAction::Continue),
        )?;
        (output.parameters, Vec::new(), output.descriptor)
    };

    // 6. Convert to biquads
    let biquads: Vec<Biquad> = x2peq(&opt_params, params.sample_rate, params.peq_model)
        .into_iter()
        .map(|(_, b)| b)
        .collect();

    // 7. Compute visualization curves
    let frequencies: Vec<f64> = standard_freq.iter().copied().collect();
    let curves = compute_visualization_curves(
        &frequencies,
        &input_normalized,
        &target_normalized,
        &biquads,
    )?;
    let corrected_curve = Curve {
        freq: standard_freq.clone(),
        spl: ndarray::Array1::from_vec(curves.corrected_curve.clone()),
        ..Default::default()
    };
    let lineage = workflow_lineage(
        input_record,
        input_normalized.clone(),
        corrected_curve,
        &target_normalized,
        &optimization_run,
    )?;

    let initial_loss = history.first().map(|x| x.1).unwrap_or(0.0);
    let final_loss = history.last().map(|x| x.1).unwrap_or(0.0);

    Ok(HeadphoneOptResult {
        biquads,
        curves,
        history,
        initial_loss,
        final_loss,
        optimization_run,
        lineage,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn optimize_drivers_crossover(
    drivers_data: crate::loss::DriversLossData,
    min_freq: f64,
    max_freq: f64,
    sample_rate: f64,
    algorithm: &str,
    max_iter: usize,
    population: usize,
    min_db: f64,
    max_db: f64,
    fixed_freqs: Option<Vec<f64>>,
    seed: Option<u64>,
) -> Result<DriverOptimizationResult, Box<dyn std::error::Error>> {
    optimize_drivers_crossover_with_smoothness(
        drivers_data,
        min_freq,
        max_freq,
        sample_rate,
        algorithm,
        max_iter,
        population,
        min_db,
        max_db,
        fixed_freqs,
        seed,
        None,
    )
}

/// Optimize a multi-driver crossover with an optional correction-curve
/// smoothness penalty.
#[allow(clippy::too_many_arguments)]
pub fn optimize_drivers_crossover_with_smoothness(
    drivers_data: crate::loss::DriversLossData,
    min_freq: f64,
    max_freq: f64,
    sample_rate: f64,
    algorithm: &str,
    max_iter: usize,
    population: usize,
    min_db: f64,
    max_db: f64,
    fixed_freqs: Option<Vec<f64>>,
    seed: Option<u64>,
    smoothness_penalty: Option<autoeq_optim::SmoothnessPenaltyConfig>,
) -> Result<DriverOptimizationResult, Box<dyn std::error::Error>> {
    validate_workflow_sample_rate(sample_rate)?;
    let n_drivers = drivers_data.drivers.len();

    // Create optimization parameters for driver optimization
    let params = with_driver_smoothness(
        create_driver_optimization_args(
            min_freq,
            max_freq,
            sample_rate,
            algorithm,
            max_iter,
            population,
            min_db,
            max_db,
            seed,
        ),
        smoothness_penalty,
    );

    // Setup objective data with optional fixed frequencies.
    // When fixed crossover frequencies are supplied we must rebuild the cached
    // objective strategy so it sees the fixed frequencies.
    let objective_data = if let Some(ref freqs) = fixed_freqs {
        let mut data = setup_drivers_objective_data(&params, drivers_data.clone());
        data.fixed_crossover_freqs = Some(freqs.clone());
        data.objective = Some(data.build_objective());
        data
    } else {
        setup_drivers_objective_data(&params, drivers_data.clone())
    };

    // Setup bounds (exclude crossover frequencies if fixed)
    let (lower_bounds, upper_bounds) = if fixed_freqs.is_some() {
        setup_drivers_bounds_fixed_freqs(&params, &drivers_data)
    } else {
        setup_drivers_bounds(&params, &drivers_data)
    };

    // Generate initial guess
    let mut x = if fixed_freqs.is_some() {
        drivers_initial_guess_fixed_freqs(&lower_bounds, &upper_bounds, n_drivers)
    } else {
        drivers_initial_guess(&lower_bounds, &upper_bounds, n_drivers)
    };
    let initial_x = x.clone();

    // Compute pre-optimization objective
    let pre_objective = crate::optim::compute_base_fitness(&x, &objective_data);

    // Run optimization and classify convergence from structured evidence.
    // A usable best-effort `Ok` whose status reports budget exhaustion must
    // NOT set `converged`: convergence, parameter usability (rollback guard
    // below), and identity fallback (fixed freqs) are independent decisions.
    let evidence = crate::optim::optimize_filters_detailed(
        &mut x,
        &lower_bounds,
        &upper_bounds,
        objective_data.clone(),
        &params,
    );
    let converged = evidence.converged;

    // Compute post-optimization objective
    let mut post_objective = crate::optim::compute_base_fitness(&x, &objective_data);
    if !post_objective.is_finite() || post_objective > pre_objective {
        x = initial_x;
        post_objective = pre_objective;
    }

    // Extract results from parameter vector
    let gains = x[0..n_drivers].to_vec();
    let delays = x[n_drivers..2 * n_drivers].to_vec();

    // Crossover frequencies: from optimization or fixed
    let crossover_freqs = if let Some(freqs) = fixed_freqs {
        freqs
    } else {
        // Parameter layout: [gains(N), delays(N), xovers(N-1)]
        let xover_freqs_log10 = &x[2 * n_drivers..];
        xover_freqs_log10.iter().map(|x| 10_f64.powf(*x)).collect()
    };

    Ok(DriverOptimizationResult {
        gains,
        delays,
        crossover_freqs,
        pre_objective,
        post_objective,
        converged,
    })
}

/// Run a multi-sub search on a prepared objective with a chosen seed.
///
/// Reuses the prepared objective data and bounds; only the seed varies per
/// call. Returns the optimization result alongside a timing breakdown that
/// separates the (amortized) setup cost from candidate-evaluation time.
pub fn optimize_multisub_prepared(
    prepared: &PreparedMultisubObjective,
    seed: Option<u64>,
) -> Result<(DriverOptimizationResult, DriverOptimizationTiming), Box<dyn std::error::Error>> {
    let mut params = prepared.params.clone();
    params.seed = seed;
    let n_drivers = prepared.n_drivers;

    // Initial guess
    let mut x = multisub_initial_guess(n_drivers);
    let initial_x = x.clone();

    // Candidate evaluation only: pre/post probes plus the optimizer itself.
    let eval_start = std::time::Instant::now();
    let pre_objective = crate::optim::compute_base_fitness(&x, &prepared.objective_data);

    // Optimize; convergence comes from structured evidence so a usable
    // best-effort `Ok` after budget exhaustion does not report converged.
    let evidence = crate::optim::optimize_filters_detailed(
        &mut x,
        &prepared.lower_bounds,
        &prepared.upper_bounds,
        prepared.objective_data.clone(),
        &params,
    );
    let converged = evidence.converged;

    let mut post_objective = crate::optim::compute_base_fitness(&x, &prepared.objective_data);
    if !post_objective.is_finite() || post_objective > pre_objective {
        x = initial_x;
        post_objective = pre_objective;
    }
    let eval_secs = eval_start.elapsed().as_secs_f64();

    // Extract results: [gains(N), delays(N)]
    let gains = x[0..n_drivers].to_vec();
    let delays = x[n_drivers..2 * n_drivers].to_vec();

    Ok((
        DriverOptimizationResult {
            gains,
            delays,
            crossover_freqs: vec![],
            pre_objective,
            post_objective,
            converged,
        },
        DriverOptimizationTiming {
            setup_secs: prepared.setup_secs,
            eval_secs,
        },
    ))
}

fn normalize_spin_curves(
    standard_freq: &ndarray::Array1<f64>,
    curves: &HashMap<String, Curve>,
) -> HashMap<String, Curve> {
    let mut interpolated: HashMap<String, Curve> = curves
        .iter()
        .map(|(name, curve)| {
            (
                name.clone(),
                read::interpolate_response(standard_freq, curve),
            )
        })
        .collect();
    let offset = interpolated
        .get("Listening Window")
        .or_else(|| interpolated.get("On Axis"))
        .and_then(|ref_curve| {
            autoeq_core::curve_transforms::mean_over_log_frequency(
                &ref_curve.freq,
                &ref_curve.spl,
                autoeq_core::NORMALIZE_LOW_FREQ,
                autoeq_core::NORMALIZE_HIGH_FREQ,
            )
        })
        .filter(|value| value.is_finite());
    if let Some(offset) = offset {
        for curve in interpolated.values_mut() {
            curve.spl = &curve.spl - offset;
        }
    }
    interpolated
}

/// Optimize multi-subwoofer configuration (gain, delay) to achieve flat summed response
#[allow(clippy::too_many_arguments)]
pub fn optimize_multisub(
    drivers_data: crate::loss::DriversLossData,
    min_freq: f64,
    max_freq: f64,
    sample_rate: f64,
    algorithm: &str,
    max_iter: usize,
    population: usize,
    min_db: f64,
    max_db: f64,
    seed: Option<u64>,
) -> Result<DriverOptimizationResult, Box<dyn std::error::Error>> {
    validate_workflow_sample_rate(sample_rate)?;
    let n_drivers = drivers_data.drivers.len();

    // Create optimization parameters for multi-sub optimization
    let mut params = create_driver_optimization_args(
        min_freq,
        max_freq,
        sample_rate,
        algorithm,
        max_iter,
        population,
        min_db,
        max_db,
        seed,
    );
    params.loss = crate::LossType::MultiSubFlat;

    // Setup objective data
    let objective_data = setup_multisub_objective_data(&params, drivers_data.clone());

    // Setup bounds (gains + delays)
    let (lower_bounds, upper_bounds) = setup_multisub_bounds(&params, n_drivers);

    // Initial guess
    let mut x = multisub_initial_guess(n_drivers);
    let initial_x = x.clone();

    // Pre-objective
    let pre_objective = crate::optim::compute_base_fitness(&x, &objective_data);

    // Optimize; convergence comes from structured evidence so a usable
    // best-effort `Ok` after budget exhaustion does not report converged.
    let evidence = crate::optim::optimize_filters_detailed(
        &mut x,
        &lower_bounds,
        &upper_bounds,
        objective_data.clone(),
        &params,
    );
    let converged = evidence.converged;

    let mut post_objective = crate::optim::compute_base_fitness(&x, &objective_data);
    if !post_objective.is_finite() || post_objective > pre_objective {
        x = initial_x;
        post_objective = pre_objective;
    }

    // Extract results: [gains(N), delays(N)]
    let gains = x[0..n_drivers].to_vec();
    let delays = x[n_drivers..2 * n_drivers].to_vec();
    let crossover_freqs = vec![];

    Ok(DriverOptimizationResult {
        gains,
        delays,
        crossover_freqs,
        pre_objective,
        post_objective,
        converged,
    })
}

#[cfg(test)]
mod spin_normalization_tests {
    use super::normalize_spin_curves;
    use crate::{Curve, read};
    use autoeq_core::{NORMALIZE_HIGH_FREQ, NORMALIZE_LOW_FREQ, mean_over_log_frequency};
    use ndarray::Array1;
    use std::collections::HashMap;

    #[test]
    fn spin_normalization_uses_shared_listening_window_offset() {
        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 64);
        let lw_spl = freq.mapv(|f| 85.0 - 0.5 * (f / 1000.0).log2());
        let sp_spl = &lw_spl - 2.0;
        let er_spl = &lw_spl - 1.0;
        let on_spl = &lw_spl + 0.5;

        let make = |spl: Array1<f64>| Curve {
            freq: freq.clone(),
            spl,
            ..Default::default()
        };
        let mut raw = HashMap::new();
        raw.insert("Listening Window".to_string(), make(lw_spl));
        raw.insert("Sound Power".to_string(), make(sp_spl));
        raw.insert("Early Reflections".to_string(), make(er_spl));
        raw.insert("On Axis".to_string(), make(on_spl));

        let grid = read::create_log_frequency_grid(100, 20.0, 20_000.0);
        let normalized = normalize_spin_curves(&grid, &raw);

        let lw = &normalized["Listening Window"];
        let sp = &normalized["Sound Power"];
        let er = &normalized["Early Reflections"];
        let on = &normalized["On Axis"];

        let lw_mean =
            mean_over_log_frequency(&lw.freq, &lw.spl, NORMALIZE_LOW_FREQ, NORMALIZE_HIGH_FREQ)
                .expect("LW 1-2 kHz mean");
        assert!(lw_mean.abs() < 1e-12, "LW mean should be 0, got {lw_mean}");
        for i in 0..grid.len() {
            assert!(
                ((lw.spl[i] - sp.spl[i]) - 2.0).abs() < 1e-12,
                "LW - SP drifted at index {i}: {}",
                lw.spl[i] - sp.spl[i]
            );
            assert!(
                ((lw.spl[i] - er.spl[i]) - 1.0).abs() < 1e-12,
                "LW - ER drifted at index {i}: {}",
                lw.spl[i] - er.spl[i]
            );
            assert!(
                ((on.spl[i] - lw.spl[i]) - 0.5).abs() < 1e-12,
                "On Axis - LW drifted at index {i}: {}",
                on.spl[i] - lw.spl[i]
            );
        }

        // Primary curve normalization when input is On Axis keeps On Axis at 0 dB @ 1-2 kHz
        // independently, without altering the spin_map LW-anchored inter-curve offsets.
        let input_normalized = read::normalize_and_interpolate_response(&grid, &raw["On Axis"]);
        let input_mean = mean_over_log_frequency(
            &input_normalized.freq,
            &input_normalized.spl,
            NORMALIZE_LOW_FREQ,
            NORMALIZE_HIGH_FREQ,
        )
        .expect("input 1-2 kHz mean");
        assert!(input_mean.abs() < 1e-12);
        assert!(
            ((on.spl[0] - lw.spl[0]) - 0.5).abs() < 1e-12,
            "spin_map offsets must remain anchored to Listening Window"
        );
    }

    #[test]
    fn spin_normalization_falls_back_to_on_axis_or_no_shift() {
        let freq = Array1::logspace(10.0, 100.0_f64.log10(), 10_000.0_f64.log10(), 32);
        let grid = freq.clone();
        let on_spl = Array1::from_elem(32, 82.0);
        let sp_spl = Array1::from_elem(32, 79.0);
        let mut raw = HashMap::new();
        raw.insert(
            "On Axis".to_string(),
            Curve {
                freq: freq.clone(),
                spl: on_spl,
                ..Default::default()
            },
        );
        raw.insert(
            "Sound Power".to_string(),
            Curve {
                freq: freq.clone(),
                spl: sp_spl.clone(),
                ..Default::default()
            },
        );

        let fallback = normalize_spin_curves(&grid, &raw);
        assert!(fallback["On Axis"].spl.iter().all(|v| v.abs() < 1e-12));
        assert!(
            fallback["Sound Power"]
                .spl
                .iter()
                .all(|v| (v + 3.0).abs() < 1e-12)
        );

        raw.remove("On Axis");
        let unshifted = normalize_spin_curves(&grid, &raw);
        assert!(
            unshifted["Sound Power"]
                .spl
                .iter()
                .zip(sp_spl.iter())
                .all(|(a, b)| (a - b).abs() < 1e-12)
        );
    }
}
