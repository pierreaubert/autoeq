
use super::helpers::candidate_within_bounds;
use super::helpers::validate_workflow_sample_rate;
pub use crate::optim::setup::*;
use crate::workflow::resume::{OptimizerState, WarmStartIdentity, save_optimizer_state};
use autoeq_optim::create_driver_optimization_params as create_driver_optimization_args;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

pub(super) struct BestCheckpoint {
    pub(super) loss: f64,
}

pub(super) type SharedBestCheckpoint = Arc<Mutex<Option<BestCheckpoint>>>;

pub(super) struct CheckpointIdentity {
    pub(super) measurement_identity: String,
    pub(super) config_identity: String,
    pub(super) normalization_hash: String,
    pub(super) sample_rate: f64,
    pub(super) lower_bounds: Vec<f64>,
    pub(super) upper_bounds: Vec<f64>,
    pub(super) algorithm: String,
    pub(super) algorithm_version: String,
    pub(super) budget: usize,
    pub(super) seed: Option<u64>,
}

pub(super) struct CheckpointProgressContext {
    pub(super) path: Option<PathBuf>,
    pub(super) identity: CheckpointIdentity,
    pub(super) objective_data: autoeq_optim::ObjectiveData,
    pub(super) constraint_spec: autoeq_optim::optim::OwnedConstraintSpec,
    pub(super) errors: Arc<Mutex<Option<String>>>,
    pub(super) best: SharedBestCheckpoint,
}

pub(super) fn checkpoint_progress_callback<F>(
    mut user_callback: Option<F>,
    context: CheckpointProgressContext,
) -> impl FnMut(&ProgressUpdate) -> crate::de::CallbackAction + Send + 'static
where
    F: FnMut(&ProgressUpdate) -> crate::de::CallbackAction + Send + 'static,
{
    move |update| {
        let identity_data = &context.identity;
        if let Some(path) = context.path.as_ref()
            && candidate_within_bounds(
                &update.params,
                &identity_data.lower_bounds,
                &identity_data.upper_bounds,
            )
            && let Ok(candidate) = autoeq_optim::optim::finalize_candidate(
                "checkpoint-progress",
                &update.params,
                &context.objective_data,
                &context.constraint_spec.as_spec(),
            )
            && candidate_within_bounds(
                &candidate.params,
                &identity_data.lower_bounds,
                &identity_data.upper_bounds,
            )
        {
            let identity = WarmStartIdentity {
                measurement_identity: &identity_data.measurement_identity,
                config_identity: &identity_data.config_identity,
                normalization_hash: Some(&identity_data.normalization_hash),
                sample_rate: identity_data.sample_rate,
                lower_bounds: &identity_data.lower_bounds,
                upper_bounds: &identity_data.upper_bounds,
                algorithm: &identity_data.algorithm,
                algorithm_version: &identity_data.algorithm_version,
                budget: identity_data.budget,
            };
            let iteration = update
                .evaluations_started
                .unwrap_or(update.generation)
                .min(identity_data.budget);
            if candidate.loss.is_finite() {
                let improved = {
                    let mut best = context
                        .best
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if best.as_ref().is_none_or(|best| candidate.loss < best.loss) {
                        *best = Some(BestCheckpoint {
                            loss: candidate.loss,
                        });
                        true
                    } else {
                        false
                    }
                };
                if improved {
                    let state = OptimizerState::from_candidate(
                        &candidate.params,
                        candidate.loss,
                        iteration,
                        identity_data.budget,
                        false,
                        identity_data.seed,
                        true,
                        &identity,
                    );
                    if let Err(error) = save_optimizer_state(&state, path) {
                        *context
                            .errors
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(format!(
                            "failed to save warm-start checkpoint {}: {error}",
                            path.display()
                        ));
                        return crate::de::CallbackAction::Stop;
                    }
                }
            }
        }
        user_callback
            .as_mut()
            .map(|callback| callback(update))
            .unwrap_or(crate::de::CallbackAction::Continue)
    }
}

/// Timing breakdown for a multi-sub optimization run.
///
/// `setup_secs` covers building the prepared objective, bounds, and initial
/// guess (measurement-derived state). `eval_secs` covers candidate evaluation
/// only: the pre/post fitness probes and `optimize_filters_detailed`, excluding
/// setup and result extraction. Use it to attribute wall-clock cost when
/// profiling repeated parameter sweeps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriverOptimizationTiming {
    /// Seconds spent preparing objective data, bounds, and initial guess.
    pub setup_secs: f64,
    /// Seconds spent evaluating candidates (pre/post probes + optimizer).
    pub eval_secs: f64,
}

/// Multi-sub objective prepared once and reused across related searches.
///
/// Bundles the built objective data, parameter bounds, optimizer parameters,
/// driver count, and the setup cost, so repeated sweeps (different seeds, warm
/// starts) do not reload or rebuild measurement-derived state. Build with
/// [`prepare_multisub_objective`] and run with [`optimize_multisub_prepared`].
#[derive(Debug, Clone)]
pub struct PreparedMultisubObjective {
    /// Optimizer parameters (loss is forced to multi-sub-flat).
    pub params: crate::OptimParams,
    /// Built objective data shared by every search on this problem.
    pub objective_data: crate::optim::ObjectiveData,
    /// Number of subwoofers (parameter layout is `[gains(N), delays(N)]`).
    pub n_drivers: usize,
    /// Gain/delay lower bounds.
    pub lower_bounds: Vec<f64>,
    /// Gain/delay upper bounds.
    pub upper_bounds: Vec<f64>,
    /// Seconds spent building this prepared state.
    pub setup_secs: f64,
}

/// Prepare multi-sub objective data once for reuse across related searches.
///
/// Builds the optimizer parameters, objective data, and parameter bounds a
/// single time so repeated sweeps (different seeds, warm starts) share the
/// measurement-derived state instead of rebuilding it per run.
#[allow(clippy::too_many_arguments)]
pub fn prepare_multisub_objective(
    drivers_data: crate::loss::DriversLossData,
    min_freq: f64,
    max_freq: f64,
    sample_rate: f64,
    algorithm: &str,
    max_iter: usize,
    population: usize,
    min_db: f64,
    max_db: f64,
) -> Result<PreparedMultisubObjective, Box<dyn std::error::Error>> {
    validate_workflow_sample_rate(sample_rate)?;
    let setup_start = std::time::Instant::now();
    let mut params = create_driver_optimization_args(
        min_freq,
        max_freq,
        sample_rate,
        algorithm,
        max_iter,
        population,
        min_db,
        max_db,
        None,
    );
    params.loss = crate::LossType::MultiSubFlat;
    let n_drivers = drivers_data.drivers.len();
    let objective_data = setup_multisub_objective_data(&params, drivers_data);
    let (lower_bounds, upper_bounds) = setup_multisub_bounds(&params, n_drivers);
    let setup_secs = setup_start.elapsed().as_secs_f64();
    Ok(PreparedMultisubObjective {
        params,
        objective_data,
        n_drivers,
        lower_bounds,
        upper_bounds,
        setup_secs,
    })
}

#[cfg(test)]
pub(super) mod checkpoint_progress_tests {
    use super::super::*;
    use super::*;
    use ndarray::Array1;

    fn constant_curve(level: f64) -> Curve {
        let freq = Array1::from_vec(vec![20.0, 1_000.0, 20_000.0]);
        Curve {
            spl: Array1::from_elem(freq.len(), level),
            freq,
            phase: None,
            ..Default::default()
        }
    }

    #[test]
    fn progress_checkpoint_records_reusable_optimizer_version() {
        let directory = tempfile::tempdir().unwrap();
        let checkpoint_path = directory.path().join("optimizer-state.json");
        let args = crate::OptimizationConfig::speaker_defaults();
        let mut params = crate::OptimParams::from(&args);
        params.num_filters = 1;
        params.maxeval = 8;
        let input = constant_curve(80.0);
        let target = constant_curve(80.0);
        let deviation = constant_curve(0.0);
        let (objective_data, _) = setup_objective_data(&params, &input, &target, &deviation, &None)
            .expect("test objective data should be valid");
        let (lower_bounds, upper_bounds) = setup_bounds(&params);
        let candidate = initial_guess(&params, &lower_bounds, &upper_bounds);
        let constraint_spec =
            autoeq_optim::optim::OwnedConstraintSpec::from_params(&params).unwrap();
        let measurement_identity = "measurement-checkpoint-test".to_owned();
        let config_identity = "config-checkpoint-test".to_owned();
        let normalization_hash = "normalization-checkpoint-test".to_owned();
        let algorithm = "autoeq:de".to_owned();
        let best_checkpoint = Arc::new(Mutex::new(Some(BestCheckpoint { loss: f64::MAX })));
        let checkpoint_errors = Arc::new(Mutex::new(None));
        let mut callback = checkpoint_progress_callback(
            Some(|_: &ProgressUpdate| crate::de::CallbackAction::Continue),
            CheckpointProgressContext {
                path: Some(checkpoint_path.clone()),
                identity: CheckpointIdentity {
                    measurement_identity: measurement_identity.clone(),
                    config_identity: config_identity.clone(),
                    normalization_hash: normalization_hash.clone(),
                    sample_rate: params.sample_rate,
                    lower_bounds: lower_bounds.clone(),
                    upper_bounds: upper_bounds.clone(),
                    algorithm: algorithm.clone(),
                    algorithm_version: autoeq_optim::optim::OPTIMIZER_IMPLEMENTATION_VERSION
                        .to_owned(),
                    budget: params.maxeval,
                    seed: params.seed,
                },
                objective_data: objective_data.clone(),
                constraint_spec,
                errors: Arc::clone(&checkpoint_errors),
                best: Arc::clone(&best_checkpoint),
            },
        );

        let update = ProgressUpdate {
            iteration: 3,
            max_iterations: params.maxeval,
            generation: 3,
            max_generations: None,
            evaluations_started: None,
            evaluation_budget: params.maxeval,
            loss: f64::MAX,
            score: None,
            convergence: 0.0,
            params: candidate,
            biquads: Vec::new(),
            filter_response: Vec::new(),
        };
        assert!(matches!(
            callback(&update),
            crate::de::CallbackAction::Continue
        ));
        assert!(
            checkpoint_errors
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_none()
        );

        let saved = load_optimizer_state(&checkpoint_path)
            .unwrap()
            .expect("progress update should write an improved checkpoint");
        assert_eq!(
            saved.algorithm_version.as_deref(),
            Some(autoeq_optim::optim::OPTIMIZER_IMPLEMENTATION_VERSION)
        );
        assert_eq!(saved.iteration, 3);
        let identity = WarmStartIdentity {
            measurement_identity: &measurement_identity,
            config_identity: &config_identity,
            normalization_hash: Some(&normalization_hash),
            sample_rate: params.sample_rate,
            lower_bounds: &lower_bounds,
            upper_bounds: &upper_bounds,
            algorithm: &algorithm,
            algorithm_version: autoeq_optim::optim::OPTIMIZER_IMPLEMENTATION_VERSION,
            budget: params.maxeval,
        };
        saved
            .check_warm_start_compatible(&identity)
            .expect("progress checkpoint should be reusable with its exact optimizer identity");
    }
}
