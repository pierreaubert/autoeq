use super::spacing::print_freq_spacing;
use autoeq::optim::{
    self, ObjectiveData, OptimizerBackend, OptimizerConfidence, OptimizerRunEvidence,
    RealOptimizerBackend,
};
use std::error::Error;

pub(super) type CandidateProgressCallback =
    Box<dyn FnMut(&autoeq::optim::setup::ProgressUpdate) -> Result<(), String> + Send + 'static>;

struct OptimizationInvocationOptions {
    progress_callback: Option<CandidateProgressCallback>,
    direct_de_warm_start: bool,
    exact_checkpoint: Option<autoeq::optim::setup::ExactDECheckpointOptions>,
}

/// Struct to hold optimization results including convergence status
pub(super) struct OptimizationResult {
    pub(super) params: Vec<f64>,
    /// Exact parameter and objective-constraint envelope selected for this
    /// invocation, retained for validation of any serialized PEQ output.
    pub(super) effective_envelope: EffectiveOptimizationEnvelope,
    pub(super) converged: bool,
    pub(super) pre_objective: Option<f64>,
    pub(super) post_objective: Option<f64>,
    /// Structured per-invocation evidence, global first and local
    /// refinement second when `refine` is enabled.
    ///
    /// Additive contract for QA tooling in other crates:
    /// `selected_for_output` marks the invocation that supplied
    /// `params`/`post_objective`. Superseded passes remain for diagnosis
    /// but must not be treated as production-acceptance inputs.
    pub(super) optimizer_evidence: Vec<OptimizerRunEvidence>,
    /// Actual completion from the global AutoEQ DE solver, when used.
    pub(super) global_de_completion: Option<autoeq::optim::de::DECompletion>,
    /// Absolute objective gap between the optimizer parameters and their
    /// integer-Hz APO serialization (`None` for non-PEQ layouts).
    /// Keeps the reported evidence aligned with the shipped preset; see
    /// [`apo_roundtrip_objective_gap`].
    pub(super) apo_roundtrip_gap: Option<f64>,
}

fn apply_de_completion(
    evidence: &mut OptimizerRunEvidence,
    completion: &autoeq::optim::de::DECompletion,
    maxeval: usize,
) -> Result<(), std::io::Error> {
    if completion.evaluations > maxeval {
        return Err(std::io::Error::other(format!(
            "AutoEQ DE exceeded maxeval: {} > {maxeval}",
            completion.evaluations
        )));
    }
    evidence.evaluation_count = Some(completion.evaluations);
    if matches!(
        evidence.termination,
        autoeq::optim::OptimizerTermination::BackendFailure
            | autoeq::optim::OptimizerTermination::InvalidResult
    ) {
        return Ok(());
    }
    let typed_stop = if completion.success {
        autoeq::optim::OptimizerBackendCompletion::Converged
    } else if completion.generations >= completion.generation_limit {
        autoeq::optim::OptimizerBackendCompletion::EvaluationLimit
    } else {
        autoeq::optim::OptimizerBackendCompletion::NonConverged
    };
    evidence.apply_backend_completion(typed_stop);
    Ok(())
}

fn attach_search_diagnostics(
    evidence: &mut OptimizerRunEvidence,
    search: &autoeq::optim::backend::BackendSearchEvidence,
) {
    evidence.backend_evaluation_count = Some(search.evaluations);
    evidence.backend_denied_evaluation_count = Some(search.denied_evaluations);
    evidence.backend_stop_cause = Some(search.stop_cause);
    evidence.generation_count = Some(search.generations);
    evidence.generation_limit = Some(search.generation_limit);
    evidence.task_callback_count = Some(search.task_callbacks);
    evidence.population_fitness_mean = search.population_mean;
    evidence.population_fitness_stddev = search.population_stddev;
}

/// Immutable snapshot of the effective limits used by one optimizer run.
///
/// The parameter boxes are the exact vectors passed to the backend. The
/// objective gain envelopes are retained separately because
/// [`autoeq::optim::OwnedConstraintSpec`] carries Q limits but deliberately
/// falls back to `ObjectiveData` for boost, cut, and composite checks.
#[derive(Debug, Clone)]
pub(super) struct EffectiveOptimizationEnvelope {
    pub(super) peq_model: autoeq::PeqModel,
    pub(super) num_filters: usize,
    pub(super) sample_rate_hz: f64,
    pub(super) loss_type: autoeq::LossType,
    pub(super) lower_bounds: Vec<f64>,
    pub(super) upper_bounds: Vec<f64>,
    pub(super) constraints: autoeq::optim::OwnedConstraintSpec,
    pub(super) max_boost_envelope: Option<Vec<(f64, f64)>>,
    pub(super) min_cut_envelope: Option<Vec<(f64, f64)>>,
    pub(super) composite_frequencies_hz: Vec<f64>,
    pub(super) composite_band_hz: [f64; 2],
    pub(super) objective_max_db: f64,
    pub(super) objective_min_db: f64,
}

impl EffectiveOptimizationEnvelope {
    pub(super) fn capture(
        params: &autoeq::OptimParams,
        objective_data: &ObjectiveData,
        lower_bounds: &[f64],
        upper_bounds: &[f64],
    ) -> Result<Self, String> {
        if params.peq_model != objective_data.peq_model {
            return Err(format!(
                "optimizer PEQ model {} does not match objective model {}",
                params.peq_model, objective_data.peq_model
            ));
        }
        if params.loss != objective_data.loss_type {
            return Err(format!(
                "optimizer loss {:?} does not match objective loss {:?}",
                params.loss, objective_data.loss_type
            ));
        }
        if !params.sample_rate.is_finite()
            || params.sample_rate <= 0.0
            || params.sample_rate != objective_data.srate
        {
            return Err(format!(
                "optimizer sample rate {} does not match objective sample rate {}",
                params.sample_rate, objective_data.srate
            ));
        }
        if !objective_data.max_db.is_finite() || !objective_data.min_db.is_finite() {
            return Err(String::from("objective gain limits must be finite"));
        }
        if lower_bounds.is_empty() || lower_bounds.len() != upper_bounds.len() {
            return Err(format!(
                "optimizer bounds must have matching non-empty vectors (lower={}, upper={})",
                lower_bounds.len(),
                upper_bounds.len()
            ));
        }
        for (index, (&lower, &upper)) in lower_bounds.iter().zip(upper_bounds).enumerate() {
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err(format!(
                    "optimizer bounds at parameter {index} are invalid: [{lower}, {upper}]"
                ));
            }
        }
        if autoeq::optim::is_peq_layout_loss(objective_data.loss_type) {
            let expected_len = params
                .num_filters
                .checked_mul(autoeq_workflow::plot::param_utils::params_per_filter(
                    params.peq_model,
                ))
                .ok_or_else(|| String::from("optimizer PEQ parameter count overflowed"))?;
            if params.num_filters == 0 || lower_bounds.len() != expected_len {
                return Err(format!(
                    "optimizer bounds have {} parameters; model {} with {} filters requires {expected_len}",
                    lower_bounds.len(),
                    params.peq_model,
                    params.num_filters
                ));
            }
        }

        let constraints = autoeq::optim::OwnedConstraintSpec::from_params(params)?;
        constraints.as_spec().validate()?;
        if let Some(knots) = objective_data.max_boost_envelope.as_deref() {
            autoeq::optim::validate_envelope_knots(knots, "objective_max_boost", false)?;
        }
        if let Some(knots) = objective_data.min_cut_envelope.as_deref() {
            autoeq::optim::validate_envelope_knots(knots, "objective_min_cut", false)?;
        }
        let has_composite_envelope = objective_data.max_boost_envelope.is_some()
            || objective_data.min_cut_envelope.is_some();
        let composite_frequencies_hz = if has_composite_envelope
            && autoeq::optim::is_peq_layout_loss(objective_data.loss_type)
        {
            if !objective_data.min_freq.is_finite()
                || !objective_data.max_freq.is_finite()
                || objective_data.min_freq <= 0.0
                || objective_data.min_freq >= objective_data.max_freq
            {
                return Err(String::from(
                    "objective composite envelope has an invalid frequency band",
                ));
            }
            let frequencies = objective_data.freqs.as_slice().ok_or_else(|| {
                String::from("objective composite envelope requires a contiguous frequency grid")
            })?;
            autoeq::optim::validated_composite_grid(
                frequencies,
                objective_data.min_freq,
                objective_data.max_freq,
                constraints.subdivisions_per_bin,
            )?;
            frequencies.to_vec()
        } else {
            Vec::new()
        };

        Ok(Self {
            peq_model: params.peq_model,
            num_filters: params.num_filters,
            sample_rate_hz: params.sample_rate,
            loss_type: objective_data.loss_type,
            lower_bounds: lower_bounds.to_vec(),
            upper_bounds: upper_bounds.to_vec(),
            constraints,
            max_boost_envelope: objective_data.max_boost_envelope.clone(),
            min_cut_envelope: objective_data.min_cut_envelope.clone(),
            composite_frequencies_hz,
            composite_band_hz: [objective_data.min_freq, objective_data.max_freq],
            objective_max_db: objective_data.max_db,
            objective_min_db: objective_data.min_db,
        })
    }
}

/// Warn threshold for the APO round-trip objective gap (absolute, in the
/// scalar objective's units). Integer-Hz serialization of typical filters
/// shifts the objective by ~1e-9..1e-6; larger gaps (low-frequency,
/// high-Q filters near the rounding grid) deserve a warning so the
/// reported evidence is never silently detached from the shipped preset.
pub(super) const APO_ROUNDTRIP_WARN_THRESHOLD: f64 = 1e-6;

/// Re-evaluate the scalar objective on the integer-Hz APO serialization of
/// `x` and return the absolute gap vs the optimizer response.
///
/// Mirrors the rounding in the saver's `save_peq_to_file` exactly (`x2peq` →
/// round frequencies → `peq2x`), so the reported optimization evidence
/// stays aligned with the shipped preset — most visible for
/// low-frequency/high-Q filters where a sub-Hz rounding step moves the
/// response most. Returns `None` when either evaluation is non-finite.
pub(super) fn apo_roundtrip_objective_gap(
    x: &[f64],
    sample_rate: f64,
    peq_model: autoeq::PeqModel,
    objective_data: &autoeq::optim::ObjectiveData,
) -> Option<f64> {
    let before = autoeq::optim::compute_fitness_penalties_ref(x, objective_data);
    if !before.is_finite() {
        return None;
    }
    let mut apo_peq = autoeq::x2peq::x2peq(x, sample_rate, peq_model);
    for (_, filter) in &mut apo_peq {
        filter.freq = filter.freq.round();
    }
    let reconstructed = autoeq::x2peq::peq2x(&apo_peq, peq_model);
    let after = autoeq::optim::compute_fitness_penalties_ref(&reconstructed, objective_data);
    if !after.is_finite() {
        return None;
    }
    Some((after - before).abs())
}

pub(super) fn perform_optimization(
    params: &autoeq::OptimParams,
    objective_data: &ObjectiveData,
) -> Result<OptimizationResult, Box<dyn Error>> {
    perform_optimization_with_bounds(params, objective_data, None)
}

pub(super) fn perform_optimization_with_bounds(
    params: &autoeq::OptimParams,
    objective_data: &ObjectiveData,
    bounds: Option<(Vec<f64>, Vec<f64>)>,
) -> Result<OptimizationResult, Box<dyn Error>> {
    perform_optimization_with_backend(params, objective_data, bounds, &RealOptimizerBackend::new())
}

pub(super) fn perform_optimization_with_candidate(
    params: &autoeq::OptimParams,
    objective_data: &ObjectiveData,
    bounds: Option<(Vec<f64>, Vec<f64>)>,
    initial_candidate: &[f64],
) -> Result<OptimizationResult, Box<dyn Error>> {
    perform_optimization_with_backend_and_candidate_and_progress_callback(
        params,
        objective_data,
        bounds,
        Some(initial_candidate),
        &RealOptimizerBackend::new(),
        OptimizationInvocationOptions {
            progress_callback: None,
            direct_de_warm_start: true,
            exact_checkpoint: None,
        },
    )
}

/// Run AutoEQ DE with candidate-bearing progress events for durable checkpoints.
/// Backends that expose only iteration/loss events cannot safely save a
/// recoverable parameter vector, so this path rejects them explicitly.
pub(super) fn perform_optimization_with_progress_callback(
    params: &autoeq::OptimParams,
    objective_data: &ObjectiveData,
    bounds: Option<(Vec<f64>, Vec<f64>)>,
    initial_candidate: Option<&[f64]>,
    callback: CandidateProgressCallback,
) -> Result<OptimizationResult, Box<dyn Error>> {
    let backend = autoeq::optim::registry::resolve(&params.algo)
        .ok_or_else(|| std::io::Error::other(format!("unknown optimizer: {}", params.algo)))?;
    if !backend.name().eq_ignore_ascii_case("autoeq:de") {
        return Err(std::io::Error::other(format!(
            "periodic warm-start checkpoints require AutoEQ DE candidate progress; {} does not expose candidate snapshots",
            backend.name()
        ))
        .into());
    }
    if matches!(
        objective_data.loss_type,
        autoeq::LossType::DriversFlat | autoeq::LossType::MultiSubFlat
    ) {
        return Err(std::io::Error::other(
            "periodic warm-start checkpoints are not supported for multi-driver optimization",
        )
        .into());
    }

    perform_optimization_with_backend_and_candidate_and_progress_callback(
        params,
        objective_data,
        bounds,
        initial_candidate,
        &RealOptimizerBackend::new(),
        OptimizationInvocationOptions {
            progress_callback: Some(callback),
            direct_de_warm_start: true,
            exact_checkpoint: None,
        },
    )
}

/// Run exact AutoEQ DE continuation with a full-state persistence callback.
///
/// This path defers baseline scoring until the math layer validates saved state.
pub(super) fn perform_optimization_with_exact_checkpoint(
    params: &autoeq::OptimParams,
    objective_data: &ObjectiveData,
    continuation: autoeq::optim::setup::ExactDECheckpointOptions,
) -> Result<OptimizationResult, Box<dyn Error>> {
    if params.refine {
        return Err(std::io::Error::other(
            "exact DE continuation does not support a follow-up local-refinement stage",
        )
        .into());
    }
    perform_optimization_with_backend_and_candidate_and_progress_callback(
        params,
        objective_data,
        None,
        None,
        &RealOptimizerBackend::new(),
        OptimizationInvocationOptions {
            progress_callback: None,
            direct_de_warm_start: false,
            exact_checkpoint: Some(continuation),
        },
    )
}

/// Backend-injectable optimization driver.
///
/// Production callers pass [`RealOptimizerBackend`]; tests inject
/// [`autoeq::optim::MockOptimizerBackend`] (or a local fake) for
/// deterministic coverage of the refinement-acceptance policy without
/// running a stochastic search.
pub(super) fn perform_optimization_with_backend(
    params: &autoeq::OptimParams,
    objective_data: &ObjectiveData,
    bounds: Option<(Vec<f64>, Vec<f64>)>,
    backend: &dyn OptimizerBackend,
) -> Result<OptimizationResult, Box<dyn Error>> {
    perform_optimization_with_backend_and_candidate(params, objective_data, bounds, None, backend)
}

pub(super) fn perform_optimization_with_backend_and_candidate(
    params: &autoeq::OptimParams,
    objective_data: &ObjectiveData,
    bounds: Option<(Vec<f64>, Vec<f64>)>,
    initial_candidate: Option<&[f64]>,
    backend: &dyn OptimizerBackend,
) -> Result<OptimizationResult, Box<dyn Error>> {
    perform_optimization_with_backend_and_candidate_and_progress_callback(
        params,
        objective_data,
        bounds,
        initial_candidate,
        backend,
        OptimizationInvocationOptions {
            progress_callback: None,
            direct_de_warm_start: false,
            exact_checkpoint: None,
        },
    )
}

fn perform_optimization_with_backend_and_candidate_and_progress_callback(
    params: &autoeq::OptimParams,
    objective_data: &ObjectiveData,
    bounds: Option<(Vec<f64>, Vec<f64>)>,
    initial_candidate: Option<&[f64]>,
    backend: &dyn OptimizerBackend,
    options: OptimizationInvocationOptions,
) -> Result<OptimizationResult, Box<dyn Error>> {
    let OptimizationInvocationOptions {
        progress_callback,
        direct_de_warm_start,
        exact_checkpoint,
    } = options;
    let resolved_backend = autoeq::optim::registry::resolve(&params.algo)
        .ok_or_else(|| std::io::Error::other(format!("unknown optimizer: {}", params.algo)))?;
    if initial_candidate.is_some() && !resolved_backend.supports_initial_candidate() {
        return Err(std::io::Error::other(format!(
            "warm-start candidates are unsupported for {} because its optimizer path does not use the supplied initial candidate",
            resolved_backend.name()
        ))
        .into());
    }
    let (lower_bounds, upper_bounds) =
        bounds.unwrap_or_else(|| autoeq::workflow::setup_bounds(params));
    let effective_envelope = EffectiveOptimizationEnvelope::capture(
        params,
        objective_data,
        &lower_bounds,
        &upper_bounds,
    )
    .map_err(std::io::Error::other)?;

    // Generate an initial guess or finalize the validated warm-start candidate.
    let mut x = if let Some(candidate) = initial_candidate {
        if candidate.is_empty()
            || candidate.len() != lower_bounds.len()
            || candidate.len() != upper_bounds.len()
        {
            return Err(std::io::Error::other(format!(
                "warm-start candidate has {} parameters; current bounds have {}",
                candidate.len(),
                lower_bounds.len()
            ))
            .into());
        }
        if let Some(index) = candidate.iter().position(|value| !value.is_finite()) {
            return Err(std::io::Error::other(format!(
                "warm-start candidate parameter {index} is not finite"
            ))
            .into());
        }
        for (index, (&value, (&lower, &upper))) in candidate
            .iter()
            .zip(lower_bounds.iter().zip(&upper_bounds))
            .enumerate()
        {
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err(std::io::Error::other(format!(
                    "warm-start bounds at parameter {index} are invalid: [{lower}, {upper}]"
                ))
                .into());
            }
            if value < lower || value > upper {
                return Err(std::io::Error::other(format!(
                    "warm-start candidate parameter {index}={value} is outside current bounds [{lower}, {upper}]"
                ))
                .into());
            }
        }
        let constraint_spec = autoeq::optim::OwnedConstraintSpec::from_params(params)
            .map_err(std::io::Error::other)?;
        autoeq::optim::finalize_candidate(
            "cli-warm-start",
            candidate,
            objective_data,
            &constraint_spec.as_spec(),
        )
        .map_err(|reason| {
            std::io::Error::other(format!("warm-start candidate is infeasible: {reason}"))
        })?
        .params
    } else if objective_data.loss_type == autoeq::LossType::DriversFlat {
        let n_drivers = objective_data.drivers_data.as_ref().unwrap().drivers.len();
        autoeq::workflow::drivers_initial_guess(&lower_bounds, &upper_bounds, n_drivers)
    } else {
        autoeq::workflow::initial_guess(params, &lower_bounds, &upper_bounds)
    };

    // Exact-resume validation must happen before scoring the requested objective.
    let pre_objective = if exact_checkpoint.is_some() {
        None
    } else {
        Some(optim::compute_fitness_penalties_ref(&x, objective_data))
    };

    let (global_result, global_de_completion, global_search_evidence, backend_completion) =
        if let Some(continuation) = exact_checkpoint {
            if initial_candidate.is_some() {
                return Err(std::io::Error::other(
                    "exact continuation cannot be combined with a warm-start candidate",
                )
                .into());
            }
            let mut global_params = params.clone();
            global_params.refine = false;
            let output =
            autoeq::optim::setup::perform_optimization_with_run_descriptor_and_exact_checkpoint(
                &global_params,
                objective_data,
                continuation,
                Box::new(|_| autoeq::de::CallbackAction::Continue),
            )?;
            x.clone_from_slice(&output.parameters);
            (
                Ok((
                    output.descriptor.stopping_reason,
                    optim::compute_fitness_penalties_ref(&x, objective_data),
                )),
                None,
                None,
                None,
            )
        } else if let Some(mut progress_callback) = progress_callback {
            use std::sync::{Arc, Mutex};

            let callback_error = Arc::new(Mutex::new(None));
            let callback_error_for_de = Arc::clone(&callback_error);
            let de_callback = move |update: &autoeq::optim::setup::ProgressUpdate| {
                match progress_callback(update) {
                    Ok(()) => autoeq::de::CallbackAction::Continue,
                    Err(error) => {
                        *callback_error_for_de
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(error);
                        autoeq::de::CallbackAction::Stop
                    }
                }
            };
            let mut global_params = params.clone();
            // Keep the CLI's existing local-refinement path and its per-pass
            // evidence contract. The candidate callback records the global pass.
            global_params.refine = false;
            let callback_config = autoeq::optim::setup::ProgressCallbackConfig {
                interval: 1,
                include_biquads: false,
                include_filter_response: false,
                frequencies: Vec::new(),
            };
            let output_result = if let Some(candidate) = initial_candidate {
                autoeq::optim::setup::perform_optimization_with_progress_and_candidate(
                    &global_params,
                    objective_data,
                    callback_config,
                    candidate,
                    de_callback,
                )
            } else {
                autoeq::optim::setup::perform_optimization_with_progress(
                    &global_params,
                    objective_data,
                    callback_config,
                    de_callback,
                )
            };
            if let Some(error) = callback_error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                return Err(std::io::Error::other(error).into());
            }
            let output = output_result?;
            x.clone_from_slice(&output.params);
            (
                Ok((
                    output.optimization_run.stopping_reason,
                    optim::compute_fitness_penalties_ref(&x, objective_data),
                )),
                None,
                None,
                None,
            )
        } else if direct_de_warm_start
            && resolved_backend.name().eq_ignore_ascii_case("autoeq:de")
            && let Some(candidate) = initial_candidate
        {
            let mut global_params = params.clone();
            global_params.refine = false;
            let output =
                autoeq::optim::setup::perform_optimization_with_run_descriptor_and_candidate(
                    &global_params,
                    objective_data,
                    candidate,
                    Box::new(|_| autoeq::de::CallbackAction::Continue),
                )?;
            x.clone_from_slice(&output.parameters);
            (
                Ok((
                    output.descriptor.stopping_reason,
                    optim::compute_fitness_penalties_ref(&x, objective_data),
                )),
                None,
                None,
                None,
            )
        } else {
            backend.optimize_filters_with_typed_completion_evidence(
                &mut x,
                &lower_bounds,
                &upper_bounds,
                objective_data.clone(),
                params,
            )
        };
    let mut global_evidence = OptimizerRunEvidence::from_backend_result(
        &params.algo,
        global_result.clone(),
        &x,
        &lower_bounds,
        &upper_bounds,
        params.maxeval,
        params.seed,
    );
    if let Some(completion) = &global_de_completion {
        apply_de_completion(&mut global_evidence, completion, params.maxeval)?;
    }
    if let Some(search) = &global_search_evidence {
        attach_search_diagnostics(&mut global_evidence, search);
    }
    if let Some(completion) = backend_completion {
        global_evidence.apply_backend_completion(completion);
    }

    match &global_result {
        Ok((status, val)) => {
            if !params.quiet {
                log::debug!(
                    "✅ Global optimization completed with status: {}. Objective function value: {:.6}",
                    status,
                    val
                );
            }
        }
        Err((e, final_value)) => {
            eprintln!("❌ Optimization failed: {:?}", e);
            eprintln!("   - Final Mean Squared Error: {:.6}", final_value);
            return Err(std::io::Error::other(e.clone()).into());
        }
    };
    let global_loss = match global_evidence.objective {
        Some(val) => val,
        None => {
            return Err(std::io::Error::other(format!(
                "global optimizer returned a non-finite objective ({})",
                global_evidence.status
            ))
            .into());
        }
    };
    // Transport-level success does not imply convergence: an `Ok` return
    // carrying a best-effort status (e.g. "... (not converged, ...)") is
    // usable but must not be reported as converged.
    if !global_evidence.converged && !global_evidence.best_effort {
        return Err(std::io::Error::other(format!(
            "global optimizer produced an unusable result ({})",
            global_evidence.status
        ))
        .into());
    }
    if !global_evidence.converged && !params.quiet {
        log::warn!(
            "Global optimization did not fully converge ({}); keeping best-effort result",
            global_evidence.status
        );
    }

    let mut converged = global_evidence.converged;
    let mut post_objective = Some(global_loss);
    let mut optimizer_evidence = vec![global_evidence];

    if !params.quiet && objective_data.loss_type != autoeq::LossType::DriversFlat {
        print_freq_spacing(&x, params, "global");
    }

    if params.refine {
        // Snapshot the global result before handing the vector to the
        // local optimizer: local methods are not guaranteed to improve
        // their input, so a regressing (or failing) refinement must roll
        // back instead of overwriting the usable global result.
        let x_before_refine = x.clone();
        let local_result = backend.optimize_filters_with_algo_override(
            &mut x,
            &lower_bounds,
            &upper_bounds,
            objective_data.clone(),
            params,
            Some(&params.local_algo),
        );
        let mut local_evidence = OptimizerRunEvidence::from_backend_result(
            &params.local_algo,
            local_result.clone(),
            &x,
            &lower_bounds,
            &upper_bounds,
            params.maxeval,
            params.seed,
        );
        match &local_result {
            Ok((local_status, local_val)) => {
                if !params.quiet {
                    log::debug!(
                        "✅ Running local refinement with {}... completed {} objective {:.6}",
                        params.local_algo,
                        local_status,
                        local_val
                    );
                }
            }
            Err((e, final_value)) => {
                // Transport-level failure keeps the usable global result
                // instead of discarding it (previous behavior returned Err).
                eprintln!("⚠️  Local refinement failed: {:?}", e);
                eprintln!("   - Final Mean Squared Error: {:.6}", final_value);
            }
        }
        let local_loss = local_evidence.objective.unwrap_or(f64::INFINITY);
        // Selection policy (mirrors the guarded RoomEQ refinement in
        // roomeq-engine `eq::optimize`): accept only a usable (finite and
        // in-bounds, i.e. confidence better than `Unusable`) refinement
        // that strictly improves the chosen scalar objective.
        let use_local =
            local_evidence.confidence != OptimizerConfidence::Unusable && local_loss < global_loss;
        local_evidence.selected_for_output = use_local;
        if use_local {
            if !params.quiet {
                log::debug!(
                    "✅ Local refinement improved objective {:.6} -> {:.6}",
                    global_loss,
                    local_loss
                );
            }
            // Convergence follows the accepted pass: a best-effort
            // refinement that improved the objective is usable but not
            // reported as converged.
            converged = local_evidence.converged;
            post_objective = Some(local_loss);
            if !params.quiet && objective_data.loss_type != autoeq::LossType::DriversFlat {
                print_freq_spacing(&x, params, "local");
                autoeq::x2peq::peq_print_from_x(&x, params.sample_rate, params.peq_model);
            }
        } else {
            if !params.quiet {
                log::debug!(
                    "Local refinement did not improve ({:.6} -> {:.6}), keeping global result",
                    global_loss,
                    local_loss
                );
            }
            x.clone_from(&x_before_refine);
        }
        optimizer_evidence[0].selected_for_output = !use_local;
        optimizer_evidence.push(local_evidence);
    }

    // Measure how far the integer-Hz APO serialization drifts from the
    // optimizer response. Non-PEQ layouts (driver gains/delays) have no
    // frequency serialization, so no gap applies.
    let apo_roundtrip_gap = if objective_data.loss_type == autoeq::LossType::DriversFlat
        || objective_data.loss_type == autoeq::LossType::MultiSubFlat
    {
        None
    } else {
        apo_roundtrip_objective_gap(&x, params.sample_rate, params.peq_model, objective_data)
    };

    Ok(OptimizationResult {
        params: x,
        effective_envelope,
        converged,
        pre_objective,
        post_objective,
        optimizer_evidence,
        global_de_completion,
        apo_roundtrip_gap,
    })
}

#[cfg(test)]
mod de_completion_tests {
    use super::*;
    use autoeq::optim::OptimizerTermination;

    fn evidence() -> OptimizerRunEvidence {
        OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Ok(("AutoDE: result available".to_string(), 2.0)),
            &[0.5],
            &[0.0],
            &[1.0],
            100,
            Some(4),
        )
    }

    #[test]
    fn solver_report_controls_termination_and_actual_evaluation_count() {
        let cases = [
            (
                true,
                "Converged: population spread",
                12,
                OptimizerTermination::Converged,
            ),
            (
                false,
                "Maximum iterations reached: 12",
                12,
                OptimizerTermination::EvaluationLimit,
            ),
            (
                false,
                "Optimization stopped by callback",
                3,
                OptimizerTermination::NonConverged,
            ),
        ];
        for (success, message, generations, expected) in cases {
            let mut run = evidence();
            apply_de_completion(
                &mut run,
                &autoeq::optim::de::DECompletion {
                    success,
                    message: message.to_string(),
                    generations,
                    generation_limit: 12,
                    evaluations: 91,
                    termination: autoeq::de::DETermination::Converged,
                    initial_seed_count: 0,
                },
                100,
            )
            .unwrap();
            assert_eq!(run.termination, expected, "{message}");
            assert_eq!(run.evaluation_count, Some(91));
        }
    }

    #[test]
    fn solver_report_rejects_an_exceeded_evaluation_cap() {
        let mut run = evidence();
        assert!(
            apply_de_completion(
                &mut run,
                &autoeq::optim::de::DECompletion {
                    success: true,
                    message: "Converged".to_string(),
                    generations: 12,
                    generation_limit: 12,
                    evaluations: 101,
                    termination: autoeq::de::DETermination::Converged,
                    initial_seed_count: 0,
                },
                100,
            )
            .is_err()
        );
    }

    #[test]
    fn typed_success_cannot_override_a_failed_final_candidate() {
        let mut run = OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Err((
                "final candidate violates spacing".to_string(),
                f64::INFINITY,
            )),
            &[0.5],
            &[0.0],
            &[1.0],
            100,
            Some(4),
        );
        apply_de_completion(
            &mut run,
            &autoeq::optim::de::DECompletion {
                success: true,
                message: "Converged".to_string(),
                generations: 12,
                generation_limit: 12,
                evaluations: 91,
                termination: autoeq::de::DETermination::Converged,
                initial_seed_count: 0,
            },
            100,
        )
        .unwrap();
        assert_eq!(run.termination, OptimizerTermination::BackendFailure);
        assert!(!run.converged);
        assert_eq!(run.evaluation_count, Some(91));
    }
}
