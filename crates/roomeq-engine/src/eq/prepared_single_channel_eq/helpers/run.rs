use super::super::super::run_control::{
    EqBudgetRefusal, EqRunControl, EqSpacingRefusal, no_search_remaining, run_optimizer,
};
use super::super::super::run_control::{OptimizerStopped, latch_observer_stop};
use super::super::super::types::PreparedSingleChannelEq;
use super::bind_prepared_objective_identity;
use super::clamp_combined_boost;
use super::extend_previous_solution;
use super::optimization_pass_context::OptimizationPassContext;
use super::types::OptimizationPassExecution;
use super::types::OptimizationPassNormalization;
use super::zero_null_filling_boosts;
use autoeq_optim::optim::OptimizerBackend;
use math_audio_iir_fir::Biquad;
use roomeq_model::OptimizerConfig;
use std::error::Error;
use std::sync::{Arc, Mutex};

/// Run a single optimization pass with the given number of filters.
///
/// Returns (filters, loss, parameter_vector, optimizer evidence).
#[allow(clippy::type_complexity)]
pub(in super::super::super) fn run_optimization_pass(
    prep: &PreparedSingleChannelEq,
    num_filters: usize,
    max_iter: usize,
    config: &OptimizerConfig,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
) -> Result<
    (
        Vec<Biquad>,
        f64,
        Vec<f64>,
        Vec<autoeq_optim::optim::OptimizerRunEvidence>,
    ),
    Box<dyn Error>,
> {
    run_optimization_pass_with_exact_checkpoint(
        prep,
        num_filters,
        max_iter,
        config,
        OptimizationPassExecution {
            callback,
            backend,
            control,
            exact: None,
            initial_parameters: None,
        },
    )
}

/// Run one prepared pass with optional exact-DE recovery state.
#[allow(clippy::type_complexity)]
pub(in super::super::super) fn run_optimization_pass_with_exact_checkpoint(
    prep: &PreparedSingleChannelEq,
    num_filters: usize,
    max_iter: usize,
    config: &OptimizerConfig,
    execution: OptimizationPassExecution<'_, '_, '_>,
) -> Result<
    (
        Vec<Biquad>,
        f64,
        Vec<f64>,
        Vec<autoeq_optim::optim::OptimizerRunEvidence>,
    ),
    Box<dyn Error>,
> {
    let context = OptimizationPassContext {
        objective_data: &prep.objective_data,
        args_template: &prep.args_template,
        peq_model: prep.peq_model,
        sample_rate: prep.sample_rate,
        normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
    };
    run_optimization_pass_with_context_and_exact_checkpoint(
        &context,
        num_filters,
        max_iter,
        config,
        execution,
    )
}

/// Run a pass using a prepared single- or multi-measurement objective.
#[allow(clippy::type_complexity)]
#[cfg(test)]
pub(in super::super::super) fn run_optimization_pass_with_context(
    context: &OptimizationPassContext<'_>,
    num_filters: usize,
    max_iter: usize,
    config: &OptimizerConfig,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
) -> Result<
    (
        Vec<Biquad>,
        f64,
        Vec<f64>,
        Vec<autoeq_optim::optim::OptimizerRunEvidence>,
    ),
    Box<dyn Error>,
> {
    run_optimization_pass_with_context_and_exact_checkpoint(
        context,
        num_filters,
        max_iter,
        config,
        OptimizationPassExecution {
            callback,
            backend,
            control,
            exact: None,
            initial_parameters: None,
        },
    )
}

/// Run one prepared pass with optional exact-DE recovery state.
#[allow(clippy::type_complexity)]
pub(in super::super::super) fn run_optimization_pass_with_context_and_exact_checkpoint(
    context: &OptimizationPassContext<'_>,
    num_filters: usize,
    max_iter: usize,
    config: &OptimizerConfig,
    execution: OptimizationPassExecution<'_, '_, '_>,
) -> Result<
    (
        Vec<Biquad>,
        f64,
        Vec<f64>,
        Vec<autoeq_optim::optim::OptimizerRunEvidence>,
    ),
    Box<dyn Error>,
> {
    let OptimizationPassExecution {
        callback,
        backend,
        control,
        exact,
        initial_parameters,
    } = execution;
    let has_exact_checkpoint = exact.is_some();
    if has_exact_checkpoint && config.refine {
        return Err("exact DE continuation cannot admit a local-refinement stage".into());
    }
    let mut optim_params = context.args_template.clone();
    // The pass count is the BASE count; a tilt-mapped template (marked by
    // resolved hinge bands) optimizes the pair on top of every pass.
    let tilt_extra = usize::from(optim_params.tilt_bands_hz.is_some()) * 2;
    optim_params.num_filters = num_filters + tilt_extra;
    optim_params.maxeval = max_iter;

    if optim_params.num_filters == 0 {
        let loss = autoeq_optim::optim::compute_fitness_penalties_ref(&[], context.objective_data);
        if !loss.is_finite() {
            return Err("identity EQ objective is not finite".into());
        }
        return Ok((Vec::new(), loss, Vec::new(), Vec::new()));
    }

    let (lower_bounds, upper_bounds) = autoeq_optim::optim::setup::setup_bounds(&optim_params);

    // Log per-filter frequency bounds for diagnostics
    {
        let ppf = autoeq_core::param_utils::params_per_filter(optim_params.peq_model);
        for i in 0..optim_params.num_filters {
            let freq_idx = i * ppf;
            let f_low = 10.0_f64.powf(lower_bounds[freq_idx]);
            let f_high = 10.0_f64.powf(upper_bounds[freq_idx]);
            let gain_idx = freq_idx + ppf - 1;
            log::debug!(
                "  Filter {} bounds: freq=[{:.1}, {:.1}] Hz, gain=[{:+.1}, {:+.1}] dB",
                i,
                f_low,
                f_high,
                lower_bounds[gain_idx],
                upper_bounds[gain_idx],
            );
        }
    }

    // Bounds already encode the configured gain policy. Modal-region boost
    // safety is handled by asymmetric/null-suppression and headroom terms; no
    // additional hard sub-Schroeder clamp is applied here.
    let mut x =
        autoeq_optim::optim::setup::initial_guess(&optim_params, &lower_bounds, &upper_bounds);
    if let Some(previous) = initial_parameters {
        if has_exact_checkpoint {
            return Err("exact DE continuation cannot admit an adaptive warm start".into());
        }
        let preserved = extend_previous_solution(
            &mut x,
            previous,
            &lower_bounds,
            &upper_bounds,
            context.peq_model,
        )?;
        if !preserved {
            log::info!(
                "Adaptive warm start includes bounded or structural changes; evaluating its new transfer before selection"
            );
        }
        // Fast analytical-LM pre-seed (~15 evals) polishes the extended (k-1) +
        // residual-peak vector before global search on real production backends
        // (never mutating seeds for test mock backends) so plateau early-exit
        // triggers much sooner on smooth EQ objectives.
        if control.is_none()
            && max_iter >= 100
            && backend.supports_controlled_runs()
            && let Some(lm_backend) = autoeq_optim::optim::registry::resolve("autoeq:lm")
        {
            let mut pre_params = optim_params.clone();
            pre_params.maxeval = 20;
            pre_params.algo = "autoeq:lm".to_string();
            let mut candidate_x = x.clone();
            let pre_before = autoeq_optim::optim::compute_fitness_penalties_ref(
                &candidate_x,
                context.objective_data,
            );
            if let Ok((_, pre_after)) = lm_backend.optimize(
                &mut candidate_x,
                &lower_bounds,
                &upper_bounds,
                context.objective_data.clone(),
                &pre_params,
                None,
            ) && pre_after.is_finite()
                && pre_after < pre_before
            {
                x = candidate_x;
            }
        }
    }
    // Preserve SmartInit diversity alongside the seeded initial vector `x`
    // (especially when `initial_parameters` is `None` and `x` is just the
    // generic `setup::initial_guess` placeholder). Exact DE recovery binds
    // `optim_params` in its identity hash and ignores seeds anyway.
    if !has_exact_checkpoint {
        optim_params.de_seed_quota = optim_params.de_seed_quota.max(2);
    }

    // CMA-ES and its local refinement consume one pass budget, rather than
    // each spending max_iter independently. Other native iteration semantics
    // and caller-supplied controls retain their existing contracts.
    let global_profile = backend.evaluation_budget_profile(
        &lower_bounds,
        &upper_bounds,
        &optim_params,
        None,
        max_iter,
    );
    let minimum_global = global_profile
        .as_ref()
        .and_then(|profile| profile.profile.as_ref())
        .map_or(1, |profile| profile.minimum_complete_batch);
    // Ordinary CMA-ES already floors its native budget at one complete batch.
    // Preserve that floor; explicit controlled runs continue to refuse budgets
    // too small for their declared complete search unit.
    let pass_budget = max_iter.max(minimum_global);
    let shared_budget = if control.is_none()
        && !has_exact_checkpoint
        && config.refine
        && backend.supports_controlled_runs()
        && global_profile.as_ref().is_some_and(|profile| {
            matches!(
                profile.backend.as_str(),
                "autoeq:cmaes" | "autoeq:de" | "autoeq:hybrid-lm"
            )
        }) {
        std::num::NonZeroUsize::new(pass_budget)
            .map(autoeq_optim::optim::run_control::OptimizerRunControl::new)
    } else {
        None
    };
    if shared_budget.is_some()
        && let Err(reason) = autoeq_optim::constraints::project_min_spacing(
            &x,
            &lower_bounds,
            &upper_bounds,
            context.peq_model,
            optim_params
                .min_spacing_oct
                .max(context.objective_data.min_spacing_oct),
        )
        && autoeq_optim::constraints::is_definite_spacing_infeasibility(&reason)
    {
        // Structural infeasibility must remain visible even when the solver's
        // minimum complete batch cannot fit the requested evaluation budget.
        return Err(reason.into());
    }
    // Reserve at most a fifth for local search, while fitting the global
    // solver's minimum batch. Unspent global evaluations remain available.
    let local_reserve = (pass_budget / 5).min(pass_budget.saturating_sub(minimum_global));
    let automatic_global = shared_budget.as_ref().map(|budget| {
        EqRunControl::new(
            budget,
            std::num::NonZeroUsize::new(pass_budget - local_reserve)
                .expect("nonzero shared budget"),
        )
    });
    let control = control.or(automatic_global.as_ref());

    // Global optimization
    let (callback, observer_stopped) = latch_observer_stop(callback);
    let stage_index = control.map(EqRunControl::stage_count);
    let global_result = match exact {
        Some(exact) => {
            if control.is_some() {
                Err(
                    "exact DE continuation cannot be combined with a controlled stage budget"
                        .into(),
                )
            } else {
                run_exact_de_optimizer(
                    &mut x,
                    &lower_bounds,
                    &upper_bounds,
                    context.objective_data.clone(),
                    &optim_params,
                    callback,
                    exact,
                )
            }
        }
        None => run_optimizer(
            backend,
            &mut x,
            &lower_bounds,
            &upper_bounds,
            context.objective_data.clone(),
            &optim_params,
            None,
            callback,
            control,
        ),
    };
    if let (Some(control), Some(index)) = (control, stage_index)
        && control.stage_count() > index
    {
        let (input, multi_input) = context.normalization_records();
        control.attach_stage_normalization(index, input, multi_input);
    }
    let mut global_evidence = global_result?;
    if observer_stopped.load(std::sync::atomic::Ordering::Acquire) {
        return Err(Box::new(OptimizerStopped));
    }

    if !global_evidence.converged {
        if global_evidence.best_effort {
            log::warn!(
                "  Global optimization did not fully converge: {}",
                global_evidence.status
            );
        } else {
            if let Some(loss) = super::super::super::helpers::resolution_refusal_identity_loss(
                context.objective_data,
                &global_evidence,
            ) {
                global_evidence.selected_for_output = false;
                let (single, multi) = context.normalization_records();
                global_evidence.input_normalization = single;
                global_evidence.multi_input_normalization = multi;
                return Ok((Vec::new(), loss, Vec::new(), vec![global_evidence]));
            }
            // Definite spacing infeasibility is typed so the adaptive
            // search can back off to fewer filters. Fixed-count passes
            // propagate it unchanged (Display preserves the message).
            if autoeq_optim::constraints::is_definite_spacing_infeasibility(&global_evidence.status)
            {
                return Err(Box::new(EqSpacingRefusal(global_evidence)));
            }
            return Err(format!(
                "global optimizer produced unusable result: {}",
                global_evidence.status
            )
            .into());
        }
    }
    // Emission-side envelope record: recompute the per-candidate limits from
    // the same objective data and refuse infeasible winners instead of
    // emitting them.
    crate::evidence_gate::verify_emission_candidate(
        context.candidate_id(false),
        &x,
        context.objective_data,
        &optim_params,
        &mut global_evidence,
    )
    .map_err(|reason| format!("prepared global candidate refused at emission: {reason}"))?;
    let global_loss = global_evidence
        .objective
        .ok_or("global optimizer did not return a finite objective")?;
    log::info!(
        "  Global optimizer result: {} (loss={:.6})",
        global_evidence.status,
        global_loss
    );
    let mut optimizer_evidence = vec![global_evidence];

    // Local refinement (COBYLA)
    let _optimizer_loss = if config.refine && !no_search_remaining(control) {
        if has_exact_checkpoint {
            return Err("exact DE continuation cannot admit a local-refinement stage".into());
        }
        log::info!(
            "  Running local refinement ({}) from global loss={:.6}",
            config.local_algo,
            global_loss
        );
        let x_before_refine = x.to_vec();
        let automatic_local = shared_budget.as_ref().and_then(|budget| {
            std::num::NonZeroUsize::new(budget.remaining_evaluations())
                .map(|remaining| EqRunControl::new(budget, remaining))
        });
        let local_control = automatic_local.as_ref().or(control);
        let stage_index = local_control.map(EqRunControl::stage_count);
        let local_result = run_optimizer(
            backend,
            &mut x,
            &lower_bounds,
            &upper_bounds,
            context.objective_data.clone(),
            &optim_params,
            Some(&optim_params.local_algo),
            None,
            local_control,
        );
        if let (Some(control), Some(index)) = (local_control, stage_index)
            && control.stage_count() > index
        {
            let (input, multi_input) = context.normalization_records();
            control.attach_stage_normalization(index, input, multi_input);
        }
        let (mut local_evidence, mut local_refused) = match local_result {
            Ok(evidence) => (evidence, false),
            Err(error) if error.is::<EqBudgetRefusal>() => (
                error
                    .downcast::<EqBudgetRefusal>()
                    .expect("checked refusal type")
                    .0,
                true,
            ),
            Err(error) => return Err(error),
        };
        if !local_evidence.converged {
            log::warn!(
                "  Local refinement did not fully converge: {}",
                local_evidence.status
            );
        }
        if !local_refused
            && let Err(reason) = crate::evidence_gate::verify_emission_candidate(
                context.candidate_id(true),
                &x,
                context.objective_data,
                &optim_params,
                &mut local_evidence,
            )
        {
            local_refused = true;
            local_evidence.confidence = autoeq_optim::optim::OptimizerConfidence::Unusable;
            local_evidence.status =
                format!("{}; emission_refused: {reason}", local_evidence.status);
            log::warn!(
                "Local refinement refused at emission; retaining verified global candidate: {reason}"
            );
        }
        let local_loss = local_evidence.objective.unwrap_or(f64::INFINITY);
        let use_local = !local_refused
            && local_evidence.confidence != autoeq_optim::optim::OptimizerConfidence::Unusable
            && local_loss < global_loss;
        local_evidence.selected_for_output = use_local;
        optimizer_evidence[0].selected_for_output = !use_local;
        optimizer_evidence.push(local_evidence);
        if use_local {
            log::info!(
                "  Local refinement: {:.6} -> {:.6} (improved {:.6})",
                global_loss,
                local_loss,
                global_loss - local_loss
            );
            local_loss
        } else {
            log::info!("  Local refinement did not improve, keeping global result");
            x.copy_from_slice(&x_before_refine);
            global_loss
        }
    } else {
        global_loss
    };

    // Apply boost and cut envelope clamps to the final result so deployed filters
    // respect the same gain limits used during fitness evaluation.
    let x_after_boost = if let Some(ref env) = context.objective_data.max_boost_envelope {
        autoeq_optim::optim::clamp_gains_to_envelope(&x, env, context.peq_model)
    } else {
        x.to_vec()
    };
    let mut x_final = if let Some(ref env) = context.objective_data.min_cut_envelope {
        autoeq_optim::optim::clamp_cuts_to_envelope(&x_after_boost, env, context.peq_model)
    } else {
        x_after_boost
    };
    clamp_combined_boost(
        &mut x_final,
        &context.objective_data.freqs,
        context.sample_rate,
        context.peq_model,
        context.objective_data.max_db,
    );
    zero_null_filling_boosts(
        &mut x_final,
        &context.objective_data.freqs,
        context.objective_data.null_suppression.as_deref(),
        context.peq_model,
    );
    let owned = autoeq_optim::optim::OwnedConstraintSpec::from_params(&optim_params)?;
    let final_candidate = autoeq_optim::optim::finalize_candidate(
        context.candidate_id(false),
        &x_final,
        context.objective_data,
        &owned.as_spec(),
    )?;
    let x_final = final_candidate.params;
    let final_loss = final_candidate.loss;
    for evidence in &mut optimizer_evidence {
        match context.normalization {
            OptimizationPassNormalization::Single(normalization) => {
                evidence.input_normalization = Some(normalization.clone());
            }
            OptimizationPassNormalization::Multi(normalization) => {
                evidence.multi_input_normalization = Some(normalization.clone());
            }
        }
        if evidence.selected_for_output {
            evidence.objective = Some(final_loss);
            evidence.constraint_report = Some(final_candidate.constrained.clone());
        }
    }

    // Convert to Biquad filters, pruning near-zero gain
    let peq = autoeq_core::x2peq::x2peq(&x_final, context.sample_rate, context.peq_model);
    let filters: Vec<Biquad> = peq
        .into_iter()
        .map(|(_weight, biquad)| biquad)
        .filter(|b| b.db_gain.abs() >= 0.05)
        .collect();

    Ok((filters, final_loss, x_final, optimizer_evidence))
}

fn run_exact_de_optimizer(
    x: &mut [f64],
    lower_bounds: &[f64],
    upper_bounds: &[f64],
    objective: autoeq_optim::optim::ObjectiveData,
    params: &autoeq_optim::OptimParams,
    mut progress: Option<autoeq_optim::optim::OptimProgressCallback>,
    exact: crate::eq::exact_recovery::ExactDERecoveryOptions,
) -> Result<autoeq_optim::optim::OptimizerRunEvidence, Box<dyn Error>> {
    let (source_run_identity, resume_state, mut persist) = exact.into_parts();
    let prepared_run_identity =
        bind_prepared_objective_identity(&source_run_identity, &objective, params)?;
    if let Some(state) = &resume_state {
        state
            .check_compatible(&prepared_run_identity)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
    }
    // A finalized checkpoint replay does not invoke the math save callback,
    // so seed the observer with the checkpoint supplied by the caller.
    let latest_checkpoint = Arc::new(Mutex::new(resume_state.clone()));
    let saved_checkpoint = Arc::clone(&latest_checkpoint);
    let save_identity = prepared_run_identity.clone();
    let save_callback = Box::new(move |checkpoint: &autoeq_optim::de::DECheckpoint| {
        let state = crate::eq::exact_recovery::ExactDERecoveryState::from_checkpoint(
            checkpoint.clone(),
            &save_identity,
        )?;
        persist(&state)?;
        let mut saved = saved_checkpoint
            .lock()
            .map_err(|_| "exact DE checkpoint observer was poisoned".to_owned())?;
        *saved = Some(state);
        Ok(())
    });
    let math_options = autoeq_optim::optim::setup::ExactDECheckpointOptions {
        checkpoint: resume_state.map(|state| state.checkpoint().clone()),
        run_identity: prepared_run_identity,
        save_callback,
    };
    let progress_callback: Box<
        dyn FnMut(&autoeq_optim::de::DEIntermediate) -> autoeq_optim::de::CallbackAction + Send,
    > = Box::new(move |intermediate| {
        progress
            .as_mut()
            .map_or(autoeq_optim::de::CallbackAction::Continue, |progress| {
                progress(intermediate.iter, intermediate.fun, None)
            })
    });
    let result =
        autoeq_optim::optim::setup::perform_optimization_with_run_descriptor_and_exact_checkpoint(
            params,
            &objective,
            math_options,
            progress_callback,
        )?;
    let exact_state = latest_checkpoint
        .lock()
        .map_err(|_| "exact DE checkpoint observer was poisoned".to_owned())?
        .clone()
        .ok_or("exact DE solver returned without a durable terminal checkpoint")?;
    let checkpoint = exact_state.checkpoint();
    let terminal = checkpoint
        .terminal
        .as_ref()
        .filter(|terminal| terminal.finalized)
        .ok_or("exact DE solver returned without a finalized terminal checkpoint")?;
    // The pinned public math checkpoint format marks callback cancellation
    // with this terminal message, but has no typed terminal-reason field.
    // Treat that version-specific state as cancellation, never as completion.
    if terminal.message == "Optimization stopped by callback" {
        return Err("exact DE observer cancellation cannot be emitted as completion".into());
    }
    if result.parameters.len() != x.len() {
        return Err(format!(
            "exact DE returned {} parameters for a {}-parameter pass",
            result.parameters.len(),
            x.len()
        )
        .into());
    }
    x.copy_from_slice(&result.parameters);
    let mut evidence = autoeq_optim::optim::OptimizerRunEvidence::from_backend_result(
        &result.descriptor.backend,
        Ok((result.descriptor.stopping_reason, result.objective_value)),
        x,
        lower_bounds,
        upper_bounds,
        params.maxeval,
        params.seed,
    );
    // The checkpoint count is cumulative across fresh-process recovery. The
    // journal separately records calls made by this process.
    evidence.evaluation_count = Some(
        checkpoint
            .evaluations
            .saturating_add(terminal.polish_evaluations),
    );
    Ok(evidence)
}
