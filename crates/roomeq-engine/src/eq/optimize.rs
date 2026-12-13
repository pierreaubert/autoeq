
use super::multi_eq_auto_optimizer_context::MultiEqAutoOptimizerContext;
use super::multi_eq_auto_optimizer_context::resolve_multi_measurement_auto_optimizer_config;
use super::prepared_single_channel_eq::prepare_single_channel_eq_with_normalization;
use super::prepared_single_channel_eq::prepare_single_channel_eq_with_spin;
#[cfg(test)]
use super::prepared_single_channel_eq::run_optimization_pass_with_context;
use super::prepared_single_channel_eq::{
    OptimizationPassContext, OptimizationPassExecution, OptimizationPassNormalization,
};
use super::prepared_single_channel_eq::{
    run_optimization_pass, run_optimization_pass_with_exact_checkpoint,
};
use super::resources::{self, EqResources};
pub use super::run_control::EqOptimizationResult;
use super::run_control::{
    ControlledEqError, ControlledEqOptimizationResult, EqBudgetRefusal, EqRunControl,
    no_search_remaining, run_optimizer, validation_objective,
};
use super::run_control::{OptimizerStopped, latch_observer_stop};
use crate::Curve;
use autoeq_optim::optim::run_control::OptimizerRunControl;
use autoeq_optim::optim::{OptimizerBackend, RealOptimizerBackend};
use math_audio_iir_fir::Biquad;
#[cfg(test)]
use roomeq_model::MultiMeasurementStrategy;
use roomeq_model::{MultiMeasurementConfig, OptimizerConfig};
use std::collections::HashMap;
use std::error::Error;
use std::num::NonZeroUsize;

#[path = "optimize/adaptive.rs"]
mod adaptive;
#[path = "optimize/apply.rs"]
mod apply;
#[path = "optimize/group.rs"]
mod group;
#[path = "optimize/helpers.rs"]
mod helpers;
#[path = "optimize/prepare.rs"]
mod prepare;
#[path = "optimize/recompiled.rs"]
mod recompiled;
#[cfg(test)]
#[path = "optimize/tests.rs"]
mod tests;
#[path = "optimize/types.rs"]
mod types;

pub(crate) use group::*;
pub(crate) use prepare::*;
pub use recompiled::*;

use adaptive::adaptive_filter_search;
use apply::apply_noise_aware_filter_threshold;
use apply::apply_total_boost_postpass;
use apply::apply_total_boost_postpass_for_objective;
use apply::apply_veto_postpass;
use apply::apply_veto_postpass_for_objective;
use helpers::uncertainty_scaled_optimizer_config;

/// Optimize EQ filters for a single channel using autoeq's workflow
///
/// # Arguments
/// * `curve` - Frequency response curve to optimize (on-axis measurement)
/// * `config` - Optimizer configuration
/// * `resources` - Optional target and impulse-response resources prepared by the workflow
/// * `sample_rate` - Sample rate for filter design
///
/// # Returns
/// * Tuple of (optimized Biquad filters, final loss value)
pub fn optimize_channel_eq(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<(Vec<Biquad>, f64), Box<dyn Error>> {
    optimize_channel_eq_detailed(curve, config, resources, sample_rate)
        .map(EqOptimizationResult::into_legacy)
}

/// Detailed variant of [`optimize_channel_eq`] retaining termination,
/// evaluation-budget, seed, constraint, restart, and confidence evidence.
pub fn optimize_channel_eq_detailed(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_inner(
        curve,
        config,
        resources,
        sample_rate,
        None,
        None,
        None,
        &RealOptimizerBackend::new(),
    )
}

pub(super) fn optimize_channel_eq_detailed_with_normalization_mean(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    normalization_mean_spl: f64,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_inner(
        curve,
        config,
        resources,
        sample_rate,
        Some(normalization_mean_spl),
        None,
        None,
        &RealOptimizerBackend::new(),
    )
}

/// Optimize one channel with the CEA-2034 spinorama curves required by the
/// speaker-score objective.
pub fn optimize_channel_eq_with_spin_detailed(
    curve: &Curve,
    spin_data: &HashMap<String, Curve>,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_inner(
        curve,
        config,
        resources,
        sample_rate,
        None,
        Some(spin_data),
        None,
        &RealOptimizerBackend::new(),
    )
}

/// Optimize EQ filters for a single channel with per-iteration progress callback
#[allow(dead_code)]
pub fn optimize_channel_eq_with_callback(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: autoeq_optim::optim::OptimProgressCallback,
) -> Result<(Vec<Biquad>, f64), Box<dyn Error>> {
    optimize_channel_eq_with_callback_detailed(curve, config, resources, sample_rate, callback)
        .map(EqOptimizationResult::into_legacy)
}

/// Callback variant retaining structured optimizer evidence.
pub fn optimize_channel_eq_with_callback_detailed(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: autoeq_optim::optim::OptimProgressCallback,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_inner(
        curve,
        config,
        resources,
        sample_rate,
        None,
        None,
        Some(callback),
        &RealOptimizerBackend::new(),
    )
}

/// Optimize a combined speaker group against one bass/treble target reference.
pub(crate) fn optimize_group_eq_with_upper_reference(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    // Only the combined main+sub response owns the broadband target. Individual
    // band-limited drivers must not use their out-of-passband noise as an anchor.
    let target = resources::target_curve(curve, resources);
    let reference =
        crate::spectral_align::upper_band_target_reference(curve, &target, config.max_freq);
    optimize_channel_eq_inner(
        curve,
        config,
        resources,
        sample_rate,
        reference,
        None,
        callback,
        &RealOptimizerBackend::new(),
    )
}

/// Forward iterative optimization: try 1..=max_filters, stop when improvement stalls.
#[expect(
    clippy::too_many_arguments,
    reason = "preserves preparation and optimizer inputs"
)]
fn optimize_channel_eq_adaptive(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    normalization_mean_spl: Option<f64>,
    spin_data: Option<&HashMap<String, Curve>>,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    let mut prep = if let Some(spin_data) = spin_data {
        prepare_single_channel_eq_with_spin(
            curve,
            config,
            resources,
            sample_rate,
            Some(spin_data),
            normalization_mean_spl,
        )?
    } else {
        prepare_single_channel_eq_with_normalization(
            curve,
            config,
            resources,
            sample_rate,
            normalization_mean_spl,
        )?
    };
    prep.objective_data = validation_objective(&prep.objective_data, control);
    let context = OptimizationPassContext {
        objective_data: &prep.objective_data,
        args_template: &prep.args_template,
        peq_model: prep.peq_model,
        sample_rate: prep.sample_rate,
        normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
    };
    let selection = adaptive_filter_search(&context, config, callback, backend, control)?;

    // Per-filter audibility veto (Stage 1 adjudication). Report-only by
    // default, so merely enabling the config records verdicts without
    // changing output.
    let (filters, loss, audibility_veto, veto_adjudication) = apply_veto_postpass(
        selection.filters,
        selection.loss,
        &prep,
        config,
        std::slice::from_ref(curve),
    );
    let (filters, loss) = apply_total_boost_postpass(filters, loss, &prep);
    log::info!(
        "  Adaptive EQ optimization: {} filters, final loss={:.6}",
        filters.len(),
        loss
    );
    Ok(EqOptimizationResult {
        filters,
        loss,
        optimizer_evidence: selection.optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        search_checkpoints: selection.search_checkpoints,
    })
}

#[allow(clippy::too_many_arguments)]
fn optimize_channel_eq_inner(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    normalization_mean_spl: Option<f64>,
    spin_data: Option<&HashMap<String, Curve>>,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_inner_with_control(
        curve,
        config,
        resources,
        sample_rate,
        normalization_mean_spl,
        spin_data,
        callback,
        backend,
        None,
        None,
    )
}

/// Optimize one channel with shared search and per-stage evaluation caps.
///
/// The supplied control spans adaptive passes and local refinement. Validation
/// and pruning scores are reported separately outside the search cap. Call
/// `request_cancel` or `request_deadline` on a control clone to close the gate;
/// this synchronous call must return before the worker can be considered joined.
/// Existing APIs retain their historical iteration budgets.
///
/// # Errors
/// Returns preparation, unsupported-backend, stop, preflight, or validation
/// failures with cumulative counters and completed stage records.
pub fn optimize_channel_eq_controlled_detailed(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    run_control: &OptimizerRunControl,
    stage_budget: NonZeroUsize,
) -> Result<ControlledEqOptimizationResult, ControlledEqError> {
    let control = EqRunControl::new(run_control, stage_budget);
    let result = control.check_terminal().and_then(|()| {
        optimize_channel_eq_inner_with_control(
            curve,
            config,
            resources,
            sample_rate,
            None,
            None,
            callback,
            &RealOptimizerBackend::new(),
            Some(&control),
            None,
        )
    });
    control.finish(result)
}

/// Run one supported single-channel AutoEQ DE optimization with safe-barrier
/// checkpoint persistence or exact continuation.
///
/// This additive entry point refuses adaptive passes, local refinement, and
/// unseeded runs before starting the solver. The caller must bind the saved
/// checkpoint identity to its complete source/configuration identity.
///
/// # Errors
/// Returns an error when the request is not one seeded AutoEQ DE pass, when
/// adaptive/local refinement is enabled, or when checkpoint validation or
/// durable persistence fails.
pub fn optimize_channel_eq_with_exact_de_checkpoint_detailed(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    exact: super::exact_recovery::ExactDERecoveryOptions,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    if exact
        .checkpoint()
        .as_ref()
        .and_then(|state| state.checkpoint().terminal.as_ref())
        .is_some_and(|terminal| terminal.message == "Optimization stopped by callback")
    {
        return Err(
            "exact DE recovery refuses a checkpoint terminated by observer cancellation".into(),
        );
    }
    if config.refine {
        return Err("exact DE recovery does not support local refinement".into());
    }
    if config.min_filter_improvement > 0.0 && config.num_filters > 1 {
        return Err("exact DE recovery does not support adaptive filter selection".into());
    }
    if config.num_filters == 0 {
        return Err("exact DE recovery requires at least one PEQ filter".into());
    }
    let backend = autoeq_optim::optim::registry::resolve(&config.algorithm)
        .ok_or_else(|| format!("unknown optimizer backend: {}", config.algorithm))?;
    if !backend.name().eq_ignore_ascii_case("autoeq:de") {
        return Err(format!(
            "exact DE recovery supports only AutoEQ DE; resolved {}",
            backend.name()
        )
        .into());
    }
    if config.seed.is_none() {
        return Err("exact DE recovery requires an explicit optimizer seed".into());
    }
    optimize_channel_eq_inner_with_control(
        curve,
        config,
        resources,
        sample_rate,
        None,
        None,
        callback,
        &RealOptimizerBackend::new(),
        None,
        Some(exact),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "preserves legacy inputs and adds optional control"
)]
fn optimize_channel_eq_inner_with_control(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    normalization_mean_spl: Option<f64>,
    spin_data: Option<&HashMap<String, Curve>>,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
    exact: Option<super::exact_recovery::ExactDERecoveryOptions>,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    if exact.is_some() && config.refine {
        return Err("exact DE recovery does not support local refinement".into());
    }
    let measurement_quality = autoeq_optim::measurements::assess_measurement_quality(curve);
    let mut uncertainty_scaled_config =
        uncertainty_scaled_optimizer_config(config, &measurement_quality);
    apply_noise_aware_filter_threshold(
        &mut uncertainty_scaled_config,
        std::slice::from_ref(curve),
        None,
    );
    let config = &uncertainty_scaled_config;

    // A progress observer must not disable the requested adaptive selection.
    if config.min_filter_improvement > 0.0 && config.num_filters > 1 {
        if exact.is_some() {
            return Err("exact DE recovery does not support adaptive filter selection".into());
        }
        return optimize_channel_eq_adaptive(
            curve,
            config,
            resources,
            sample_rate,
            normalization_mean_spl,
            spin_data,
            callback,
            backend,
            control,
        );
    }

    // Single-pass optimization when adaptive selection is disabled.
    let mut prep = if let Some(spin_data) = spin_data {
        prepare_single_channel_eq_with_spin(
            curve,
            config,
            resources,
            sample_rate,
            Some(spin_data),
            normalization_mean_spl,
        )?
    } else {
        prepare_single_channel_eq_with_normalization(
            curve,
            config,
            resources,
            sample_rate,
            normalization_mean_spl,
        )?
    };
    prep.objective_data = validation_objective(&prep.objective_data, control);
    let (filters, loss, _x, optimizer_evidence) = match exact {
        Some(exact) => run_optimization_pass_with_exact_checkpoint(
            &prep,
            config.num_filters,
            config.max_iter,
            config,
            OptimizationPassExecution {
                callback,
                backend,
                control,
                exact: Some(exact),
                initial_parameters: None,
            },
        )?,
        None => run_optimization_pass(
            &prep,
            config.num_filters,
            config.max_iter,
            config,
            callback,
            backend,
            control,
        )?,
    };

    // Same Stage 1 veto as the adaptive path: the legacy single-pass path
    // never ran elimination, so without this its micro filters ship
    // unexamined. Report-only by default.
    let (filters, loss, audibility_veto, veto_adjudication) =
        apply_veto_postpass(filters, loss, &prep, config, std::slice::from_ref(curve));
    let (filters, loss) = apply_total_boost_postpass(filters, loss, &prep);

    log::info!(
        "EQ optimization: {} filters, final loss={:.6}",
        filters.len(),
        loss
    );

    Ok(EqOptimizationResult {
        filters,
        loss,
        optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        search_checkpoints: Vec::new(),
    })
}

/// Optimize EQ filters across multiple measurement curves simultaneously.
///
/// Finds a single shared EQ that works well across all measurements,
/// using the configured multi-measurement strategy to combine per-curve losses.
///
/// # Arguments
/// * `curves` - Multiple frequency response curves (different positions/measurements)
/// * `config` - Optimizer configuration
/// * `multi_config` - Multi-measurement strategy configuration
/// * `resources` - Optional target and impulse-response resources prepared by the workflow
/// * `sample_rate` - Sample rate for filter design
///
/// # Returns
/// * Tuple of (optimized Biquad filters, final loss value)
#[allow(dead_code)]
pub fn optimize_channel_eq_multi(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<(Vec<Biquad>, f64), Box<dyn Error>> {
    optimize_channel_eq_multi_detailed(curves, config, multi_config, resources, sample_rate)
        .map(EqOptimizationResult::into_legacy)
}

/// Detailed multi-measurement variant retaining optimizer evidence.
pub fn optimize_channel_eq_multi_detailed(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_multi_inner(
        curves,
        config,
        multi_config,
        resources,
        sample_rate,
        None,
        &RealOptimizerBackend::new(),
    )
}

#[allow(dead_code)]
pub fn optimize_channel_eq_multi_with_auto_optimizer(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    auto_context: MultiEqAutoOptimizerContext,
) -> Result<(Vec<Biquad>, f64), Box<dyn Error>> {
    optimize_channel_eq_multi_with_auto_optimizer_detailed(
        curves,
        config,
        multi_config,
        resources,
        sample_rate,
        auto_context,
    )
    .map(EqOptimizationResult::into_legacy)
}

pub fn optimize_channel_eq_multi_with_auto_optimizer_detailed(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    auto_context: MultiEqAutoOptimizerContext,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    let resolved_config =
        resolve_multi_measurement_auto_optimizer_config(curves, config, auto_context);
    optimize_channel_eq_multi_inner(
        curves,
        &resolved_config,
        multi_config,
        resources,
        sample_rate,
        None,
        &RealOptimizerBackend::new(),
    )
}

/// Auto-optimizer variant retaining per-iteration progress reporting.
#[allow(clippy::too_many_arguments)]
pub fn optimize_channel_eq_multi_with_auto_optimizer_and_callback_detailed(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    auto_context: MultiEqAutoOptimizerContext,
    callback: autoeq_optim::optim::OptimProgressCallback,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    let resolved_config =
        resolve_multi_measurement_auto_optimizer_config(curves, config, auto_context);
    optimize_channel_eq_multi_inner(
        curves,
        &resolved_config,
        multi_config,
        resources,
        sample_rate,
        Some(callback),
        &RealOptimizerBackend::new(),
    )
}

/// Optimize EQ across multiple measurement curves with per-iteration progress callback
#[allow(dead_code)]
pub fn optimize_channel_eq_multi_with_callback(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: autoeq_optim::optim::OptimProgressCallback,
) -> Result<(Vec<Biquad>, f64), Box<dyn Error>> {
    optimize_channel_eq_multi_with_callback_detailed(
        curves,
        config,
        multi_config,
        resources,
        sample_rate,
        callback,
    )
    .map(EqOptimizationResult::into_legacy)
}

/// Callback variant retaining structured optimizer evidence.
pub fn optimize_channel_eq_multi_with_callback_detailed(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: autoeq_optim::optim::OptimProgressCallback,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_multi_inner(
        curves,
        config,
        multi_config,
        resources,
        sample_rate,
        Some(callback),
        &RealOptimizerBackend::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn optimize_channel_eq_multi_inner(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_multi_inner_with_control(
        curves,
        config,
        multi_config,
        resources,
        sample_rate,
        callback,
        backend,
        None,
    )
}

/// Optimize shared EQ across measurements under one search evaluation cap.
///
/// Each global or refinement invocation receives a fresh stage quota, while
/// total search, component counts, cancellation, and deadline state are shared.
/// Validation is counted separately. The supplied observer covers global search.
///
/// # Errors
/// Returns preparation, stop, preflight, or validation failures with run evidence.
#[expect(
    clippy::too_many_arguments,
    reason = "adds explicit run controls to existing multi-EQ inputs"
)]
pub fn optimize_channel_eq_multi_controlled_detailed(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    run_control: &OptimizerRunControl,
    stage_budget: NonZeroUsize,
) -> Result<ControlledEqOptimizationResult, ControlledEqError> {
    let control = EqRunControl::new(run_control, stage_budget);
    let result = control.check_terminal().and_then(|()| {
        optimize_channel_eq_multi_inner_with_control(
            curves,
            config,
            multi_config,
            resources,
            sample_rate,
            callback,
            &RealOptimizerBackend::new(),
            Some(&control),
        )
    });
    control.finish(result)
}

#[expect(
    clippy::too_many_arguments,
    reason = "preserves legacy inputs and adds optional control"
)]
fn optimize_channel_eq_multi_inner_with_control(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    let (primary, optim_params, effective_config, input_normalization) =
        prepare_multi_measurement_objective_recorded(
            curves,
            config,
            multi_config,
            resources,
            sample_rate,
        )?;
    let config = &effective_config;
    let primary = validation_objective(&primary, control);
    let final_objective = primary.clone();

    if config.min_filter_improvement > 0.0 && config.num_filters > 1 {
        return optimize_channel_eq_multi_adaptive_prepared(
            curves,
            config,
            primary,
            optim_params,
            input_normalization,
            sample_rate,
            callback,
            backend,
            control,
        );
    }

    if optim_params.num_filters == 0 {
        let loss = autoeq_optim::optim::compute_fitness_penalties_ref(&[], &final_objective);
        if !loss.is_finite() {
            return Err("identity EQ objective is not finite".into());
        }
        return Ok(EqOptimizationResult {
            filters: Vec::new(),
            loss,
            optimizer_evidence: Vec::new(),
            audibility_veto: Vec::new(),
            veto_adjudication: None,
            search_checkpoints: Vec::new(),
        });
    }

    // Setup bounds and initial guess
    let (lower_bounds, upper_bounds) = autoeq_optim::optim::setup::setup_bounds(&optim_params);
    let mut x =
        autoeq_optim::optim::setup::initial_guess(&optim_params, &lower_bounds, &upper_bounds);

    // Clone objective data for potential local refinement
    let primary_for_refine = if config.refine {
        Some(primary.clone())
    } else {
        None
    };

    // Run global optimization
    let (callback, observer_stopped) = latch_observer_stop(callback);
    let stage_index = control.map(EqRunControl::stage_count);
    let global_result = run_optimizer(
        backend,
        &mut x,
        &lower_bounds,
        &upper_bounds,
        primary,
        &optim_params,
        None,
        callback,
        control,
    );
    if let (Some(control), Some(index)) = (control, stage_index)
        && control.stage_count() > index
    {
        control.attach_stage_normalization(index, None, Some(input_normalization.clone()));
    }
    let mut global_evidence = global_result?;
    if observer_stopped.load(std::sync::atomic::Ordering::Acquire) {
        return Err(Box::new(OptimizerStopped));
    }

    if !global_evidence.converged {
        if global_evidence.best_effort {
            log::warn!(
                "  Multi-measurement global optimization did not fully converge: {}",
                global_evidence.status
            );
        } else {
            if let Some(loss) =
                super::helpers::resolution_refusal_identity_loss(&final_objective, &global_evidence)
            {
                global_evidence.selected_for_output = false;
                global_evidence.multi_input_normalization = Some(input_normalization);
                return Ok(EqOptimizationResult {
                    filters: Vec::new(),
                    loss,
                    optimizer_evidence: vec![global_evidence],
                    audibility_veto: Vec::new(),
                    veto_adjudication: None,
                    search_checkpoints: Vec::new(),
                });
            }
            return Err(format!(
                "multi-measurement global optimizer produced unusable result: {}",
                global_evidence.status
            )
            .into());
        }
    }
    // Emission-side envelope record: recompute the per-candidate limits from
    // the same objective data and refuse infeasible winners instead of
    // emitting them. Dispatchers already finalize production winners; this
    // attaches the diagnostics and judges mock-backed paths alike.
    crate::evidence_gate::verify_emission_candidate(
        "multi-measurement-global",
        &x,
        &final_objective,
        &optim_params,
        &mut global_evidence,
    )
    .map_err(|reason| {
        format!("multi-measurement global candidate refused at emission: {reason}")
    })?;
    let global_loss = global_evidence
        .objective
        .ok_or("multi-measurement optimizer did not return a finite objective")?;
    let mut optimizer_evidence = vec![global_evidence];

    // Local refinement (COBYLA) to polish the global solution.
    //
    // Local optimizers are not guaranteed to monotonically improve their
    // input — for some seeds the cobyla refine produces a worse point
    // than DE found (regression surfaced by the multi-channel
    // small_stereo_2_2_group QA case after the C-FFI nlopt → pure-Rust
    // cobyla swap). Snapshot the global result and roll back if the
    // refine regresses.
    let _optimizer_loss =
        if let Some(refine_data) = primary_for_refine.filter(|_| !no_search_remaining(control)) {
            log::info!(
                "  Running local refinement ({}) from global loss={:.6}",
                config.local_algo,
                global_loss
            );
            let x_before_refine = x.to_vec();
            let refine_snapshot = refine_data.clone();
            let stage_index = control.map(EqRunControl::stage_count);
            let local_result = run_optimizer(
                backend,
                &mut x,
                &lower_bounds,
                &upper_bounds,
                refine_data,
                &optim_params,
                Some(&optim_params.local_algo),
                None,
                control,
            );
            if let (Some(control), Some(index)) = (control, stage_index)
                && control.stage_count() > index
            {
                control.attach_stage_normalization(index, None, Some(input_normalization.clone()));
            }
            let (mut local_evidence, local_refused) = match local_result {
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
                    "  Multi-measurement local refinement did not fully converge: {}",
                    local_evidence.status
                );
            }
            if !local_refused
                && let Err(reason) = crate::evidence_gate::verify_emission_candidate(
                    "multi-measurement-refine",
                    &x,
                    &refine_snapshot,
                    &optim_params,
                    &mut local_evidence,
                )
            {
                log::warn!(
                    "  Multi-measurement local refine refused at emission ({reason}); rolling back to global result"
                );
                local_evidence.confidence = autoeq_optim::optim::OptimizerConfidence::Unusable;
            }
            let local_loss = local_evidence.objective.unwrap_or(f64::INFINITY);
            let use_local = local_evidence.confidence
                != autoeq_optim::optim::OptimizerConfidence::Unusable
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
                log::info!(
                    "  Local refinement did not improve ({:.6} -> {:.6}), keeping global result",
                    global_loss,
                    local_loss
                );
                x.copy_from_slice(&x_before_refine);
                global_loss
            }
        } else {
            global_loss
        };

    let x_after_boost = if let Some(envelope) = &config.max_boost_envelope {
        autoeq_optim::optim::clamp_gains_to_envelope(&x, envelope, optim_params.peq_model)
    } else {
        x.to_vec()
    };
    let x_final = if let Some(envelope) = &config.min_cut_envelope {
        autoeq_optim::optim::clamp_cuts_to_envelope(
            &x_after_boost,
            envelope,
            optim_params.peq_model,
        )
    } else {
        x_after_boost
    };
    let owned = autoeq_optim::optim::OwnedConstraintSpec::from_params(&optim_params)?;
    let final_candidate = autoeq_optim::optim::finalize_candidate(
        "multi-measurement-final",
        &x_final,
        &final_objective,
        &owned.as_spec(),
    )?;
    let x_final = final_candidate.params;
    let final_loss = final_candidate.loss;
    for evidence in &mut optimizer_evidence {
        evidence.multi_input_normalization = Some(input_normalization.clone());
        if evidence.selected_for_output {
            evidence.objective = Some(final_loss);
            evidence.constraint_report = Some(final_candidate.constrained.clone());
        }
    }
    let peq = autoeq_core::x2peq::x2peq(&x_final, sample_rate, optim_params.peq_model);
    let filters: Vec<Biquad> = peq
        .into_iter()
        .map(|(_weight, biquad)| biquad)
        .filter(|b| b.db_gain.abs() >= 0.05)
        .collect();

    log::info!(
        "Multi-measurement EQ optimization ({:?}): {} filters, final loss={:.6}",
        multi_config.strategy,
        filters.len(),
        final_loss
    );

    let (filters, final_loss, audibility_veto, veto_adjudication) =
        apply_veto_postpass_for_objective(filters, final_loss, &final_objective, config, curves);
    let (filters, final_loss) =
        apply_total_boost_postpass_for_objective(filters, final_loss, &final_objective);
    Ok(EqOptimizationResult {
        filters,
        loss: final_loss,
        optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        search_checkpoints: Vec::new(),
    })
}

/// Multi-measurement adaptive path sharing the same prepared joint objective
/// across every filter-count pass.
#[expect(
    clippy::too_many_arguments,
    reason = "preserves the multi-measurement preparation and controlled-run inputs"
)]
fn optimize_channel_eq_multi_adaptive_prepared(
    curves: &[Curve],
    config: &OptimizerConfig,
    objective_data: autoeq_optim::optim::ObjectiveData,
    args_template: autoeq_optim::OptimParams,
    normalization: roomeq_model::MultiInputNormalizationEvidence,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    let context = OptimizationPassContext {
        objective_data: &objective_data,
        args_template: &args_template,
        peq_model: args_template.peq_model,
        sample_rate,
        normalization: OptimizationPassNormalization::Multi(&normalization),
    };
    let selection = adaptive_filter_search(&context, config, callback, backend, control)?;
    let (filters, loss, audibility_veto, veto_adjudication) = apply_veto_postpass_for_objective(
        selection.filters,
        selection.loss,
        &objective_data,
        config,
        curves,
    );
    let (filters, loss) = apply_total_boost_postpass_for_objective(filters, loss, &objective_data);
    let mut optimizer_evidence = selection.optimizer_evidence;
    for evidence in &mut optimizer_evidence {
        evidence.multi_input_normalization = Some(normalization.clone());
        if evidence.selected_for_output {
            evidence.objective = Some(loss);
        }
    }
    Ok(EqOptimizationResult {
        filters,
        loss,
        optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        search_checkpoints: Vec::new(),
    })
}

#[cfg(test)]
mod harman_regression_tests {
    use super::*;
    use ndarray::Array1;

    use roomeq_model::target_tilt::build_complete_target_curve;
    use roomeq_model::{TargetResponseConfig, TargetShape, UserPreference};

    fn make_curve_with_freqs(freqs: Vec<f64>, spl: Vec<f64>) -> Curve {
        Curve {
            freq: Array1::from_vec(freqs),
            spl: Array1::from_vec(spl),
            phase: None,
            ..Default::default()
        }
    }

    fn harman_curve(freqs: &[f64], bass_shelf_db: f64) -> Curve {
        let config = TargetResponseConfig {
            shape: TargetShape::Harman,
            preference: UserPreference {
                bass_shelf_db,
                bass_shelf_freq: 200.0,
                ..Default::default()
            },
            ..Default::default()
        };
        build_complete_target_curve(&Array1::from_vec(freqs.to_vec()), &config)
    }

    /// Regression test: optimization should not produce NaN or Inf loss with Harman target
    #[test]
    fn test_harman_target_no_nan_loss() {
        let freqs = vec![100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0];
        let spl = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let curve = make_curve_with_freqs(freqs, spl);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 1000,
            population: 10,
            seed: Some(42),
            tolerance: 1e-3,
            atolerance: 1e-3,
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq(&curve, &config, None, 48000.0);
        assert!(
            result.is_ok(),
            "Optimization should succeed with Harman target"
        );

        let (_, loss) = result.unwrap();
        assert!(loss.is_finite(), "Loss should be finite, got {}", loss);
        assert!(loss >= 0.0, "Loss should be non-negative");
    }

    /// Regression test: Harman target curve at reference frequency should be ~0 dB
    #[test]
    fn test_harman_target_reference_frequency() {
        let freqs: Vec<f64> = (0..100)
            .map(|i| 20.0 * (1000.0 / 20.0_f64).powf(i as f64 / 99.0))
            .collect();
        let curve = harman_curve(&freqs, 0.0);

        let idx_ref = freqs
            .iter()
            .position(|f| (f - 1000.0).abs() < freqs[1] - freqs[0])
            .unwrap_or(freqs.len() / 2);

        assert!(
            curve.spl[idx_ref].abs() < 0.1,
            "At 1kHz reference, target should be ~0 dB, got {:.4}",
            curve.spl[idx_ref]
        );
    }

    /// Regression test: Harman target with bass boost adds bass below shelf freq
    #[test]
    fn test_harman_target_with_bass_boost() {
        let freqs: Vec<f64> = (0..100)
            .map(|i| 20.0 * (1000.0 / 20.0_f64).powf(i as f64 / 99.0))
            .collect();
        let curve = harman_curve(&freqs, 6.0);

        let freq_step = freqs[1] - freqs[0];

        let idx_bass = freqs
            .iter()
            .position(|f| (f - 100.0).abs() < freq_step * 2.0)
            .unwrap_or(5);
        assert!(
            curve.spl[idx_bass] > 4.0,
            "At 100Hz with +6dB bass boost, should have >4dB boost, got {:.2}",
            curve.spl[idx_bass]
        );

        let idx_ref = freqs
            .iter()
            .position(|f| (f - 1000.0).abs() < freq_step * 2.0)
            .unwrap_or(freqs.len() / 2);
        assert!(
            curve.spl[idx_ref].abs() < 0.5,
            "At 1kHz reference, should be ~0 dB, got {:.4}",
            curve.spl[idx_ref]
        );
    }

    /// Regression test: Harman target has downward tilt at high frequencies
    #[test]
    fn test_harman_target_high_frequency_tilt() {
        let freqs: Vec<f64> = (0..100)
            .map(|i| 20.0 * (1000.0 / 20.0_f64).powf(i as f64 / 99.0))
            .collect();
        let curve = harman_curve(&freqs, 0.0);

        let freq_step = freqs[1] - freqs[0];

        let idx_low = freqs
            .iter()
            .position(|f| (f - 200.0).abs() < freq_step * 2.0)
            .unwrap_or(10);
        let idx_high = freqs.len() - 1;

        assert!(
            curve.spl[idx_high] < curve.spl[idx_low] - 1.0,
            "High freq should be significantly below low freq (tilt), got low={:.2}, high={:.2}",
            curve.spl[idx_low],
            curve.spl[idx_high]
        );
    }
}

#[cfg(test)]
mod controlled_pipeline_tests {
    use super::*;
    use autoeq_optim::optim::OptimizerDispatchOutcome;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    fn curve() -> Curve {
        let frequencies: Vec<f64> = (0..96)
            .map(|i| 30.0 * (100.0_f64).powf(i as f64 / 95.0))
            .collect();
        let levels = frequencies
            .iter()
            .map(|frequency| {
                let distance = (frequency / 250.0).log2();
                6.0 * (-0.5 * (distance / 0.4).powi(2)).exp()
            })
            .collect::<Vec<_>>();
        Curve {
            freq: frequencies.into(),
            spl: levels.into(),
            ..Default::default()
        }
    }

    fn config() -> OptimizerConfig {
        OptimizerConfig {
            algorithm: "autoeq:cobra".into(),
            local_algo: "autoeq:cobyla".into(),
            min_freq: 40.0,
            max_freq: 2500.0,
            num_filters: 1,
            max_iter: 100_000,
            seed: Some(42),
            refine: false,
            ..Default::default()
        }
    }

    fn positive(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn assert_drained(snapshot: &autoeq_optim::optim::run_control::OptimizerRunSnapshot) {
        assert_eq!(snapshot.evaluations_in_flight, 0);
        assert_eq!(snapshot.validation_evaluations_in_flight, 0);
        assert_eq!(snapshot.evaluations_started, snapshot.evaluations_completed);
        assert!(snapshot.evaluations_started <= snapshot.evaluation_budget);
    }

    fn exact_options(
        checkpoint: Option<crate::eq::exact_recovery::ExactDERecoveryState>,
        saved: Arc<Mutex<Option<crate::eq::exact_recovery::ExactDERecoveryState>>>,
        save_calls: Arc<AtomicUsize>,
    ) -> crate::eq::exact_recovery::ExactDERecoveryOptions {
        crate::eq::exact_recovery::ExactDERecoveryOptions::new(
            "room-recovery/channel:front-left/objective-v1",
            checkpoint,
            Box::new(move |checkpoint| {
                save_calls.fetch_add(1, Ordering::Relaxed);
                *saved
                    .lock()
                    .map_err(|_| "test checkpoint mutex poisoned".to_owned())? =
                    Some(checkpoint.clone());
                Ok(())
            }),
        )
        .expect("valid engine-owned exact recovery options")
    }

    #[test]
    fn exact_terminal_checkpoint_replay_preserves_filters_and_logical_count() {
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        config.strategy = "rand1bin".into();
        config.num_filters = 1;
        config.max_iter = 48;
        config.population = 4;
        config.seed = Some(42);
        config.refine = false;
        config.min_filter_improvement = 0.0;

        let saved = Arc::new(Mutex::new(None));
        let first_save_calls = Arc::new(AtomicUsize::new(0));
        let first_progress_calls = Arc::new(AtomicUsize::new(0));
        let progress_counter = Arc::clone(&first_progress_calls);
        let first = optimize_channel_eq_with_exact_de_checkpoint_detailed(
            &curve(),
            &config,
            None,
            48_000.0,
            Some(Box::new(move |_, _, _| {
                progress_counter.fetch_add(1, Ordering::Relaxed);
                autoeq_optim::de::CallbackAction::Continue
            })),
            exact_options(None, Arc::clone(&saved), Arc::clone(&first_save_calls)),
        )
        .expect("fresh exact DE should finish");
        let checkpoint = saved
            .lock()
            .expect("test checkpoint mutex")
            .clone()
            .expect("fresh exact run persisted checkpoints");
        let terminal = checkpoint
            .checkpoint()
            .terminal
            .as_ref()
            .expect("terminal state was persisted");
        assert!(terminal.finalized);
        assert!(checkpoint.checkpoint().generation > 0);
        assert!(first_progress_calls.load(Ordering::Relaxed) > 0);
        assert!(first_save_calls.load(Ordering::Relaxed) > 1);

        let resumed_save_calls = Arc::new(AtomicUsize::new(0));
        let resumed_progress_calls = Arc::new(AtomicUsize::new(0));
        let progress_counter = Arc::clone(&resumed_progress_calls);
        let resumed_saved = Arc::new(Mutex::new(None));
        let resumed = optimize_channel_eq_with_exact_de_checkpoint_detailed(
            &curve(),
            &config,
            None,
            48_000.0,
            Some(Box::new(move |_, _, _| {
                progress_counter.fetch_add(1, Ordering::Relaxed);
                autoeq_optim::de::CallbackAction::Continue
            })),
            exact_options(
                Some(checkpoint),
                resumed_saved,
                Arc::clone(&resumed_save_calls),
            ),
        )
        .expect("finalized exact checkpoint should reconstruct without search");

        assert_eq!(first.loss.to_bits(), resumed.loss.to_bits());
        assert_eq!(first.filters.len(), resumed.filters.len());
        for (first_filter, resumed_filter) in first.filters.iter().zip(&resumed.filters) {
            assert_eq!(
                format!("{:?}", first_filter.filter_type),
                format!("{:?}", resumed_filter.filter_type)
            );
            assert_eq!(first_filter.freq.to_bits(), resumed_filter.freq.to_bits());
            assert_eq!(first_filter.srate.to_bits(), resumed_filter.srate.to_bits());
            assert_eq!(first_filter.q.to_bits(), resumed_filter.q.to_bits());
            assert_eq!(
                first_filter.db_gain.to_bits(),
                resumed_filter.db_gain.to_bits()
            );
        }
        assert_eq!(
            first.optimizer_evidence[0].evaluation_count,
            resumed.optimizer_evidence[0].evaluation_count,
            "logical cumulative DE count must survive terminal replay"
        );
        assert_eq!(resumed_progress_calls.load(Ordering::Relaxed), 0);
        assert_eq!(resumed_save_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn exact_mode_refuses_refinement_and_identity_filter_before_dispatch() {
        for (refine, num_filters) in [(true, 1), (false, 0)] {
            let mut config = config();
            config.algorithm = "autoeq:de".into();
            config.seed = Some(42);
            config.refine = refine;
            config.num_filters = num_filters;
            let save_calls = Arc::new(AtomicUsize::new(0));
            let save_counter = Arc::clone(&save_calls);
            let result = optimize_channel_eq_with_exact_de_checkpoint_detailed(
                &curve(),
                &config,
                None,
                48_000.0,
                None,
                crate::eq::exact_recovery::ExactDERecoveryOptions::new(
                    "room-recovery/refusal",
                    None,
                    Box::new(move |_| {
                        save_counter.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    }),
                )
                .expect("valid refusal options"),
            );
            assert!(result.is_err());
            assert_eq!(save_calls.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn exact_callback_stop_cannot_replay_as_success() {
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        config.strategy = "rand1bin".into();
        config.num_filters = 1;
        config.max_iter = 48;
        config.population = 4;
        config.seed = Some(42);
        config.refine = false;
        config.min_filter_improvement = 0.0;

        let saved = Arc::new(Mutex::new(None));
        let first_save_calls = Arc::new(AtomicUsize::new(0));
        let stop_result = optimize_channel_eq_with_exact_de_checkpoint_detailed(
            &curve(),
            &config,
            None,
            48_000.0,
            Some(Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Stop)),
            exact_options(None, Arc::clone(&saved), Arc::clone(&first_save_calls)),
        );
        assert!(
            stop_result.is_err(),
            "observer Stop must not produce a candidate"
        );
        assert!(first_save_calls.load(Ordering::Relaxed) >= 1);
        let cancelled_checkpoint = saved
            .lock()
            .expect("test checkpoint mutex")
            .clone()
            .expect("the checkpoint save callback observed the cancellation state");
        let terminal = cancelled_checkpoint
            .checkpoint()
            .terminal
            .as_ref()
            .expect("callback stop is represented as a terminal checkpoint");
        assert!(terminal.finalized);
        assert_eq!(terminal.message, "Optimization stopped by callback");

        let replay_save_calls = Arc::new(AtomicUsize::new(0));
        let replay_progress_calls = Arc::new(AtomicUsize::new(0));
        let progress_counter = Arc::clone(&replay_progress_calls);
        let replay = optimize_channel_eq_with_exact_de_checkpoint_detailed(
            &curve(),
            &config,
            None,
            48_000.0,
            Some(Box::new(move |_, _, _| {
                progress_counter.fetch_add(1, Ordering::Relaxed);
                autoeq_optim::de::CallbackAction::Continue
            })),
            exact_options(
                Some(cancelled_checkpoint),
                Arc::new(Mutex::new(None)),
                Arc::clone(&replay_save_calls),
            ),
        );
        assert!(
            replay.is_err(),
            "a saved cancellation cannot replay as success"
        );
        assert_eq!(replay_progress_calls.load(Ordering::Relaxed), 0);
        assert_eq!(replay_save_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn controlled_pipeline_nsga_front_validation_survives_exact_search_cap() {
        for algorithm in ["autoeq:nsga2", "autoeq:nsga3"] {
            for multi in [false, true] {
                let mut config = config();
                config.algorithm = algorithm.into();
                config.population = 16;
                let control = OptimizerRunControl::new(positive(16));
                let output = if multi {
                    optimize_channel_eq_multi_controlled_detailed(
                        &[curve(), curve()],
                        &config,
                        &MultiMeasurementConfig::default(),
                        None,
                        48000.0,
                        None,
                        &control,
                        positive(16),
                    )
                } else {
                    optimize_channel_eq_controlled_detailed(
                        &curve(),
                        &config,
                        None,
                        48000.0,
                        None,
                        &control,
                        positive(16),
                    )
                }
                .unwrap_or_else(|error| panic!("{algorithm} multi={multi}: {error}"));
                assert_eq!(output.stages.len(), 1);
                assert_eq!(output.snapshot.evaluations_started, 16);
                assert_eq!(output.snapshot.evaluations_refused, 0);
                assert_eq!(output.snapshot.validation_evaluations_refused, 0);
                assert!(output.snapshot.validation_evaluations_completed > 0);
                assert_eq!(
                    output.snapshot.validation_component_evaluations_completed,
                    output.snapshot.validation_evaluations_completed * if multi { 2 } else { 1 },
                );
                if multi {
                    assert!(output.stages.iter().all(|stage| {
                        stage
                            .evidence
                            .multi_input_normalization
                            .as_ref()
                            .is_some_and(|normalization| normalization.objectives.len() == 2)
                    }));
                }
                assert!(output.result.loss.is_finite());
                assert_drained(&output.snapshot);
            }
        }
    }

    #[test]
    fn controlled_pipeline_refinement_uses_remaining_shared_budget() {
        let mut config = config();
        config.refine = true;
        let control = OptimizerRunControl::new(positive(64));
        let output = optimize_channel_eq_controlled_detailed(
            &curve(),
            &config,
            None,
            48000.0,
            None,
            &control,
            positive(32),
        )
        .unwrap();
        assert_eq!(output.stages.len(), 2);
        assert_eq!(output.stages[0].evidence.algorithm, "autoeq:cobra");
        assert_eq!(output.stages[1].evidence.algorithm, "autoeq:cobyla");
        let stage_counts: usize = output
            .stages
            .iter()
            .map(|stage| stage.stage_snapshot.unwrap().evaluations_started)
            .sum();
        assert_eq!(stage_counts, output.snapshot.evaluations_started);
        assert!(
            output
                .stages
                .iter()
                .all(|stage| stage.stage_snapshot.unwrap().evaluations_started <= 32)
        );
        assert!(
            output
                .stages
                .iter()
                .all(|stage| stage.evidence.input_normalization.is_some())
        );
        assert!(output.snapshot.validation_evaluations_completed > 0);
        assert!(output.result.loss.is_finite());
        assert_drained(&output.snapshot);
    }

    #[test]
    fn controlled_multi_adaptive_passes_keep_every_seat_under_fresh_stage_caps() {
        let first = curve();
        let mut second = curve();
        second.spl = second.freq.mapv(|frequency| {
            let distance = (frequency / 630.0).log2();
            -5.0 * (-0.5 * (distance / 0.32).powi(2)).exp()
        });
        let curves = [first, second];
        let mut config = config();
        config.num_filters = 3;
        config.min_filter_improvement = 0.001;
        config.min_db = -8.0;
        config.max_db = 3.0;
        config.max_boost_envelope = Some(vec![(40.0, 8.0), (2500.0, 8.0)]);
        config.min_cut_envelope = Some(vec![(40.0, -8.0), (2500.0, -8.0)]);
        let control = OptimizerRunControl::new(positive(192));
        let output = optimize_channel_eq_multi_controlled_detailed(
            &curves,
            &config,
            &MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::WeightedSum,
                ..MultiMeasurementConfig::default()
            },
            None,
            48_000.0,
            None,
            &control,
            positive(64),
        )
        .expect("adaptive optimization should retain its prepared joint objective");

        assert!(
            output.stages.len() >= 2,
            "adaptive path did not run multiple passes"
        );
        assert!(output.snapshot.evaluations_started <= 192);
        assert_eq!(
            output.snapshot.component_evaluations_started,
            output.snapshot.evaluations_started * curves.len(),
            "every search candidate must score both training measurements"
        );
        assert_eq!(
            output.snapshot.component_evaluations_completed,
            output.snapshot.component_evaluations_started
        );
        for stage in &output.stages {
            let stage_counts = stage.stage_snapshot.expect("adaptive stage quota recorded");
            assert_eq!(stage_counts.evaluation_budget, 64);
            assert!(stage_counts.evaluations_started <= 64);
            let profile = &stage.search_profile;
            assert_eq!(profile.dispatch_algorithm, stage.evidence.algorithm);
            assert_eq!(profile.resolved_backend.as_deref(), Some("autoeq:cobra"));
            assert_eq!(profile.effective_evaluation_limit, 64);
            assert_eq!(profile.stage_evaluation_budget, Some(64));
            assert_eq!(profile.parameter_dimension, profile.lower_bounds.len());
            assert_eq!(profile.parameter_dimension, profile.upper_bounds.len());
            let budget = profile
                .budget_profile
                .expect("registered adaptive backend supplies its search profile");
            assert_eq!(
                budget.requested_evaluations,
                profile.effective_evaluation_limit
            );
            assert_eq!(budget.solver_evaluation_limit, Some(64));
            assert_eq!(
                budget.initial_batch_size,
                profile
                    .parameter_dimension
                    .saturating_mul(3)
                    .saturating_add(1)
                    .min(profile.effective_evaluation_limit),
                "per-pass batch profile must use that pass's actual vector dimension"
            );
            assert_eq!(
                stage_counts.component_evaluations_started,
                stage_counts.evaluations_started * curves.len()
            );
            let normalization = stage
                .evidence
                .multi_input_normalization
                .as_ref()
                .expect("all seats retained in stage evidence");
            assert_eq!(normalization.objectives.len(), curves.len());
            assert_ne!(
                normalization.objectives[0].input_curve_identity,
                normalization.objectives[1].input_curve_identity,
                "distinct measurements must not collapse to the first seat"
            );
        }
        assert!(
            output
                .stages
                .windows(2)
                .all(|passes| passes[0].search_profile.parameter_dimension
                    < passes[1].search_profile.parameter_dimension),
            "adaptive passes with more filters must report their larger dispatched vectors"
        );
        assert_eq!(output.result.optimizer_evidence.len(), output.stages.len());
        assert!(
            output
                .result
                .filters
                .iter()
                .all(|filter| { (-8.0 - 1e-6..=8.0 + 1e-6).contains(&filter.db_gain) })
        );
        let realized = autoeq_core::response::compute_peq_complex_response(
            &output.result.filters,
            &curves[0].freq,
            48_000.0,
        );
        let peak_cascade_db = realized
            .iter()
            .map(|value| 20.0 * value.norm().log10())
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            peak_cascade_db <= config.max_db + 0.05,
            "adaptive multi-measurement output exceeded the summed-cascade ceiling: {peak_cascade_db:.4} dB"
        );
        assert!(output.result.loss.is_finite());
        assert_drained(&output.snapshot);
    }

    #[test]
    fn controlled_multi_adaptive_preflight_refusal_keeps_prepared_seat_identities() {
        let curves = [curve(), curve()];
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        config.num_filters = 2;
        config.min_filter_improvement = 0.001;
        let control = OptimizerRunControl::new(positive(8));
        let error = optimize_channel_eq_multi_controlled_detailed(
            &curves,
            &config,
            &MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::WeightedSum,
                ..MultiMeasurementConfig::default()
            },
            None,
            48_000.0,
            None,
            &control,
            positive(1),
        )
        .expect_err("DE cannot start its complete initialization batch under one score");

        assert_eq!(error.snapshot().evaluations_started, 0);
        assert_eq!(error.stages().len(), 1);
        let stage = &error.stages()[0];
        assert!(matches!(
            &stage.dispatch,
            OptimizerDispatchOutcome::NotStartedBudgetRefusal(_)
        ));
        assert_eq!(stage.stage_snapshot.unwrap().evaluations_started, 0);
        assert_eq!(
            stage
                .evidence
                .multi_input_normalization
                .as_ref()
                .expect("prepared identities survive preflight refusal")
                .objectives
                .len(),
            curves.len()
        );
    }

    #[test]
    fn controlled_multi_adaptive_refuses_candidate_outside_strict_cut_envelope() {
        let first = curve();
        let mut second = curve();
        second.spl = second.freq.mapv(|frequency| {
            let distance = (frequency / 630.0).log2();
            -5.0 * (-0.5 * (distance / 0.32).powi(2)).exp()
        });
        let curves = [first, second];
        let mut config = config();
        config.num_filters = 3;
        config.min_filter_improvement = 0.001;
        config.min_db = -2.5;
        config.max_db = 3.0;
        config.max_boost_envelope = Some(vec![(40.0, 1.5), (2500.0, 1.5)]);
        config.min_cut_envelope = Some(vec![(40.0, -2.5), (2500.0, -2.5)]);
        let control = OptimizerRunControl::new(positive(192));

        let outcome = optimize_channel_eq_multi_controlled_detailed(
            &curves,
            &config,
            &MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::WeightedSum,
                ..MultiMeasurementConfig::default()
            },
            None,
            48_000.0,
            None,
            &control,
            positive(64),
        );

        let (stages, total_started) = match outcome {
            Ok(output) => {
                // With COBRA DRC fixed, the solver can find a genuinely feasible
                // candidate strictly inside the configured [-2.5, +1.5] dB envelope.
                let realized = autoeq_core::response::compute_peq_complex_response(
                    &output.result.filters,
                    &curves[0].freq,
                    48_000.0,
                );
                for &z in &realized {
                    let db = 20.0 * z.norm().max(1e-12).log10();
                    assert!(
                        (-2.5 - 1e-2..=1.5 + 1e-2).contains(&db),
                        "delivered composite response {db:.3} dB must stay within [-2.5, +1.5] dB"
                    );
                }
                (output.stages, output.snapshot.evaluations_started)
            }
            Err(error) => {
                assert!(
                    error
                        .to_string()
                        .contains("composite gain envelope breached"),
                    "the refusal should identify the violated correction envelope: {error}"
                );
                let total = error.snapshot().evaluations_started;
                (error.stages().to_vec(), total)
            }
        };
        assert!((1..=3).contains(&stages.len()));
        let started: usize = stages
            .iter()
            .map(|stage| {
                let snapshot = stage
                    .stage_snapshot
                    .expect("adaptive pass has a quota receipt");
                assert!(snapshot.evaluations_started <= 64);
                snapshot.evaluations_started
            })
            .sum();
        assert_eq!(total_started, started);
        assert!((1..=192).contains(&started));
        assert!(stages.iter().all(|stage| {
            stage
                .evidence
                .multi_input_normalization
                .as_ref()
                .is_some_and(|normalization| normalization.objectives.len() == curves.len())
        }));
    }

    #[test]
    fn controlled_pipeline_exhausted_global_skips_refinement_single_and_multi() {
        let mut config = config();
        config.refine = true;
        for multi in [false, true] {
            let control = OptimizerRunControl::new(positive(32));
            let output = if multi {
                optimize_channel_eq_multi_controlled_detailed(
                    &[curve(), curve()],
                    &config,
                    &MultiMeasurementConfig::default(),
                    None,
                    48000.0,
                    None,
                    &control,
                    positive(32),
                )
            } else {
                optimize_channel_eq_controlled_detailed(
                    &curve(),
                    &config,
                    None,
                    48000.0,
                    None,
                    &control,
                    positive(32),
                )
            }
            .unwrap();
            assert_eq!(output.stages.len(), 1);
            assert_eq!(output.snapshot.evaluations_started, 32);
            assert_eq!(
                output.snapshot.component_evaluations_started,
                32 * if multi { 2 } else { 1 }
            );
            assert!(output.result.loss.is_finite());
            assert_drained(&output.snapshot);
        }
    }

    #[test]
    fn controlled_pipeline_adaptive_refusal_preserves_last_finalized_winner() {
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        config.population = 4;
        config.num_filters = 4;
        config.min_filter_improvement = 1e-12;
        let control = OptimizerRunControl::new(positive(33));
        let output = optimize_channel_eq_controlled_detailed(
            &curve(),
            &config,
            None,
            48000.0,
            None,
            &control,
            positive(32),
        )
        .unwrap();
        assert_eq!(output.stages.len(), 2);
        assert!(matches!(
            output.stages[1].dispatch,
            OptimizerDispatchOutcome::NotStartedBudgetRefusal(_)
        ));
        assert!(
            output.snapshot.evaluations_started > 0 && output.snapshot.evaluations_started <= 32
        );
        assert_eq!(
            output.snapshot.evaluations_started,
            output.stages[0].stage_snapshot.unwrap().evaluations_started
        );
        assert!(
            !output
                .result
                .optimizer_evidence
                .last()
                .unwrap()
                .selected_for_output
        );
        assert!(
            output
                .result
                .optimizer_evidence
                .iter()
                .any(|evidence| evidence.selected_for_output)
        );
        assert!(output.result.loss.is_finite());
        assert_drained(&output.snapshot);
    }

    #[test]
    fn controlled_adaptive_lower_root_budget_lowers_search_evaluations() {
        let run = |root_budget: usize| {
            let mut config = config();
            config.algorithm = "autoeq:de".into();
            config.population = 4;
            config.num_filters = 4;
            config.min_filter_improvement = 1e-12;
            let control = OptimizerRunControl::new(positive(root_budget));
            let output = optimize_channel_eq_controlled_detailed(
                &curve(),
                &config,
                None,
                48000.0,
                None,
                &control,
                positive(192),
            )
            .expect("adaptive refusal preserves a winner");
            let stage_sum: usize = output
                .stages
                .iter()
                .map(|stage| stage.stage_snapshot.unwrap().evaluations_started)
                .sum();
            assert_eq!(
                stage_sum, output.snapshot.evaluations_started,
                "stage counters must reconcile with the root snapshot"
            );
            output.snapshot
        };
        let small = run(96);
        let large = run(192);
        assert!(small.evaluations_started <= 96, "small root: {small:?}");
        assert!(large.evaluations_started <= 192, "large root: {large:?}");
        assert!(
            small.evaluations_started < large.evaluations_started,
            "lowering the root budget must lower actual work: {} vs {}",
            small.evaluations_started,
            large.evaluations_started
        );
    }

    #[test]
    fn adaptive_run_records_observation_checkpoints_for_would_stop_replay() {
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        config.population = 4;
        config.num_filters = 4;
        config.min_filter_improvement = 1e-12;
        let control = OptimizerRunControl::new(positive(192));
        let output = optimize_channel_eq_controlled_detailed(
            &curve(),
            &config,
            None,
            48000.0,
            None,
            &control,
            positive(192),
        )
        .expect("adaptive run");
        let checkpoints = &output.result.search_checkpoints;
        assert!(!checkpoints.is_empty(), "adaptive passes must be recorded");
        assert_eq!(checkpoints[0].unit_index, 1);
        for window in checkpoints.windows(2) {
            assert_eq!(window[1].unit_index, window[0].unit_index + 1);
            assert!(window[1].cumulative_evaluations >= window[0].cumulative_evaluations);
            assert!(window[1].elapsed_ms >= window[0].elapsed_ms);
            assert!(
                window[1].best_loss <= window[0].best_loss + 1e-12,
                "retained best must never regress: {window:?}"
            );
            assert!(window[1].distinct_candidates >= window[0].distinct_candidates);
        }
        for checkpoint in checkpoints {
            assert_eq!(checkpoint.best_fingerprint.len(), 64);
            assert!(checkpoint.binding_constraint.distance.is_finite());
        }
        let report = crate::eq::replay_would_stop(
            checkpoints,
            crate::eq::WouldStopPolicy {
                min_units: 2,
                patience: 2,
                min_improvement: 0.01,
            },
        )
        .expect("would-stop replay over the live trajectory");
        assert_eq!(
            report.full_budget_loss,
            checkpoints.last().unwrap().best_loss
        );
        if report.would_stop_unit.is_some() {
            assert!(report.evaluations_saved <= checkpoints.last().unwrap().cumulative_evaluations);
        }
    }

    #[test]
    fn controlled_pipeline_initial_preflight_refuses_without_scoring() {
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        let control = OptimizerRunControl::new(positive(1));
        let error = optimize_channel_eq_controlled_detailed(
            &curve(),
            &config,
            None,
            48000.0,
            None,
            &control,
            positive(1),
        )
        .unwrap_err();
        assert_eq!(error.stages().len(), 1);
        assert!(matches!(
            error.stages()[0].dispatch,
            OptimizerDispatchOutcome::NotStartedBudgetRefusal(_)
        ));
        assert_eq!(error.snapshot().evaluations_started, 0);
        assert_eq!(error.snapshot().validation_evaluations_started, 0);
        assert_drained(&error.snapshot());
    }

    #[test]
    fn controlled_pipeline_observer_stop_blocks_validation_and_refinement() {
        let mut config = config();
        config.refine = true;
        let control = OptimizerRunControl::new(positive(64));
        let error = optimize_channel_eq_controlled_detailed(
            &curve(),
            &config,
            None,
            48000.0,
            Some(Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Stop)),
            &control,
            positive(32),
        )
        .unwrap_err();
        assert!(error.snapshot().cancellation_requested);
        assert_eq!(error.stages().len(), 1);
        assert_eq!(error.snapshot().validation_evaluations_started, 0);
        assert_drained(&error.snapshot());
    }

    #[test]
    fn controlled_pipeline_preexisting_stop_and_deadline_do_no_work() {
        for deadline in [false, true] {
            let control = OptimizerRunControl::new(positive(64));
            if deadline {
                control.request_deadline();
            } else {
                control.request_cancel();
            }
            let error = optimize_channel_eq_controlled_detailed(
                &curve(),
                &config(),
                None,
                48000.0,
                None,
                &control,
                positive(32),
            )
            .unwrap_err();
            assert!(error.stages().is_empty());
            assert_eq!(error.snapshot().evaluations_started, 0);
            assert_eq!(error.snapshot().validation_evaluations_started, 0);
        }
    }

    #[test]
    fn controlled_pipeline_custom_backend_has_no_unbounded_fallback() {
        let control = OptimizerRunControl::new(positive(64));
        let context = EqRunControl::new(&control, positive(32));
        let backend = autoeq_optim::optim::MockOptimizerBackend::default();
        let result = optimize_channel_eq_inner_with_control(
            &curve(),
            &config(),
            None,
            48000.0,
            None,
            None,
            None,
            &backend,
            Some(&context),
            None,
        );
        let error = context.finish(result).unwrap_err();
        assert!(error.reason.contains("does not support controlled runs"));
        assert_eq!(error.snapshot().evaluations_started, 0);
        assert_eq!(error.snapshot().validation_evaluations_started, 0);
    }
}
