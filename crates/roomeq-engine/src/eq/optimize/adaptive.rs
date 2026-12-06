
use super::super::consts::backward_eliminate;
use super::super::helpers::{adaptive_budget_for_step, adaptive_total_budget};
use super::super::prepared_single_channel_eq::run_optimization_pass_with_context_and_exact_checkpoint;
use super::super::prepared_single_channel_eq::{
    OptimizationPassContext, OptimizationPassExecution,
};
use super::super::run_control::{
    EqBudgetRefusal, EqRunControl, EqSpacingRefusal, no_search_remaining,
};
use super::super::search_checkpoint::{BindingConstraint, SearchCheckpoint, candidate_fingerprint};
use super::helpers::max_spacing_feasible_filter_count;
use super::helpers::variance_loss_perturbation_bound;
use super::types::AdaptiveSelection;
use crate::PeqModel;
use autoeq_optim::optim::OptimizerBackend;
use math_audio_iir_fir::Biquad;
use roomeq_model::OptimizerConfig;
use std::error::Error;

/// Shared pass selection for single- and multi-measurement adaptive EQ.
pub(super) fn adaptive_filter_search(
    context: &OptimizationPassContext<'_>,
    config: &OptimizerConfig,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
) -> Result<AdaptiveSelection, Box<dyn Error>> {
    let max_filters = config.num_filters;
    let spacing = context
        .args_template
        .min_spacing_oct
        .max(context.objective_data.min_spacing_oct);
    let feasible_max_filters = if context.args_template.peq_model == PeqModel::Pk {
        max_spacing_feasible_filter_count(
            max_filters,
            context.args_template.min_freq,
            context.args_template.max_freq,
            spacing,
        )
    } else {
        max_filters
    };
    if feasible_max_filters < max_filters {
        let available_octaves =
            (context.args_template.max_freq / context.args_template.min_freq).log2();
        log::info!(
            "Skipping adaptive Pk filter counts above {} as spacing-infeasible: available {:.6} octaves, minimum spacing {:.6} octaves",
            feasible_max_filters,
            available_octaves,
            spacing,
        );
    }
    let base_budget_per_step = adaptive_budget_for_step(config.max_iter, max_filters, 1);

    // Ordinary path: cap cumulative work across filter counts at the
    // schedule sum by shrinking later pass budgets as earlier passes
    // spend. (An EqRunControl here would switch DE to the controlled
    // dispatch, which lacks smart initialization and warm starts.)
    let total_adaptive_budget =
        adaptive_total_budget(config.max_iter, max_filters, feasible_max_filters);
    let mut spent_evaluations = 0usize;
    let mut search_checkpoints: Vec<SearchCheckpoint> = Vec::new();
    let mut distinct_candidates: std::collections::HashSet<String> = Default::default();
    let search_started = std::time::Instant::now();

    let mut best_filters: Vec<Biquad> = vec![];
    let mut best_loss = f64::INFINITY;
    let mut best_parameters = Vec::new();
    let mut optimizer_evidence = Vec::new();
    // Each pass owns its callback, while the user's observer spans all passes.
    // Observing progress must not select a different optimization algorithm.
    let callback = callback.map(|callback| std::sync::Arc::new(std::sync::Mutex::new(callback)));
    let stopped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let last_iteration = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

    log::info!(
        "  Adaptive filter selection: up to {} requested Pk filters ({} spacing-feasible), threshold={:.6}, base budget/step={}",
        max_filters,
        feasible_max_filters,
        config.min_filter_improvement,
        base_budget_per_step
    );

    for k in 1..=feasible_max_filters {
        if let Some(control) = control {
            control.check_terminal()?;
        }
        if k > 1 && (no_search_remaining(control) || spent_evaluations >= total_adaptive_budget) {
            break;
        }
        let budget_per_step = adaptive_budget_for_step(config.max_iter, max_filters, k);
        // Reserve a bounded cold-start alternative for the first stall,
        // funded from this pass's quota so the root total is unchanged.
        let budget_per_step =
            budget_per_step.min(total_adaptive_budget.saturating_sub(spent_evaluations));
        let alt_reserve = if k > 1 { budget_per_step / 5 } else { 0 };
        let primary_budget = budget_per_step - alt_reserve;
        if let Some(control) = control {
            control.set_stage_budget_for_pass(primary_budget);
        }
        let pass_callback = callback.as_ref().map(|callback| {
            let callback = std::sync::Arc::clone(callback);
            let stopped = std::sync::Arc::clone(&stopped);
            let last_iteration = std::sync::Arc::clone(&last_iteration);
            let offset = last_iteration.load(std::sync::atomic::Ordering::Relaxed);
            Box::new(move |iteration, loss, epa| {
                let iteration = offset.saturating_add(iteration);
                last_iteration.fetch_max(iteration, std::sync::atomic::Ordering::Relaxed);
                let action = callback.lock().expect("progress callback mutex poisoned")(
                    iteration, loss, epa,
                );
                if !matches!(&action, autoeq_optim::de::CallbackAction::Continue) {
                    stopped.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                action
            }) as autoeq_optim::optim::OptimProgressCallback
        });
        let pass = run_optimization_pass_with_context_and_exact_checkpoint(
            context,
            k,
            primary_budget,
            config,
            OptimizationPassExecution {
                callback: pass_callback,
                backend,
                control,
                exact: None,
                initial_parameters: (!best_parameters.is_empty())
                    .then_some(best_parameters.as_slice()),
            },
        );
        let (mut filters, mut loss, mut parameters, mut pass_evidence) = match pass {
            Ok(pass) => pass,
            Err(error) if k > 1 && error.is::<EqBudgetRefusal>() => {
                let mut evidence = error
                    .downcast::<EqBudgetRefusal>()
                    .expect("checked refusal type")
                    .0;
                evidence.selected_for_output = false;
                optimizer_evidence.push(evidence);
                break;
            }
            // Backoff needs only a valid completed pass: an empty best is
            // the identity correction, already reachable via the stall rule.
            Err(error) if k > 1 && error.is::<EqSpacingRefusal>() && best_loss.is_finite() => {
                let mut evidence = error
                    .downcast::<EqSpacingRefusal>()
                    .expect("checked refusal type")
                    .0;
                evidence.selected_for_output = false;
                optimizer_evidence.push(evidence);
                log::warn!(
                    "  Adaptive: {k} filters cannot satisfy minimum spacing; keeping {}",
                    best_filters.len()
                );
                break;
            }
            Err(error) => return Err(error),
        };
        if stopped.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("Adaptive EQ optimization stopped by progress callback".into());
        }

        spent_evaluations = spent_evaluations.saturating_add(
            pass_evidence
                .iter()
                .filter_map(|evidence| evidence.evaluation_count)
                .sum::<usize>(),
        );
        let mut improvement = best_loss - loss;
        log::info!(
            "  Adaptive: k={}/{}, loss={:.6}, improvement={:.6}",
            k,
            max_filters,
            loss,
            improvement
        );

        let mut threshold = config.min_filter_improvement;
        let mut pass_noise_floor: Option<f64> = None;
        if k > 1 {
            match adaptive_variance_noise_floor(
                context.objective_data,
                &best_parameters,
                &parameters,
            ) {
                Some(Ok(floor)) => {
                    pass_noise_floor = Some(floor);
                    threshold = threshold.max(floor);
                    log::info!(
                        "  Adaptive variance noise floor: comparison={floor:.6}, effective={threshold:.6}; not statistical confidence"
                    );
                }
                Some(Err(reason)) => {
                    if let Some(control) = control {
                        control.check_terminal()?;
                    }
                    for evidence in &mut pass_evidence {
                        evidence.selected_for_output = false;
                    }
                    optimizer_evidence.extend(pass_evidence);
                    log::warn!(
                        "  Adaptive variance noise assessment refused: {reason}; keeping previous qualified filter count"
                    );
                    break;
                }
                None => {}
            }
        }
        if k > 1 && improvement < threshold && alt_reserve > 0 && !no_search_remaining(control) {
            // First stall at this count: one bounded cold alternative
            // start, so a poor warm start cannot discard this layout.
            if let Some(control) = control {
                control.set_stage_budget_for_pass(alt_reserve);
            }
            let alt = run_optimization_pass_with_context_and_exact_checkpoint(
                context,
                k,
                alt_reserve.min(total_adaptive_budget.saturating_sub(spent_evaluations)),
                config,
                OptimizationPassExecution {
                    callback: None,
                    backend,
                    control,
                    exact: None,
                    initial_parameters: None,
                },
            );
            match alt {
                Ok((alt_filters, alt_loss, alt_parameters, alt_evidence))
                    if best_loss - alt_loss >= threshold =>
                {
                    log::info!(
                        "  Adaptive: cold alternative at k={k} loss={alt_loss:.6} beats warm stall; keeping it"
                    );
                    for evidence in &mut pass_evidence {
                        evidence.selected_for_output = false;
                    }
                    optimizer_evidence.extend(pass_evidence);
                    spent_evaluations = spent_evaluations.saturating_add(
                        alt_evidence
                            .iter()
                            .filter_map(|evidence| evidence.evaluation_count)
                            .sum::<usize>(),
                    );
                    filters = alt_filters;
                    loss = alt_loss;
                    parameters = alt_parameters;
                    pass_evidence = alt_evidence;
                    improvement = best_loss - loss;
                }
                Ok((_, _, _, mut alt_evidence)) => {
                    spent_evaluations = spent_evaluations.saturating_add(
                        alt_evidence
                            .iter()
                            .filter_map(|evidence| evidence.evaluation_count)
                            .sum::<usize>(),
                    );
                    for evidence in &mut alt_evidence {
                        evidence.selected_for_output = false;
                    }
                    optimizer_evidence.extend(alt_evidence);
                }
                Err(_) => {}
            }
        }
        {
            // Observation checkpoint for this completed search unit. The
            // retained best after this unit is the pass candidate when it
            // clears the stall threshold (or is the first pass), otherwise
            // the previous best that selection keeps.
            let retains_pass_candidate = k == 1 || improvement >= threshold;
            let (retained_loss, retained_parameters) = if retains_pass_candidate {
                (loss, &parameters)
            } else {
                (best_loss, &best_parameters)
            };
            distinct_candidates.insert(candidate_fingerprint(&parameters));
            let previous_cumulative = search_checkpoints
                .last()
                .map_or(0, |checkpoint| checkpoint.cumulative_evaluations);
            let binding_constraint = if k == 1 {
                BindingConstraint {
                    name: "initial_exploration".into(),
                    observed: spent_evaluations as f64,
                    limit: total_adaptive_budget as f64,
                    distance: total_adaptive_budget as f64 - spent_evaluations as f64,
                }
            } else if spent_evaluations >= total_adaptive_budget {
                BindingConstraint {
                    name: "evaluation_budget".into(),
                    observed: spent_evaluations as f64,
                    limit: total_adaptive_budget as f64,
                    distance: total_adaptive_budget as f64 - spent_evaluations as f64,
                }
            } else {
                BindingConstraint {
                    name: "min_filter_improvement".into(),
                    observed: improvement,
                    limit: threshold,
                    distance: improvement - threshold,
                }
            };
            search_checkpoints.push(SearchCheckpoint {
                unit_index: k,
                cumulative_evaluations: spent_evaluations,
                unit_evaluations: spent_evaluations.saturating_sub(previous_cumulative),
                elapsed_ms: u64::try_from(search_started.elapsed().as_millis()).unwrap_or(u64::MAX),
                loss,
                improvement: (k > 1).then_some(improvement),
                best_loss: retained_loss,
                best_fingerprint: candidate_fingerprint(retained_parameters),
                distinct_candidates: distinct_candidates.len(),
                binding_constraint,
                noise_floor: pass_noise_floor,
            });
        }
        if k > 1 && improvement < threshold {
            for evidence in &mut pass_evidence {
                evidence.selected_for_output = false;
            }
            optimizer_evidence.extend(pass_evidence);
            log::info!(
                "  Stopping at {} filters: improvement {:.6} < threshold {:.6}",
                k - 1,
                improvement,
                threshold
            );
            break;
        }

        for evidence in &mut optimizer_evidence {
            evidence.selected_for_output = false;
        }
        optimizer_evidence.extend(pass_evidence);
        best_filters = filters;
        best_loss = loss;
        best_parameters = parameters;
    }

    // Experimental veto removals must all share the postpass's frozen F0.
    // Running a separate loudness eliminator here both erased rollback history
    // and changed report-only output before the advisory postpass could see it.
    // Preserve raw-loss elimination only for legacy or explicit fallback use.
    let uses_veto = config
        .filter_audibility
        .is_some_and(|veto| veto.enabled && !veto.elimination_raw_loss_fallback);
    if !uses_veto && config.elimination_threshold > 0.0 && best_filters.len() > 1 {
        let (pruned, pruned_loss) = backward_eliminate(
            best_filters,
            context.objective_data,
            context.peq_model,
            config.elimination_threshold,
        );
        best_filters = pruned;
        best_loss = pruned_loss;
    }
    for checkpoint in &search_checkpoints {
        log::info!(
            "  Adaptive checkpoint: k={}, loss={:.6}, improvement={:?}, best={:.6}, cumulative_evaluations={}, elapsed_ms={}, distinct={}, binding={} distance={:.6}",
            checkpoint.unit_index,
            checkpoint.loss,
            checkpoint.improvement,
            checkpoint.best_loss,
            checkpoint.cumulative_evaluations,
            checkpoint.elapsed_ms,
            checkpoint.distinct_candidates,
            checkpoint.binding_constraint.name,
            checkpoint.binding_constraint.distance,
        );
    }
    Ok(AdaptiveSelection {
        filters: best_filters,
        loss: best_loss,
        optimizer_evidence,
        search_checkpoints,
    })
}

pub(super) fn adaptive_variance_noise_floor(
    data: &autoeq_optim::optim::ObjectiveData,
    previous: &[f64],
    current: &[f64],
) -> Option<Result<f64, String>> {
    let multi = data.multi_objective.as_ref()?;
    if multi.strategy != autoeq_optim::roomeq::MultiMeasurementStrategy::VariancePenalized {
        return None;
    }
    let bounds: Vec<_> = multi
        .objectives
        .iter()
        .zip(&multi.weights)
        .map(|(objective, weight)| {
            if *weight == 0.0 {
                Some(0.0)
            } else {
                objective.captured_loss_perturbation_bound
            }
        })
        .collect::<Option<_>>()?;
    // These scores use the normal controlled validation gate; counters/budgets
    // include them. Refusal cannot authorize an unassessed more complex model.
    let before = autoeq_optim::optim::compute_pareto_objectives(previous, data);
    let after = autoeq_optim::optim::compute_pareto_objectives(current, data);
    Some(
        match (
            variance_loss_perturbation_bound(
                &before,
                &multi.weights,
                &bounds,
                multi.variance_lambda,
            ),
            variance_loss_perturbation_bound(
                &after,
                &multi.weights,
                &bounds,
                multi.variance_lambda,
            ),
        ) {
            (Some(before), Some(after)) if (before + after).is_finite() => Ok(before + after),
            _ => Err(String::from(
                "per-seat validation or finite variance perturbation bound unavailable",
            )),
        },
    )
}
