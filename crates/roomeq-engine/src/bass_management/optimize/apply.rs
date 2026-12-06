
use super::super::correlated_routes::CORRELATED_BASS_MAX_HZ;
use super::super::helpers::differential_evolution_minimize;
use super::super::predict::apply_source_pre_route_transfer;
use super::super::sub_driver_info::{
    sum_sub_output_responses_on_grid, sum_weighted_sub_output_responses_on_grid,
};
use super::super::types::SubDriverInfo;
use super::super::types::per_sub_crossover_keys;
use super::super::types::per_sub_crossover_plans;
use super::consts::PER_SUB_SPLICE_EVALS_PER_OUTPUT;
use super::consts::PER_SUB_SPLICE_TIE_EPS;
use super::consts::constrained_route_loss;
use super::consts::route_actuation_regularization_db;
use super::helpers::low_pass_driver_inputs;
use crate::topology::{
    apply_crossover_response_to_curve, apply_delay_and_polarity_to_curve,
    bass_management_max_underfill_db_with_target, bass_management_objective_with_target,
    complex_sum_mains,
};
use crate::{Curve, home_cinema};
use roomeq_model::RoomConfig;
use std::collections::{BTreeMap, HashMap};

/// Apply the common physical-sub correction to a summed driver response.
///
/// Driver metadata contains the measured per-driver acoustic responses plus
/// output alignment.  The deployed LFE chain subsequently applies the common
/// correction designed from `measured_sub_curve` to
/// `corrected_sub_curve`.  Route optimization must include the same transfer
/// or it evaluates a different low branch than the exported DSP graph.
/// Apply the shared subwoofer correction to a physical driver response.
///
/// Only the electrical correction is extended outside common measurement support.
/// Returns `None` when overlapping support or coherent phase is unavailable.
pub fn apply_common_sub_correction(
    driver_sum: &Curve,
    measured_sub_curve: &Curve,
    corrected_sub_curve: &Curve,
) -> Option<Curve> {
    // Only the common electrical correction is extrapolated here. Never divide
    // two independently extrapolated acoustic tails: their slope difference can
    // become hundreds of dB above a short sub measurement.
    let low = measured_sub_curve
        .freq
        .first()?
        .max(*corrected_sub_curve.freq.first()?);
    let high = measured_sub_curve
        .freq
        .last()?
        .min(*corrected_sub_curve.freq.last()?);
    if low >= high {
        return None;
    }
    let correction_grid = driver_sum.freq.mapv(|frequency| frequency.clamp(low, high));
    let measured =
        autoeq_core::curve_transforms::interpolate_log_space(&correction_grid, measured_sub_curve);
    let corrected =
        autoeq_core::curve_transforms::interpolate_log_space(&correction_grid, corrected_sub_curve);
    let measured_phase = measured.phase.as_ref()?;
    let corrected_phase = corrected.phase.as_ref()?;
    let mut result = driver_sum.clone();
    let result_phase = result.phase.as_mut()?;

    for index in 0..result.freq.len() {
        result.spl[index] += corrected.spl[index] - measured.spl[index];
        result_phase[index] += corrected_phase[index] - measured_phase[index];
    }
    Some(result)
}

/// Jointly search physical low-pass, delay, and polarity on routed input sums.
/// Matrix weights and per-source controls match the deployed graph.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_per_sub_splice_selection(
    config: &RoomConfig,
    main_roles: &[String],
    aligned_pre_eq_curves: &HashMap<String, Curve>,
    measured_sub_curve: Option<&Curve>,
    corrected_sub_curve: Option<&Curve>,
    source_pre_route_transfers: Option<&HashMap<String, Curve>>,
    target_curves: Option<&HashMap<String, Curve>>,
    group_results: &mut BTreeMap<String, home_cinema::BassManagementGroupReport>,
    sub_outputs: &mut [home_cinema::BassManagementSubOutputReport],
    drivers: &[SubDriverInfo],
    sample_rate: f64,
    source_results: &[home_cinema::BassManagementSourceReport],
    routing_matrix: Option<&[Vec<f64>]>,
    control: Option<&autoeq_optim::optim::run_control::OptimizerRunControl>,
    notify: Option<&dyn Fn(f64) -> f64>,
) -> Vec<String> {
    if per_sub_crossover_keys(config).is_empty() {
        return Vec::new();
    }
    let Some(plans) = per_sub_crossover_plans(config) else {
        return vec!["per_sub_splice_skipped_unresolvable_crossover".into()];
    };
    if plans.len() != drivers.len() || drivers.len() != sub_outputs.len() {
        return vec!["per_sub_splice_skipped_driver_count_mismatch".into()];
    }
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    let mut initial = Vec::new();
    for (plan, output) in plans.iter().zip(sub_outputs.iter()) {
        let (low, high) = plan.selectable_bounds_hz();
        // Preserve specialized DBA steering. Other sub outputs use the same
        // nonnegative 20 ms delay authority as the existing route optimizer.
        let fixed = output.strategy_source.starts_with("dba_");
        let delay = output.delay_ms.max(0.0);
        let polarity = f64::from(output.polarity_inverted);
        lower.extend([
            low,
            if fixed { delay } else { 0.0 },
            if fixed { polarity } else { 0.0 },
        ]);
        upper.extend([
            high,
            if fixed { delay } else { delay.max(20.0) },
            if fixed { polarity } else { 1.0 },
        ]);
        initial.extend([
            output.selected_low_pass_hz.unwrap_or(high).clamp(low, high),
            delay,
            polarity,
        ]);
    }
    let decode = |params: &[f64]| {
        let mut outputs = sub_outputs.to_vec();
        for (index, output) in outputs.iter_mut().enumerate() {
            let base = index * 3;
            output.selected_low_pass_hz = Some(params[base].clamp(lower[base], upper[base]));
            output.delay_ms = params[base + 1].clamp(lower[base + 1], upper[base + 1]);
            output.polarity_inverted = params[base + 2]
                .round()
                .clamp(lower[base + 2], upper[base + 2])
                >= 0.5;
        }
        outputs
    };
    let physical_fields = |filtered: &[SubDriverInfo],
                           outputs: &[home_cinema::BassManagementSubOutputReport]|
     -> Option<Vec<Curve>> {
        let grid = &filtered.first()?.processing.as_ref()?.curve.freq;
        filtered
            .iter()
            .zip(outputs)
            .map(|(driver, output)| {
                sum_sub_output_responses_on_grid(
                    grid,
                    std::slice::from_ref(driver),
                    std::slice::from_ref(output),
                )
            })
            .collect()
    };
    let initial_outputs = decode(&initial);
    let initial_frequencies: Vec<_> = initial_outputs
        .iter()
        .filter_map(|output| output.selected_low_pass_hz)
        .collect();
    let Some(reference_physical) =
        low_pass_driver_inputs(config, drivers, &initial_frequencies, sample_rate)
            .and_then(|filtered| physical_fields(&filtered, &initial_outputs))
    else {
        return vec!["per_sub_splice_skipped_missing_physical_phase".into()];
    };
    // The correlated-array gate below protects the incoming array's
    // coherence. It is only armed when the incoming splice itself is
    // feasible: worst-bin efficiency regression against a broken
    // incoming splice explodes for almost any relative-delay change
    // (a shifted summation null reads as near-total loss at that bin),
    // which would forbid the repair this stage exists to make. The
    // flag is set from the baseline evaluation before the search runs;
    // final correlated acceptance against configured routes still
    // judges the delivered array downstream.
    let correlated_active = std::cell::Cell::new(true);
    let evaluate = |params: &[f64]| -> Option<(f64, Vec<f64>, bool)> {
        let outputs = decode(params);
        let frequencies: Vec<_> = outputs
            .iter()
            .filter_map(|output| output.selected_low_pass_hz)
            .collect();
        let filtered = low_pass_driver_inputs(config, drivers, &frequencies, sample_rate)?;
        let candidate_physical = physical_fields(&filtered, &outputs)?;
        let mut cancellation_passed = true;
        // A splice fit must not consume a coherent array by opposing its
        // physical outputs. Respect explicit independent stereo matrix columns:
        // only drivers actually excited by the same input form a coherent set.
        for column in 0..if routing_matrix.is_some() {
            main_roles.len()
        } else {
            1
        } {
            let weights: Vec<_> = routing_matrix.map_or_else(
                || Some(vec![1.0; outputs.len()]),
                |matrix| matrix.iter().map(|row| row.get(column).copied()).collect(),
            )?;
            let weighted = |curves: &[Curve]| -> Vec<Curve> {
                curves
                    .iter()
                    .zip(&weights)
                    .filter_map(|(curve, &weight)| {
                        if weight.abs() <= f64::EPSILON {
                            return None;
                        }
                        let mut curve = curve.clone();
                        curve
                            .spl
                            .mapv_inplace(|level| level + 20.0 * weight.abs().log10());
                        if weight.is_sign_negative() {
                            *curve.phase.as_mut().expect("validated physical phase") += 180.0;
                        }
                        Some(curve)
                    })
                    .collect()
            };
            let before = weighted(&reference_physical);
            let after = weighted(&candidate_physical);
            if correlated_active.get() && before.len() >= 2 {
                let (loss, _) = roomeq_model::quality::correlated_bass_efficiency_regression(
                    &before,
                    &after,
                    CORRELATED_BASS_MAX_HZ,
                )
                .ok()?;
                cancellation_passed &= loss
                    <= config
                        .optimizer
                        .finalization
                        .max_correlated_bass_regression_db
                        + 1e-6;
            }
        }
        let mut losses = Vec::new();
        for role in main_roles {
            let main = aligned_pre_eq_curves.get(role)?;
            let group_id = home_cinema::group_id_for_role(home_cinema::role_for_channel(role));
            let group = group_results.get(group_id)?;
            let frequency = group
                .selected_crossover_hz
                .or(group.configured_crossover_hz)?;
            let source = source_results
                .iter()
                .find(|source| source.source_channel == *role && source.group_id == group_id);
            let mut sub = if let Some(matrix) = routing_matrix {
                let column = main_roles.iter().position(|input| input == role)?;
                if matrix.len() != outputs.len() {
                    return None;
                }
                let weights = matrix
                    .iter()
                    .map(|row| row.get(column).copied())
                    .collect::<Option<Vec<_>>>()?;
                sum_weighted_sub_output_responses_on_grid(
                    &main.freq, &filtered, &outputs, &weights,
                )?
            } else {
                sum_sub_output_responses_on_grid(&main.freq, &filtered, &outputs)?
            };
            sub = apply_common_sub_correction(&sub, measured_sub_curve?, corrected_sub_curve?)?;
            sub = apply_source_pre_route_transfer(
                &sub,
                source_pre_route_transfers.and_then(|transfers| transfers.get(role)),
            )?;
            let main_branch = apply_crossover_response_to_curve(
                main,
                &group.crossover_type,
                frequency,
                sample_rate,
                false,
            );
            let main_branch = apply_delay_and_polarity_to_curve(
                &main_branch,
                source.map_or(group.main_delay_ms, |source| source.main_delay_ms),
                false,
            );
            sub.spl.mapv_inplace(|level| {
                level + source.map_or(group.trim_db, |source| source.trim_db)
            });
            let sub = apply_delay_and_polarity_to_curve(
                &sub,
                source.map_or(group.bass_route_delay_ms, |source| {
                    source.bass_route_delay_ms
                }),
                source.map_or(group.polarity_inverted, |source| source.polarity_inverted),
            );
            let predicted = complex_sum_mains(&[&main_branch, &sub]);
            let target = target_curves.and_then(|targets| targets.get(role));
            let loss = bass_management_objective_with_target(Some(&predicted), target, frequency)?;
            let underfill =
                bass_management_max_underfill_db_with_target(Some(&predicted), target, frequency)
                    .unwrap_or(0.0);
            let cancellation = crate::topology::assess_configured_crossover_cancellation(
                config,
                role,
                &main_branch,
                &sub,
                &predicted,
                frequency,
            )?;
            cancellation_passed &= cancellation.accepted;
            losses.push(constrained_route_loss(loss, underfill, &cancellation));
        }
        if losses.is_empty() {
            return None;
        }
        // Reuse the existing one-cycle delay price so partial hole filling
        // does not reward redundant wrapped delays on the physical outputs.
        let delay_price = outputs
            .iter()
            .filter(|output| !output.strategy_source.starts_with("dba_"))
            .map(|output| {
                route_actuation_regularization_db(
                    0.0,
                    0.0,
                    output.delay_ms,
                    0.0,
                    output.selected_low_pass_hz.unwrap_or(0.0),
                    0.0,
                )
            })
            .sum::<f64>()
            / outputs.len() as f64;
        let score = 0.5 * losses.iter().sum::<f64>() / losses.len() as f64
            + 0.5 * losses.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            + delay_price;
        score
            .is_finite()
            .then_some((score, losses, cancellation_passed))
    };
    use autoeq_optim::optim::run_control::EvaluationStage;
    let validate = |params: &[f64]| {
        control.map_or_else(
            || evaluate(params),
            |control| {
                control
                    .evaluate(EvaluationStage::Validation, 1, || evaluate(params))
                    .flatten()
            },
        )
    };
    let Some((baseline, baseline_losses, baseline_cancellation)) = validate(&initial) else {
        return vec!["per_sub_splice_skipped_missing_phase_or_correction".into()];
    };
    correlated_active.set(baseline_cancellation);
    let feasible = |losses: &[f64], cancellation_passed: bool| {
        cancellation_passed
            && losses
                .iter()
                .zip(&baseline_losses)
                .all(|(after, before)| *after <= *before + PER_SUB_SPLICE_TIE_EPS)
    };
    // Reserve search effort for the later group and source route stages.
    // Discrete polarity preparation consumes the same cap as the DE scores.
    let limit = control
        .map_or_else(
            || super::super::helpers::bass_stage_evaluation_limit(config),
            |control| control.remaining_evaluations() / 3,
        )
        .min(PER_SUB_SPLICE_EVALS_PER_OUTPUT * sub_outputs.len());
    let search_calls = std::cell::Cell::new(0);
    let search = |params: &[f64]| {
        if search_calls.get() >= limit {
            return None;
        }
        let score = || {
            search_calls.set(search_calls.get() + 1);
            let result = evaluate(params);
            if let Some(notify) = notify {
                notify(
                    result
                        .as_ref()
                        .map_or(f64::INFINITY, |(score, _, _)| *score),
                );
            }
            result
        };
        control.map_or_else(score, |control| {
            control
                .evaluate(EvaluationStage::Search, 1, score)
                .flatten()
        })
    };
    // Exact polarity seeds avoid depending on random discovery of a discrete
    // phase repair while another source is already at its optimum.
    let mut seed = initial.clone();
    let mut seed_score = baseline;
    for index in 0..sub_outputs.len() {
        let base = index * 3;
        if lower[base + 2] == upper[base + 2] {
            continue;
        }
        let mut trial = seed.clone();
        trial[base + 2] = 1.0 - trial[base + 2];
        if let Some((score, _, _)) = search(&trial)
            && score + PER_SUB_SPLICE_TIE_EPS < seed_score
        {
            seed = trial;
            seed_score = score;
        }
    }
    let objective = |params: &[f64]| {
        search(params)
            .filter(|(_, losses, passed)| feasible(losses, *passed))
            .map_or(f64::INFINITY, |(score, _, _)| score)
    };
    // Keep the original controls unless the independently validated winner
    // improves every source without spending the array's coherent efficiency.
    let (candidate, _) = differential_evolution_minimize(
        &lower,
        &upper,
        &seed,
        &objective,
        config.optimizer.population.min(initial.len() * 4),
        limit.saturating_sub(search_calls.get()),
        config.optimizer.seed.unwrap_or(42),
    );
    let improved = validate(&candidate).is_some_and(|(score, losses, cancellation_passed)| {
        cancellation_passed
            && score + PER_SUB_SPLICE_TIE_EPS < baseline
            && losses
                .iter()
                .zip(&baseline_losses)
                .all(|(after, before)| *after <= *before + PER_SUB_SPLICE_TIE_EPS)
    });
    let selected_params = if improved { &candidate } else { &initial };
    let score_after = validate(selected_params).map_or(baseline, |(score, _, _)| score);
    let selected = decode(selected_params);
    let frequencies: Vec<_> = selected
        .iter()
        .filter_map(|output| output.selected_low_pass_hz)
        .collect();
    sub_outputs.clone_from_slice(&selected);
    for group in group_results.values_mut() {
        group.selected_sub_low_pass_hz = frequencies.clone();
        group.advisories.push("per_sub_splice_lp_selected".into());
    }
    vec![
        format!(
            "per_sub_splice_lp_selected:{}",
            plans
                .iter()
                .zip(&frequencies)
                .map(|(plan, frequency)| format!(
                    "sub{}:{}={frequency:.3}",
                    plan.sub_index + 1,
                    plan.crossover_key
                ))
                .collect::<Vec<_>>()
                .join(",")
        ),
        format!(
            "per_sub_splice_joint_lp_delay_polarity:{}; score_before={baseline:.9}; score_after={score_after:.9}; matrix={}",
            if improved { "improved" } else { "retained" },
            routing_matrix.is_some()
        ),
        "per_sub_splice_routes_use_driver_lp".into(),
        "per_sub_splice_scored_deployed_array_per_input".into(),
        "per_sub_splice_representative_curves_only; final_seat_replay_required".into(),
    ]
}
