use super::correlated_routes::CORRELATED_BASS_MAX_HZ;
use super::helpers::grouped_home_cinema_roles;
use super::helpers::{
    differential_evolution_minimize, differential_evolution_minimize_with_control,
};
use super::predict::apply_source_pre_route_transfer;
use super::sub_driver_info::{
    sum_sub_output_responses_on_grid, sum_weighted_sub_output_responses_on_grid,
};
use super::types::BassManagementJointGroupInput;
use super::types::SubDriverInfo;
use super::types::group_crossover_plan;
use crate::error::{AutoeqError, Result};
use crate::topology::{
    all_curves_have_usable_phase, all_curves_share_frequency_grid,
    apply_crossover_response_to_curve, apply_delay_and_polarity_to_curve, average_mains_magnitude,
    bass_management_crossover_type_candidates, bass_management_max_underfill_db_with_target,
    bass_management_objective, bass_management_objective_with_target, complex_sum_mains,
    correctable_dip_depth_db, curve_has_usable_phase, normalize_crossover_delays,
    predict_bass_management_sum, select_bass_management_crossover_type,
};
use crate::{Curve, home_cinema};
#[cfg(test)]
use consts::POOL_OVERRUN_WEIGHT;
use roomeq_model::{CrossoverConfig, RoomConfig, headroom::HeadroomBudget};
use std::collections::{BTreeMap, HashMap};

#[path = "optimize/apply.rs"]
mod apply;
#[path = "optimize/consts.rs"]
mod consts;
#[path = "optimize/helpers.rs"]
mod helpers;
#[path = "optimize/joint.rs"]
mod joint;
#[cfg(test)]
#[path = "optimize/tests.rs"]
mod tests;
#[cfg(test)]
#[path = "optimize/types.rs"]
mod types;

pub use apply::*;
pub use helpers::*;

use apply::apply_per_sub_splice_selection;
use consts::ROUTE_OPTIMIZER_UNDERFILL_LIMIT_DB;
use consts::constrained_route_loss;
use consts::route_actuation_regularization_db;
use helpers::candidate_restores_hard_safety;
use helpers::crossover_underfill_metrics;
use helpers::low_pass_driver_inputs;
use helpers::measured_source_route_trim_db;
use helpers::should_accept_route_candidate;
use joint::joint_group_frequency_bounds;

#[allow(clippy::too_many_arguments)]
pub fn optimize_home_cinema_group_crossovers(
    config: &RoomConfig,
    main_roles: &[String],
    aligned_curves: &HashMap<String, Curve>,
    aligned_pre_eq_curves: &HashMap<String, Curve>,
    sub_role: &str,
    fallback_crossover: &CrossoverConfig,
    sample_rate: f64,
    _bass_management: Option<&home_cinema::EffectiveBassManagement>,
) -> Result<BTreeMap<String, home_cinema::BassManagementGroupReport>> {
    let mut reports = BTreeMap::new();
    let mut joint_inputs = Vec::new();
    let sub_curve = &aligned_pre_eq_curves[sub_role];

    for (group_id, roles) in grouped_home_cinema_roles(main_roles) {
        let mut advisories = Vec::new();
        let plan = group_crossover_plan(config, fallback_crossover, &group_id)?;
        let main_refs: Vec<&Curve> = roles
            .iter()
            .map(|role| &aligned_pre_eq_curves[role])
            .collect();
        let mut measured_refs: Vec<&Curve> =
            roles.iter().map(|role| &aligned_curves[role]).collect();
        measured_refs.push(&aligned_curves[sub_role]);
        let mut phase_refs = main_refs.clone();
        phase_refs.push(sub_curve);
        let measured_phase_available = all_curves_have_usable_phase(&measured_refs);
        let processed_phase_available = all_curves_have_usable_phase(&phase_refs);
        let shared_grid_available = all_curves_share_frequency_grid(&measured_refs)
            && all_curves_share_frequency_grid(&phase_refs);
        let source_phase_available =
            measured_phase_available && processed_phase_available && shared_grid_available;

        if !measured_phase_available || !processed_phase_available {
            advisories.push("missing_phase_group_crossover_alignment_skipped".to_string());
        } else if !shared_grid_available {
            advisories
                .push("frequency_grid_mismatch_group_crossover_alignment_skipped".to_string());
        }

        // Independent logical inputs do not form one coherent tonal source.
        // Keep the compatibility magnitude average and defer phase-sensitive
        // route optimization until it can score each source independently.
        let virtual_main = average_mains_magnitude(&main_refs);
        let phase_available = false;
        if source_phase_available {
            advisories.push("per_source_route_optimizer_deferred".to_string());
        }
        if matches!(
            plan.crossover_type.trim().to_ascii_lowercase().as_str(),
            "auto" | "optimize"
        ) {
            advisories
                .push("auto_crossover_type_fallback_lr24_without_phase_evaluation".to_string());
        }
        joint_inputs.push(BassManagementJointGroupInput {
            group_id: group_id.clone(),
            roles: roles.clone(),
            plan: plan.clone(),
            virtual_main: virtual_main.clone(),
            phase_available,
            advisories: advisories.clone(),
        });
        let selected_type = select_bass_management_crossover_type(
            &plan.crossover_type,
            &virtual_main,
            sub_curve,
            plan.frequency_hz,
            sample_rate,
        );
        let selected_type_str = selected_type.as_str();

        let objective_before_curve = predict_bass_management_sum(
            &virtual_main,
            sub_curve,
            selected_type_str,
            plan.frequency_hz,
            sample_rate,
            0.0,
            0.0,
            0.0,
            0.0,
            false,
        );
        let objective_before =
            bass_management_objective(objective_before_curve.as_ref(), plan.frequency_hz);

        let final_freq = plan.frequency_hz;
        let main_delay_ms = 0.0;
        let bass_delay_ms = 0.0;
        let polarity_inverted = false;
        let trim_db = 0.0;
        let objective_after = objective_before;

        if advisories.is_empty() {
            advisories.push("ok".to_string());
        }
        reports.insert(
            group_id.clone(),
            home_cinema::BassManagementGroupReport {
                group_id,
                roles,
                crossover_type: selected_type_str.to_string(),
                selected_crossover_hz: Some(final_freq),
                configured_crossover_hz: Some(plan.configured_hz),
                main_delay_ms,
                bass_route_delay_ms: bass_delay_ms,
                polarity_inverted,
                trim_db,
                objective_before,
                objective_after,
                selected_sub_low_pass_hz: Vec::new(),
                advisories,
            },
        );
    }

    if let Some(joint_reports) = optimize_home_cinema_joint_group_crossovers(
        config,
        &joint_inputs,
        &reports,
        sub_curve,
        sample_rate,
    ) {
        reports = joint_reports;
    }

    Ok(reports)
}

fn optimize_home_cinema_joint_group_crossovers(
    config: &RoomConfig,
    inputs: &[BassManagementJointGroupInput],
    current_reports: &BTreeMap<String, home_cinema::BassManagementGroupReport>,
    sub_curve: &Curve,
    sample_rate: f64,
) -> Option<BTreeMap<String, home_cinema::BassManagementGroupReport>> {
    let optimizable: Vec<&BassManagementJointGroupInput> = inputs
        .iter()
        .filter(|input| input.phase_available)
        .collect();
    if optimizable.is_empty() {
        return None;
    }

    // Phase 1 headroom budget: values identical to the inlined config reads
    // below; behavior-neutral by construction (see roomeq_model::headroom).
    let headroom_budget = HeadroomBudget::from_legacy_config(config);
    let mut lower_bounds = Vec::new();
    let mut upper_bounds = Vec::new();
    let mut initial = Vec::new();
    let mut type_candidates = Vec::new();

    for input in &optimizable {
        let candidates: Vec<String> =
            bass_management_crossover_type_candidates(&input.plan.crossover_type)
                .into_iter()
                .filter(|candidate| candidate.parse::<crate::loss::CrossoverType>().is_ok())
                .collect();
        let candidates = if candidates.is_empty() {
            vec!["LR24".to_string()]
        } else {
            candidates
        };
        let current_report = current_reports.get(&input.group_id);
        let selected_type = current_report
            .map(|report| report.crossover_type.clone())
            .unwrap_or_else(|| {
                select_bass_management_crossover_type(
                    &input.plan.crossover_type,
                    &input.virtual_main,
                    sub_curve,
                    input.plan.frequency_hz,
                    sample_rate,
                )
            });
        let initial_type_idx = candidates
            .iter()
            .position(|candidate| candidate == &selected_type)
            .unwrap_or(0) as f64;
        type_candidates.push(candidates);

        let (min_freq, max_freq) = input
            .plan
            .frequency_range
            .unwrap_or((input.plan.frequency_hz, input.plan.frequency_hz));
        lower_bounds.extend_from_slice(&[
            min_freq,
            0.0,
            0.0,
            0.0,
            0.0,
            headroom_budget.max_route_trim_down_db,
        ]);
        upper_bounds.extend_from_slice(&[
            max_freq,
            (type_candidates.last().unwrap().len().saturating_sub(1)) as f64,
            20.0,
            20.0,
            1.0,
            headroom_budget.max_route_trim_up_db,
        ]);
        initial.extend_from_slice(&[
            current_report
                .and_then(|report| report.selected_crossover_hz)
                .unwrap_or(input.plan.frequency_hz),
            initial_type_idx,
            current_report
                .map(|report| report.main_delay_ms)
                .unwrap_or(0.0),
            current_report
                .map(|report| report.bass_route_delay_ms)
                .unwrap_or(0.0),
            current_report
                .map(|report| f64::from(report.polarity_inverted))
                .unwrap_or(0.0),
            current_report.map(|report| report.trim_db).unwrap_or(0.0),
        ]);
    }

    let objective = |params: &[f64]| -> f64 {
        let mut total = 0.0;
        let mut trim_power = 0.0;
        for (idx, input) in optimizable.iter().enumerate() {
            let base = idx * 6;
            let freq = params[base].clamp(lower_bounds[base], upper_bounds[base]);
            let candidates = &type_candidates[idx];
            let type_idx = params[base + 1]
                .round()
                .clamp(0.0, (candidates.len().saturating_sub(1)) as f64)
                as usize;
            let xover_type = &candidates[type_idx];
            let main_delay = params[base + 2].clamp(0.0, 20.0);
            let bass_delay = params[base + 3].clamp(0.0, 20.0);
            let inverted = params[base + 4] >= 0.5;
            let trim = params[base + 5].clamp(lower_bounds[base + 5], upper_bounds[base + 5]);
            let predicted = predict_bass_management_sum(
                &input.virtual_main,
                sub_curve,
                xover_type,
                freq,
                sample_rate,
                0.0,
                trim,
                main_delay,
                bass_delay,
                inverted,
            );
            let Some(group_loss) = bass_management_objective(predicted.as_ref(), freq) else {
                return 1.0e12;
            };
            total += group_loss;
            trim_power += 10.0_f64.powf(trim / 10.0);
        }

        // Soft shared-bus headroom pressure: keep the DE from winning a small
        // crossover smoothness gain by asking all groups to boost the sub bus.
        let trim_power_db = 10.0 * trim_power.max(1e-12).log10();
        let allowed = config
            .system
            .as_ref()
            .and_then(|system| system.bass_management.as_ref())
            .map(|bm| bm.headroom_margin_db)
            .unwrap_or(6.0);
        let headroom_excess = (trim_power_db - allowed).max(0.0);
        total + headroom_excess * headroom_excess * 2.0
    };

    let baseline = optimizable
        .iter()
        .filter_map(|input| {
            current_reports
                .get(&input.group_id)
                .and_then(|report| report.objective_after.or(report.objective_before))
        })
        .sum::<f64>();
    let baseline = if baseline.is_finite() && baseline > 0.0 {
        baseline
    } else {
        objective(&initial)
    };
    let (best, best_score) = differential_evolution_minimize(
        &lower_bounds,
        &upper_bounds,
        &initial,
        &objective,
        config.optimizer.population,
        super::helpers::bass_stage_evaluation_limit(config),
        config.optimizer.seed.unwrap_or(0x514_ba55),
    );
    if best_score >= baseline - 1.0e-6 {
        return None;
    }

    let mut reports = BTreeMap::new();
    for input in inputs {
        if !input.phase_available {
            let mut advisories = input.advisories.clone();
            if advisories.is_empty() {
                advisories.push("phase_unavailable_joint_group_skipped".to_string());
            }
            reports.insert(
                input.group_id.clone(),
                home_cinema::BassManagementGroupReport {
                    group_id: input.group_id.clone(),
                    roles: input.roles.clone(),
                    crossover_type: input.plan.crossover_type.clone(),
                    selected_crossover_hz: Some(input.plan.frequency_hz),
                    configured_crossover_hz: Some(input.plan.configured_hz),
                    main_delay_ms: 0.0,
                    bass_route_delay_ms: 0.0,
                    polarity_inverted: false,
                    trim_db: 0.0,
                    objective_before: None,
                    objective_after: None,
                    selected_sub_low_pass_hz: Vec::new(),
                    advisories,
                },
            );
        }
    }

    let mut decoded = Vec::new();
    for (idx, input) in optimizable.iter().enumerate() {
        let base = idx * 6;
        let freq = best[base].clamp(lower_bounds[base], upper_bounds[base]);
        let candidates = &type_candidates[idx];
        let type_idx = best[base + 1]
            .round()
            .clamp(0.0, (candidates.len().saturating_sub(1)) as f64)
            as usize;
        let main_delay = best[base + 2].clamp(0.0, 20.0);
        let bass_delay = best[base + 3].clamp(0.0, 20.0);
        let inverted = best[base + 4] >= 0.5;
        let trim = best[base + 5].clamp(lower_bounds[base + 5], upper_bounds[base + 5]);
        decoded.push((
            idx,
            input,
            freq,
            candidates[type_idx].clone(),
            main_delay,
            bass_delay,
            inverted,
            trim,
        ));
    }

    let min_delay = if decoded
        .iter()
        .flat_map(|(_, _, _, _, main_delay, bass_delay, _, _)| [*main_delay, *bass_delay])
        .fold(f64::INFINITY, f64::min)
        .is_finite()
    {
        {
            decoded
                .iter()
                .flat_map(|(_, _, _, _, main_delay, bass_delay, _, _)| [*main_delay, *bass_delay])
                .fold(f64::INFINITY, f64::min)
        }
    } else {
        0.0
    };

    for (_, input, freq, xover_type, main_delay, bass_delay, inverted, trim) in decoded {
        let objective_before_curve = predict_bass_management_sum(
            &input.virtual_main,
            sub_curve,
            &xover_type,
            input.plan.frequency_hz,
            sample_rate,
            0.0,
            0.0,
            0.0,
            0.0,
            false,
        );
        let objective_after_curve = predict_bass_management_sum(
            &input.virtual_main,
            sub_curve,
            &xover_type,
            freq,
            sample_rate,
            0.0,
            trim,
            main_delay - min_delay,
            bass_delay - min_delay,
            inverted,
        );
        let mut advisories = input.advisories.clone();
        advisories.push("joint_de_optimized".to_string());
        reports.insert(
            input.group_id.clone(),
            home_cinema::BassManagementGroupReport {
                group_id: input.group_id.clone(),
                roles: input.roles.clone(),
                crossover_type: xover_type,
                selected_crossover_hz: Some(freq),
                configured_crossover_hz: Some(input.plan.configured_hz),
                main_delay_ms: main_delay - min_delay,
                bass_route_delay_ms: bass_delay - min_delay,
                polarity_inverted: inverted,
                trim_db: trim,
                objective_before: bass_management_objective(
                    objective_before_curve.as_ref(),
                    input.plan.frequency_hz,
                ),
                objective_after: bass_management_objective(objective_after_curve.as_ref(), freq),
                selected_sub_low_pass_hz: Vec::new(),
                advisories,
            },
        );
    }

    Some(reports)
}

#[allow(clippy::too_many_arguments)]
pub fn optimize_bass_management_joint_solution(
    config: &RoomConfig,
    main_roles: &[String],
    aligned_measurement_curves: &HashMap<String, Curve>,
    aligned_pre_eq_curves: &HashMap<String, Curve>,
    source_pre_route_transfers: Option<&HashMap<String, Curve>>,
    target_curves: Option<&HashMap<String, Curve>>,
    group_results: &mut BTreeMap<String, home_cinema::BassManagementGroupReport>,
    source_results: &mut Vec<home_cinema::BassManagementSourceReport>,
    sub_outputs: &mut [home_cinema::BassManagementSubOutputReport],
    drivers: Option<&[SubDriverInfo]>,
    sub_role: &str,
    sample_rate: f64,
) -> Vec<String> {
    optimize_bass_management_joint_solution_with_matrix(
        config,
        main_roles,
        aligned_measurement_curves,
        aligned_pre_eq_curves,
        source_pre_route_transfers,
        target_curves,
        group_results,
        source_results,
        sub_outputs,
        drivers,
        sub_role,
        sample_rate,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn optimize_bass_management_joint_solution_with_matrix(
    config: &RoomConfig,
    main_roles: &[String],
    aligned_measurement_curves: &HashMap<String, Curve>,
    aligned_pre_eq_curves: &HashMap<String, Curve>,
    source_pre_route_transfers: Option<&HashMap<String, Curve>>,
    target_curves: Option<&HashMap<String, Curve>>,
    group_results: &mut BTreeMap<String, home_cinema::BassManagementGroupReport>,
    source_results: &mut Vec<home_cinema::BassManagementSourceReport>,
    sub_outputs: &mut [home_cinema::BassManagementSubOutputReport],
    drivers: Option<&[SubDriverInfo]>,
    sub_role: &str,
    sample_rate: f64,
    routing_matrix: Option<&[Vec<f64>]>,
) -> Vec<String> {
    let budget = config
        .optimizer
        .bass_management_evaluation_limit
        .unwrap_or_else(|| {
            std::num::NonZeroUsize::new(config.optimizer.max_iter.max(1)).expect("positive budget")
        });
    let control = autoeq_optim::optim::run_control::OptimizerRunControl::new(budget);
    optimize_bass_management_joint_solution_controlled(
        config,
        main_roles,
        aligned_measurement_curves,
        aligned_pre_eq_curves,
        source_pre_route_transfers,
        target_curves,
        group_results,
        source_results,
        sub_outputs,
        drivers,
        sub_role,
        sample_rate,
        routing_matrix,
        &control,
        None,
    )
    .unwrap_or_else(|error| vec![format!("source_route_search_refused:{error}")])
}

/// Search routes with a shared strict score budget and cooperative cancellation.
///
/// Changes are committed only after search returns without a stop request.
/// Baseline and selected-candidate acoustic checks remain outside the search cap.
///
/// # Errors
///
/// Returns an error on user cancellation or deadline expiry, leaving all route
/// settings and output controls unchanged.
#[allow(clippy::too_many_arguments)]
pub fn optimize_bass_management_joint_solution_controlled(
    config: &RoomConfig,
    main_roles: &[String],
    aligned_measurement_curves: &HashMap<String, Curve>,
    aligned_pre_eq_curves: &HashMap<String, Curve>,
    source_pre_route_transfers: Option<&HashMap<String, Curve>>,
    target_curves: Option<&HashMap<String, Curve>>,
    group_results: &mut BTreeMap<String, home_cinema::BassManagementGroupReport>,
    source_results: &mut Vec<home_cinema::BassManagementSourceReport>,
    sub_outputs: &mut [home_cinema::BassManagementSubOutputReport],
    drivers: Option<&[SubDriverInfo]>,
    sub_role: &str,
    sample_rate: f64,
    routing_matrix: Option<&[Vec<f64>]>,
    control: &autoeq_optim::optim::run_control::OptimizerRunControl,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
) -> Result<Vec<String>> {
    let callback = callback.map(std::cell::RefCell::new);
    let start = std::time::Instant::now();
    let before = control.snapshot();
    let effective_limit = control.remaining_evaluations();
    if before.cancellation_requested || before.deadline_reached {
        return Err(AutoeqError::OptimizationFailed {
            message: "bass route search stopped before scoring".into(),
        });
    }
    let mut proposed_groups = group_results.clone();
    let mut proposed_sources = source_results.clone();
    let mut proposed_outputs = sub_outputs.to_vec();
    let mut advisories = optimize_bass_management_joint_solution_impl(
        config,
        main_roles,
        aligned_measurement_curves,
        aligned_pre_eq_curves,
        source_pre_route_transfers,
        target_curves,
        &mut proposed_groups,
        &mut proposed_sources,
        &mut proposed_outputs,
        drivers,
        sub_role,
        sample_rate,
        routing_matrix,
        control,
        callback.as_ref(),
    );
    let after = control.snapshot();
    if after.cancellation_requested || after.deadline_reached {
        return Err(AutoeqError::OptimizationFailed {
            message: "bass route search cancelled or deadline reached".into(),
        });
    }
    *group_results = proposed_groups;
    *source_results = proposed_sources;
    sub_outputs.clone_from_slice(&proposed_outputs);
    advisories.push(format!("bass_route_search:objective_evaluations={};stage_evaluation_limit={};root_evaluation_limit={};validation_evaluations={};elapsed_ms={:.3};stop={}",
        after.evaluations_completed - before.evaluations_completed, effective_limit, after.evaluation_budget,
        after.validation_evaluations_completed - before.validation_evaluations_completed,
        start.elapsed().as_secs_f64()*1000.0, if control.remaining_evaluations() == 0 { "evaluation_budget" } else { "stage_allocation_complete" }));
    Ok(advisories)
}

#[allow(clippy::too_many_arguments)]
fn optimize_bass_management_joint_solution_impl(
    config: &RoomConfig,
    main_roles: &[String],
    aligned_measurement_curves: &HashMap<String, Curve>,
    aligned_pre_eq_curves: &HashMap<String, Curve>,
    source_pre_route_transfers: Option<&HashMap<String, Curve>>,
    target_curves: Option<&HashMap<String, Curve>>,
    group_results: &mut BTreeMap<String, home_cinema::BassManagementGroupReport>,
    source_results: &mut Vec<home_cinema::BassManagementSourceReport>,
    sub_outputs: &mut [home_cinema::BassManagementSubOutputReport],
    drivers: Option<&[SubDriverInfo]>,
    sub_role: &str,
    sample_rate: f64,
    routing_matrix: Option<&[Vec<f64>]>,
    control: &autoeq_optim::optim::run_control::OptimizerRunControl,
    callback: Option<&std::cell::RefCell<autoeq_optim::optim::OptimProgressCallback>>,
) -> Vec<String> {
    let notify = |score| {
        if let Some(callback) = callback {
            let action = callback.borrow_mut()(control.snapshot().evaluations_started, score, None);
            if matches!(action, autoeq_optim::de::CallbackAction::Stop) {
                control.request_cancel();
            }
        }
        score
    };
    let driver_responses_need_common_correction = drivers.is_some();
    let driver_inputs = if let Some(drivers) = drivers {
        drivers.to_vec()
    } else {
        vec![SubDriverInfo {
            name: sub_role.to_string(),
            gain: 0.0,
            delay: 0.0,
            inverted: false,
            processing: None,
            initial_curve: aligned_pre_eq_curves.get(sub_role).cloned(),
        }]
    };
    if driver_inputs.len() != sub_outputs.len() || driver_inputs.is_empty() {
        return vec!["source_route_optimizer_skipped_driver_metadata_mismatch".to_string()];
    }
    if driver_inputs.iter().any(|driver| {
        driver
            .initial_curve
            .as_ref()
            .map(|curve| !curve_has_usable_phase(curve))
            .unwrap_or(true)
    }) {
        return vec!["source_route_optimizer_skipped_missing_sub_phase".to_string()];
    }
    let Some(measured_sub_curve) = aligned_measurement_curves.get(sub_role) else {
        return vec!["source_route_optimizer_skipped_missing_measured_sub".to_string()];
    };

    let existing_sources = source_results.clone();
    let grouped_roles = grouped_home_cinema_roles(main_roles);
    let group_count = grouped_roles.len().max(1);
    // Phase 1 headroom budget: values identical to the inlined config reads
    // replaced here; behavior-neutral by construction.
    let headroom_budget = HeadroomBudget::from_legacy_config(config);
    // Joint-pool enforcement stays OFF, hard and soft: capping trim-up at
    // the fixed-policy remainder over-constrains electrically feasible
    // fixtures (measured genelec-fir: MSO spends the 6 dB policy pool while
    // the -20 dBFS provisioned sub bus still holds ~10 dB of true headroom,
    // so hard enforcement collapsed a 0.41 dB correction into a 0.04 dB
    // placebo), and a soft pool price settles need-blind between the anchor
    // pull and the pool (measured: weights 10 and 30 both tip genelec-fir
    // into identity while unknown needs pool dominance to move). Correct
    // enforcement needs true-headroom pools spanning route+FIR (Phase 3d).
    // The Phase 2 advisory below still reports the joint-pool position
    // (`pool_db`) so wars stay diagnosed without harming feasible fixtures.
    let applied_mso_boost_db = sub_outputs
        .iter()
        .map(|output| output.gain_db)
        .fold(f64::NEG_INFINITY, f64::max);
    let max_route_trim = headroom_budget.max_route_trim_up_db;
    let mut optimized_sources = Vec::new();
    let mut correlated_alternatives = Vec::new();
    let mut overall_advisories = Vec::new();
    overall_advisories.extend(apply_per_sub_splice_selection(
        config,
        main_roles,
        aligned_pre_eq_curves,
        aligned_measurement_curves.get(sub_role),
        aligned_pre_eq_curves.get(sub_role),
        source_pre_route_transfers,
        target_curves,
        group_results,
        sub_outputs,
        &driver_inputs,
        sample_rate,
        &existing_sources,
        routing_matrix,
        Some(control),
        Some(&notify),
    ));
    let per_group_max_iter = control.remaining_evaluations() / group_count;

    let frequencies: Vec<_> = sub_outputs
        .iter()
        .filter_map(|output| output.selected_low_pass_hz)
        .collect();
    let per_driver_low_pass_active =
        !frequencies.is_empty() && frequencies.len() == driver_inputs.len();
    let driver_inputs = low_pass_driver_inputs(config, &driver_inputs, &frequencies, sample_rate)
        .unwrap_or(driver_inputs);

    for (group_index, (group_id, roles)) in grouped_roles.into_iter().enumerate() {
        let Some(previous_group) = group_results.get(&group_id).cloned() else {
            continue;
        };
        let sources: Vec<(String, Curve)> = roles
            .iter()
            .filter_map(|role| {
                aligned_pre_eq_curves
                    .get(role)
                    .cloned()
                    .map(|curve| (role.clone(), curve))
            })
            .collect();
        if sources.len() != roles.len()
            || sources
                .iter()
                .any(|(_, curve)| !curve_has_usable_phase(curve))
        {
            overall_advisories.push(format!(
                "source_route_optimizer_skipped_missing_main_phase:{group_id}"
            ));
            continue;
        }

        let mut sub_curves = Vec::with_capacity(sources.len());
        for (source_channel, source_curve) in &sources {
            let routed_sub_curve = routing_matrix.and_then(|matrix| {
                let source_index = main_roles.iter().position(|role| role == source_channel)?;
                if matrix.len() != driver_inputs.len() {
                    return None;
                }
                let weights = matrix
                    .iter()
                    .map(|row| row.get(source_index).copied())
                    .collect::<Option<Vec<_>>>()?;
                sum_weighted_sub_output_responses_on_grid(
                    &source_curve.freq,
                    &driver_inputs,
                    sub_outputs,
                    &weights,
                )
            });
            let Some(mut sub_curve) =
                routing_matrix.map(|_| routed_sub_curve).unwrap_or_else(|| {
                    sum_sub_output_responses_on_grid(
                        &source_curve.freq,
                        &driver_inputs,
                        sub_outputs,
                    )
                })
            else {
                overall_advisories.push(format!(
                    "source_route_optimizer_skipped_sub_grid:{group_id}"
                ));
                sub_curves.clear();
                break;
            };
            if driver_responses_need_common_correction {
                let Some(corrected_sub_curve) = aligned_pre_eq_curves.get(sub_role) else {
                    overall_advisories.push(format!(
                        "source_route_optimizer_skipped_missing_corrected_sub:{group_id}"
                    ));
                    sub_curves.clear();
                    break;
                };
                let Some(corrected_driver_sum) = apply_common_sub_correction(
                    &sub_curve,
                    measured_sub_curve,
                    corrected_sub_curve,
                ) else {
                    overall_advisories.push(format!(
                        "source_route_optimizer_skipped_invalid_sub_correction:{group_id}"
                    ));
                    sub_curves.clear();
                    break;
                };
                sub_curve = corrected_driver_sum;
            }
            let Some(source_sub_curve) = apply_source_pre_route_transfer(
                &sub_curve,
                source_pre_route_transfers.and_then(|transfers| transfers.get(source_channel)),
            ) else {
                overall_advisories.push(format!(
                    "source_route_optimizer_skipped_pre_route_grid:{group_id}:{source_channel}"
                ));
                sub_curves.clear();
                break;
            };
            sub_curves.push(source_sub_curve);
        }
        if sub_curves.len() != sources.len() {
            continue;
        }

        let mut type_candidates: Vec<String> =
            bass_management_crossover_type_candidates(&previous_group.crossover_type)
                .into_iter()
                .filter(|candidate| candidate.parse::<crate::loss::CrossoverType>().is_ok())
                .collect();
        if type_candidates.is_empty() {
            type_candidates.push("LR24".to_string());
        }
        let current_type_index = type_candidates
            .iter()
            .position(|candidate| candidate == &previous_group.crossover_type)
            .unwrap_or(0) as f64;
        let current_frequency = previous_group
            .selected_crossover_hz
            .or(previous_group.configured_crossover_hz)
            .unwrap_or(80.0);
        let (minimum_frequency, maximum_frequency) =
            joint_group_frequency_bounds(config, &group_id, current_frequency);

        let mut lower_bounds = vec![minimum_frequency, 0.0];
        let mut upper_bounds = vec![
            maximum_frequency,
            type_candidates.len().saturating_sub(1) as f64,
        ];
        let mut initial = vec![
            current_frequency.clamp(minimum_frequency, maximum_frequency),
            current_type_index,
        ];
        for (source_channel, _) in &sources {
            let previous_source = existing_sources.iter().find(|source| {
                source.source_channel == *source_channel && source.group_id == group_id
            });
            lower_bounds.extend_from_slice(&[
                0.0,
                0.0,
                0.0,
                headroom_budget.max_route_trim_down_db,
            ]);
            upper_bounds.extend_from_slice(&[20.0, 20.0, 1.0, max_route_trim]);
            initial.extend_from_slice(&[
                previous_source
                    .map(|source| source.main_delay_ms)
                    .unwrap_or(previous_group.main_delay_ms)
                    .max(0.0),
                previous_source
                    .map(|source| source.bass_route_delay_ms)
                    .unwrap_or(previous_group.bass_route_delay_ms)
                    .max(0.0),
                f64::from(
                    previous_source
                        .map(|source| source.polarity_inverted)
                        .unwrap_or(previous_group.polarity_inverted),
                ),
                aligned_measurement_curves
                    .get(source_channel)
                    .map(|main_curve| {
                        measured_source_route_trim_db(
                            main_curve,
                            measured_sub_curve,
                            target_curves.and_then(|targets| targets.get(source_channel)),
                            current_frequency,
                            headroom_budget.max_route_trim_down_db,
                            max_route_trim,
                        )
                    })
                    .unwrap_or_else(|| {
                        previous_source
                            .map(|source| source.trim_db)
                            .unwrap_or(previous_group.trim_db)
                            .clamp(headroom_budget.max_route_trim_down_db, max_route_trim)
                    }),
            ]);
        }

        // Anchor trim regularization at the measured level-difference seed
        // (initial trim per source) so the penalty prices chase deviations,
        // not legitimate target tracking.
        let trim_anchors: Vec<f64> = (0..sources.len()).map(|i| initial[2 + i * 4 + 3]).collect();
        log::debug!("source route group '{group_id}' trim anchors: {trim_anchors:?}");

        type CrossoverEvaluation = (
            f64,
            Vec<f64>,
            Vec<f64>,
            Vec<roomeq_model::CrossoverCancellationEvidence>,
            Vec<Curve>,
        );
        // Independent route searches need only their own acoustic branches.
        // Shared-variable search still evaluates the complete group below.
        let evaluate_source = |source_index: usize,
                               main_base: &Curve,
                               bass_base: &Curve,
                               frequency: f64,
                               route: &[f64]|
         -> Option<(
            f64,
            f64,
            f64,
            roomeq_model::CrossoverCancellationEvidence,
            f64,
            Curve,
        )> {
            let source_channel = &sources[source_index].0;
            let (main_delay_ms, bass_delay_ms) =
                normalize_crossover_delays(route[0].clamp(0.0, 20.0), route[1].clamp(0.0, 20.0));
            let polarity_inverted = route[2].round().clamp(0.0, 1.0) >= 0.5;
            let trim_db = route[3].clamp(headroom_budget.max_route_trim_down_db, max_route_trim);
            let main_branch = apply_delay_and_polarity_to_curve(main_base, main_delay_ms, false);
            let mut bass_branch =
                apply_delay_and_polarity_to_curve(bass_base, bass_delay_ms, polarity_inverted);
            bass_branch.spl.mapv_inplace(|value| value + trim_db);
            let predicted = complex_sum_mains(&[&main_branch, &bass_branch]);
            let target = target_curves.and_then(|targets| targets.get(source_channel));
            let loss = bass_management_objective_with_target(Some(&predicted), target, frequency)?;
            let penalty = route_actuation_regularization_db(
                trim_db,
                trim_anchors[source_index],
                main_delay_ms,
                bass_delay_ms,
                frequency,
                headroom_budget.joint_route_trim_up_db(applied_mso_boost_db),
            );
            let evidence = crate::topology::assess_configured_crossover_cancellation(
                config,
                source_channel,
                &main_branch,
                &bass_branch,
                &predicted,
                frequency,
            )?;
            let target_underfill =
                bass_management_max_underfill_db_with_target(Some(&predicted), target, frequency)
                    .unwrap_or(0.0);
            let (safety_underfill, constrained_underfill) =
                crossover_underfill_metrics(evidence.final_db, target_underfill);
            Some((
                loss,
                safety_underfill,
                constrained_underfill,
                evidence,
                penalty,
                predicted,
            ))
        };
        let evaluate = |params: &[f64]| -> Option<CrossoverEvaluation> {
            let frequency = params[0].clamp(minimum_frequency, maximum_frequency);
            let type_index = params[1]
                .round()
                .clamp(0.0, type_candidates.len().saturating_sub(1) as f64)
                as usize;
            let crossover_type = &type_candidates[type_index];
            let mut losses = Vec::with_capacity(sources.len());
            let mut predicted_sources = Vec::with_capacity(sources.len());
            let mut cancellation_underfills = Vec::with_capacity(sources.len());
            let mut cancellation_evidence = Vec::with_capacity(sources.len());
            let mut constrained_underfills = Vec::with_capacity(sources.len());
            let mut actuation_penalties = Vec::with_capacity(sources.len());
            for (source_index, (_, source_curve)) in sources.iter().enumerate() {
                let base = 2 + source_index * 4;
                let main_base = apply_crossover_response_to_curve(
                    source_curve,
                    crossover_type,
                    frequency,
                    sample_rate,
                    false,
                );
                let bass_base = if per_driver_low_pass_active {
                    sub_curves[source_index].clone()
                } else {
                    apply_crossover_response_to_curve(
                        &sub_curves[source_index],
                        crossover_type,
                        frequency,
                        sample_rate,
                        true,
                    )
                };
                let (loss, safety_underfill, constrained_underfill, evidence, penalty, predicted) =
                    evaluate_source(
                        source_index,
                        &main_base,
                        &bass_base,
                        frequency,
                        &params[base..base + 4],
                    )?;
                losses.push(loss);
                predicted_sources.push(predicted);
                actuation_penalties.push(penalty);
                cancellation_evidence.push(evidence);
                cancellation_underfills.push(safety_underfill);
                constrained_underfills.push(constrained_underfill);
            }
            let constrained_losses = losses
                .iter()
                .zip(&constrained_underfills)
                .zip(&cancellation_evidence)
                .zip(&actuation_penalties)
                .map(|(((loss, underfill), evidence), penalty)| {
                    constrained_route_loss(*loss, *underfill, evidence) + penalty
                })
                .collect::<Vec<_>>();
            let mean = constrained_losses.iter().sum::<f64>() / constrained_losses.len() as f64;
            let worst = constrained_losses
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            Some((
                0.5 * mean + 0.5 * worst,
                losses,
                cancellation_underfills,
                cancellation_evidence,
                predicted_sources,
            ))
        };
        let objective = |params: &[f64]| {
            evaluate(params)
                .map(|(loss, _, _, _, _)| loss)
                .unwrap_or(1.0e12)
        };
        let validate = |params: &[f64]| {
            control
                .evaluate(
                    autoeq_optim::optim::run_control::EvaluationStage::Validation,
                    sources.len(),
                    || evaluate(params),
                )
                .flatten()
        };
        let Some((baseline_score, baseline_losses, baseline_underfills, _, baseline_sources)) =
            validate(&initial)
        else {
            overall_advisories.push(format!(
                "source_route_optimizer_skipped_invalid_baseline:{group_id}"
            ));
            continue;
        };
        let seed = config.optimizer.seed.unwrap_or(0x514_ba55)
            ^ (group_index as u64).wrapping_mul(0x9e37_79b9);
        let shared_initial = initial[..2].to_vec();
        let shared_lower_bounds = lower_bounds[..2].to_vec();
        let shared_upper_bounds = upper_bounds[..2].to_vec();
        let shared_objective = |shared: &[f64]| {
            let mut params = initial.clone();
            params[..2].copy_from_slice(shared);
            notify(objective(&params))
        };
        let shared_max_iter = per_group_max_iter / 3;
        let (best_shared, best_shared_score) = differential_evolution_minimize_with_control(
            &shared_lower_bounds,
            &shared_upper_bounds,
            &shared_initial,
            &shared_objective,
            config.optimizer.population,
            shared_max_iter,
            seed,
            Some(control),
        );
        let mut refined = initial.clone();
        if best_shared_score < baseline_score {
            refined[..2].copy_from_slice(&best_shared);
        }

        // With the shared crossover fixed, solve every logical source in an
        // independent four-variable stage. A phase change on R/C therefore
        // cannot perturb L's route delay, polarity, or trim.
        let source_max_iter =
            per_group_max_iter.saturating_sub(shared_max_iter) / sources.len().max(1);
        let mut source_families = Vec::with_capacity(sources.len());
        for (source_index, (source_channel, source_curve)) in sources.iter().enumerate() {
            let base = 2 + source_index * 4;
            let mut route_initial = initial[base..base + 4].to_vec();
            let route_lower_bounds = lower_bounds[base..base + 4].to_vec();
            let route_upper_bounds = upper_bounds[base..base + 4].to_vec();
            let measured_trim = aligned_measurement_curves
                .get(source_channel)
                .map(|main_curve| {
                    measured_source_route_trim_db(
                        main_curve,
                        measured_sub_curve,
                        target_curves.and_then(|targets| targets.get(source_channel)),
                        refined[0],
                        headroom_budget.max_route_trim_down_db,
                        max_route_trim,
                    )
                })
                .unwrap_or(route_initial[3]);
            // The measured level difference is a useful deterministic seed,
            // but it is not the deployed crossover optimum.  The objective
            // below evaluates the corrected main, the physical sub-output
            // response, crossover filters, phase, and target together.  Do
            // not collapse the trim bounds to the measurement estimate or
            // the optimizer can only repair delay/polarity while retaining a
            // deep level-induced crossover notch.
            route_initial[3] = measured_trim;
            refined[base + 3] = measured_trim;
            let frequency = refined[0].clamp(minimum_frequency, maximum_frequency);
            let type_index = refined[1]
                .round()
                .clamp(0.0, type_candidates.len().saturating_sub(1) as f64)
                as usize;
            let crossover_type = &type_candidates[type_index];
            let main_base = apply_crossover_response_to_curve(
                source_curve,
                crossover_type,
                frequency,
                sample_rate,
                false,
            );
            let bass_base = if per_driver_low_pass_active {
                sub_curves[source_index].clone()
            } else {
                apply_crossover_response_to_curve(
                    &sub_curves[source_index],
                    crossover_type,
                    frequency,
                    sample_rate,
                    true,
                )
            };
            // Retain only two already-scored alternatives, without expanding
            // the search quota or rendering unrelated sources inside the loop.
            let families = std::cell::RefCell::new([None::<(f64, [f64; 4])>; 2]);
            let route_score = |route: &[f64]| {
                evaluate_source(source_index, &main_base, &bass_base, frequency, route)
                    .map(|(loss, underfill, _, evidence, _, _)| {
                        let excess = (correctable_dip_depth_db(underfill)
                            - ROUTE_OPTIMIZER_UNDERFILL_LIMIT_DB
                                .min(config.optimizer.max_crossover_cancellation_db))
                        .max(0.0);
                        let (main_delay_ms, bass_delay_ms) = normalize_crossover_delays(
                            route[0].clamp(0.0, 20.0),
                            route[1].clamp(0.0, 20.0),
                        );
                        let frequency = refined[0].clamp(minimum_frequency, maximum_frequency);
                        let penalty = route_actuation_regularization_db(
                            route[3].clamp(headroom_budget.max_route_trim_down_db, max_route_trim),
                            trim_anchors[source_index],
                            main_delay_ms,
                            bass_delay_ms,
                            frequency,
                            headroom_budget.joint_route_trim_up_db(applied_mso_boost_db),
                        );
                        let score = loss + 1_000.0 * excess * excess + penalty;
                        let polarity = usize::from(route[2].round().clamp(0.0, 1.0) >= 0.5);
                        let mut families = families.borrow_mut();
                        if evidence.accepted
                            && score.is_finite()
                            && families[polarity].is_none_or(|(previous, _)| score < previous)
                        {
                            families[polarity] =
                                Some((score, [route[0], route[1], route[2], route[3]]));
                        }
                        score
                    })
                    .unwrap_or(1.0e12)
            };
            let route_objective = |route: &[f64]| notify(route_score(route));
            let route_seed = seed ^ (source_index as u64 + 1).wrapping_mul(0x85eb_ca6b);
            let (best_route, best_route_score) = differential_evolution_minimize_with_control(
                &route_lower_bounds,
                &route_upper_bounds,
                &route_initial,
                &route_objective,
                config.optimizer.population,
                source_max_iter,
                route_seed,
                Some(control),
            );
            let initial_score = control
                .evaluate(
                    autoeq_optim::optim::run_control::EvaluationStage::Validation,
                    1,
                    || route_score(&route_initial),
                )
                .unwrap_or(f64::INFINITY);
            if best_route_score < initial_score {
                refined[base..base + 4].copy_from_slice(&best_route);
            }
            source_families.push(families.into_inner());
        }

        let candidate = validate(&refined);
        let regressed_source = candidate
            .as_ref()
            .is_some_and(|(_, candidate_losses, _, _, _)| {
                candidate_losses
                    .iter()
                    .zip(&baseline_losses)
                    .any(|(after, before)| *after > *before + (before.abs() * 0.01).max(1.0e-9))
            });
        let candidate_underfill_db = candidate
            .as_ref()
            .and_then(|(_, _, underfills, _, _)| underfills.iter().copied().reduce(f64::max));
        log::debug!(
            "source route group '{group_id}' crossover underfill: baseline={baseline_underfills:?}, candidate={:?}",
            candidate
                .as_ref()
                .map(|(_, _, underfills, _, _)| underfills)
        );
        // Phase 2 headroom pre-pass (advisory only): predict per-source
        // splice feasibility against the joint trim pool. Magnitudes only:
        // delay/polarity do not change levels and trim is what is being
        // budgeted. No verdict changes; Phase 3 consumers act on these.
        {
            let assessed_frequency = refined[0].clamp(minimum_frequency, maximum_frequency);
            let assessed_type = refined[1]
                .round()
                .clamp(0.0, type_candidates.len().saturating_sub(1) as f64)
                as usize;
            let assessed_crossover = &type_candidates[assessed_type];
            let applied_sub_boost = applied_mso_boost_db;
            for (source_index, (source_channel, source_curve)) in sources.iter().enumerate() {
                let Some(sub_curve) = sub_curves.get(source_index) else {
                    continue;
                };
                let main_branch = apply_crossover_response_to_curve(
                    source_curve,
                    assessed_crossover,
                    assessed_frequency,
                    sample_rate,
                    false,
                );
                let sub_branch = if per_driver_low_pass_active {
                    sub_curve.clone()
                } else {
                    apply_crossover_response_to_curve(
                        sub_curve,
                        assessed_crossover,
                        assessed_frequency,
                        sample_rate,
                        true,
                    )
                };
                if let Some(verdict) = super::headroom_assess::assess_splice_headroom(
                    source_channel,
                    &main_branch,
                    &sub_branch,
                    target_curves.and_then(|targets| targets.get(source_channel)),
                    assessed_frequency,
                    &headroom_budget,
                    applied_sub_boost,
                ) {
                    let strategy = match verdict.strategy {
                        roomeq_model::headroom::HeadroomStrategy::Balanced => "balanced",
                        roomeq_model::headroom::HeadroomStrategy::SubFlexes => "sub_flexes",
                        roomeq_model::headroom::HeadroomStrategy::MainProtects => "main_protects",
                        roomeq_model::headroom::HeadroomStrategy::Fixed => "fixed",
                    };
                    overall_advisories.push(format!(
                        "headroom_splice:{source_channel}:requires_db={:+.1}:pool_db={:.1}:shortfall_db={:.1}:strategy={strategy}",
                        verdict.required_sub_boost_db,
                        headroom_budget.joint_route_trim_up_db(applied_sub_boost),
                        verdict.shortfall_db,
                    ));
                }
            }
        }
        // The route pass runs before the narrow-band corrective EQ pass.  A
        // measured response can therefore already exceed the final absolute
        // underfill limit.  Reject candidates that introduce or worsen an
        // excessive dip, but allow a strictly improving candidate to reach
        // the corrective pass instead of restoring a demonstrably worse
        // baseline route.
        let limit = config.optimizer.max_crossover_cancellation_db;
        let tolerance = roomeq_model::CROSSOVER_CANCELLATION_TOLERANCE_DB;
        let worsened_excessive_underfill = candidate
            .as_ref()
            .is_some_and(|(_, _, _, evidence, _)| evidence.iter().any(|e| !e.accepted));
        let improving_but_still_excessive =
            candidate.as_ref().is_some_and(|(_, _, _, evidence, _)| {
                evidence
                    .iter()
                    .any(|e| e.accepted && e.final_db > limit + tolerance)
            });
        // Programme-plane coherence protection uses the band-integrated
        // measure: per-source delay repair necessarily shifts single-bin
        // summation nulls between programme channels, so the worst-bin
        // measure vetoes the alignment this stage exists to find. The
        // worst-bin measure remains in force on the physical sub array,
        // where every output carries the same signal.
        let correlated_regression = candidate.as_ref().is_some_and(|(_, _, _, _, responses)| {
            if responses.len() < 2 {
                return false;
            }
            roomeq_model::quality::correlated_bass_band_efficiency_regression(
                &baseline_sources,
                responses,
                CORRELATED_BASS_MAX_HZ,
            )
            .map_or(true, |(loss, _)| {
                loss > config
                    .optimizer
                    .finalization
                    .max_correlated_bass_regression_db
                    + 1e-6
            })
        });
        if correlated_regression {
            overall_advisories.push(format!(
                "source_route_correlated_regression_retained_baseline:{group_id}"
            ));
        }
        let accepted = !correlated_regression
            && candidate
                .as_ref()
                .is_some_and(|(score, _, _, evidence, _)| {
                    should_accept_route_candidate(
                        *score,
                        baseline_score,
                        regressed_source,
                        evidence,
                    )
                });
        let safety_restored = accepted
            && candidate
                .as_ref()
                .is_some_and(|(_, _, _, evidence, _)| candidate_restores_hard_safety(evidence));
        let cached_crossover = [refined[0], refined[1]];
        let chosen = if accepted { refined } else { initial.clone() };
        let Some((chosen_score, chosen_losses, _, _, chosen_responses)) = validate(&chosen) else {
            break;
        };
        let chosen_frequency = chosen[0].clamp(minimum_frequency, maximum_frequency);
        let chosen_type_index = chosen[1]
            .round()
            .clamp(0.0, type_candidates.len().saturating_sub(1) as f64)
            as usize;

        let mut group_source_reports = Vec::with_capacity(sources.len());
        for (source_index, (source_channel, _)) in sources.iter().enumerate() {
            let base = 2 + source_index * 4;
            let (main_delay_ms, bass_route_delay_ms) = normalize_crossover_delays(
                chosen[base].clamp(0.0, 20.0),
                chosen[base + 1].clamp(0.0, 20.0),
            );
            group_source_reports.push(home_cinema::BassManagementSourceReport {
                source_channel: source_channel.clone(),
                group_id: group_id.clone(),
                main_delay_ms,
                bass_route_delay_ms,
                polarity_inverted: chosen[base + 2].round().clamp(0.0, 1.0) >= 0.5,
                trim_db: chosen[base + 3]
                    .clamp(headroom_budget.max_route_trim_down_db, max_route_trim),
                objective_before: Some(baseline_losses[source_index]),
                objective_after: Some(chosen_losses[source_index]),
                accepted,
                safety_restored,
                advisories: vec![if accepted {
                    if improving_but_still_excessive {
                        format!(
                            "source_route_de_optimized_pending_underfill_correction:{:.3}db",
                            candidate_underfill_db.unwrap_or(f64::INFINITY)
                        )
                    } else {
                        "source_route_de_optimized".to_string()
                    }
                } else if worsened_excessive_underfill {
                    format!(
                        "source_route_optimizer_rejected_crossover_underfill:{:.3}db",
                        candidate_underfill_db.unwrap_or(f64::INFINITY)
                    )
                } else if regressed_source {
                    "source_route_optimizer_reverted_source_regression".to_string()
                } else {
                    "source_route_optimizer_no_improvement".to_string()
                }],
            });
        }

        let mut updated_group = previous_group;
        updated_group.crossover_type = type_candidates[chosen_type_index].clone();
        updated_group.selected_crossover_hz = Some(chosen_frequency);
        if let Some(first) = group_source_reports.first() {
            // Compatibility fields remain representative for older readers.
            updated_group.main_delay_ms = first.main_delay_ms;
            updated_group.bass_route_delay_ms = first.bass_route_delay_ms;
            updated_group.polarity_inverted = first.polarity_inverted;
            updated_group.trim_db = first.trim_db;
        }
        updated_group.objective_before = Some(baseline_score);
        updated_group.objective_after = Some(if accepted {
            candidate
                .map(|(score, _, _, _, _)| score)
                .unwrap_or(baseline_score)
        } else {
            baseline_score
        });
        updated_group
            .advisories
            .retain(|advisory| advisory != "ok" && !advisory.starts_with("joint_route_"));
        updated_group.advisories.push(if accepted {
            if improving_but_still_excessive {
                format!(
                    "per_source_route_de_optimized_pending_underfill_correction:{:.3}db",
                    candidate_underfill_db.unwrap_or(f64::INFINITY)
                )
            } else {
                "per_source_route_de_optimized".to_string()
            }
        } else if worsened_excessive_underfill {
            format!(
                "per_source_route_optimizer_rejected_crossover_underfill:{:.3}db",
                candidate_underfill_db.unwrap_or(f64::INFINITY)
            )
        } else if regressed_source {
            "per_source_route_optimizer_reverted_source_regression".to_string()
        } else {
            "per_source_route_optimizer_no_improvement".to_string()
        });
        // A group can be coherent on its own while cancelling another group.
        // Validate two combinations of the cached source polarity families on
        // this same crossover, preserving the existing source acceptance rule.
        let mut reference_params = chosen.clone();
        for route in reference_params[2..].as_chunks_mut::<4>().0 {
            route.fill(0.0);
        }
        if let Some((_, _, _, _, reference_fields)) = validate(&reference_params) {
            let pair_fields = |fields: Vec<Curve>| {
                sources
                    .iter()
                    .map(|(name, _)| name.clone())
                    .zip(fields)
                    .collect::<Vec<_>>()
            };
            let current = super::correlated_routes::GroupCandidate {
                group: updated_group.clone(),
                sources: group_source_reports.clone(),
                responses: pair_fields(chosen_responses),
                score: chosen_score,
            };
            let mut common_polarity = [None, None];
            // The cached routes were scored at `refined`'s crossover. Never
            // transplant them onto a different restored crossover or type.
            if chosen[..2] == cached_crossover {
                for (polarity, slot) in common_polarity.iter_mut().enumerate() {
                    let mut params = chosen.clone();
                    let mut complete = true;
                    for (index, families) in source_families.iter().enumerate() {
                        if let Some((_, route)) = families[polarity] {
                            params[2 + index * 4..6 + index * 4].copy_from_slice(&route);
                        } else {
                            complete = false;
                            break;
                        }
                    }
                    if !complete {
                        continue;
                    }
                    let Some((score, losses, _, evidence, responses)) = validate(&params) else {
                        continue;
                    };
                    let regressed = losses.iter().zip(&baseline_losses).enumerate().any(
                        |(index, (after, before))| {
                            *after > *before + (before.abs() * 0.01).max(1e-9)
                                && !candidate_restores_hard_safety(std::slice::from_ref(
                                    &evidence[index],
                                ))
                        },
                    );
                    if regressed {
                        continue;
                    }
                    if !should_accept_route_candidate(score, baseline_score, regressed, &evidence) {
                        continue;
                    }
                    if sources.len() >= 2
                        && roomeq_model::quality::correlated_bass_band_efficiency_regression(
                            &baseline_sources,
                            &responses,
                            CORRELATED_BASS_MAX_HZ,
                        )
                        .map_or(true, |(loss, _)| {
                            loss > config
                                .optimizer
                                .finalization
                                .max_correlated_bass_regression_db
                                + 1e-6
                        })
                    {
                        continue;
                    }
                    let mut alternative = current.clone();
                    alternative.score = score;
                    alternative.responses = pair_fields(responses);
                    for (index, source) in alternative.sources.iter_mut().enumerate() {
                        let base = 2 + index * 4;
                        (source.main_delay_ms, source.bass_route_delay_ms) =
                            normalize_crossover_delays(
                                params[base].clamp(0.0, 20.0),
                                params[base + 1].clamp(0.0, 20.0),
                            );
                        source.polarity_inverted = polarity == 1;
                        source.trim_db = params[base + 3]
                            .clamp(headroom_budget.max_route_trim_down_db, max_route_trim);
                        source.objective_after = Some(losses[index]);
                        source.accepted = true;
                        source.safety_restored =
                            candidate_restores_hard_safety(std::slice::from_ref(&evidence[index]));
                        source.advisories =
                            vec!["cached_correlated_route_candidate_verified".into()];
                    }
                    if let Some(first) = alternative.sources.first() {
                        alternative.group.main_delay_ms = first.main_delay_ms;
                        alternative.group.bass_route_delay_ms = first.bass_route_delay_ms;
                        alternative.group.polarity_inverted = first.polarity_inverted;
                        alternative.group.trim_db = first.trim_db;
                    }
                    alternative.group.objective_after = Some(score);
                    alternative
                        .group
                        .advisories
                        .push("cached_correlated_route_candidate_verified".into());
                    *slot = Some(alternative);
                }
            }
            correlated_alternatives.push(super::correlated_routes::GroupAlternatives {
                reference: pair_fields(reference_fields),
                current,
                common_polarity,
            });
        }
        group_results.insert(group_id, updated_group);
        optimized_sources.extend(group_source_reports);
    }

    if let Some(selected) = super::correlated_routes::select(
        &correlated_alternatives,
        main_roles,
        config
            .optimizer
            .finalization
            .max_correlated_bass_regression_db,
    ) {
        optimized_sources.clear();
        for candidate in selected {
            group_results.insert(candidate.group.group_id.clone(), candidate.group);
            optimized_sources.extend(candidate.sources);
        }
        overall_advisories.push("cross_group_correlated_route_candidates_selected".into());
    }
    if !optimized_sources.is_empty() {
        for optimized in optimized_sources {
            if let Some(existing) = source_results.iter_mut().find(|source| {
                source.source_channel == optimized.source_channel
                    && source.group_id == optimized.group_id
            }) {
                *existing = optimized;
            } else {
                source_results.push(optimized);
            }
        }
    } else if overall_advisories.is_empty() {
        overall_advisories.push("source_route_optimizer_skipped_no_eligible_groups".to_string());
    }
    if source_results.iter().any(|source| source.accepted) {
        overall_advisories.push("per_source_route_de_optimized".to_string());
    }
    overall_advisories
}
