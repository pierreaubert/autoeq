//! Stage 6 (Post-EQ for subwoofer and routed mains) for home-cinema with subwoofer.

use super::super::bass_management::*;
use super::super::run::{run_post_eq, run_routed_training_post_eq};
use super::super::types::WorkflowAssembly;
use super::super::workflow::{workflow_progress_callback, workflow_stage_event};
use super::consts::{
    BASS_MANAGEMENT_LOG_TARGET, DESIRED_CROSSOVER_TARGET_UNDERFILL_DB, crossover_timing_refused,
};
use super::helpers::protected_main_target_preservation;
use super::physical::physical_sub_speaker_config;
use super::post::{post_eq_crossover_cancellation, post_eq_useful_output_loss};
use super::realize::{realize_routed_main_training_branch, realize_routed_sub_training_branch};
use crate::measurement::load_source_individual_with_frequency_samples;
use math_audio_iir_fir::{Biquad, BiquadFilterType};
use rayon::prelude::*;
use roomeq_engine::error::{AutoeqError, Result};
use roomeq_engine::topology::{
    apply_crossover_response_to_curve, apply_delay_and_polarity_to_curve, complex_sum_mains,
    compute_flat_loss,
};
use roomeq_engine::{
    Curve, OptimizerRunEvidence, PipelineStepId, PipelineStepStatus,
    bass_management as engine_bass_management, home_cinema as engine_home_cinema, response,
};
use roomeq_model::{
    CurveData, PluginConfigWrapper, RoomConfig, StageOutcome, StageStatus, SystemConfig,
};
use std::collections::{BTreeMap, HashMap};

/// Compute the gain adjustment (dB) applied to a pre-EQ subwoofer training seat
/// before route gain (`route_applied_sub_gain_db`) is added by routed prediction.
///
/// The pre-EQ subwoofer seat curve does not yet include `sub_gain_raw`, so the
/// required common-branch adjustment before applying `+route_applied_sub_gain_db`
/// is `sub_gain_post - route_applied_sub_gain_db` (yielding net gain `sub_gain_post`).
pub fn routed_sub_training_gain_adjust_db(
    sub_gain_post: f64,
    _sub_gain_raw: f64,
    route_applied_sub_gain_db: f64,
) -> f64 {
    sub_gain_post - route_applied_sub_gain_db
}

pub(super) struct HomeCinemaPostEqRequest<'a, 'cfg, 'p, 's> {
    pub config: &'a RoomConfig,
    pub sys: &'a SystemConfig,
    pub main_roles: &'a [String],
    pub sub_role: &'a str,
    pub gains: &'a HashMap<String, f64>,
    pub pre_eq_plugins: &'a HashMap<String, Vec<PluginConfigWrapper>>,
    pub pre_eq_fir_coeffs: &'a HashMap<String, Vec<f64>>,
    pub pre_eq_target_curves: &'a HashMap<String, CurveData>,
    pub pre_eq_initial_curves: &'a HashMap<String, Curve>,
    pub aligned_pre_eq_curves: &'a HashMap<String, Curve>,
    pub optimizer_source_pre_route_transfers: &'a HashMap<String, Curve>,
    pub main_post_curves: &'a HashMap<String, Curve>,
    pub sub_preprocess: &'a SubPreprocessResult,
    pub xover_type_str: &'a str,
    pub final_xo_freq: f64,
    pub main_gain_post: f64,
    pub sub_gain_raw: f64,
    pub sub_gain_post: f64,
    pub route_applied_sub_gain_db: f64,
    pub bass_route_upper_hz: f64,
    pub representative_bass_route_type: &'a str,
    pub representative_bass_route_hz: f64,
    pub group_results_by_id: &'a BTreeMap<String, engine_home_cinema::BassManagementGroupReport>,
    pub bass_management_optimization: &'a engine_home_cinema::BassManagementOptimizationReport,
    pub bass_routing_graph: Option<&'a engine_home_cinema::BassManagementRoutingGraph>,
    pub timing_reference: &'a std::result::Result<String, String>,
    pub sub_post: &'a mut Curve,
    pub routed_common_sub_post: &'a mut Curve,
    pub optimizer_evidence_by_channel: &'a mut HashMap<String, Vec<OptimizerRunEvidence>>,
    pub sample_rate: f64,
    pub output_dir: &'a std::path::Path,
    pub assembly: &'a mut WorkflowAssembly<'cfg, 'p, 's>,
}

pub(super) struct HomeCinemaPostEqOutput {
    pub post_eq_filters: HashMap<String, Vec<Biquad>>,
    pub post_eq_output_rejections: Vec<(String, f64)>,
    pub post_eq_main_preservation: Vec<StageOutcome>,
    pub routed_target_curves: HashMap<String, CurveData>,
}

pub(super) fn run_home_cinema_post_eq(
    req: HomeCinemaPostEqRequest<'_, '_, '_, '_>,
) -> Result<HomeCinemaPostEqOutput> {
    let HomeCinemaPostEqRequest {
        config,
        sys,
        main_roles,
        sub_role,
        gains,
        pre_eq_plugins,
        pre_eq_fir_coeffs,
        pre_eq_target_curves,
        pre_eq_initial_curves,
        aligned_pre_eq_curves,
        optimizer_source_pre_route_transfers,
        main_post_curves,
        sub_preprocess,
        xover_type_str,
        final_xo_freq,
        main_gain_post,
        sub_gain_raw,
        sub_gain_post,
        route_applied_sub_gain_db,
        bass_route_upper_hz,
        representative_bass_route_type,
        representative_bass_route_hz,
        group_results_by_id,
        bass_management_optimization,
        bass_routing_graph,
        timing_reference,
        sub_post,
        routed_common_sub_post,
        optimizer_evidence_by_channel,
        sample_rate,
        output_dir,
        assembly,
    } = req;
    let sub_role = sub_role.to_string();
    let apply_chain = |curve: &Curve,
                       xover_type: &str,
                       xover_freq: f64,
                       is_lowpass: bool,
                       gain: f64,
                       delay: f64,
                       invert: bool|
     -> Curve {
        let mut c = apply_crossover_response_to_curve(
            curve,
            xover_type,
            xover_freq,
            sample_rate,
            is_lowpass,
        );
        c.spl.mapv_inplace(|v| v + gain);
        apply_delay_and_polarity_to_curve(&c, delay, invert)
    };
    // 6. Post-EQ
    let mut post_eq_filters: HashMap<String, Vec<Biquad>> = HashMap::new();
    let mut post_eq_output_rejections: Vec<(String, f64)> = Vec::new();
    let mut post_eq_main_preservation = Vec::new();
    let mut routed_target_curves: HashMap<String, CurveData> = HashMap::new();
    let main_post_max_freq = config.optimizer.max_freq;
    let main_post_eq_offset = usize::from(!sub_preprocess.common_eq_complete);
    let total_post_eq_passes = main_roles.len() + main_post_eq_offset;

    // Dedicated multi-seat/all-pass sub EQ is already complete.
    if !sub_preprocess.common_eq_complete {
        let sub_progress_base = 0.91;
        workflow_stage_event(
            &mut assembly.stage_callback,
            PipelineStepId::TopologyWorkflowExecution,
            PipelineStepStatus::InProgress,
            &format!("Post-EQ for {sub_role}"),
            sub_progress_base,
        )?;
        let mut opt_config = config.optimizer.clone();
        opt_config.max_freq = bass_route_upper_hz - 20.0;
        let sub_post_eq_band_empty = opt_config.max_freq <= opt_config.min_freq;
        if sub_post_eq_band_empty {
            log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                "  Sub Post-EQ skipped: bass-route upper bound {:.1} Hz leaves no optimization band above min_freq {:.1} Hz after the 20 Hz guard band",
                bass_route_upper_hz,
                opt_config.min_freq,
            );
        }
        let sub_min_score = config.optimizer.min_freq.max(20.0);
        let sub_callback = workflow_progress_callback(
            &assembly.progress_factory,
            &format!("Post-EQ {sub_role}"),
            0,
            total_post_eq_passes,
            opt_config.max_iter,
        );
        let mut post_eq_result = run_post_eq(
            sub_post,
            &opt_config,
            config.target_curve.as_ref(),
            sample_rate,
            sub_callback,
        )?;
        let mut filters = post_eq_result.filters;
        // Joint main/sub objective: the sub correction is delivered inside
        // every main's coherent splice sum, so a filter set that flattens
        // the sub alone can still worsen the delivered sum at the splice.
        // Score candidates on the per-role coherent sums and, when the
        // routed graph is available, also optimize a candidate directly
        // against those sums (exact where the bass branch dominates, a
        // bounded approximation through the splice). The better joint
        // candidate wins; gain-halving repair and the existing sub-alone
        // and cancellation gates still decide acceptance below.
        if let Some(graph) = bass_routing_graph.as_ref() {
            let joint_score = |candidate: &[Biquad]| -> f64 {
                let routed_after = if candidate.is_empty() {
                    routed_common_sub_post.clone()
                } else {
                    let resp = response::compute_peq_complex_response(
                        candidate,
                        &routed_common_sub_post.freq,
                        sample_rate,
                    );
                    response::apply_complex_response(routed_common_sub_post, &resp)
                };
                let mut total = 0.0;
                for role in main_roles {
                    let group_id = engine_home_cinema::group_id_for_role(
                        engine_home_cinema::role_for_channel(role),
                    );
                    let role_xover_freq = group_results_by_id
                        .get(group_id)
                        .and_then(|group| group.selected_crossover_hz)
                        .unwrap_or(final_xo_freq);
                    let Some(sum) =
                        engine_bass_management::predict_deployed_source_curve_from_routes(
                            Some(&main_post_curves[role]),
                            &routed_after,
                            optimizer_source_pre_route_transfers.get(role),
                            graph,
                            role,
                            sample_rate,
                        )
                    else {
                        return f64::INFINITY;
                    };
                    let prepared_target = pre_eq_target_curves.get(role).cloned().map(Curve::from);
                    total += roomeq_engine::topology::bass_management_objective_with_target(
                        Some(&sum),
                        prepared_target.as_ref(),
                        role_xover_freq,
                    )
                    .unwrap_or_else(|| {
                        compute_flat_loss(&sum, role_xover_freq, main_post_max_freq)
                    });
                }
                total
            };
            let baseline_joint = joint_score(&[]);
            if baseline_joint.is_finite() {
                let joint_curves: Vec<Curve> = main_roles
                    .iter()
                    .filter_map(|role| {
                        engine_bass_management::predict_deployed_source_curve_from_routes(
                            Some(&main_post_curves[role]),
                            routed_common_sub_post,
                            optimizer_source_pre_route_transfers.get(role),
                            graph,
                            role,
                            sample_rate,
                        )
                    })
                    .collect();
                if joint_curves.len() == main_roles.len()
                    && !joint_curves.is_empty()
                    && let Ok(mut joint_result) = run_routed_training_post_eq(
                        &sub_role,
                        &joint_curves,
                        &opt_config,
                        config.target_curve.as_ref(),
                        sample_rate,
                        None,
                    )
                    && joint_score(&joint_result.filters) < joint_score(&filters)
                {
                    {
                        for evidence in &mut post_eq_result.optimizer_evidence {
                            evidence.selected_for_output = false;
                        }
                        optimizer_evidence_by_channel
                            .entry(sub_role.clone())
                            .or_default()
                            .append(&mut post_eq_result.optimizer_evidence);
                        post_eq_result.optimizer_evidence =
                            std::mem::take(&mut joint_result.optimizer_evidence);
                        filters = joint_result.filters;
                    }
                }
                // Bounded repair: halve every gain (coefficients recomputed,
                // since `Biquad` caches them) until the joint sum improves
                // over the uncorrected splice or the correction vanishes.
                let joint_before_repair = joint_score(&filters);
                let mut repair_attempts = 0usize;
                while joint_score(&filters) >= baseline_joint && repair_attempts < 6 {
                    repair_attempts += 1;
                    for filter in &mut filters {
                        filter.update_params(
                            filter.filter_type,
                            filter.freq,
                            filter.srate,
                            filter.q,
                            filter.db_gain * 0.5,
                        );
                    }
                }
                if repair_attempts > 0 {
                    log::info!(target: BASS_MANAGEMENT_LOG_TARGET,
                        "  Sub Post-EQ joint repair: {} gain halvings (joint splice objective {:.4} -> {:.4}, baseline {:.4})",
                        repair_attempts,
                        joint_before_repair,
                        joint_score(&filters),
                        baseline_joint
                    );
                }
            }
        }

        let pre = compute_flat_loss(sub_post, sub_min_score, bass_route_upper_hz);
        let eq_resp = response::compute_peq_complex_response(&filters, &sub_post.freq, sample_rate);
        let sub_after_eq = response::apply_complex_response(sub_post, &eq_resp);
        let post = compute_flat_loss(&sub_after_eq, sub_min_score, bass_route_upper_hz);
        let routed_common_sub_after_eq =
            response::apply_complex_response(routed_common_sub_post, &eq_resp);
        let routed_underfill = bass_routing_graph.as_ref().and_then(|graph| {
            main_roles
                .iter()
                .map(|role| {
                    let group_id = engine_home_cinema::group_id_for_role(
                        engine_home_cinema::role_for_channel(role),
                    );
                    let role_xover_freq = group_results_by_id
                        .get(group_id)
                        .and_then(|group| group.selected_crossover_hz)
                        .unwrap_or(final_xo_freq);
                    let mut main = main_post_curves[role].clone();
                    let mut bass = engine_bass_management::predict_bass_source_curve_from_routes(
                        &routed_common_sub_after_eq,
                        optimizer_source_pre_route_transfers.get(role),
                        graph,
                        role,
                        sample_rate,
                    )?;
                    if let Some(filters) = post_eq_filters
                        .get(role)
                        .filter(|filters| !filters.is_empty())
                    {
                        let main_response = response::compute_peq_complex_response(
                            filters,
                            &main.freq,
                            sample_rate,
                        );
                        main = response::apply_complex_response(&main, &main_response);
                        let bass_response = response::compute_peq_complex_response(
                            filters,
                            &bass.freq,
                            sample_rate,
                        );
                        bass = response::apply_complex_response(&bass, &bass_response);
                    }
                    post_eq_crossover_cancellation(config, role, &main, &bass, role_xover_freq)
                        .map(|evidence| (role.as_str(), evidence))
                })
                .collect::<Option<Vec<_>>>()?
                .into_iter()
                .max_by(|left, right| {
                    (!left.1.accepted)
                        .cmp(&!right.1.accepted)
                        .then_with(|| left.1.final_db.total_cmp(&right.1.final_db))
                })
        });
        // Without calibrated main/sub timing the coherent cancellation
        // verdict is arbitrary; keep Sub Post-EQ on its score instead of
        // rejecting corrections on luck.
        let routed_underfill_accepted =
            crossover_timing_refused(Some(bass_management_optimization))
                || routed_underfill
                    .as_ref()
                    .is_some_and(|(_, evidence)| evidence.accepted);
        // The SPL-loss allowance belongs to mains/surrounds/heights, not
        // subwoofer peak reduction. Sub EQ must still improve its response
        // and preserve every receiving main's crossover integration.
        if sub_post_eq_band_empty {
            post_eq_filters.insert(sub_role.clone(), Vec::new());
        } else if post < pre && routed_underfill_accepted {
            optimizer_evidence_by_channel
                .entry(sub_role.clone())
                .or_default()
                .append(&mut post_eq_result.optimizer_evidence);
            post_eq_filters.insert(sub_role.clone(), filters);
        } else {
            for evidence in &mut post_eq_result.optimizer_evidence {
                evidence.selected_for_output = false;
            }
            optimizer_evidence_by_channel
                .entry(sub_role.clone())
                .or_default()
                .append(&mut post_eq_result.optimizer_evidence);
            if let Some((role, underfill_db)) = routed_underfill
                .filter(|_| !routed_underfill_accepted)
                .map(|(role, evidence)| (role, evidence.final_db))
            {
                log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                    "  Sub Post-EQ discarded: routed crossover underfill for '{}' is {:.3} dB",
                    role,
                    underfill_db,
                );
            } else {
                log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                    "  Sub Post-EQ discarded: score {:.4} -> {:.4} or full-band useful output loss exceeded its budget",
                    pre,
                    post
                );
            }
            post_eq_filters.insert(sub_role.clone(), Vec::new());
        }
    }

    // The physical-sub Post-EQ is output-owned and is shared by every
    // redirected source. Select it before source-specific Post-EQ so each
    // routed training curve contains the same common output transfer as the
    // emitted graph. The existing cancellation screen is invariant to a
    // common linear PEQ applied to both splice branches.
    if let Some(filters) = post_eq_filters
        .get(&sub_role)
        .filter(|filters| !filters.is_empty())
    {
        let response = response::compute_peq_complex_response(
            filters,
            &routed_common_sub_post.freq,
            sample_rate,
        );
        *routed_common_sub_post =
            response::apply_complex_response(routed_common_sub_post, &response);
    }

    // Deployed-sum predictions must see the physical sub low-pass. When a
    // route omits its own low-pass, the delivered graph applies the
    // destination chain's crossover instead, so filter the common sub
    // curve the same way before predicting; routes that carry a low-pass
    // already apply it inside the prediction and must not see it twice.
    let deployed_common_sub_post = match bass_routing_graph.as_ref() {
        Some(graph)
            if graph
                .routes
                .iter()
                .filter(|route| route.route_kind == "redirected_bass_lowpass_to_sub")
                .all(|route| route.low_pass_hz.is_none()) =>
        {
            apply_crossover_response_to_curve(
                routed_common_sub_post,
                representative_bass_route_type,
                representative_bass_route_hz,
                sample_rate,
                true,
            )
        }
        _ => routed_common_sub_post.clone(),
    };

    struct MainPostEqRoleResult {
        role: String,
        filters: Vec<Biquad>,
        routed_target: Option<CurveData>,
        preservation: Option<StageOutcome>,
        output_rejection: Option<f64>,
        optimizer_evidence: Vec<OptimizerRunEvidence>,
    }

    for (role_index, role) in main_roles.iter().enumerate() {
        let post_eq_ordinal = role_index + main_post_eq_offset;
        let role_progress_base =
            0.91 + (post_eq_ordinal as f64 / total_post_eq_passes as f64) * 0.03;
        workflow_stage_event(
            &mut assembly.stage_callback,
            PipelineStepId::TopologyWorkflowExecution,
            PipelineStepStatus::InProgress,
            &format!("Post-EQ for {role}"),
            role_progress_base,
        )?;
    }

    let sub_post_eq_shared: Vec<Biquad> =
        post_eq_filters.get(&sub_role).cloned().unwrap_or_default();
    let progress_factory = &assembly.progress_factory;
    let frequency_samples = assembly.frequency_samples;

    let main_post_eq_outcomes: Vec<MainPostEqRoleResult> = main_roles
        .par_iter()
        .enumerate()
        .map(|(role_index, role)| -> Result<MainPostEqRoleResult> {
        let post_eq_ordinal = role_index + main_post_eq_offset;
        let mut opt_config = config.optimizer.clone();
        let group_id =
            engine_home_cinema::group_id_for_role(engine_home_cinema::role_for_channel(role));
        let role_group = group_results_by_id.get(group_id);
        let role_xover_type = role_group
            .map(|group| group.crossover_type.as_str())
            .unwrap_or(xover_type_str);
        let role_xover_freq = group_results_by_id
            .get(group_id)
            .and_then(|g| g.selected_crossover_hz)
            .unwrap_or(final_xo_freq);
        let role_main_delay = engine_home_cinema::resolved_source_route_settings(
            role,
            group_id,
            Some(bass_management_optimization),
        )
        .main_delay_ms;
        // The broadband main correction has already run. Reserve this pass
        // for the routed crossover residual so its filters are not spent on
        // unrelated high-frequency details.
        opt_config.min_freq = opt_config.min_freq.max(role_xover_freq * 0.5);
        opt_config.max_freq = opt_config.max_freq.min(role_xover_freq * 2.0);
        if let Err(reason) = &timing_reference {
            return Ok(MainPostEqRoleResult {
                role: role.clone(),
                filters: Vec::new(),
                routed_target: None,
                preservation: Some(StageOutcome {
                    stage: format!("routed_common_eq_timing_{role}"),
                    status: StageStatus::Degraded,
                    checks: vec![roomeq_model::StageCheck {
                        id: "coherent_common_correction_timing_reference".into(),
                        kind: roomeq_model::StageCheckKind::Structural,
                        passed: false,
                        observed: None,
                        limit: None,
                        diagnostic: Some(serde_json::json!({
                            "verdict": "InsufficientEvidence",
                            "refusal_reason": format!("coherent timing reference refused: {reason}"),
                            "common_coherent_correction_applied": false,
                            "individual_correction_scope": "retained; requires final native graph validation",
                        }).to_string()),
                    }],
                    advisories: vec!["common_coherent_eq_refused_before_candidate_evaluation".into()],
                }),
                output_rejection: None,
                optimizer_evidence: Vec::new(),
            });
        }
        let post_curve = bass_routing_graph
            .as_ref()
            .and_then(|graph| {
                engine_bass_management::predict_deployed_source_curve_from_routes(
                    Some(&main_post_curves[role]),
                    &deployed_common_sub_post,
                    optimizer_source_pre_route_transfers.get(role),
                    graph,
                    role,
                    sample_rate,
                )
            })
            .unwrap_or_else(|| main_post_curves[role].clone());
        let routed_training_curves = if let Some(graph) = bass_routing_graph.as_ref() {
            let source = resolve_single_source(role, config, sys)?;
            let main_seats =
                load_source_individual_with_frequency_samples(source, frequency_samples)
                    .map_err(|error| AutoeqError::InvalidMeasurement {
                    message: format!("could not load routed training seats for '{role}': {error}"),
                })?;
            let sub_seats = sub_preprocess
                .shared_eq_seats
                .as_ref()
                .cloned()
                .unwrap_or_else(|| vec![sub_preprocess.combined_curve.clone()]);
            let sub_speaker = physical_sub_speaker_config(config, sys)?;
            let identity_order = sub_speaker
                .as_ref()
                .ok_or_else(|| "physical_sub_source_identity_unavailable".to_string())
                .and_then(|sub| {
                    crate::group_measurements::routed_seat_identity_order(
                        config,
                        source,
                        sub,
                        main_seats.len(),
                        sub_seats.len(),
                    )
                });
            let seat_count = match identity_order {
                Ok(ids) => ids.len(),
                Err(reason) => {
                    return Ok(MainPostEqRoleResult {
                        role: role.clone(),
                        filters: Vec::new(),
                        routed_target: None,
                        preservation: Some(StageOutcome {
                            stage: format!("routed_common_eq_identity_{role}"),
                            status: StageStatus::Degraded,
                            checks: vec![roomeq_model::StageCheck {
                                id: "physical_seat_identity_and_configured_weights".into(),
                                kind: roomeq_model::StageCheckKind::Structural,
                                passed: false, observed: None, limit: None,
                                diagnostic: Some(serde_json::json!({
                                    "verdict": "InsufficientEvidence",
                                    "refusal_reason": reason,
                                    "common_coherent_correction_applied": false,
                                    "individual_correction_scope": "retained; requires final native graph validation",
                                }).to_string()),
                            }],
                            advisories: vec!["common_coherent_eq_refused_without_physical_seat_join; no_primary_fallback_or_singleton_broadcast".into()],
                        }),
                        output_rejection: None,
                        optimizer_evidence: Vec::new(),
                    });
                }
            };
            if let Some(derived) =
                crate::home_cinema::derive_all_channel_multiseat_config_with_frequency_samples(
                    config,
                    role,
                    source,
                    frequency_samples,
                )
            {
                opt_config.multi_measurement = Some(derived);
            }
            if seat_count == 0 {
                log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                    "  {role} routed Post-EQ refused: routed training seats are unavailable"
                );
                None
            } else {
                let common_freq = &aligned_pre_eq_curves[role].freq;
                let common_low = common_freq[0];
                let common_high = common_freq[common_freq.len() - 1];
                let plugins = pre_eq_plugins.get(role).cloned().unwrap_or_default();
                let align_gain = *gains.get(role).unwrap_or(&0.0);
                let sub_plugins = pre_eq_plugins.get(&sub_role).cloned().unwrap_or_default();
                let sub_post_eq = sub_post_eq_shared.as_slice();
                let mut routed = Vec::with_capacity(seat_count);
                let mut unavailable_reason = None;
                for seat_index in 0..seat_count {
                    let main_seat = &main_seats[seat_index];
                    if main_seat.freq[0] > common_low
                        || main_seat.freq[main_seat.freq.len() - 1] < common_high
                    {
                        unavailable_reason = Some(format!(
                            "main training seat {seat_index} does not cover the common routed grid"
                        ));
                        break;
                    }
                    let main_input = autoeq_core::interpolate_log_space(common_freq, main_seat);
                    let main_post = realize_routed_main_training_branch(
                        role,
                        &plugins,
                        &main_input,
                        align_gain,
                        role_xover_type,
                        role_xover_freq,
                        main_gain_post,
                        role_main_delay,
                        sample_rate,
                        output_dir,
                        pre_eq_fir_coeffs.get(role).map(Vec::as_slice),
                    )?;
                    let sub_seat = &sub_seats[seat_index];
                    if sub_seat.freq[0] > common_low
                        || sub_seat.freq[sub_seat.freq.len() - 1] < common_high
                    {
                        unavailable_reason = Some(format!(
                            "sub training seat {seat_index} does not cover the common routed grid"
                        ));
                        break;
                    }
                    let sub_common = realize_routed_sub_training_branch(
                        &sub_role,
                        &sub_plugins,
                        sub_seat,
                        routed_sub_training_gain_adjust_db(
                            sub_gain_post,
                            sub_gain_raw,
                            route_applied_sub_gain_db,
                        ),
                        sub_post_eq,
                        sample_rate,
                        output_dir,
                        pre_eq_fir_coeffs.get(&sub_role).map(Vec::as_slice),
                    )?;
                    // Match the deployed graph's physical low-pass, as for
                    // `deployed_common_sub_post` above.
                    let sub_common = if graph
                        .routes
                        .iter()
                        .filter(|route| route.route_kind == "redirected_bass_lowpass_to_sub")
                        .all(|route| route.low_pass_hz.is_none())
                    {
                        apply_crossover_response_to_curve(
                            &sub_common,
                            role_xover_type,
                            role_xover_freq,
                            sample_rate,
                            true,
                        )
                    } else {
                        sub_common
                    };
                    let Some(routed_seat) =
                        engine_bass_management::predict_deployed_source_curve_from_routes(
                            Some(&main_post),
                            &sub_common,
                            optimizer_source_pre_route_transfers.get(role),
                            graph,
                            role,
                            sample_rate,
                        )
                    else {
                        unavailable_reason = Some(format!(
                            "routed prediction unavailable for training seat {seat_index}; phase or route transfer is missing"
                        ));
                        break;
                    };
                    if routed_seat.freq[0] > post_curve.freq[0]
                        || routed_seat.freq[routed_seat.freq.len() - 1]
                            < post_curve.freq[post_curve.freq.len() - 1]
                    {
                        unavailable_reason = Some(format!(
                            "routed training seat {seat_index} does not cover primary-seat scorecard support"
                        ));
                        break;
                    }
                    routed.push(autoeq_core::interpolate_log_space(
                        &post_curve.freq,
                        &routed_seat,
                    ));
                }
                if let Some(reason) = unavailable_reason {
                    log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                        "  {role} routed Post-EQ refused: {reason}"
                    );
                    None
                } else {
                    Some(routed)
                }
            }
        } else {
            None
        };
        if bass_routing_graph.is_some() && routed_training_curves.is_none() {
            return Ok(MainPostEqRoleResult {
                role: role.clone(),
                filters: Vec::new(),
                routed_target: None,
                preservation: Some(StageOutcome {
                    stage: format!("routed_common_eq_training_evidence_{role}"),
                    status: StageStatus::Degraded,
                    checks: vec![roomeq_model::StageCheck {
                        id: "complete_coherent_training_response".into(),
                        kind: roomeq_model::StageCheckKind::Structural,
                        passed: false, observed: None, limit: None,
                        diagnostic: Some("InsufficientEvidence: common correction refused; routed training transfer or grid unavailable".into()),
                    }],
                    advisories: vec!["no_primary_fallback_for_missing_coherent_training_evidence".into()],
                }),
                output_rejection: None,
                optimizer_evidence: Vec::new(),
            });
        }
        let prepared_target = pre_eq_target_curves.get(role).cloned().map(Curve::from);
        let routed_target = prepared_target.as_ref().map(Into::into);
        if opt_config.min_freq >= opt_config.max_freq {
            log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                "  Skipping {role} routed Post-EQ: invalid optimization band [{:.1}, {:.1}] Hz",
                config.optimizer.min_freq,
                config.optimizer.max_freq
            );
            return Ok(MainPostEqRoleResult {
                role: role.clone(),
                filters: Vec::new(),
                routed_target,
                preservation: None,
                output_rejection: None,
                optimizer_evidence: Vec::new(),
            });
        }

        let post_eq_callback = workflow_progress_callback(
            progress_factory,
            &format!("Post-EQ {role}"),
            post_eq_ordinal,
            total_post_eq_passes,
            opt_config.max_iter,
        );
        let mut post_eq_result = if let Some(training_curves) = routed_training_curves {
            // The routed sum stays coherent well above the crossover, and
            // main pre-EQ filters near 2-3x the crossover can fight the
            // splice there. Let the joint pass reach 4x the crossover so it
            // can repair that interaction; the preservation gate still
            // protects the main band from 2x upward.
            let mut joint_config = opt_config.clone();
            joint_config.max_freq = (role_xover_freq * 4.0).min(config.optimizer.max_freq);
            run_routed_training_post_eq(
                role,
                &training_curves,
                &joint_config,
                config.target_curve.as_ref(),
                sample_rate,
                post_eq_callback,
            )?
        } else {
            run_post_eq(
                &post_curve,
                &opt_config,
                config.target_curve.as_ref(),
                sample_rate,
                post_eq_callback,
            )?
        };
        let main_curve = &main_post_curves[role];
        let bass_before_post_eq = bass_routing_graph.as_ref().and_then(|graph| {
            engine_bass_management::predict_bass_source_curve_from_routes(
                &deployed_common_sub_post,
                optimizer_source_pre_route_transfers.get(role),
                graph,
                role,
                sample_rate,
            )
        });
        let cancellation_before_post_eq = bass_before_post_eq.as_ref().and_then(|bass| {
            post_eq_crossover_cancellation(config, role, main_curve, bass, role_xover_freq)
        });
        // Guard against boosting into a destructive main/sub phase cancellation
        // null: pre-route EQ boosts both branches identically and cannot heal
        // phase cancellation, only consume headroom.
        let destructive_cancellation = cancellation_before_post_eq
            .as_ref()
            .is_some_and(|evidence| evidence.final_db > 3.0);

        let mut filters = post_eq_result.filters;
        // The broad optimizer minimizes aggregate target error. Close any
        // remaining narrow crossover dip explicitly because this EQ is
        // serialized pre-route and therefore corrects both branches equally,
        // unless the crossover dip is caused by destructive phase cancellation.
        let mut filler_index: Option<usize> = None;
        for _ in 0..if destructive_cancellation { 0 } else { 2 } {
            let eq_response =
                response::compute_peq_complex_response(&filters, &post_curve.freq, sample_rate);
            let corrected_sum = response::apply_complex_response(&post_curve, &eq_response);
            let Some((frequency, underfill_db)) =
                roomeq_engine::topology::bass_management_worst_underfill_with_target(
                    Some(&corrected_sum),
                    prepared_target.as_ref(),
                    role_xover_freq,
                )
            else {
                break;
            };
            let excess_db = underfill_db - DESIRED_CROSSOVER_TARGET_UNDERFILL_DB;
            if excess_db <= 1.0e-9 {
                break;
            }

            let gain_db = (excess_db + 0.25).min(opt_config.max_db.max(0.0));
            if gain_db <= 0.01 {
                break;
            }
            // A positive optimizer peak already addressing this dip
            // (within a third of an octave) is topped up instead of
            // stacking a second peak on the same feature: stacking
            // overshoots the dip's shoulders, and the combined gain
            // stays within the per-filter boost authority either way.
            let top_up = filters.iter().position(|filter| {
                filter.filter_type == BiquadFilterType::Peak
                    && filter.db_gain > 0.0
                    && (filter.freq / frequency).log2().abs() <= 1.0 / 3.0
            });
            match top_up {
                Some(index) => {
                    let combined =
                        (filters[index].db_gain + gain_db).min(opt_config.max_db.max(0.0));
                    if combined - filters[index].db_gain <= 0.01 {
                        break;
                    }
                    let (filter_type, freq, srate, q) = {
                        let existing = &filters[index];
                        (
                            existing.filter_type,
                            existing.freq,
                            existing.srate,
                            existing.q,
                        )
                    };
                    filters[index].update_params(filter_type, freq, srate, q, combined);
                    if filler_index.is_none() {
                        filler_index = Some(index);
                    }
                }
                None if filler_index.is_some() => break,
                None => {
                    filters.push(Biquad::new(
                        BiquadFilterType::Peak,
                        frequency,
                        sample_rate,
                        1.0,
                        gain_db,
                    ));
                    filler_index = Some(filters.len() - 1);
                }
            }
        }

        // Evaluate acceptance over the same band reported in the final channel
        // score. The optimizer keeps its 20 Hz crossover guard band, but a
        // candidate must not damage that guard band enough to regress the
        // published response score.
        let pre = roomeq_engine::topology::bass_management_objective_with_target(
            Some(&post_curve),
            prepared_target.as_ref(),
            role_xover_freq,
        )
        .unwrap_or_else(|| compute_flat_loss(&post_curve, role_xover_freq, main_post_max_freq));
        let pre_target_underfill_db =
            roomeq_engine::topology::bass_management_max_underfill_db_with_target(
                Some(&post_curve),
                prepared_target.as_ref(),
                role_xover_freq,
            );
        // Joint-correction repair: the crossover-band optimizer does not
        // price its filters' tails above the splice, so a candidate that
        // improves the coherent sum can still regress the protected main
        // band and be discarded whole. Halve every gain (bounded, six
        // attempts) and re-evaluate the complete gate set at each scale;
        // only a scale passing every gate is accepted, otherwise the
        // original unscaled evidence is reported and discarded as before.
        let mut candidate_filters = filters.clone();
        let mut main_eq_resp;
        let mut main_curve_after;
        let mut bass_branch;
        let mut post_curve_after;
        let mut post;
        let mut cancellation_evidence;
        let mut target_underfill_db;
        let mut repair_attempts = 0usize;
        loop {
            main_eq_resp = response::compute_peq_complex_response(
                &candidate_filters,
                &main_curve.freq,
                sample_rate,
            );
            main_curve_after = response::apply_complex_response(main_curve, &main_eq_resp);
            bass_branch = bass_before_post_eq.as_ref().map(|bass| {
                let bass_eq_resp = response::compute_peq_complex_response(
                    &candidate_filters,
                    &bass.freq,
                    sample_rate,
                );
                response::apply_complex_response(bass, &bass_eq_resp)
            });
            post_curve_after = bass_branch
                .as_ref()
                .map(|bass| complex_sum_mains(&[&main_curve_after, bass]))
                .unwrap_or_else(|| main_curve_after.clone());
            post = roomeq_engine::topology::bass_management_objective_with_target(
                Some(&post_curve_after),
                prepared_target.as_ref(),
                role_xover_freq,
            )
            .unwrap_or_else(|| {
                compute_flat_loss(&post_curve_after, role_xover_freq, main_post_max_freq)
            });
            cancellation_evidence = bass_branch.as_ref().and_then(|bass| {
                post_eq_crossover_cancellation(
                    config,
                    role,
                    &main_curve_after,
                    bass,
                    role_xover_freq,
                )
            });
            target_underfill_db =
                roomeq_engine::topology::bass_management_max_underfill_db_with_target(
                    Some(&post_curve_after),
                    prepared_target.as_ref(),
                    role_xover_freq,
                );
            let protected_probe = pre_eq_target_curves
                .get(role)
                .cloned()
                .map(Curve::from)
                .and_then(|target| {
                    let align_gain_db = gains.get(role).copied().unwrap_or(0.0);
                    let mut routing_input = pre_eq_initial_curves[role].clone();
                    routing_input
                        .spl
                        .mapv_inplace(|level| level + align_gain_db);
                    let routing_baseline = apply_chain(
                        &routing_input,
                        role_xover_type,
                        role_xover_freq,
                        false,
                        main_gain_post,
                        role_main_delay,
                        false,
                    );
                    protected_main_target_preservation(
                        &pre_eq_initial_curves[role],
                        &routing_baseline,
                        main_curve,
                        &main_curve_after,
                        &target,
                        align_gain_db,
                        config.optimizer.smooth_n,
                        (role_xover_freq * 2.0, main_post_max_freq),
                    )
                });
            let protected_regressed = protected_probe.as_ref().is_some_and(|report| {
                report.metrics.post_target_weighted_rms_db
                    > report.metrics.pre_target_weighted_rms_db + 1e-6
            });
            if !protected_regressed || repair_attempts >= 6 {
                break;
            }
            repair_attempts += 1;
            // `Biquad` caches its coefficients at construction; scaling
            // must recompute them, not merely rewrite `db_gain`.
            for filter in &mut candidate_filters {
                filter.update_params(
                    filter.filter_type,
                    filter.freq,
                    filter.srate,
                    filter.q,
                    filter.db_gain * 0.5,
                );
            }
        }
        if repair_attempts > 0 {
            filters = candidate_filters;
        }
        // Without calibrated main/sub timing the coherent cancellation
        // verdict is arbitrary; screen Post-EQ on its mains and output
        // preservation instead of rejecting corrections on luck.
        let cancellation_screened = !crossover_timing_refused(Some(bass_management_optimization));
        // Common pre-route EQ inherits the incoming cancellation. Screen its
        // incremental effect here; final routed replay retains the original
        // configured-baseline policy for the complete correction.
        let cancellation_accepted = !cancellation_screened
            || cancellation_before_post_eq
                .as_ref()
                .zip(cancellation_evidence.as_ref())
                .is_some_and(|(before, after)| {
                    before.final_db.is_finite()
                        && after.final_db.is_finite()
                        && after.final_db
                            <= before.final_db + roomeq_model::CROSSOVER_CANCELLATION_TOLERANCE_DB
                });
        let target_accepted = match (pre_target_underfill_db, target_underfill_db) {
            (Some(before), Some(after)) => {
                roomeq_engine::topology::post_eq_underfill_is_acceptable(before, after)
            }
            (None, None) => prepared_target.is_none(),
            _ => false,
        };
        // Judge the crossover on its delivered main-plus-bass sum. The
        // isolated main must preserve its response above the splice window,
        // where the common EQ should not trade away unrelated correction.
        let main_pre_score = compute_flat_loss(main_curve, role_xover_freq, main_post_max_freq);
        let main_post_score =
            compute_flat_loss(&main_curve_after, role_xover_freq, main_post_max_freq);
        let main_protected_min_hz = role_xover_freq * 2.0;
        // The stored owning-main target includes initial level alignment.
        // Remove route-only transfer while retaining that alignment on both
        // pressure curves; a raw-plane curve must not meet an aligned target.
        let align_gain_db = gains.get(role).copied().unwrap_or(0.0);
        let mut routing_input = pre_eq_initial_curves[role].clone();
        routing_input
            .spl
            .mapv_inplace(|level| level + align_gain_db);
        let routing_baseline = apply_chain(
            &routing_input,
            role_xover_type,
            role_xover_freq,
            false,
            main_gain_post,
            role_main_delay,
            false,
        );
        let protected_target = pre_eq_target_curves.get(role).cloned().map(Curve::from);
        let protected_report = protected_target.as_ref().and_then(|target| {
            protected_main_target_preservation(
                &pre_eq_initial_curves[role],
                &routing_baseline,
                main_curve,
                &main_curve_after,
                target,
                align_gain_db,
                config.optimizer.smooth_n,
                (main_protected_min_hz, main_post_max_freq),
            )
        });
        let (main_protected_pre, main_protected_post) = protected_report
            .as_ref()
            .map(|report| {
                (
                    report.metrics.pre_target_weighted_rms_db,
                    report.metrics.post_target_weighted_rms_db,
                )
            })
            .unwrap_or((f64::NAN, f64::NAN));
        let mains_preserved = main_protected_pre.is_finite()
            && main_protected_post.is_finite()
            && main_protected_post <= main_protected_pre + 1e-6;
        let preservation = Some(StageOutcome {
            stage: format!("post_eq_main_target_preservation_{role}"),
            status: if mains_preserved { StageStatus::Applied } else { StageStatus::Degraded },
            checks: vec![roomeq_model::StageCheck {
                id: "preserved_main_target_weighted_rms_db".to_string(),
                kind: roomeq_model::StageCheckKind::Quality,
                passed: mains_preserved,
                observed: main_protected_post.is_finite().then_some(main_protected_post),
                limit: main_protected_pre.is_finite().then_some(main_protected_pre + 1e-6),
                diagnostic: Some(serde_json::json!({
                    "before_target_weighted_rms_db": main_protected_pre.is_finite().then_some(main_protected_pre),
                    "protected_band_hz": [main_protected_min_hz, main_post_max_freq],
                    "smoothing_n": config.optimizer.smooth_n,
                    "target_source": "owning_main_pre_eq_target",
                    "reference_plane": "initially_aligned_main_output_before_structural_routing",
                    "initial_alignment_gain_db": align_gain_db,
                    "structural_main_route_gain_db": main_gain_post,
                    "evidence_available": protected_report.is_some(),
                }).to_string()),
            }],
            advisories: vec![if protected_report.is_some() {
                "historical_common_peq_candidate_screen; final_native_graph_validation_required".to_string()
            } else {
                "common_peq_refused_insufficient_owning_target_evidence".to_string()
            }],
        });
        let output_loss = post_eq_useful_output_loss(
            &post_curve,
            &post_curve_after,
            prepared_target.as_ref(),
            config.optimizer.min_freq,
            main_post_max_freq,
        )?;
        let output_preserved =
            output_loss <= config.optimizer.finalization.max_useful_output_loss_db;
        let output_rejection = (!output_preserved).then_some(output_loss);
        // Compare this pass against its immediate input, and label the older
        // configured baseline separately. Common pre-route EQ cannot repair
        // the relative cancellation already present in that input.
        let failed_gates: Vec<_> = [
            (post < pre, "combined_objective_not_improved"),
            (
                cancellation_accepted,
                "cancellation_regressed_vs_without_post_eq",
            ),
            (
                target_accepted,
                "target_shortfall_not_good_or_materially_improved",
            ),
            (mains_preserved, "main_score_outside_crossover_regressed"),
            (output_preserved, "useful_output_loss"),
        ]
        .into_iter()
        .filter_map(|(passed, reason)| (!passed).then_some(reason))
        .collect();
        let accepted = failed_gates.is_empty();
        let metric = |value: Option<f64>| {
            value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.6}"))
        };
        let target_without = metric(pre_target_underfill_db);
        let target_with = metric(target_underfill_db);
        let target_reduction_pct = metric(
            pre_target_underfill_db
                .zip(target_underfill_db)
                .filter(|(before, _)| *before > 1e-9)
                .map(|(before, after)| 100.0 * (before - after) / before),
        );
        let cancellation_without = metric(cancellation_before_post_eq.as_ref().map(|e| e.final_db));
        let cancellation_with = metric(cancellation_evidence.as_ref().map(|e| e.final_db));
        let configured_baseline =
            metric(cancellation_evidence.as_ref().and_then(|e| e.baseline_db));
        let peak_eq_gain_db = main_eq_resp
            .iter()
            .map(|value| 20.0 * value.norm().log10())
            .fold(f64::NEG_INFINITY, f64::max);
        let cancellation_limit_db = config.optimizer.max_crossover_cancellation_db;
        let target_limit_db = roomeq_engine::topology::MAX_ACCEPTED_CROSSOVER_UNDERFILL_DB;
        let output_loss_limit_db = config.optimizer.finalization.max_useful_output_loss_db;
        let decision = if accepted { "accepted" } else { "discarded" };
        log::log!(target: BASS_MANAGEMENT_LOG_TARGET,
            if accepted { log::Level::Info } else { log::Level::Warn },
            "{role} Post-EQ {decision}: without/with this pass: target_shortfall_db={target_without}/{target_with}, target_shortfall_db_reduction_pct={target_reduction_pct}, cancellation_db={cancellation_without}/{cancellation_with}, combined_objective={pre:.6}/{post:.6}, main_only_score={main_pre_score:.6}/{main_post_score:.6}, main_score_above_{main_protected_min_hz:.1}_hz={main_protected_pre:.6}/{main_protected_post:.6}; configured_baseline_cancellation_db={configured_baseline}; cancellation_screened={cancellation_screened}, configured_cancellation_limit_db={cancellation_limit_db:.3}, target_limit_db={target_limit_db:.3}+0.05_or_20pct_and_1dB_improvement; useful_output_loss_db={output_loss:.6}, output_loss_limit_db={output_loss_limit_db:.6}, peak_eq_gain_db={peak_eq_gain_db:.6}; failed_gates={failed_gates:?}"
        );
        if !accepted {
            for evidence in &mut post_eq_result.optimizer_evidence {
                evidence.selected_for_output = false;
            }
        }
        Ok(MainPostEqRoleResult {
            role: role.clone(),
            filters: if accepted { filters } else { Vec::new() },
            routed_target,
            preservation,
            output_rejection,
            optimizer_evidence: post_eq_result.optimizer_evidence,
        })
    })
    .collect::<Result<Vec<_>>>()?;

    for mut outcome in main_post_eq_outcomes {
        if let Some(target) = outcome.routed_target {
            routed_target_curves.insert(outcome.role.clone(), target);
        }
        if let Some(stage) = outcome.preservation {
            post_eq_main_preservation.push(stage);
        }
        if let Some(loss) = outcome.output_rejection {
            post_eq_output_rejections.push((outcome.role.clone(), loss));
        }
        if !outcome.optimizer_evidence.is_empty() {
            optimizer_evidence_by_channel
                .entry(outcome.role.clone())
                .or_default()
                .append(&mut outcome.optimizer_evidence);
        }
        post_eq_filters.insert(outcome.role, outcome.filters);
    }

    Ok(HomeCinemaPostEqOutput {
        post_eq_filters,
        post_eq_output_rejections,
        post_eq_main_preservation,
        routed_target_curves,
    })
}
