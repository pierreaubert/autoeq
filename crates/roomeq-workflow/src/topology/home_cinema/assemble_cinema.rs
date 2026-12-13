//! Stage 7 (Output Chain Building) and Stage 8 (Scoring & Metadata Assembly)
//! for home-cinema with subwoofer.

use super::super::bass_management::*;
use super::super::types::WorkflowAssembly;
use super::super::workflow::workflow_stage_event;
use super::apply::calibrate_post_dsp_input_levels;
use super::consts::{BASS_MANAGEMENT_LOG_TARGET, crossover_timing_refused};
use super::helpers::{embedded_convolution_irs, per_driver_low_pass_plan};
use super::reconstruct::{
    reconstruct_deployed_source_curves_unenforced,
    reconstruct_deployed_source_curves_with_evidence, replay_until_splice_safe,
};
use super::role_splice_outcome::{collect_routed_splice_outcomes, format_splice_margin};
use log::info;
use math_audio_iir_fir::Biquad;
use roomeq_engine::channel_measurements::MeasurementConditioningReceipt;
use roomeq_engine::error::{AutoeqError, Result};
use roomeq_engine::room_result::{ChannelOptimizationResult, RoomOptimizationResult};
use roomeq_engine::topology::{compute_flat_loss, mark_plugin_stage, mark_route_owned_plugin};
use roomeq_engine::{
    Curve, OptimizerRunEvidence, PipelineStepId, PipelineStepStatus,
    home_cinema as engine_home_cinema, output, response,
};
use roomeq_model::decision_ledger::DecisionRecord;
use roomeq_model::{
    ChannelDspChain, CurveData, DriverDspChain, OptimizationMetadata, PluginConfigWrapper,
    RoomConfig, StageOutcome, StageStatus,
};
use std::collections::{BTreeMap, HashMap};

pub(super) struct HomeCinemaAssembleRequest<'a, 'cfg, 'p, 's> {
    pub config: &'a RoomConfig,
    pub main_roles: &'a [String],
    pub sub_role: String,
    pub gains: &'a HashMap<String, f64>,
    pub main_alignment_band: (f64, f64),
    pub pre_eq_plugins: &'a HashMap<String, Vec<PluginConfigWrapper>>,
    pub pre_eq_fir_coeffs: &'a HashMap<String, Vec<f64>>,
    pub pre_eq_target_curves: &'a HashMap<String, CurveData>,
    pub pre_eq_initial_curves: &'a HashMap<String, Curve>,
    pub main_conditioning: HashMap<String, MeasurementConditioningReceipt>,
    pub fir_output_alignment: Option<Vec<(String, f64)>>,
    pub optimizer_evidence_by_channel: HashMap<String, Vec<OptimizerRunEvidence>>,
    pub multi_seat_rejections: HashMap<String, Vec<String>>,
    pub sub_preprocess: SubPreprocessResult,
    pub xover_type_str: &'a str,
    pub final_xo_freq: f64,
    pub main_gain_post: f64,
    pub route_applied_sub_gain_db: f64,
    pub metadata_sub_delay_ms: f64,
    pub metadata_sub_inverted: bool,
    pub bass_route_upper_hz: f64,
    pub representative_bass_route_type: &'a str,
    pub representative_bass_route_hz: f64,
    pub sub_gain_limited: bool,
    pub main_post_curves: HashMap<String, Curve>,
    pub sub_post: Curve,
    pub group_results_by_id: BTreeMap<String, engine_home_cinema::BassManagementGroupReport>,
    pub bass_management: Option<engine_home_cinema::EffectiveBassManagement>,
    pub bass_management_optimization: engine_home_cinema::BassManagementOptimizationReport,
    pub bass_routing_graph: Option<engine_home_cinema::BassManagementRoutingGraph>,
    pub crossover_provisional: Vec<DecisionRecord>,
    pub post_eq_filters: HashMap<String, Vec<Biquad>>,
    pub post_eq_output_rejections: Vec<(String, f64)>,
    pub post_eq_main_preservation: Vec<StageOutcome>,
    pub routed_target_curves: HashMap<String, CurveData>,
    pub sample_rate: f64,
    pub output_dir: &'a std::path::Path,
    pub assembly: &'a mut WorkflowAssembly<'cfg, 'p, 's>,
}

pub(super) fn assemble_home_cinema_result(
    req: HomeCinemaAssembleRequest<'_, '_, '_, '_>,
) -> Result<RoomOptimizationResult> {
    let HomeCinemaAssembleRequest {
        config,
        main_roles,
        sub_role,
        gains,
        main_alignment_band,
        pre_eq_plugins,
        pre_eq_fir_coeffs,
        pre_eq_target_curves,
        pre_eq_initial_curves,
        mut main_conditioning,
        fir_output_alignment,
        mut optimizer_evidence_by_channel,
        multi_seat_rejections,
        sub_preprocess,
        xover_type_str,
        final_xo_freq,
        main_gain_post,
        route_applied_sub_gain_db,
        metadata_sub_delay_ms,
        metadata_sub_inverted,
        bass_route_upper_hz,
        representative_bass_route_type,
        representative_bass_route_hz,
        sub_gain_limited,
        main_post_curves,
        sub_post,
        group_results_by_id,
        bass_management,
        mut bass_management_optimization,
        mut bass_routing_graph,
        crossover_provisional,
        post_eq_filters,
        post_eq_output_rejections,
        post_eq_main_preservation,
        routed_target_curves,
        sample_rate,
        output_dir,
        assembly,
    } = req;
    // 7. Build output chains
    let mut channel_chains = HashMap::new();

    for role in main_roles {
        let mut plugins = Vec::new();
        let align_gain = *gains.get(role).unwrap_or(&0.0);
        if align_gain.abs() > 0.01 {
            plugins.push(mark_plugin_stage(
                output::create_gain_plugin(align_gain),
                "pre_route",
            ));
        }

        if let Some(stack) = pre_eq_plugins.get(role) {
            plugins.extend(stack.clone());
        }

        let group_id =
            engine_home_cinema::group_id_for_role(engine_home_cinema::role_for_channel(role));
        let group = group_results_by_id.get(group_id);
        let role_xover_type = group
            .map(|g| g.crossover_type.as_str())
            .unwrap_or(xover_type_str);
        let role_xover_freq = group
            .and_then(|g| g.selected_crossover_hz)
            .unwrap_or(final_xo_freq);
        let role_main_delay = engine_home_cinema::resolved_source_route_settings(
            role,
            group_id,
            Some(&bass_management_optimization),
        )
        .main_delay_ms;

        plugins.push(mark_route_owned_plugin(output::create_crossover_plugin(
            role_xover_type,
            role_xover_freq,
            "high",
        )));

        if main_gain_post.abs() > 0.01 {
            plugins.push(mark_route_owned_plugin(output::create_gain_plugin(
                main_gain_post,
            )));
        }

        if role_main_delay.abs() > 0.01 {
            plugins.push(mark_route_owned_plugin(output::create_delay_plugin(
                role_main_delay,
            )));
        }

        let eqs = post_eq_filters.get(role);
        if let Some(e) = eqs
            && !e.is_empty()
        {
            plugins.push(mark_plugin_stage(
                output::create_labeled_eq_plugin(e, "post_eq"),
                "pre_route",
            ));
        }

        let intermediate = &main_post_curves[role];
        let final_curve_obj = if let Some(e) = eqs {
            if !e.is_empty() {
                let resp =
                    response::compute_peq_complex_response(e, &intermediate.freq, sample_rate);
                response::apply_complex_response(intermediate, &resp)
            } else {
                intermediate.clone()
            }
        } else {
            intermediate.clone()
        };

        // The canonical DSP graph owns level alignment, while its PEQ was
        // designed against the generic channel workflow's prepared input.
        // Preserve that exact input so reconstructing the final response does
        // not apply alignment twice or evaluate PEQ against a different curve.
        let initial_data: CurveData = (&pre_eq_initial_curves[role]).into();
        let final_data: CurveData = (&final_curve_obj).into();
        let eq_resp = output::compute_eq_response(&initial_data, &final_data);
        let mut chain = ChannelDspChain {
            physical_correction_target: None,
            channel: role.clone(),
            plugins,
            drivers: None,
            initial_curve: Some(initial_data),
            final_curve: Some(final_data),
            eq_response: Some(eq_resp),
            pre_ir: None,
            post_ir: None,
            fir_temporal_masking: None,
            direct_early_late_correction: None,
            joint_sub: None,
            early_reflections: None,
            t60_octaves: None,
            speech_transmission: None,
            waterfall: None,
            resonance_decays: None,
            wavelet: None,
            early_late_curves: None,
            target_curve: routed_target_curves
                .get(role)
                .cloned()
                .or_else(|| pre_eq_target_curves.get(role).cloned()),
        };
        // This owning target was calibrated at the Main solve handoff.
        // Its pressure plane is independent of the common routed-sum target.
        chain.physical_correction_target = pre_eq_target_curves.get(role).cloned().map(|curve| {
            roomeq_model::PhysicalCorrectionTarget {
                curve,
                measurement_alignment_gain_db: gains.get(role).copied().unwrap_or(0.0),
            }
        });
        if let Some(target) = &chain.physical_correction_target {
            target
                .validate()
                .map_err(|message| AutoeqError::InvalidMeasurement { message })?;
        }
        let embedded_irs = embedded_convolution_irs(
            &chain.plugins,
            pre_eq_fir_coeffs.get(role).map(Vec::as_slice),
        )?;
        match crate::ctc::apply_channel_dsp_chain_to_curve_with_embedded_irs(
            &chain,
            &pre_eq_initial_curves[role],
            sample_rate,
            output_dir,
            &embedded_irs,
        ) {
            Ok(realized) => {
                let realized_data: CurveData = (&realized).into();
                chain.eq_response = chain
                    .initial_curve
                    .as_ref()
                    .map(|initial| output::compute_eq_response(initial, &realized_data));
                chain.final_curve = Some(realized_data);
            }
            Err(error) => log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                "Could not reconstruct canonical home-cinema response for '{}': {}",
                role,
                error
            ),
        }
        channel_chains.insert(role.clone(), chain);
    }

    let mut sub_plugins = Vec::new();
    let sub_align_gain = *gains.get(&sub_role).unwrap_or(&0.0);
    if sub_align_gain.abs() > 0.01 {
        sub_plugins.push(mark_plugin_stage(
            output::create_gain_plugin(sub_align_gain),
            "pre_route",
        ));
    }

    if let Some(stack) = pre_eq_plugins.get(&sub_role) {
        sub_plugins.extend(stack.clone());
    }

    sub_plugins.push(mark_route_owned_plugin(output::create_crossover_plugin(
        representative_bass_route_type,
        representative_bass_route_hz,
        "low",
    )));

    if metadata_sub_inverted || route_applied_sub_gain_db.abs() > 0.01 {
        sub_plugins.push(mark_route_owned_plugin(
            output::create_gain_plugin_with_invert(
                route_applied_sub_gain_db,
                metadata_sub_inverted,
            ),
        ));
    }

    if metadata_sub_delay_ms.abs() > 0.01 {
        sub_plugins.push(mark_route_owned_plugin(output::create_delay_plugin(
            metadata_sub_delay_ms,
        )));
    }

    let sub_eqs = post_eq_filters.get(&sub_role);
    if let Some(e) = sub_eqs
        && !e.is_empty()
    {
        sub_plugins.push(mark_plugin_stage(
            output::create_labeled_eq_plugin(e, "post_eq"),
            "post_route",
        ));
    }

    let final_sub_curve = if let Some(e) = sub_eqs {
        if !e.is_empty() {
            let resp = response::compute_peq_complex_response(e, &sub_post.freq, sample_rate);
            response::apply_complex_response(&sub_post, &resp)
        } else {
            sub_post.clone()
        }
    } else {
        sub_post.clone()
    };

    let sub_output_by_role: HashMap<String, engine_home_cinema::BassManagementSubOutputReport> =
        bass_management_optimization
            .sub_output_results
            .iter()
            .cloned()
            .map(|output| (output.output_role.clone(), output))
            .collect();
    // Deploy each selected low-pass before the physical driver sum. The
    // redirected routes omit a second group low-pass when these are active.
    // Legacy single-crossover configurations retain their shared route LP.
    let per_driver_low_passes: Vec<Option<output::PerDriverLowPass>> = sub_preprocess
        .drivers
        .as_ref()
        .map(|drivers| {
            drivers
                .iter()
                .enumerate()
                .map(|(index, driver)| {
                    per_driver_low_pass_plan(
                        config,
                        index,
                        &driver.name,
                        &sub_output_by_role,
                        representative_bass_route_type,
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let mut driver_chains = sub_preprocess.drivers.as_ref().map(|drivers| {
        drivers
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let mut driver_plugins = d
                    .processing
                    .as_ref()
                    .map(|processing| {
                        processing
                            .plugins
                            .iter()
                            .cloned()
                            .map(|plugin| mark_plugin_stage(plugin, "post_route"))
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let output_settings = sub_output_by_role.get(&d.name);
                let gain_db = output_settings
                    .map(|output| output.gain_db - route_applied_sub_gain_db)
                    .unwrap_or(d.gain);
                let delay_ms = output_settings
                    .map(|output| output.delay_ms)
                    .unwrap_or(d.delay);
                // Every route feeding this output already carries its
                // delay (`bass_route_delay_ms + output.delay_ms`), and
                // each realization of a routed branch (seat replay,
                // export, delay compilation) applies the route delay on
                // top of the driver chain. Emitting the same delay again
                // as a driver plugin would realize the optimizer's
                // per-output delay twice, so only keep a driver delay
                // plugin when no route carries it.
                let route_carries_delay = bass_routing_graph.as_ref().is_some_and(|graph| {
                    graph.routes.iter().any(|route| {
                        route.destination == d.name
                            && matches!(
                                route.route_kind.as_str(),
                                "redirected_bass_lowpass_to_sub" | "lfe_lowpass_to_sub"
                            )
                    })
                });
                let inverted = output_settings
                    .map(|output| output.polarity_inverted)
                    .unwrap_or(d.inverted);
                if inverted || gain_db.abs() > 0.01 {
                    if inverted {
                        driver_plugins.push(mark_plugin_stage(
                            output::create_gain_plugin_with_invert(gain_db, true),
                            "post_route",
                        ));
                    } else {
                        driver_plugins.push(mark_plugin_stage(
                            output::create_gain_plugin(gain_db),
                            "post_route",
                        ));
                    }
                }
                if delay_ms.abs() > 0.001 && !route_carries_delay {
                    driver_plugins.push(mark_plugin_stage(
                        output::create_delay_plugin(delay_ms),
                        "post_route",
                    ));
                }
                let driver_curve = d.initial_curve.as_ref().map(|c| c.into());
                DriverDspChain {
                    measured_acoustics: None,
                    name: d.name.clone(),
                    index: i,
                    plugins: driver_plugins,
                    initial_curve: driver_curve,
                    measured_band_hz: None,
                }
            })
            .collect::<Vec<DriverDspChain>>()
    });
    if let Some(chains) = driver_chains.as_mut() {
        output::stamp_per_driver_low_passes(chains, &per_driver_low_passes, Some("post_route"));
        let deployed = per_driver_low_passes
            .iter()
            .flatten()
            .filter(|plan| plan.is_deployable())
            .count();
        if deployed > 0 {
            info!(target: BASS_MANAGEMENT_LOG_TARGET,
                "  Deployed per-sub low-pass to {deployed} sub driver(s) pre-sum (redirected-bass cutoff owned by drivers)"
            );
            bass_management_optimization
                .advisories
                .push(format!("per_sub_lp_deployed_to_drivers:{deployed}"));
        }
    }

    // The sub PEQ uses the preprocessed combined measurement as its input.
    let sub_initial_data: CurveData = (&pre_eq_initial_curves[&sub_role]).into();
    let sub_final_data: CurveData = (&final_sub_curve).into();
    let sub_eq_resp = output::compute_eq_response(&sub_initial_data, &sub_final_data);
    let sub_chain = ChannelDspChain {
        physical_correction_target: None,
        channel: sub_role.clone(),
        plugins: sub_plugins,
        drivers: driver_chains,
        initial_curve: Some(sub_initial_data),
        final_curve: Some(sub_final_data),
        eq_response: Some(sub_eq_resp),
        pre_ir: None,
        post_ir: None,
        fir_temporal_masking: None,
        direct_early_late_correction: None,
        joint_sub: sub_preprocess.joint_sub.clone(),
        // Bass-managed sub chains combine drivers and routing; they carry
        // no single measured-IR acoustic report.
        early_late_curves: None,
        early_reflections: None,
        t60_octaves: None,
        speech_transmission: None,
        waterfall: None,
        resonance_decays: None,
        wavelet: None,
        target_curve: pre_eq_target_curves.get(&sub_role).cloned(),
    };
    channel_chains.insert(sub_role.clone(), sub_chain);

    let (post_dsp_input_trims, mut deployed_source_curves) =
        if let Some(graph) = bass_routing_graph.as_mut() {
            calibrate_post_dsp_input_levels(
                config,
                main_roles,
                &sub_role,
                main_alignment_band,
                sample_rate,
                output_dir,
                pre_eq_fir_coeffs,
                &mut channel_chains,
                graph,
                Some(&bass_management_optimization),
            )?
        } else {
            (HashMap::new(), HashMap::new())
        };
    for (role, trim_db) in &post_dsp_input_trims {
        info!(target: BASS_MANAGEMENT_LOG_TARGET, " Post-DSP input level trim '{}': {:+.2} dB", role, trim_db);
    }

    // 8. Compute scores
    let max_freq = config.optimizer.max_freq;
    let sub_min_score = config.optimizer.min_freq.max(20.0);
    let mut channel_results = HashMap::new();

    for role in main_roles {
        let intermediate = &main_post_curves[role];
        let group_id =
            engine_home_cinema::group_id_for_role(engine_home_cinema::role_for_channel(role));
        let role_xover_freq = group_results_by_id
            .get(group_id)
            .and_then(|g| g.selected_crossover_hz)
            .unwrap_or(final_xo_freq);
        let pre_score = compute_flat_loss(&pre_eq_initial_curves[role], role_xover_freq, max_freq);
        let final_curve_obj = if let Some(e) = post_eq_filters.get(role) {
            if !e.is_empty() {
                let resp =
                    response::compute_peq_complex_response(e, &intermediate.freq, sample_rate);
                response::apply_complex_response(intermediate, &resp)
            } else {
                intermediate.clone()
            }
        } else {
            intermediate.clone()
        };
        let post_score = compute_flat_loss(&final_curve_obj, role_xover_freq, max_freq);

        channel_results.insert(
            role.clone(),
            ChannelOptimizationResult {
                measurement_conditioning: main_conditioning.remove(role),
                name: role.clone(),
                pre_score,
                post_score,
                initial_curve: pre_eq_initial_curves[role].clone(),
                final_curve: final_curve_obj,
                biquads: post_eq_filters.get(role).cloned().unwrap_or_default(),
                fir_coeffs: pre_eq_fir_coeffs.get(role).cloned(),
                optimizer_evidence: optimizer_evidence_by_channel
                    .remove(role)
                    .unwrap_or_default(),
                audibility_veto: Vec::new(),
                veto_adjudication: None,
            },
        );
    }

    {
        let pre_score = compute_flat_loss(
            &pre_eq_initial_curves[&sub_role],
            sub_min_score,
            bass_route_upper_hz,
        );
        let post_score = compute_flat_loss(&final_sub_curve, sub_min_score, bass_route_upper_hz);
        channel_results.insert(
            sub_role.clone(),
            ChannelOptimizationResult {
                measurement_conditioning: None,
                name: sub_role.clone(),
                pre_score,
                post_score,
                initial_curve: pre_eq_initial_curves[&sub_role].clone(),
                final_curve: final_sub_curve.clone(),
                biquads: post_eq_filters.get(&sub_role).cloned().unwrap_or_default(),
                fir_coeffs: pre_eq_fir_coeffs.get(&sub_role).cloned(),
                optimizer_evidence: optimizer_evidence_by_channel
                    .remove(&sub_role)
                    .unwrap_or_default(),
                audibility_veto: Vec::new(),
                veto_adjudication: None,
            },
        );
    }

    // Scores and result curves must describe the calibrated graph, not the
    // pre-calibration optimizer intermediates.
    for role in main_roles {
        let group_id =
            engine_home_cinema::group_id_for_role(engine_home_cinema::role_for_channel(role));
        let role_xover_freq = group_results_by_id
            .get(group_id)
            .and_then(|group| group.selected_crossover_hz)
            .unwrap_or(final_xo_freq);
        if let Some(final_data) = channel_chains
            .get(role)
            .and_then(|chain| chain.final_curve.clone())
            && let Some(result) = channel_results.get_mut(role)
        {
            let final_curve: Curve = final_data.into();
            result.post_score = compute_flat_loss(&final_curve, role_xover_freq, max_freq);
            result.final_curve = final_curve;
        }
    }
    if let Some(final_data) = channel_chains
        .get(&sub_role)
        .and_then(|chain| chain.final_curve.clone())
        && let Some(result) = channel_results.get_mut(&sub_role)
    {
        let final_curve: Curve = final_data.into();
        result.post_score = compute_flat_loss(&final_curve, sub_min_score, bass_route_upper_hz);
        result.final_curve = final_curve;
    }
    let mut final_post_eq_reverted = false;
    let mut splice_reverted_roles: Vec<String> = Vec::new();
    let mut splice_verdict_margins: Vec<String> = Vec::new();
    let role_crossover_hz = |role: &str| {
        let group_id =
            engine_home_cinema::group_id_for_role(engine_home_cinema::role_for_channel(role));
        group_results_by_id
            .get(group_id)
            .and_then(|group| group.selected_crossover_hz)
            .unwrap_or(final_xo_freq)
    };
    if let Some(graph) = bass_routing_graph.as_ref() {
        // Without calibrated main/sub timing there is no coherent verdict to
        // defer: reconstruct unenforced directly.
        let (first_replay, splices) =
            if crossover_timing_refused(Some(&bass_management_optimization)) {
                (
                    reconstruct_deployed_source_curves_unenforced(
                        &channel_chains,
                        pre_eq_fir_coeffs,
                        graph,
                        Some(&bass_management_optimization),
                        sample_rate,
                        output_dir,
                    ),
                    Vec::new(),
                )
            } else {
                reconstruct_deployed_source_curves_with_evidence(
                    &channel_chains,
                    pre_eq_fir_coeffs,
                    graph,
                    Some(&bass_management_optimization),
                    sample_rate,
                    output_dir,
                )
            };
        let first_replay = first_replay.or_else(|error| {
            // This executor assembles an internal correction candidate. Keep a
            // crossover-rejected candidate available to cumulative refinement;
            // the public pipeline must still pass strict final routed replay.
            // Missing measurements and other reconstruction errors are not
            // repairable by changing correction strength.
            if !splices.iter().any(|splice| !splice.accepted) {
                return Err(error);
            }
            log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                "Deferring candidate crossover rejection to final correction selection: {error}"
            );
            reconstruct_deployed_source_curves_unenforced(
                &channel_chains,
                pre_eq_fir_coeffs,
                graph,
                Some(&bass_management_optimization),
                sample_rate,
                output_dir,
            )
        });
        deployed_source_curves = match first_replay {
            Ok(curves) => curves,
            Err(first_error)
                if channel_chains.values().any(|chain| {
                    chain.plugins.iter().any(|plugin| {
                        plugin
                            .parameters
                            .get("label")
                            .and_then(serde_json::Value::as_str)
                            == Some("post_eq")
                    })
                }) =>
            {
                log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                    "Final serialized routed replay rejected Post-EQ; restoring the pre-Post-EQ snapshot: {first_error}"
                );
                let names = channel_chains.keys().cloned().collect::<Vec<_>>();
                for name in names {
                    let Some(mut chain) = channel_chains.get(&name).cloned() else {
                        continue;
                    };
                    let plugin_count = chain.plugins.len();
                    chain.plugins.retain(|plugin| {
                        plugin
                            .parameters
                            .get("label")
                            .and_then(serde_json::Value::as_str)
                            != Some("post_eq")
                    });
                    if chain.plugins.len() == plugin_count {
                        continue;
                    }

                    let initial: Curve = chain
                        .initial_curve
                        .clone()
                        .ok_or_else(|| AutoeqError::InvalidMeasurement {
                            message: format!(
                                "channel '{}' has no initial curve for Post-EQ rollback",
                                name
                            ),
                        })?
                        .into();
                    let embedded_irs = embedded_convolution_irs(
                        &chain.plugins,
                        pre_eq_fir_coeffs.get(&name).map(Vec::as_slice),
                    )?;
                    let realized = crate::ctc::apply_channel_dsp_chain_to_curve_with_embedded_irs(
                        &chain,
                        &initial,
                        sample_rate,
                        output_dir,
                        &embedded_irs,
                    )?;
                    let realized_data: CurveData = (&realized).into();
                    chain.eq_response = chain
                        .initial_curve
                        .as_ref()
                        .map(|initial| output::compute_eq_response(initial, &realized_data));
                    chain.final_curve = Some(realized_data);
                    channel_chains.insert(name.clone(), chain);

                    if let Some(channel_result) = channel_results.get_mut(&name) {
                        channel_result.final_curve = realized.clone();
                        channel_result.biquads.clear();
                        channel_result.post_score = if name == sub_role {
                            compute_flat_loss(&realized, sub_min_score, bass_route_upper_hz)
                        } else {
                            let group_id = engine_home_cinema::group_id_for_role(
                                engine_home_cinema::role_for_channel(&name),
                            );
                            let crossover_hz = group_results_by_id
                                .get(group_id)
                                .and_then(|group| group.selected_crossover_hz)
                                .unwrap_or(final_xo_freq);
                            compute_flat_loss(&realized, crossover_hz, max_freq)
                        };
                    }
                }
                final_post_eq_reverted = true;
                replay_until_splice_safe(
                    &mut channel_chains,
                    &mut channel_results,
                    &mut splice_reverted_roles,
                    pre_eq_fir_coeffs,
                    graph,
                    Some(&bass_management_optimization),
                    sample_rate,
                    output_dir,
                    &role_crossover_hz,
                    &sub_role,
                    sub_min_score,
                    bass_route_upper_hz,
                    max_freq,
                )?
            }
            Err(_) => replay_until_splice_safe(
                &mut channel_chains,
                &mut channel_results,
                &mut splice_reverted_roles,
                pre_eq_fir_coeffs,
                graph,
                Some(&bass_management_optimization),
                sample_rate,
                output_dir,
                &role_crossover_hz,
                &sub_role,
                sub_min_score,
                bass_route_upper_hz,
                max_freq,
            )?,
        };
        // WP4d transfer evidence: per-role splice margins at the verdict,
        // on the exact chains the gate just passed. Without calibrated
        // main/sub timing there is no coherent verdict to record.
        splice_verdict_margins = if crossover_timing_refused(Some(&bass_management_optimization)) {
            vec!["splice_verdict_margins_unassessed:coherent_timing_refused".to_string()]
        } else {
            match collect_routed_splice_outcomes(
                &channel_chains,
                pre_eq_fir_coeffs,
                graph,
                Some(&bass_management_optimization),
                sample_rate,
                output_dir,
            ) {
                Ok((_, outcomes)) => outcomes.iter().map(format_splice_margin).collect(),
                Err(error) => {
                    vec![format!("splice_verdict_margins_unassessed:{error}")]
                }
            }
        };
    }
    let (avg_pre, avg_post) = crate::chain_realization::mean_channel_scores(&channel_results);

    info!(target: BASS_MANAGEMENT_LOG_TARGET,
        "Average pre-score: {:.4}, post-score: {:.4}",
        avg_pre, avg_post
    );

    let epa_cfg = config.optimizer.epa_config.clone().unwrap_or_default();
    let epa_per_channel = output::compute_epa_per_channel(&channel_chains, &epa_cfg);
    let epa_multichannel = output::compute_epa_multichannel(&channel_chains, &epa_cfg);
    let multi_seat_correction = Some(
        crate::home_cinema::multi_seat_correction_report_with_frequency_samples(
            config,
            &channel_results,
            Some(&multi_seat_rejections),
            assembly.frequency_samples,
        ),
    );
    workflow_stage_event(
        &mut assembly.stage_callback,
        PipelineStepId::TopologyWorkflowExecution,
        PipelineStepStatus::Completed,
        "Home-cinema bass-management topology complete",
        0.94,
    )?;

    let mut bass_management_report =
        engine_home_cinema::bass_management_report_with_optimization_and_sample_rate(
            config,
            Some(route_applied_sub_gain_db),
            sub_gain_limited,
            Some(bass_management_optimization),
            sample_rate,
        );
    if let Some(report) = bass_management_report.as_mut()
        && let Some(graph) = bass_routing_graph.as_ref()
    {
        report.routing_graph = Some(graph.clone());
        if let Some(effective) = bass_management.as_ref() {
            report.headroom_simulation = engine_home_cinema::simulate_bass_bus_headroom(
                Some(graph),
                &effective.config.headroom_model,
                effective.config.headroom_margin_db,
                sample_rate,
            );
        }
        if !report
            .advisory
            .contains("post_dsp_input_levels_aligned_down")
        {
            if report.advisory == "ok" {
                report.advisory = "post_dsp_input_levels_aligned_down".to_string();
            } else {
                report
                    .advisory
                    .push_str(";post_dsp_input_levels_aligned_down");
            }
        }
    }

    Ok(RoomOptimizationResult {
        finalized_decisions: None,
        channels: channel_chains,
        channel_results,
        deployed_source_curves,
        combined_pre_score: avg_pre,
        combined_post_score: avg_post,
        metadata: OptimizationMetadata {
            final_convolution_sha256: None,
            pre_score: avg_pre,
            post_score: avg_post,
            algorithm: config.optimizer.algorithm.clone(),
            loss_type: Some(config.optimizer.loss_type.clone()),
            iterations: config.optimizer.max_iter,
            timestamp: chrono::Utc::now().to_rfc3339(),
            inter_channel_deviation: None,
            epa_per_channel,
            epa_multichannel,
            group_delay: None,
            mixed_phase_per_channel: None,
            perceptual_metrics: None,
            home_cinema_layout: Some(engine_home_cinema::analyze_layout(config)),
            multi_seat_coverage: Some(crate::home_cinema::multi_seat_coverage(config)),
            multi_seat_correction,
            bass_management: bass_management_report,
            timing_diagnostics: None,
            ctc: None,
            perceptual_policy: None,
            bootstrap_uncertainty: None,
            validation_bundle: None,
            supporting_source: None,
            correction_acceptance: None,
            audibility_veto: None,
            veto_adjudication: None,
            optimizer_evidence: None,
            stage_outcomes: {
                let mut outcomes = post_eq_main_preservation;
                if let Some(alignment) = fir_output_alignment {
                    if !alignment.is_empty() {
                        outcomes.push(StageOutcome {
                            stage: "routed_fir_output_latency_alignment".into(),
                            status: StageStatus::Applied,
                            checks: Vec::new(),
                            advisories: alignment
                                .into_iter()
                                .map(|(name, delay)| {
                                    format!("{name}:added_design_delay_ms={delay:.9}")
                                })
                                .collect(),
                        });
                    }
                } else {
                    outcomes.push(StageOutcome {
                        stage: "routed_fir_output_latency_alignment".into(),
                        status: StageStatus::Skipped,
                        checks: Vec::new(),
                        advisories: vec!["unknown_or_unsupported_fir_delay; no_delay_inferred; final_native_validation_required".into()],
                    });
                }
                for (channel, loss) in post_eq_output_rejections {
                    outcomes.push(StageOutcome {
                        stage: format!("post_eq_useful_output_{channel}"),
                        status: StageStatus::Degraded,
                        checks: Vec::new(),
                        advisories: vec![format!(
                            "candidate_discarded; representative_stage_unexplained_loss_db={loss}; limit_db={}; final_native_seat_validation_still_required",
                            config.optimizer.finalization.max_useful_output_loss_db
                        )],
                    });
                }
                let mut generated_channels: Vec<_> = pre_eq_fir_coeffs.iter().collect();
                generated_channels.sort_by_key(|(name, _)| *name);
                for (name, coefficients) in generated_channels {
                    outcomes.push(StageOutcome {
                        checks: Vec::new(),
                        stage: format!("routed_pre_eq_fir_{name}"),
                        status: StageStatus::Applied,
                        advisories: vec![format!("generated_taps={}", coefficients.len())],
                    });
                }
                if final_post_eq_reverted {
                    outcomes.push(StageOutcome {
                        checks: Vec::new(),
                        stage: "routed_post_eq_final_replay".to_string(),
                        status: StageStatus::Degraded,
                        advisories: vec![
                            "post_eq_reverted_after_serialized_route_replay".to_string(),
                        ],
                    });
                }
                if !splice_reverted_roles.is_empty() {
                    outcomes.push(StageOutcome {
                        checks: Vec::new(),
                        stage: "routed_splice_final_replay".to_string(),
                        status: StageStatus::Degraded,
                        advisories: splice_reverted_roles
                            .iter()
                            .map(|stage| format!("splice_cancellation_reverted_{stage}"))
                            .collect(),
                    });
                }
                if !splice_verdict_margins.is_empty() {
                    outcomes.push(StageOutcome {
                        checks: Vec::new(),
                        stage: "splice_verdict_margins".to_string(),
                        status: StageStatus::Applied,
                        advisories: splice_verdict_margins,
                    });
                }
                outcomes
            },
            qa_seed_distribution: None,
            effective_config: None,
            t60_flatness_tolerance_s: config.report_t60_tolerance_s(),
            operation_gates: None,
            provisional_decisions: crossover_provisional,
            epa_provenance: None,
            playback_summary: None,
            ..Default::default()
        },
    })
}
