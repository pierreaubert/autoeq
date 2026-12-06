//! Home-cinema with-subwoofer workflow orchestrator.

use super::super::bass_management::*;
use super::super::types::WorkflowAssembly;
use super::super::workflow::{workflow_progress_callback, workflow_search_callback};
use super::assemble_cinema::{HomeCinemaAssembleRequest, assemble_home_cinema_result};
use super::consts::BASS_MANAGEMENT_LOG_TARGET;
use super::crossover_solve::{
    HomeCinemaCrossoverRequest, HomeCinemaCrossoverSolution, solve_home_cinema_crossover,
};
use super::helpers::with_sub_crossover_alignment;
pub(super) use super::no_sub::optimize_home_cinema_no_sub;
use super::physical::physical_sub_tonal_objective_curve;
use super::post_eq::{HomeCinemaPostEqOutput, HomeCinemaPostEqRequest, run_home_cinema_post_eq};
use super::pre_eq::{HomeCinemaPreEqOutput, HomeCinemaPreEqRequest, run_level_align_and_pre_eq};
use super::stereo::{
    stereo_candidate_serialized_replay_rejection, stereo_route_headroom_margin_db,
    stereo_route_objective,
};
use log::info;
use roomeq_engine::error::{AutoeqError, Result};
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_engine::topology::{
    apply_crossover_response_to_curve, apply_delay_and_polarity_to_curve,
    bass_management_objective, predict_bass_management_sum,
};
use roomeq_engine::{
    Curve, bass_management as engine_bass_management, home_cinema as engine_home_cinema,
};
use roomeq_model::{
    RoomConfig, StereoBassRoutingCandidateReport, StereoBassRoutingReport, StereoBassTopology,
    SystemConfig, SystemModel,
};
use std::collections::HashMap;
#[expect(
    clippy::too_many_arguments,
    reason = "workflow stage carries the prepared routing context"
)]
pub(super) fn optimize_home_cinema_with_sub(
    config: &RoomConfig,
    sys: &SystemConfig,
    main_roles: &[String],
    curves: &HashMap<String, Curve>,
    sub_preprocess: SubPreprocessResult,
    phase_quality_advisories: Vec<String>,
    sample_rate: f64,
    output_dir: &std::path::Path,
    assembly: &mut WorkflowAssembly<'_, '_, '_>,
    total_channels: usize,
) -> Result<RoomOptimizationResult> {
    let sub_role = engine_home_cinema::bass_output_role(config, sys);
    let post_eq_resources =
        crate::prepare_eq_resources(&config.optimizer, config.target_curve.as_ref()).map_err(
            |error| AutoeqError::InvalidConfiguration {
                message: format!("failed to prepare home-cinema target curve: {error}"),
            },
        )?;

    // Resolve crossover config
    let sub_sys = sys.subwoofers.as_ref().unwrap();
    let xover_key = sub_sys
        .crossover
        .as_deref()
        .ok_or(AutoeqError::InvalidConfiguration {
            message: "Subwoofer config requires 'crossover' reference".to_string(),
        })?;
    let xover_config = config
        .crossovers
        .as_ref()
        .and_then(|m| m.get(xover_key))
        .ok_or(AutoeqError::InvalidConfiguration {
            message: format!("Crossover '{}' not found in crossovers section", xover_key),
        })?;
    let xover_type_str = &xover_config.crossover_type;
    let bass_management = engine_home_cinema::effective_bass_management(config);

    let (min_xo, max_xo, est_xo) = if let Some(f) = xover_config.frequency {
        (f, f, f)
    } else if let Some((min, max)) = xover_config.frequency_range {
        (min, max, (min * max).sqrt())
    } else {
        return Err(AutoeqError::InvalidConfiguration {
            message: "Subwoofer crossover requires 'frequency' or 'frequency_range'".to_string(),
        });
    };

    let HomeCinemaPreEqOutput {
        main_alignment_band,
        gains,
        aligned_curves,
        pre_eq_plugins,
        pre_eq_fir_coeffs,
        pre_eq_target_curves,
        pre_eq_initial_curves,
        main_conditioning,
        fir_output_alignment,
        mut optimizer_evidence_by_channel,
        multi_seat_rejections,
        aligned_pre_eq_curves,
        optimizer_pre_eq_curves,
        optimizer_source_pre_route_transfers,
    } = run_level_align_and_pre_eq(HomeCinemaPreEqRequest {
        config,
        sys,
        main_roles,
        sub_role: &sub_role,
        curves,
        sub_preprocess: &sub_preprocess,
        post_eq_resources: &post_eq_resources,
        max_xo,
        est_xo,
        sample_rate,
        output_dir,
        assembly,
        total_channels,
    })?;

    let HomeCinemaCrossoverSolution {
        sub_curve_aligned,
        virtual_main,
        timing_reference,
        phase_available,
        mut optimization_advisories,
        final_xover_type,
        objective_before,
        crossover_provisional,
        final_xo_freq,
        main_gain_post,
        sub_gain_raw,
        sub_gain_post,
        main_delay_post,
        sub_delay_post,
        sub_inverted,
        mut group_results_by_id,
    } = solve_home_cinema_crossover(HomeCinemaCrossoverRequest {
        config,
        sys,
        main_roles,
        sub_role: &sub_role,
        sub_preprocess: &sub_preprocess,
        xover_config,
        xover_type_str,
        min_xo,
        max_xo,
        est_xo,
        bass_management: bass_management.as_ref(),
        gains: &gains,
        aligned_curves: &aligned_curves,
        aligned_pre_eq_curves: &aligned_pre_eq_curves,
        optimizer_pre_eq_curves: &optimizer_pre_eq_curves,
        phase_quality_advisories,
        sample_rate,
        assembly,
    })?;
    let sub_curve = &sub_curve_aligned;
    let xover_type_str = final_xover_type.as_str();
    let progress_factory = assembly.progress_factory;
    // 5. Apply crossover filters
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
        for s in c.spl.iter_mut() {
            *s += gain;
        }
        apply_delay_and_polarity_to_curve(&c, delay, invert)
    };

    // Keep the shared crossover selection intact when moving to per-source
    // routing. Its gain, delay and polarity describe one acoustic candidate.
    for group in group_results_by_id.values_mut() {
        group.main_delay_ms += main_delay_post;
    }
    let mut main_post_curves = HashMap::new();
    for role in main_roles {
        let group_id =
            engine_home_cinema::group_id_for_role(engine_home_cinema::role_for_channel(role));
        let group = group_results_by_id.get(group_id);
        let role_xover_type = group
            .map(|g| g.crossover_type.as_str())
            .unwrap_or(xover_type_str);
        let role_xover_freq = group
            .and_then(|g| g.selected_crossover_hz)
            .unwrap_or(final_xo_freq);
        let role_main_delay = group.map(|g| g.main_delay_ms).unwrap_or(main_delay_post);
        let post = apply_chain(
            &aligned_pre_eq_curves[role],
            role_xover_type,
            role_xover_freq,
            false,
            main_gain_post,
            role_main_delay,
            false,
        );
        main_post_curves.insert(role.clone(), post);
    }
    let preliminary_sub_output_results = with_sub_crossover_alignment(
        bass_management_sub_output_results(
            &sub_role,
            sub_preprocess.drivers.as_deref(),
            sub_gain_post,
            &sub_sys.config,
        ),
        sub_delay_post,
        sub_inverted,
    );
    let preliminary_bass_management_optimization = joint_bass_management_report_from_parts(
        &group_results_by_id.values().cloned().collect::<Vec<_>>(),
        &[],
        &preliminary_sub_output_results,
    );
    let preliminary_bass_routing_graph = engine_home_cinema::bass_management_routing_graph(
        config,
        Some(&preliminary_bass_management_optimization),
    );
    let sub_post_initial =
        physical_sub_tonal_objective_curve(&aligned_pre_eq_curves[&sub_role], sub_gain_post);

    // Re-align sub level post-crossover (use first main as reference)
    let ref_main_post = &main_post_curves[&main_roles[0]];
    let main_freqs_f32: Vec<f32> = ref_main_post.freq.iter().map(|&f| f as f32).collect();
    let main_spl_f32: Vec<f32> = ref_main_post.spl.iter().map(|&s| s as f32).collect();
    let sub_freqs_f32: Vec<f32> = sub_post_initial.freq.iter().map(|&f| f as f32).collect();
    let sub_spl_f32: Vec<f32> = sub_post_initial.spl.iter().map(|&s| s as f32).collect();

    let main_mean = math_audio_dsp::analysis::compute_average_response(
        &main_freqs_f32,
        &main_spl_f32,
        Some((main_alignment_band.0 as f32, main_alignment_band.1 as f32)),
    ) as f64;
    let sub_mean = math_audio_dsp::analysis::compute_average_response(
        &sub_freqs_f32,
        &sub_spl_f32,
        Some((
            20.0,
            preliminary_bass_routing_graph
                .as_ref()
                .map(|graph| bass_route_upper_frequency_hz(Some(graph), final_xo_freq))
                .unwrap_or(final_xo_freq) as f32,
        )),
    ) as f64;

    let sub_correction = 0.0;
    info!(target: BASS_MANAGEMENT_LOG_TARGET,
        "  Physical sub level retained: Main={:.2} dB, Sub={:.2} dB, Common tonal correction={:+.2} dB",
        main_mean, sub_mean, sub_correction
    );

    let lfe_physical_gain = bass_management
        .as_ref()
        .filter(|bm| bm.config.apply_lfe_gain_to_chain)
        .map(|bm| bm.config.lfe_playback_gain_db)
        .unwrap_or(0.0);
    let requested_sub_gain = sub_gain_post + sub_correction + lfe_physical_gain;
    let (sub_gain_post, mut sub_gain_limited) =
        engine_home_cinema::limited_sub_gain(requested_sub_gain, bass_management.as_ref());
    if sub_gain_limited {
        log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
            "  Bass management limited sub gain from {:+.2} dB to {:+.2} dB for headroom",
            requested_sub_gain,
            sub_gain_post
        );
        optimization_advisories.push("sub_gain_limited_for_headroom".to_string());
    }
    let mut sub_post = sub_post_initial.clone();
    for s in sub_post.spl.iter_mut() {
        *s += sub_gain_post - sub_gain_raw;
    }
    let objective_after_curve = predict_bass_management_sum(
        &virtual_main,
        sub_curve,
        xover_type_str,
        final_xo_freq,
        sample_rate,
        main_gain_post,
        sub_gain_post,
        main_delay_post,
        sub_delay_post,
        sub_inverted,
    );
    let objective_after = bass_management_objective(objective_after_curve.as_ref(), final_xo_freq);
    if optimization_advisories.is_empty() {
        optimization_advisories.push("ok".to_string());
    }
    let mut sub_output_results = with_sub_crossover_alignment(
        bass_management_sub_output_results(
            &sub_role,
            sub_preprocess.drivers.as_deref(),
            sub_gain_post,
            &sub_sys.config,
        ),
        sub_delay_post,
        sub_inverted,
    );
    if limit_bass_management_sub_output_gains(&mut sub_output_results, bass_management.as_ref()) {
        sub_gain_limited = true;
        optimization_advisories.retain(|existing| existing != "ok");
        if !optimization_advisories.contains(&"sub_gain_limited_for_headroom".to_string()) {
            optimization_advisories.push("sub_gain_limited_for_headroom".to_string());
        }
    }
    let optimize_source_routes = phase_available
        && bass_management
            .as_ref()
            .map(|bm| bm.config.optimize_groups)
            .unwrap_or(true);
    let baseline_reason = if timing_reference.is_err() {
        "source_route_optimizer_skipped_unverified_timing"
    } else if !phase_available {
        "source_route_optimizer_skipped_missing_phase"
    } else if !optimize_source_routes {
        "source_route_optimization_disabled"
    } else {
        "source_route_optimizer_baseline"
    };
    let mut source_results = engine_bass_management::baseline_bass_management_source_reports(
        main_roles,
        &optimizer_pre_eq_curves,
        &group_results_by_id,
        &sub_output_results,
        sub_preprocess.drivers.as_deref(),
        &sub_role,
        sample_rate,
        baseline_reason,
    );
    let bass_management_target_curves = post_eq_resources.target.as_ref().map(|_| {
        main_roles
            .iter()
            .filter_map(|role| {
                aligned_pre_eq_curves.get(role).map(|curve| {
                    (
                        role.clone(),
                        roomeq_engine::fir::prepared_fir_target_curve(
                            curve,
                            config.optimizer.active_correction_band(),
                            &post_eq_resources,
                        ),
                    )
                })
            })
            .collect::<HashMap<_, _>>()
    });
    let mut stereo_routing = None;
    let is_stereo_pair = matches!(sys.model, SystemModel::Stereo)
        && main_roles == ["L", "R"]
        && sub_output_results.len() == 2
        && sub_preprocess
            .drivers
            .as_ref()
            .is_some_and(|drivers| drivers.len() == 2);
    let route_budget = config
        .optimizer
        .bass_management_evaluation_limit
        .unwrap_or_else(|| {
            std::num::NonZeroUsize::new(config.optimizer.max_iter.max(1)).expect("positive budget")
        });
    let route_control = roomeq_engine::OptimizerRunControl::new(route_budget);
    let sub_output_advisories = if optimize_source_routes && is_stereo_pair {
        let candidate_specs = [
            (
                StereoBassTopology::DirectPair,
                vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            ),
            (
                StereoBassTopology::CrossedPair,
                vec![vec![0.0, 1.0], vec![1.0, 0.0]],
            ),
            (
                StereoBassTopology::DualMono,
                vec![vec![0.5, 0.5], vec![0.5, 0.5]],
            ),
        ];
        let mut candidate_runs = Vec::with_capacity(candidate_specs.len());
        for (topology, matrix) in candidate_specs {
            let mut candidate_groups = group_results_by_id.clone();
            let mut candidate_sources = source_results.clone();
            let mut candidate_outputs = sub_output_results.clone();
            let candidate_control = route_control.with_stage_budget(
                std::num::NonZeroUsize::new((route_budget.get() / 3).max(1))
                    .expect("positive quota"),
            );
            let route_callback = workflow_progress_callback(
                &progress_factory,
                &sub_role,
                main_roles.len(),
                total_channels,
                route_budget.get(),
            )
            .map(workflow_search_callback);
            let advisories =
                engine_bass_management::optimize_bass_management_joint_solution_controlled(
                    config,
                    main_roles,
                    &aligned_curves,
                    &optimizer_pre_eq_curves,
                    Some(&optimizer_source_pre_route_transfers),
                    bass_management_target_curves.as_ref(),
                    &mut candidate_groups,
                    &mut candidate_sources,
                    &mut candidate_outputs,
                    sub_preprocess.drivers.as_deref(),
                    &sub_role,
                    sample_rate,
                    Some(&matrix),
                    &candidate_control,
                    route_callback,
                )?;
            let objective = stereo_route_objective(&candidate_sources);
            let headroom_margin_db =
                stereo_route_headroom_margin_db(config, &matrix, &candidate_outputs);
            let replay_rejection = sub_preprocess.drivers.as_deref().map_or_else(
                || Some("serialized_replay_missing_physical_outputs".to_string()),
                |drivers| {
                    stereo_candidate_serialized_replay_rejection(
                        config,
                        main_roles,
                        &aligned_pre_eq_curves,
                        &optimizer_source_pre_route_transfers,
                        &candidate_groups,
                        &candidate_sources,
                        &candidate_outputs,
                        drivers,
                        aligned_curves
                            .get(&sub_role)
                            .zip(aligned_pre_eq_curves.get(&sub_role)),
                        &matrix,
                        sample_rate,
                    )
                    .err()
                },
            );
            let rejection_reason = if objective.is_none_or(|value| !value.is_finite()) {
                Some("candidate_objective_unavailable_after_serialized_route_replay".to_string())
            } else if headroom_margin_db < 0.0 {
                Some(format!(
                    "electrical_headroom_margin_exceeded:{headroom_margin_db:.3}db"
                ))
            } else if replay_rejection.is_some() {
                replay_rejection
            } else {
                None
            };
            let report = StereoBassRoutingCandidateReport {
                topology,
                objective,
                rejection_reason,
                headroom_margin_db,
                matrix,
            };
            candidate_runs.push((
                report,
                candidate_groups,
                candidate_sources,
                candidate_outputs,
                advisories,
            ));
        }

        let reports = candidate_runs
            .iter()
            .map(|(report, ..)| report.clone())
            .collect::<Vec<_>>();
        let selected = engine_home_cinema::select_stereo_bass_candidate(&reports)
            .cloned()
            .ok_or_else(|| AutoeqError::OptimizationFailed {
                message: format!(
                    "all stereo bass routing candidates failed acoustic or electrical safety: {}",
                    reports
                        .iter()
                        .map(|report| format!(
                            "{:?}: {}",
                            report.topology,
                            report
                                .rejection_reason
                                .as_deref()
                                .unwrap_or("objective unavailable")
                        ))
                        .collect::<Vec<_>>()
                        .join("; ")
                ),
            })?;
        let selected_index = candidate_runs
            .iter()
            .position(|(report, ..)| report.topology == selected.topology)
            .expect("selected stereo routing candidate belongs to evaluated set");
        let (_, selected_groups, selected_sources, selected_outputs, advisories) =
            candidate_runs.swap_remove(selected_index);
        group_results_by_id = selected_groups;
        source_results = selected_sources;
        sub_output_results = selected_outputs;
        stereo_routing = Some(StereoBassRoutingReport {
            selected_topology: selected.topology,
            matrix: selected.matrix.clone(),
            candidates: reports,
            selection_basis:
                "serialized_graph_splice_and_headroom_pass_then_lowest_robust_objective_then_headroom_margin_then_direct_crossed_dual_mono"
                    .to_string(),
        });
        advisories
    } else if optimize_source_routes {
        let route_callback = workflow_progress_callback(
            &progress_factory,
            &sub_role,
            main_roles.len(),
            total_channels,
            route_budget.get(),
        )
        .map(workflow_search_callback);
        engine_bass_management::optimize_bass_management_joint_solution_controlled(
            config,
            main_roles,
            &aligned_curves,
            &optimizer_pre_eq_curves,
            Some(&optimizer_source_pre_route_transfers),
            bass_management_target_curves.as_ref(),
            &mut group_results_by_id,
            &mut source_results,
            &mut sub_output_results,
            sub_preprocess.drivers.as_deref(),
            &sub_role,
            sample_rate,
            None,
            &route_control,
            route_callback,
        )?
    } else {
        vec![baseline_reason.to_string()]
    };
    log::debug!(target: BASS_MANAGEMENT_LOG_TARGET,
        "  Bass-management source-route optimizer advisories: {:?}",
        sub_output_advisories
    );
    for advisory in sub_output_advisories {
        optimization_advisories.retain(|existing| existing != "ok");
        if !optimization_advisories.contains(&advisory) {
            optimization_advisories.push(advisory);
        }
    }
    for source in &source_results {
        info!(target: BASS_MANAGEMENT_LOG_TARGET,
            "  Source route '{}': main_delay={:.3} ms, bass_delay={:.3} ms, invert={}, trim={:+.2} dB, accepted={}, advisories={:?}",
            source.source_channel,
            source.main_delay_ms,
            source.bass_route_delay_ms,
            source.polarity_inverted,
            source.trim_db,
            source.accepted,
            source.advisories,
        );
    }
    if limit_bass_management_sub_output_gains(&mut sub_output_results, bass_management.as_ref()) {
        sub_gain_limited = true;
        optimization_advisories.retain(|existing| existing != "ok");
        if !optimization_advisories.contains(&"sub_gain_limited_for_headroom".to_string()) {
            optimization_advisories.push("sub_gain_limited_for_headroom".to_string());
        }
    }

    // Joint bass-management optimization updates group crossover frequency,
    // type, and delay. Re-render the main routes from that accepted solution
    // before post-EQ and export so reported curves and the canonical DSP graph
    // describe the same serial processing.
    for role in main_roles {
        let group_id =
            engine_home_cinema::group_id_for_role(engine_home_cinema::role_for_channel(role));
        let group = group_results_by_id.get(group_id);
        let role_xover_type = group
            .map(|group| group.crossover_type.as_str())
            .unwrap_or(xover_type_str);
        let role_xover_freq = group
            .and_then(|group| group.selected_crossover_hz)
            .unwrap_or(final_xo_freq);
        let role_main_delay = engine_home_cinema::resolved_source_route_settings(
            role,
            group_id,
            Some(&joint_bass_management_report_from_parts(
                &group_results_by_id.values().cloned().collect::<Vec<_>>(),
                &source_results,
                &sub_output_results,
            )),
        )
        .main_delay_ms;
        main_post_curves.insert(
            role.clone(),
            apply_chain(
                &aligned_pre_eq_curves[role],
                role_xover_type,
                role_xover_freq,
                false,
                main_gain_post,
                role_main_delay,
                false,
            ),
        );
    }

    let route_applied_sub_gain_db = sub_output_results
        .iter()
        .map(|output| output.gain_db)
        .fold(f64::NEG_INFINITY, f64::max);
    let route_applied_sub_gain_db = if route_applied_sub_gain_db.is_finite() {
        route_applied_sub_gain_db
    } else {
        sub_gain_post
    };
    // `sub_post` includes the physical-output gain so the serialized sub chain
    // and its standalone response remain complete. Routed prediction applies
    // that same gain from `BassManagementRoute`, therefore its common physical
    // sub input must exclude the route-owned gain or post-EQ sees it twice.
    let mut routed_common_sub_post = sub_post.clone();
    routed_common_sub_post
        .spl
        .mapv_inplace(|level| level - route_applied_sub_gain_db);
    let primary_group = group_results_by_id
        .get("lcr")
        .or_else(|| group_results_by_id.values().next());
    let metadata_main_delay_ms = primary_group
        .map(|group| group.main_delay_ms)
        .unwrap_or(main_delay_post);
    let metadata_sub_delay_ms = primary_group
        .map(|group| group.bass_route_delay_ms)
        .unwrap_or(sub_delay_post);
    let metadata_sub_inverted = primary_group
        .map(|group| group.polarity_inverted)
        .unwrap_or(sub_inverted);
    let metadata_crossover_type = primary_group
        .map(|group| group.crossover_type.clone())
        .unwrap_or_else(|| xover_type_str.to_string());
    let metadata_crossover_hz = primary_group
        .and_then(|group| group.selected_crossover_hz)
        .unwrap_or(final_xo_freq);
    let aggregate_objective_before = group_results_by_id
        .values()
        .filter_map(|group| group.objective_before)
        .reduce(|a, b| a + b)
        .or(objective_before);
    let aggregate_objective_after = group_results_by_id
        .values()
        .filter_map(|group| group.objective_after)
        .reduce(|a, b| a + b)
        .or(objective_after);
    let mut bass_management_optimization = engine_home_cinema::BassManagementOptimizationReport {
        crossover_cancellation: config.optimizer.crossover_cancellation_baseline.clone(),
        applied: phase_available,
        phase_required: true,
        phase_available,
        configured_crossover_hz: Some(est_xo),
        optimized_crossover_hz: Some(metadata_crossover_hz),
        crossover_range_hz: xover_config.frequency_range,
        crossover_type: metadata_crossover_type,
        main_delay_ms: metadata_main_delay_ms,
        sub_delay_ms: metadata_sub_delay_ms,
        relative_sub_delay_ms: metadata_sub_delay_ms - metadata_main_delay_ms,
        sub_polarity_inverted: metadata_sub_inverted,
        requested_sub_gain_db: requested_sub_gain,
        applied_sub_gain_db: route_applied_sub_gain_db,
        gain_limited: sub_gain_limited,
        estimated_bass_bus_peak_gain_db: None,
        objective_before: aggregate_objective_before,
        objective_after: aggregate_objective_after,
        group_results: group_results_by_id.values().cloned().collect(),
        source_results,
        sub_output_results,
        stereo_routing,
        advisories: optimization_advisories,
    };
    let bass_routing_graph = engine_home_cinema::bass_management_routing_graph(
        config,
        Some(&bass_management_optimization),
    );
    log::debug!(target: BASS_MANAGEMENT_LOG_TARGET, "  Bass-management routing graph: {bass_routing_graph:?}");
    let deprecated_peak_gain_extra = if bass_management_optimization.sub_output_results.is_empty() {
        sub_gain_post
    } else {
        0.0
    };
    bass_management_optimization.estimated_bass_bus_peak_gain_db =
        engine_home_cinema::estimated_bass_bus_peak_gain_db_for_config(
            config,
            bass_routing_graph.as_ref(),
            deprecated_peak_gain_extra,
            sample_rate,
        );
    let bass_route_upper_hz =
        bass_route_upper_frequency_hz(bass_routing_graph.as_ref(), final_xo_freq);
    let (representative_bass_route_type, representative_bass_route_hz) =
        representative_bass_route_signature(
            bass_routing_graph.as_ref(),
            xover_type_str,
            final_xo_freq,
        );
    let HomeCinemaPostEqOutput {
        post_eq_filters,
        post_eq_output_rejections,
        post_eq_main_preservation,
        routed_target_curves,
    } = run_home_cinema_post_eq(HomeCinemaPostEqRequest {
        config,
        sys,
        main_roles,
        sub_role: &sub_role,
        gains: &gains,
        pre_eq_plugins: &pre_eq_plugins,
        pre_eq_fir_coeffs: &pre_eq_fir_coeffs,
        pre_eq_target_curves: &pre_eq_target_curves,
        pre_eq_initial_curves: &pre_eq_initial_curves,
        aligned_pre_eq_curves: &aligned_pre_eq_curves,
        optimizer_source_pre_route_transfers: &optimizer_source_pre_route_transfers,
        main_post_curves: &main_post_curves,
        sub_preprocess: &sub_preprocess,
        xover_type_str,
        final_xo_freq,
        main_gain_post,
        sub_gain_raw,
        sub_gain_post,
        route_applied_sub_gain_db,
        bass_route_upper_hz,
        representative_bass_route_type: &representative_bass_route_type,
        representative_bass_route_hz,
        group_results_by_id: &group_results_by_id,
        bass_management_optimization: &bass_management_optimization,
        bass_routing_graph: bass_routing_graph.as_ref(),
        timing_reference: &timing_reference,
        sub_post: &mut sub_post,
        routed_common_sub_post: &mut routed_common_sub_post,
        optimizer_evidence_by_channel: &mut optimizer_evidence_by_channel,
        sample_rate,
        output_dir,
        assembly,
    })?;

    assemble_home_cinema_result(HomeCinemaAssembleRequest {
        config,
        main_roles,
        sub_role,
        gains: &gains,
        main_alignment_band,
        pre_eq_plugins: &pre_eq_plugins,
        pre_eq_fir_coeffs: &pre_eq_fir_coeffs,
        pre_eq_target_curves: &pre_eq_target_curves,
        pre_eq_initial_curves: &pre_eq_initial_curves,
        main_conditioning,
        fir_output_alignment,
        optimizer_evidence_by_channel,
        multi_seat_rejections,
        sub_preprocess,
        xover_type_str,
        final_xo_freq,
        main_gain_post,
        route_applied_sub_gain_db,
        metadata_sub_delay_ms,
        metadata_sub_inverted,
        bass_route_upper_hz,
        representative_bass_route_type: &representative_bass_route_type,
        representative_bass_route_hz,
        sub_gain_limited,
        main_post_curves,
        sub_post,
        group_results_by_id,
        bass_management,
        bass_management_optimization,
        bass_routing_graph,
        crossover_provisional,
        post_eq_filters,
        post_eq_output_rejections,
        post_eq_main_preservation,
        routed_target_curves,
        sample_rate,
        output_dir,
        assembly,
    })
}
