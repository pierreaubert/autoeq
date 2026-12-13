use super::assemble::assemble_generic_result_with_frequency_samples;
use super::assemble::assemble_workflow_result_with_frequency_samples;
use super::execute::execute_generic_channels_with_recovery_and_frequency_samples;
use super::execute::execute_topology_workflow_with_probe_arrivals;
use super::helpers::generic_channel_progress_iterations;
use super::misc_mod::select_topology_route;
use super::misc_mod::validate_room_optimization_with_frequency_samples;
use super::prepare::prepare_room_optimization_with_frequency_samples;
use super::process::process_speaker_internal;
use super::reports::*;
use super::room_optimization_progress::emit_pipeline_event;
pub use super::room_optimization_progress::*;
use super::room_optimization_result::sanity_check_result;
pub use super::room_optimization_result::*;
pub use super::types::*;
use super::types_mod::FrozenCandidateReplay;
use super::types_mod::RoomOptimizationRecovery;
use log::info;
use roomeq_engine::{PipelineEvent, PipelineObserver, PipelineStepId};
use roomeq_model::{
    AutoeqError, OptimizerConfig, ProcessingMode, Result, RoomConfig, SpeakerConfig, StageCheck,
    StageCheckKind, StageOutcome, StageStatus, TargetCurveConfig,
};
use std::collections::HashMap;
use std::path::Path;

pub(in super::super) fn optimize_room_pipeline_impl_with_frequency_samples(
    request: roomeq_engine::EngineRequest<'_>,
    context: &super::types::WorkflowContext<'_>,
    observer: Option<Box<dyn PipelineObserver>>,
    frequency_samples: usize,
    finalization_diagnostic: Option<(
        super::types::FinalizationDiagnosticTrial,
        &dyn super::types::FinalizationDiagnosticSink,
    )>,
) -> Result<RoomOptimizationResult> {
    optimize_room_pipeline_impl_with_optional_recovery(
        request,
        context,
        observer,
        frequency_samples,
        None,
        finalization_diagnostic,
    )
}

pub(in super::super) fn optimize_room_pipeline_impl_with_recovery(
    request: roomeq_engine::EngineRequest<'_>,
    context: &super::types::WorkflowContext<'_>,
    observer: Option<Box<dyn PipelineObserver>>,
    frequency_samples: usize,
    recovery: &crate::room_recovery::RoomRecoverySession,
    finalization_diagnostic: Option<(
        super::types::FinalizationDiagnosticTrial,
        &dyn super::types::FinalizationDiagnosticSink,
    )>,
) -> Result<RoomOptimizationResult> {
    optimize_room_pipeline_impl_with_optional_recovery(
        request,
        context,
        observer,
        frequency_samples,
        Some(recovery),
        finalization_diagnostic,
    )
}

pub(super) fn optimize_room_pipeline_impl_with_optional_recovery(
    request: roomeq_engine::EngineRequest<'_>,
    context: &super::types::WorkflowContext<'_>,
    observer: Option<Box<dyn PipelineObserver>>,
    frequency_samples: usize,
    recovery: Option<&crate::room_recovery::RoomRecoverySession>,
    finalization_diagnostic: Option<(
        super::types::FinalizationDiagnosticTrial,
        &dyn super::types::FinalizationDiagnosticSink,
    )>,
) -> Result<RoomOptimizationResult> {
    let (identity_config, identity_receipt) =
        super::input_snapshot::normalize_seat_identity(request.config);
    let snapshot = super::input_snapshot::freeze(&identity_config)?;
    let request = roomeq_engine::EngineRequest {
        config: &snapshot,
        ..request
    };
    let (seat_captures, input_receipt) =
        super::seat_replay::capture_with_receipt(request.config, context.validation_measurements)?;
    let replay = FrozenCandidateReplay {
        search_config: request.config,
        captures: &seat_captures,
        identity_receipt: &identity_receipt,
        input_receipt: &input_receipt,
    };
    let observers = super::hybrid_parts::Observers::new(observer);
    let mut result = optimize_room_candidate(
        request,
        context,
        observers.observer(),
        frequency_samples,
        recovery,
        finalization_diagnostic,
        replay,
    )?;
    if request.config.optimizer.processing_mode == ProcessingMode::Hybrid && recovery.is_none() {
        let comparison = super::seat_replay::ConfiguredComparison::new(
            &result,
            &seat_captures,
            context.validation_measurements,
            request.config,
            request.sample_rate,
            context.output_dir.unwrap_or_else(|| Path::new(".")),
        );
        let comparison_complete = super::hybrid_parts::select_with_reference(
            &mut result,
            |mode| {
                let mut search_config = request.config.clone();
                search_config.optimizer.processing_mode = mode.clone();
                search_config.optimizer.mixed_config = None;
                let part_dir = context
                    .output_dir
                    .unwrap_or_else(|| Path::new("."))
                    .join("hybrid-parts")
                    .join(match mode {
                        ProcessingMode::LowLatency => "iir",
                        _ => "fir",
                    });
                if observers.stopped() {
                    return Err(AutoeqError::OptimizationFailed {
                        message: "hybrid part comparison stopped".into(),
                    });
                }
                info!(
                    "Hybrid comparison: evaluating standalone {:?} under requested Hybrid safety budgets",
                    mode
                );
                context.artifact_store.create_dir_all(&part_dir)?;
                let part_context = super::types::WorkflowContext {
                    output_dir: Some(&part_dir),
                    artifact_store: context.artifact_store,
                    validation_measurements: context.validation_measurements,
                };
                if observers.stopped() {
                    return Err(AutoeqError::OptimizationFailed {
                        message: "hybrid part comparison stopped".into(),
                    });
                }
                let mut candidate = optimize_room_candidate(
                    request,
                    &part_context,
                    observers.observer(),
                    frequency_samples,
                    None,
                    None,
                    FrozenCandidateReplay {
                        search_config: &search_config,
                        ..replay
                    },
                )?;
                super::hybrid_parts::relocate_resources(
                    &mut candidate,
                    Path::new("hybrid-parts")
                        .join(match mode {
                            ProcessingMode::LowLatency => "iir",
                            _ => "fir",
                        })
                        .as_path(),
                    context.output_dir.unwrap_or_else(|| Path::new(".")),
                    context.artifact_store,
                    request.sample_rate,
                )?;
                Ok(candidate)
            },
            &comparison,
        );
        let processing = crate::final_ledger::processing_snapshot(&result)
            .map_err(|message| AutoeqError::OptimizationFailed { message })?;
        if !comparison_complete {
            let checks = result
                .metadata
                .stage_outcomes
                .last()
                .map(|stage| stage.checks.clone())
                .unwrap_or_default();
            super::finalization::publish_baseline(
                &mut result,
                replay.captures,
                context.validation_measurements,
                request.config,
                request.sample_rate,
                context.output_dir.unwrap_or_else(|| Path::new(".")),
                context.artifact_store,
                "hybrid_best_part_comparison_unavailable",
                checks,
            )?;
        }
        // Selection adds diagnostics even when the processing stays unchanged.
        // Bind them for API callers as well as later native export consumers.
        crate::final_ledger::finalize_result_ledger(&mut result, &processing, request.sample_rate)
            .map_err(|message| AutoeqError::OptimizationFailed { message })?;
    }
    // Publish only after provenance and final decisions describe the delivered
    // graph. Bundle publication also binds its known report reference.
    generate_validation_bundle_report(
        &mut result,
        request.config,
        context.output_dir,
        context.artifact_store,
        request.sample_rate,
    )?;
    Ok(result)
}

pub(super) fn optimize_room_candidate(
    request: roomeq_engine::EngineRequest<'_>,
    context: &super::types::WorkflowContext<'_>,
    observer: Option<Box<dyn PipelineObserver>>,
    frequency_samples: usize,
    recovery: Option<&crate::room_recovery::RoomRecoverySession>,
    finalization_diagnostic: Option<(
        super::types::FinalizationDiagnosticTrial,
        &dyn super::types::FinalizationDiagnosticSink,
    )>,
    replay: FrozenCandidateReplay<'_>,
) -> Result<RoomOptimizationResult> {
    let local_config = replay.search_config.clone();
    let mut result = optimize_room_impl_with_recovery_and_frequency_samples(
        &local_config,
        request.sample_rate,
        context.output_dir,
        request.probe_arrival_overrides,
        observer,
        context.artifact_store,
        RoomOptimizationRecovery {
            frequency_samples,
            recovery,
        },
    )?;
    if result.metadata.subwoofer_controllability.is_none() {
        result.metadata.subwoofer_controllability =
            compute_subwoofer_controllability_for_room(&local_config, frequency_samples);
    }
    maybe_apply_mimo_active_damping(
        &mut result,
        &local_config,
        request.sample_rate,
        context.output_dir,
        context.artifact_store,
    )?;
    // F4 graph boundary: compile relative advances to causal delays before
    // downstream replay, selection, and save. Amendment 4 enforces the
    // ordering structurally: the boundary always stamps the ledger (even a
    // zero-offset no-op), replay divergence fails closed here because the
    // pre-compile splice verdict would no longer cover the shipped graph,
    // and the final ledger refuses any negative delay that a later stage
    // might reintroduce. Compilation preserves inter-branch timing on
    // replayed stages, so replay evaluates the same acoustics the host
    // will realize everywhere the transfer condition holds.
    {
        let routes = result
            .metadata
            .bass_management
            .as_mut()
            .and_then(|bass| bass.routing_graph.as_mut())
            .map(|graph| &mut graph.routes);
        let compilation =
            crate::delay_compile::compile_graph_delays_causal(&mut result.channels, routes);
        if compilation.common_latency_ms > 0.0 {
            info!(
                "  Delay compilation: {} branches shifted by {:.3} ms common latency",
                compilation.branches, compilation.common_latency_ms
            );
        }
        if compilation.replay_diverged {
            return Err(AutoeqError::OptimizationFailed {
                message: format!(
                    "delay compilation diverged from pre-compile replay ({}); \
                     splice verdict does not cover the shipped graph",
                    compilation.advisories.join("; "),
                ),
            });
        }
        // Serialize the common offset the host must realize: every branch
        // total rose by this amount, preserving inter-branch timing. The
        // stamp is unconditional so the ledger distinguishes "compiled
        // clean" from "compile never ran". The native-result audit
        // independently verifies that the final graph carries no negative
        // delays.
        let mut compile_check = StageCheck::pass(
            "delay_compile:common_latency_ms",
            StageCheckKind::Structural,
        );
        compile_check.observed = Some(compilation.common_latency_ms);
        compile_check.diagnostic = Some(format!(
            "{} branches share {:.6} ms common latency after causal compilation",
            compilation.branches, compilation.common_latency_ms
        ));
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "delay_compile_causal".to_string(),
            status: if compilation.common_latency_ms > 0.0 || !compilation.advisories.is_empty() {
                StageStatus::Applied
            } else {
                StageStatus::Skipped
            },
            advisories: compilation.advisories,
            checks: vec![compile_check],
        });
    }
    super::room_optimization_result::record_peq_candidates(&mut result, request.config);
    let decision_processing = crate::final_ledger::processing_snapshot(&result)
        .map_err(|message| AutoeqError::OptimizationFailed { message })?;
    super::per_driver_fir::distribute_routed_firs(
        &mut result,
        request.config,
        context.output_dir.unwrap_or_else(|| Path::new(".")),
        context.artifact_store,
    )?;
    super::validation_scorecard::attach_validation_scorecard(
        &mut result,
        context.validation_measurements,
        request.sample_rate,
        roomeq_model::auto_tune::resolved_schroeder_hz(&request.config.optimizer),
        request.config.optimizer.processing_mode.clone(),
    )?;
    if let Some(diagnostic) = finalization_diagnostic {
        super::finalization::select_with_diagnostic_sink(
            &mut result,
            replay.captures,
            context.validation_measurements,
            request.config,
            request.sample_rate,
            context.output_dir.unwrap_or_else(|| Path::new(".")),
            context.artifact_store,
            Some(diagnostic),
        )?;
    } else {
        super::finalization::select(
            &mut result,
            replay.captures,
            context.validation_measurements,
            request.config,
            request.sample_rate,
            context.output_dir.unwrap_or_else(|| Path::new(".")),
            context.artifact_store,
        )?;
    }
    // Check the delivered controls against physical drive limits.
    super::finalization::verify_declared_physical_drive(
        &mut result,
        request.config,
        request.sample_rate,
        context.output_dir.unwrap_or_else(|| Path::new(".")),
    )?;
    result
        .metadata
        .stage_outcomes
        .push(replay.identity_receipt.clone());
    super::seat_replay::attach_configured_comparison(
        &mut result,
        replay.captures,
        context.validation_measurements,
        request.config,
        request.sample_rate,
        context.output_dir.unwrap_or_else(|| Path::new(".")),
    );
    result
        .metadata
        .stage_outcomes
        .push(replay.input_receipt.clone());
    crate::evidence_intake::attach_measurement_conditioning(&mut result, request.config)
        .map_err(|message| AutoeqError::OptimizationFailed { message })?;
    crate::evidence_intake::attach_optimizer_conditioning(&mut result)
        .map_err(|message| AutoeqError::OptimizationFailed { message })?;
    crate::final_ledger::finalize_result_ledger(
        &mut result,
        &decision_processing,
        request.sample_rate,
    )
    .map_err(|message| AutoeqError::OptimizationFailed { message })?;
    Ok(result)
}

pub(super) fn optimize_room_impl_with_recovery_and_frequency_samples(
    config: &RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    observer: Option<Box<dyn PipelineObserver>>,
    store: &dyn crate::artifacts::ArtifactStore,
    recovery: RoomOptimizationRecovery<'_>,
) -> Result<RoomOptimizationResult> {
    let RoomOptimizationRecovery {
        frequency_samples,
        recovery,
    } = recovery;
    let (observer_shared, config) =
        prepare_room_optimization_with_frequency_samples(config, observer, frequency_samples)?;
    validate_room_optimization_with_frequency_samples(
        &config,
        &observer_shared,
        frequency_samples,
    )?;
    let route = select_topology_route(&config, &observer_shared)?;
    if recovery.is_some() && route != TopologyRoute::Generic {
        return Err(AutoeqError::InvalidConfiguration {
            message: "exact recovery is available only for generic single-channel rooms".into(),
        });
    }
    let config = &config;

    let mut result = match route {
        TopologyRoute::Stereo2_0 | TopologyRoute::Stereo2_1 | TopologyRoute::HomeCinema => {
            let sys = config
                .system
                .as_ref()
                .ok_or_else(|| AutoeqError::InvalidConfiguration {
                    message: format!("topology route {route:?} requires system configuration"),
                })?;
            let workflow_result = execute_topology_workflow_with_probe_arrivals(
                config,
                sys,
                sample_rate,
                output_dir,
                probe_arrival_overrides,
                &observer_shared,
                route,
                frequency_samples,
            )?;
            assemble_workflow_result_with_frequency_samples(
                workflow_result,
                config,
                sys,
                sample_rate,
                output_dir,
                probe_arrival_overrides,
                &observer_shared,
                store,
                frequency_samples,
            )?
        }
        TopologyRoute::Generic => {
            emit_pipeline_event(
                &observer_shared,
                PipelineEvent::completed(
                    PipelineStepId::TopologyRouteSelection,
                    "Selected generic channel optimization",
                ),
            )?;
            let (generic, total_speakers) =
                execute_generic_channels_with_recovery_and_frequency_samples(
                    config,
                    sample_rate,
                    output_dir,
                    probe_arrival_overrides,
                    &observer_shared,
                    frequency_samples,
                    recovery,
                )?;
            assemble_generic_result_with_frequency_samples(
                generic,
                total_speakers,
                config,
                sample_rate,
                output_dir,
                &observer_shared,
                store,
                frequency_samples,
            )?
        }
    };

    if let Some(reports) = roomeq_engine::output::take_mixed_phase_reports(&mut result.channels) {
        result.metadata.mixed_phase_per_channel = Some(reports);
    }
    // Both assembly paths have completed final level alignment, CTC and
    // convolution binding. Assess that serialized graph, not optimizer caches.
    // The separately configured correction acceptance policy remains unchanged.
    let electrical = crate::electrical_headroom::final_graph_unit_peak_stage(
        &result.to_dsp_chain_output(),
        sample_rate,
        output_dir.unwrap_or(Path::new(".")),
    );
    result.metadata.stage_outcomes.push(electrical);

    emit_pipeline_event(
        &observer_shared,
        PipelineEvent::started(
            PipelineStepId::SanityCheck,
            "Checking final optimization result",
        )
        .with_overall_progress(1.0),
    )?;
    sanity_check_result(&result)?;
    emit_pipeline_event(
        &observer_shared,
        PipelineEvent::completed(
            PipelineStepId::SanityCheck,
            "Final optimization result checked",
        )
        .with_overall_progress(1.0),
    )?;
    Ok(result)
}

/// Optimize a single speaker (simple or group)
///
/// # Arguments
/// * `channel_name` - Name of the channel
/// * `speaker_config` - Speaker configuration
/// * `optimizer_config` - Optimizer parameters
/// * `target_curve` - Optional target curve configuration
/// * `sample_rate` - Sample rate for filter design
/// * `callback` - Optional per-iteration optimizer progress callback
///
/// # Returns
/// * `SpeakerOptimizationResult` containing DSP chain and optimization results
pub fn optimize_speaker(
    channel_name: &str,
    speaker_config: &SpeakerConfig,
    optimizer_config: &OptimizerConfig,
    target_curve: Option<&TargetCurveConfig>,
    sample_rate: f64,
    callback: Option<SpeakerOptimizationCallback>,
) -> Result<SpeakerOptimizationResult> {
    let optimizer_config = optimizer_config.clone();

    // Create a minimal RoomConfig for internal processing
    let room_config = RoomConfig {
        version: roomeq_model::default_config_version(),
        system: None,
        speakers: HashMap::new(),
        crossovers: None,
        target_curve: target_curve.cloned(),
        optimizer: optimizer_config,
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
        provenance: Default::default(),
    };
    let max_iterations = generic_channel_progress_iterations(&room_config);
    let channel_for_progress = channel_name.to_string();
    let eq_callback: Option<roomeq_engine::OptimProgressCallback> = callback.map(|mut callback| {
        Box::new(move |iteration, loss, epa_preference| {
            let action = callback(&RoomOptimizationProgress {
                current_speaker: channel_for_progress.clone(),
                speaker_index: 0,
                total_speakers: 1,
                iteration,
                max_iterations,
                loss,
                overall_progress: if max_iterations > 0 {
                    (iteration as f64 / max_iterations as f64).min(1.0)
                } else {
                    0.0
                },
                message: None,
                epa_preference,
                step_id: None,
                step_status: None,
            });
            match action {
                CallbackAction::Continue => roomeq_engine::CallbackAction::Continue,
                CallbackAction::Stop => roomeq_engine::CallbackAction::Stop,
            }
        }) as roomeq_engine::OptimProgressCallback
    });

    let (
        chain,
        pre_score,
        post_score,
        initial_curve,
        final_curve,
        biquads,
        _mean_spl,
        _arrival_time_ms,
        fir_coeffs,
        optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        measurement_conditioning,
        // Multi-segment authorization is enforced in-engine; the per-segment
        // report is visible at the single-channel boundary and is not
        // re-published down this chain.
        _segment_support,
    ) = process_speaker_internal(
        channel_name,
        speaker_config,
        &room_config,
        sample_rate,
        None,
        eq_callback,
        None, // no shared mean for standalone single-channel optimization
        None, // no probe_arrival_overrides on the standalone path
        crate::DEFAULT_FREQUENCY_SAMPLES,
        None,
    )?;

    Ok(SpeakerOptimizationResult {
        chain,
        pre_score,
        post_score,
        initial_curve,
        final_curve,
        biquads,
        fir_coeffs,
        optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        measurement_conditioning,
    })
}

fn compute_subwoofer_controllability_for_room(
    config: &RoomConfig,
    frequency_samples: usize,
) -> Option<roomeq_model::SubControllabilityReport> {
    use roomeq_engine::multisub::controllability::{
        DEFAULT_COLLINEAR_CONDITION_RATIO_THRESHOLD, DEFAULT_CONTROLLABILITY_BAND_HZ,
        analyze_subwoofer_controllability,
    };

    // 1. Explicit `SpeakerConfig::MultiSub` group in `config.speakers`
    let mut candidate_group: Option<roomeq_model::MultiSubGroup> =
        config.speakers.values().find_map(|speaker| match speaker {
            SpeakerConfig::MultiSub(group) if group.subwoofers.len() >= 2 => Some(group.clone()),
            _ => None,
        });

    // 2. System v3 `system.subwoofers` with >= 2 physical subwoofer outputs
    if candidate_group.is_none()
        && let Some(sub_sys) = config
            .system
            .as_ref()
            .and_then(|sys| sys.subwoofers.as_ref())
        && sub_sys.outputs.len() >= 2
    {
        let sources: Vec<roomeq_model::MeasurementSource> = sub_sys
            .outputs
            .iter()
            .filter_map(|out| match config.speakers.get(&out.speaker)? {
                SpeakerConfig::Single(src) => Some(src.clone()),
                _ => None,
            })
            .collect();
        if sources.len() >= 2 {
            candidate_group = Some(roomeq_model::MultiSubGroup {
                name: "subwoofers".to_string(),
                speaker_name: None,
                subwoofers: sources,
                allpass_optimization: false,
                joint_optimization: false,
            });
        }
    }

    let group = candidate_group?;
    let seats = crate::group_measurements::load_multisub_seat_measurements_with_frequency_samples(
        &group,
        frequency_samples,
    )
    .ok()??;
    if seats.len() < 2 || seats.first()?.len() < 2 {
        return None;
    }

    // Align onto shared grid if individual sub sweeps used slightly different grids.
    let ref_freq = seats[0][0].freq.clone();
    let aligned: Vec<Vec<roomeq_model::Curve>> = seats
        .into_iter()
        .map(|sub_seats| {
            sub_seats
                .into_iter()
                .map(|curve| {
                    if roomeq_engine::analysis::frequency_grid::same_frequency_grid(
                        &ref_freq,
                        &curve.freq,
                    ) {
                        curve
                    } else {
                        autoeq_measurements::read::interpolate_log_space(&ref_freq, &curve)
                    }
                })
                .collect()
        })
        .collect();

    analyze_subwoofer_controllability(
        &aligned,
        DEFAULT_CONTROLLABILITY_BAND_HZ,
        DEFAULT_COLLINEAR_CONDITION_RATIO_THRESHOLD,
    )
}

fn maybe_apply_mimo_active_damping(
    result: &mut RoomOptimizationResult,
    config: &roomeq_model::RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    artifact_store: &dyn crate::artifacts::ArtifactStore,
) -> Result<()> {
    let Some(mimo_cfg) = config
        .optimizer
        .mimo_active_damping
        .as_ref()
        .filter(|cfg| cfg.enabled)
    else {
        return Ok(());
    };

    // Collect channels carrying native measured room impulse responses and shared clock identity.
    let mut channel_names: Vec<String> = result.channels.keys().cloned().collect();
    channel_names.sort();

    let mut sources = Vec::new();
    let mut seat0_rirs = Vec::new();
    for ch_name in &channel_names {
        let chain = &result.channels[ch_name];
        let Some(ref pre_ir) = chain.pre_ir else {
            continue;
        };
        if pre_ir.amplitude.is_empty() {
            continue;
        }
        let timing_ref = config
            .speakers
            .get(ch_name)
            .and_then(|spk| match spk {
                roomeq_model::SpeakerConfig::Single(src) => {
                    src.provenance().timing_reference_id.clone()
                }
                _ => None,
            })
            .or_else(|| {
                chain
                    .drivers
                    .as_ref()
                    .and_then(|d| d.first())
                    .and_then(|d| d.measured_acoustics.as_ref())
                    .and_then(|m| m.timing_reference_id.clone())
            });
        let lower = ch_name.to_ascii_lowercase();
        let is_sub = lower.starts_with("sub") || lower == "lfe";
        sources.push(roomeq_engine::mimo_damping::MimoSourceSpec {
            name: ch_name.clone(),
            is_primary_input: !is_sub,
            f3_hz: Some(if is_sub { 20.0 } else { 35.0 }),
            thd_db: None,
            timing_reference_id: timing_ref,
        });
        seat0_rirs.push(
            pre_ir
                .amplitude
                .iter()
                .map(|&v| f64::from(v))
                .collect::<Vec<f64>>(),
        );
    }

    if sources.len() < 2 {
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "mimo_active_damping".to_string(),
            status: StageStatus::Skipped,
            advisories: vec![
                "MIMO active room damping requires >= 2 channels with measured room impulse responses".to_string(),
            ],
            checks: Vec::new(),
        });
        return Ok(());
    }

    let matrix = roomeq_engine::mimo_damping::MimoSeatRirMatrix {
        sample_rate_hz: sample_rate,
        sources,
        training_rirs: vec![seat0_rirs],
        validation_rirs: Vec::new(),
    };
    let synthesis =
        match roomeq_engine::mimo_damping::synthesize_mimo_active_damping(&matrix, mimo_cfg) {
            Ok(s) => s,
            Err(err) => {
                result.metadata.stage_outcomes.push(StageOutcome {
                    stage: "mimo_active_damping".to_string(),
                    status: StageStatus::Skipped,
                    advisories: vec![err.to_string()],
                    checks: Vec::new(),
                });
                return Ok(());
            }
        };

    let base_dir = output_dir.unwrap_or_else(|| Path::new("."));
    artifact_store.create_dir_all(base_dir)?;
    for route in &synthesis.report.routes {
        if let Some(ref wav_name) = route.fir_wav_path {
            let wav_bytes = encode_mono_f32_wav_bytes(&route.fir_taps, sample_rate.round() as u32);
            artifact_store.write(&base_dir.join(wav_name), &wav_bytes)?;
        }
    }

    let mut check = StageCheck::pass(
        "mimo_active_damping:pre_ringing",
        StageCheckKind::Structural,
    );
    check.observed = Some(synthesis.report.variance_reduction_ratio);
    result.metadata.mimo_active_damping = Some(synthesis.report);
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "mimo_active_damping".to_string(),
        status: StageStatus::Applied,
        advisories: Vec::new(),
        checks: vec![check],
    });
    Ok(())
}

fn encode_mono_f32_wav_bytes(taps: &[f64], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (taps.len() * 4) as u32;
    let riff_size = 36_u32.saturating_add(data_bytes);
    let mut buf = Vec::with_capacity(44 + taps.len() * 4);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&3_u16.to_le_bytes()); // IEEE float32
    buf.extend_from_slice(&1_u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate.saturating_mul(4)).to_le_bytes());
    buf.extend_from_slice(&4_u16.to_le_bytes());
    buf.extend_from_slice(&32_u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &tap in taps {
        buf.extend_from_slice(&(tap as f32).to_le_bytes());
    }
    buf
}
