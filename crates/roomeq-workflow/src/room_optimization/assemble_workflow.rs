//! Post-topology workflow result assembly (timing, phase, mixed-phase, reports).

use super::apply::{
    apply_inter_channel_timbre_matching_stage,
    apply_topology_height_alignment_with_frequency_samples, apply_topology_phase_alignment,
};
use super::broadband::{
    broadband_matching_within_correction_band, broadband_shelves_supported_by_band,
    shared_alignment_fit_band,
};
use super::gd::*;
use super::helpers::is_subwoofer_channel;
use super::misc_mod::{
    create_time_alignment_plugin, group_delay_budget_ms,
    phase_arrivals_for_channels_with_frequency_samples, record_missing_fir_reversions,
    share_main_target_curves, should_run_standalone_phase_correction,
};
use super::phase::*;
use super::prepare::{prepare_cumulative_correction, prepare_final_channel_level_alignment};
use super::reports::*;
use super::room_optimization_progress::{
    RoomOptimizationProgress, SharedPipelineObserver, emit_pipeline_event, send_progress,
};
use super::room_optimization_result::{RoomOptimizationResult, apply_ctc_if_enabled};
use crate::chain_realization::total_chain_delay_ms;
use log::{debug, info, warn};
use roomeq_engine::{PipelineEvent, PipelineStepId, PipelineStepStatus, output};
use roomeq_model::{
    AutoeqError, Curve, ProcessingMode, Result, RoomConfig, StageOutcome, StageStatus,
    SystemConfig, SystemModel,
};
use std::collections::HashMap;
use std::path::Path;

#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_workflow_result_with_frequency_samples(
    mut result: RoomOptimizationResult,
    config: &RoomConfig,
    sys: &SystemConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    observer_shared: &SharedPipelineObserver,
    store: &dyn crate::artifacts::ArtifactStore,
    frequency_samples: usize,
) -> Result<RoomOptimizationResult> {
    let workflow_name = match sys.model {
        SystemModel::Stereo => {
            if sys.subwoofers.is_some() {
                "Stereo 2.1"
            } else {
                "Stereo 2.0"
            }
        }
        SystemModel::HomeCinema => "Home Cinema",
        SystemModel::Custom => "Custom",
    };
    let mut workflow_refresh_needed = false;
    let channel_arrivals = phase_arrivals_for_channels_with_frequency_samples(
        config,
        &result.channel_results,
        probe_arrival_overrides,
        frequency_samples,
    );

    // Probe arrivals are explicit measurement metadata and must respect the
    // normal delay policy. Phase-derived arrivals are the topology equivalent
    // of generic-route auto IR sync and may insert alignment delays.
    let phase_ir_sync = probe_arrival_overrides.is_none();
    if (config.optimizer.allow_delay() || phase_ir_sync) && channel_arrivals.len() > 1 {
        let alignment_delays =
            roomeq_engine::analysis::time_align::calculate_alignment_delays(&channel_arrivals);
        for (channel_name, delay_ms) in &alignment_delays {
            let applied = if *delay_ms > 0.01
                && let Some(chain) = result.channels.get_mut(channel_name)
            {
                chain
                    .plugins
                    .insert(0, create_time_alignment_plugin(config, *delay_ms));
                true
            } else {
                false
            };
            if applied {
                sync_reported_phase_adjustment(
                    channel_name,
                    &mut result.channel_results,
                    &mut result.channels,
                    *delay_ms,
                    false,
                    sample_rate,
                );
                workflow_refresh_needed = true;
            }
        }
    }

    // Topology executors own crossover/routing, but sub-main phase alignment
    // remains a final-channel operation. Run the same optimizer used by the
    // generic route after their chains have been assembled.
    if !should_run_standalone_phase_correction(config)
        && apply_topology_phase_alignment(
            config,
            &mut result.channel_results,
            &mut result.channels,
            observer_shared,
            sample_rate,
        )?
    {
        workflow_refresh_needed = true;
    }

    // Send post-workflow summary
    let summary: Vec<String> = result
        .channel_results
        .iter()
        .map(|(name, ch)| format!("  {}: {:.4} -> {:.4}", name, ch.pre_score, ch.post_score))
        .collect();
    send_progress(
        observer_shared,
        PipelineStepId::TopologyWorkflowExecution,
        PipelineStepStatus::Completed,
        &RoomOptimizationProgress {
            current_speaker: String::new(),
            speaker_index: result.channel_results.len(),
            total_speakers: result.channel_results.len(),
            iteration: 0,
            max_iterations: 0,
            loss: result.combined_post_score,
            overall_progress: 0.90,
            message: Some(format!(
                "{} workflow complete:\n{}",
                workflow_name,
                summary.join("\n")
            )),
            epa_preference: None,
            step_id: None,
            step_status: None,
        },
    )?;
    // Workflows only do IIR. If FIR/Hybrid mode is requested, post-generate
    // full FIR coefficients for each channel.
    if matches!(
        config.optimizer.processing_mode,
        ProcessingMode::PhaseLinear | ProcessingMode::Hybrid
    ) {
        send_progress(
            observer_shared,
            PipelineStepId::FirGeneration,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: "FIR generation".to_string(),
                speaker_index: 0,
                total_speakers: result.channel_results.len(),
                iteration: 0,
                max_iterations: 0,
                loss: 0.0,
                overall_progress: 0.95,
                message: Some("Generating FIR coefficients...".to_string()),
                epa_preference: None,
                step_id: None,
                step_status: None,
            },
        )?;
        let out_dir = output_dir.unwrap_or(Path::new("."));
        let names: Vec<String> = result.channel_results.keys().cloned().collect();
        for name in names {
            let chain_has_correction = result.channels.get(&name).is_some_and(|chain| {
                chain
                    .plugins
                    .iter()
                    .any(|plugin| matches!(plugin.plugin_type.as_str(), "eq" | "convolution"))
            });
            let chain_has_fir = result.channels.get(&name).is_some_and(|chain| {
                chain
                    .plugins
                    .iter()
                    .any(|plugin| plugin.plugin_type == "convolution")
            });
            let generated = if let Some(ch) = result.channel_results.get_mut(&name) {
                if !should_post_generate_fir(
                    config.optimizer.processing_mode.clone(),
                    ch.fir_coeffs.is_some(),
                    chain_has_correction,
                    chain_has_fir,
                ) {
                    None
                } else {
                    let generated = post_generate_fir(
                        &name,
                        &ch.initial_curve,
                        &ch.final_curve,
                        &config.optimizer,
                        config.target_curve.as_ref(),
                        sample_rate,
                        Some(out_dir),
                        result.channels.get(&name),
                    ).ok_or_else(|| AutoeqError::OptimizationFailed {
                        message: format!("required post-workflow FIR generation or sidecar write failed for '{name}' in {}", out_dir.display()),
                    })?;
                    ch.fir_coeffs = Some(generated.coeffs.clone());
                    Some(generated)
                }
            } else {
                None
            };

            let Some(generated) = generated else {
                continue;
            };

            if let Some(chain) = result.channels.get_mut(&name) {
                chain
                    .plugins
                    .push(generated.convolution_plugin(&config.optimizer, sample_rate));
            }
            sync_reported_fir_adjustment(
                &name,
                &mut result.channel_results,
                &mut result.channels,
                &generated.coeffs,
                sample_rate,
            );
            workflow_refresh_needed = true;
        }
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(PipelineStepId::FirGeneration, "FIR coefficients generated")
                .with_overall_progress(0.95),
        )?;
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(PipelineStepId::FirGeneration, "FIR generation not needed")
                .with_overall_progress(0.95),
        )?;
    }
    // MixedPhase: post-generate short excess-phase FIR for each channel
    // and add convolution plugin to the DSP chain.
    if config.optimizer.processing_mode == ProcessingMode::MixedPhase {
        send_progress(
            observer_shared,
            PipelineStepId::MixedPhaseFirGeneration,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: "Mixed-phase FIR".to_string(),
                speaker_index: 0,
                total_speakers: result.channel_results.len(),
                iteration: 0,
                max_iterations: 0,
                loss: 0.0,
                overall_progress: 0.95,
                message: Some("Generating mixed-phase FIR...".to_string()),
                epa_preference: None,
                step_id: None,
                step_status: None,
            },
        )?;
        let out_dir = output_dir.unwrap_or(Path::new("."));
        let names: Vec<String> = result.channel_results.keys().cloned().collect();
        for name in names {
            let chain_has_fir = result.channels.get(&name).is_some_and(|chain| {
                chain
                    .plugins
                    .iter()
                    .any(|plugin| plugin.plugin_type == "convolution")
            });
            let generated = if let Some(ch) = result.channel_results.get_mut(&name) {
                if ch.fir_coeffs.is_some() || chain_has_fir {
                    None
                } else {
                    let generated = match post_generate_mixed_phase_fir(
                        &name,
                        &ch.initial_curve,
                        &config.optimizer,
                        sample_rate,
                        Some(out_dir),
                    ) {
                        Ok(generated) => generated,
                        Err(MixedPhasePostError::Artifact(message)) => {
                            return Err(AutoeqError::OptimizationFailed { message });
                        }
                        Err(MixedPhasePostError::Candidate(error)) => {
                            warn!(
                                "Mixed-phase FIR candidate rejected for '{}': {}",
                                name, error
                            );
                            None
                        }
                    };
                    if let Some(generated) = &generated {
                        ch.fir_coeffs = Some(generated.coeffs.clone());
                    }
                    generated
                }
            } else {
                None
            };

            let Some(generated) = generated else {
                continue;
            };

            if let Some(chain) = result.channels.get_mut(&name) {
                chain.plugins.push(
                    if let Some(report) = generated.mixed_phase_report.as_ref() {
                        roomeq_engine::output::create_mixed_phase_convolution_plugin(
                            &generated.filename,
                            report,
                        )
                    } else {
                        roomeq_engine::output::create_convolution_plugin(&generated.filename)
                    },
                );
            }
            sync_reported_fir_adjustment(
                &name,
                &mut result.channel_results,
                &mut result.channels,
                &generated.coeffs,
                sample_rate,
            );
            workflow_refresh_needed = true;
        }
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(
                PipelineStepId::MixedPhaseFirGeneration,
                "Mixed-phase FIR generated",
            )
            .with_overall_progress(0.955),
        )?;
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::MixedPhaseFirGeneration,
                "Mixed-phase FIR not needed",
            )
            .with_overall_progress(0.955),
        )?;
    }
    // Standalone phase correction (rePhase-style)
    if should_run_standalone_phase_correction(config) {
        send_progress(
            observer_shared,
            PipelineStepId::PhaseCorrection,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: "Phase correction".to_string(),
                speaker_index: 0,
                total_speakers: result.channel_results.len(),
                iteration: 0,
                max_iterations: 0,
                loss: 0.0,
                overall_progress: 0.96,
                message: Some("Phase correction...".to_string()),
                epa_preference: None,
                step_id: None,
                step_status: None,
            },
        )?;
    }
    // Evidence intake runs on every pipeline pass: per-channel operation
    // boundaries are evaluated from declared provenance and attached to the
    // result whether or not phase correction is enabled.
    let mut phase_names: Vec<String> = result.channel_results.keys().cloned().collect();
    // Canonical order: HashMap iteration is per-process random; sort so
    // `operation_gates` (and hashes over it) are deterministic across runs.
    phase_names.sort();
    let gate_inputs: Vec<crate::evidence_intake::ChannelGateInput<'_>> = phase_names
        .iter()
        .filter_map(|name| {
            result.channel_results.get(name).map(|ch| {
                let source = crate::evidence_intake::resolve_channel_source(config, name);
                crate::evidence_intake::ChannelGateInput {
                    channel: name,
                    source,
                    freq_hz: ch.initial_curve.freq.as_slice().unwrap_or(&[]),
                    has_phase_data: ch
                        .initial_curve
                        .phase
                        .as_ref()
                        .is_some_and(|p| !p.is_empty()),
                }
            })
        })
        .collect();
    let phase_gates = crate::evidence_intake::gate_all_channels(&gate_inputs, None);
    result.metadata.operation_gates = Some(phase_gates.clone());
    if should_run_standalone_phase_correction(config)
        && let Some(ref pc_config) = config.optimizer.phase_correction
    {
        let out_dir = output_dir.unwrap_or(Path::new("."));
        for name in &phase_names {
            if let Some(ch) = result.channel_results.get_mut(name)
                && let Some(chain) = result.channels.get_mut(name)
            {
                let gate = phase_gates.iter().find(|gate| gate.channel == *name);
                let before_plugins = chain.plugins.len();
                if let Some(gate) = gate {
                    let refusals = apply_phase_correction(
                        name,
                        ch,
                        chain,
                        pc_config,
                        sample_rate,
                        Some(out_dir),
                        gate,
                        config.optimizer.target_response.as_ref(),
                        config
                            .optimizer
                            .schroeder_split
                            .as_ref()
                            .filter(|split| split.enabled)
                            .map(|split| split.schroeder_freq),
                    );
                    result.metadata.provisional_decisions.extend(refusals);
                }
                workflow_refresh_needed |= chain.plugins.len() != before_plugins;
            }
        }
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(PipelineStepId::PhaseCorrection, "Phase correction complete")
                .with_overall_progress(0.96),
        )?;
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::PhaseCorrection,
                "Phase correction not enabled",
            )
            .with_overall_progress(0.96),
        )?;
    }

    if should_run_standalone_phase_correction(config)
        && apply_topology_phase_alignment(
            config,
            &mut result.channel_results,
            &mut result.channels,
            observer_shared,
            sample_rate,
        )?
    {
        workflow_refresh_needed = true;
    }

    if config
        .optimizer
        .inter_channel_timbre_matching
        .as_ref()
        .is_some_and(|config| config.enabled)
    {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::started(
                PipelineStepId::InterChannelTimbreMatching,
                "Running inter-channel timbre matching",
            )
            .with_overall_progress(0.962),
        )?;
        if let Some(stage_outcome) = apply_inter_channel_timbre_matching_stage(
            config,
            sample_rate,
            &result.deployed_source_curves,
            &mut result.channel_results,
            &mut result.channels,
        ) {
            workflow_refresh_needed |= matches!(
                stage_outcome.status,
                StageStatus::Applied | StageStatus::Degraded
            );
            let event = match stage_outcome.status {
                StageStatus::Applied | StageStatus::Degraded => PipelineEvent::completed(
                    PipelineStepId::InterChannelTimbreMatching,
                    format!("Inter-channel timbre matching: {:?}", stage_outcome.status),
                ),
                StageStatus::Skipped | StageStatus::Failed => PipelineEvent::skipped(
                    PipelineStepId::InterChannelTimbreMatching,
                    format!(
                        "Inter-channel timbre matching: {:?} ({})",
                        stage_outcome.status,
                        stage_outcome.advisories.join(", ")
                    ),
                ),
            };
            emit_pipeline_event(observer_shared, event.with_overall_progress(0.962))?;
            result.metadata.stage_outcomes.push(stage_outcome);
        }
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::InterChannelTimbreMatching,
                "Inter-channel timbre matching not enabled",
            )
            .with_overall_progress(0.962),
        )?;
    }

    // Topology workflows return a pre-assembled result and therefore do not
    // pass through `assemble_generic_result`, where height alignment
    // historically lived. Apply the same feature before GD optimization so
    // home-cinema configurations do not silently ignore it.
    if let Some(height_config) = config
        .optimizer
        .height_channel_alignment
        .as_ref()
        .filter(|height| height.enabled)
    {
        let stage_outcome = apply_topology_height_alignment_with_frequency_samples(
            &mut result,
            height_config,
            config,
            probe_arrival_overrides,
            sample_rate,
            frequency_samples,
        );
        let event = match stage_outcome.status {
            StageStatus::Applied | StageStatus::Degraded => PipelineEvent::completed(
                PipelineStepId::HeightChannelAlignment,
                format!("Height-channel alignment: {:?}", stage_outcome.status),
            ),
            StageStatus::Skipped | StageStatus::Failed => PipelineEvent::skipped(
                PipelineStepId::HeightChannelAlignment,
                format!(
                    "Height-channel alignment: {:?} ({})",
                    stage_outcome.status,
                    stage_outcome.advisories.join(", ")
                ),
            ),
        };
        emit_pipeline_event(observer_shared, event.with_overall_progress(0.964))?;
        result.metadata.stage_outcomes.push(stage_outcome);
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::HeightChannelAlignment,
                "Height-channel alignment not enabled",
            )
            .with_overall_progress(0.964),
        )?;
    }

    result.metadata.timing_diagnostics =
        build_timing_diagnostics(config, &channel_arrivals, &result.channels);
    emit_pipeline_event(
        observer_shared,
        PipelineEvent::started(
            PipelineStepId::GroupDelayOptimization,
            "Running GD optimization",
        )
        .with_overall_progress(0.965),
    )?;
    // Heartbeat: GD optimization can take several seconds on
    // wide configurations. Without this InProgress event the
    // UI stays on "Running GD optimization" Started state for
    // the whole duration which reads as a hang.
    emit_pipeline_event(
        observer_shared,
        PipelineEvent::new(
            PipelineStepId::GroupDelayOptimization,
            PipelineStepStatus::InProgress,
        )
        .with_message(
            if config.optimizer.processing_mode == ProcessingMode::PhaseLinear {
                "Phase-linear FIR group-delay optimization..."
            } else {
                "Group-delay optimization..."
            },
        )
        .with_overall_progress(0.965),
    )?;
    let workflow_group_delay_summary =
        if config.optimizer.processing_mode == ProcessingMode::PhaseLinear {
            try_run_phase_linear_fir_gd(
                config,
                &mut result.channel_results,
                &mut result.channels,
                sample_rate,
                output_dir,
            )
        } else {
            try_run_gd_opt_with_frequency_samples(
                config,
                &mut result.channel_results,
                &mut result.channels,
                sample_rate,
                frequency_samples,
            )
        };
    if let Some(summary) = workflow_group_delay_summary {
        workflow_refresh_needed |= summary.applied;
        result.metadata.group_delay = Some(summary);
    }
    emit_pipeline_event(
        observer_shared,
        PipelineEvent::completed(
            PipelineStepId::GroupDelayOptimization,
            "GD optimization complete",
        )
        .with_overall_progress(0.965),
    )?;

    // Compute IR waveforms for the workflow result
    send_progress(
        observer_shared,
        PipelineStepId::ImpulseResponseComputation,
        PipelineStepStatus::Started,
        &RoomOptimizationProgress {
            current_speaker: "IR computation".to_string(),
            speaker_index: 0,
            total_speakers: result.channel_results.len(),
            iteration: 0,
            max_iterations: 0,
            loss: 0.0,
            overall_progress: 0.97,
            message: Some("Computing impulse responses...".to_string()),
            epa_preference: None,
            step_id: None,
            step_status: None,
        },
    )?;
    let ir_total = result.channel_results.len();
    let ir_names: Vec<String> = result.channel_results.keys().cloned().collect();
    for (ir_index, channel_name) in ir_names.iter().enumerate() {
        // Per-channel heartbeat: long IR convolutions can run
        // for hundreds of milliseconds each, so users see one
        // chip moving instead of a single "Started" stuck for
        // the whole loop.
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::new(
                PipelineStepId::ImpulseResponseComputation,
                PipelineStepStatus::InProgress,
            )
            .with_channel(channel_name.clone())
            .with_channels(ir_index, ir_total)
            .with_message(format!("Computing impulse response for {channel_name}"))
            .with_overall_progress(0.97),
        )?;
        let ch_result = match result.channel_results.get(channel_name) {
            Some(ch) => ch,
            None => continue,
        };
        let delay_ms = result
            .channels
            .get(channel_name)
            .map(total_chain_delay_ms)
            .unwrap_or(0.0);
        let initial_curve = ch_result.initial_curve.clone();
        let biquads = ch_result.biquads.clone();
        let fir_coeffs = ch_result.fir_coeffs.clone();
        if let Some((pre_ir, post_ir)) =
            roomeq_engine::analysis::ir_waveform::compute_channel_ir_waveforms(
                &initial_curve,
                &biquads,
                fir_coeffs.as_deref(),
                delay_ms,
                sample_rate,
            )
            && let Some(chain) = result.channels.get_mut(channel_name)
        {
            chain.pre_ir = Some(pre_ir);
            chain.post_ir = Some(post_ir);
        }
    }
    emit_pipeline_event(
        observer_shared,
        PipelineEvent::completed(
            PipelineStepId::ImpulseResponseComputation,
            "Impulse responses computed",
        )
        .with_overall_progress(0.97),
    )?;

    // Compute inter-channel deviation and optionally correct it
    if result.channel_results.len() > 1 {
        send_progress(
            observer_shared,
            PipelineStepId::ChannelMatching,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: "Channel matching".to_string(),
                speaker_index: 0,
                total_speakers: result.channel_results.len(),
                iteration: 0,
                max_iterations: 0,
                loss: 0.0,
                overall_progress: 0.98,
                message: Some("Channel matching analysis...".to_string()),
                epa_preference: None,
                step_id: None,
                step_status: None,
            },
        )?;
        let plugin_count_before_icd: usize = result
            .channels
            .values()
            .map(|chain| chain.plugins.len())
            .sum();
        compute_and_correct_icd(&mut result, config, sample_rate);
        let plugin_count_after_icd: usize = result
            .channels
            .values()
            .map(|chain| chain.plugins.len())
            .sum();
        workflow_refresh_needed |= plugin_count_after_icd != plugin_count_before_icd;
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(PipelineStepId::ChannelMatching, "Channel matching complete")
                .with_overall_progress(0.98),
        )?;
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::ChannelMatching,
                "Channel matching not needed",
            )
            .with_overall_progress(0.98),
        )?;
    }
    // The runtime acceptance gate reads FIR temporal-masking evidence; stages
    // that add FIR taps late (e.g. redirected bass) must have that evidence
    // computed before the gate runs, not only in the post-gate refresh.
    let sidecar_dir = output_dir.unwrap_or(Path::new("."));
    refresh_temporal_ir_evidence(&mut result, config, sample_rate, sidecar_dir);
    prepare_cumulative_correction(
        &mut result,
        sample_rate,
        config.optimizer.smooth_n,
        (config.optimizer.min_freq, config.optimizer.max_freq),
        sidecar_dir,
        config.optimizer.processing_mode.clone(),
        group_delay_budget_ms(config),
    )?;
    record_missing_fir_reversions(
        &mut result,
        config.optimizer.processing_mode.clone(),
        config.optimizer.fir.is_some(),
    );
    let level_alignment =
        prepare_final_channel_level_alignment(&mut result, config, sample_rate, sidecar_dir);
    workflow_refresh_needed |= level_alignment.status == StageStatus::Applied;
    result.metadata.stage_outcomes.push(level_alignment);
    // Finals now share the aligned level basis; publish the one room target
    // on that same basis instead of each channel's design-time anchor.
    share_main_target_curves(&mut result, config);

    emit_pipeline_event(
        observer_shared,
        PipelineEvent::started(PipelineStepId::MetadataRefresh, "Refreshing reports")
            .with_overall_progress(0.99),
    )?;
    if workflow_refresh_needed {
        log::debug!("Refreshing reports after workflow DSP mutations");
        refresh_final_reports(&mut result, config, sample_rate, sidecar_dir);
    } else {
        refresh_direct_early_late_reports(&mut result, config);
        refresh_perceptual_policy_reports(&mut result, config);
    }
    update_perceptual_metrics(&mut result.metadata, Some(&result.channels), Some(config));
    apply_ctc_if_enabled(&mut result, config, sample_rate, output_dir)?;
    crate::export::bind_final_convolution_artifacts(&mut result, sidecar_dir, store, sample_rate)?;
    emit_pipeline_event(
        observer_shared,
        PipelineEvent::completed(PipelineStepId::MetadataRefresh, "Reports refreshed")
            .with_overall_progress(0.99),
    )?;

    Ok(result)
}
