use super::helpers::generic_channel_progress_iterations;
use super::room_optimization_progress::RoomOptimizationProgress;
use super::room_optimization_progress::SharedPipelineObserver;
use super::room_optimization_progress::send_progress;
use super::types::MixedModeResult;
use super::types::SpeakerProcessResult;
use crate::channel::process_single_channel_with_frequency_samples;
use crate::group_processing::{
    process_cardioid_with_callback_and_frequency_samples,
    process_dba_with_callback_and_frequency_samples,
    process_multisub_group_with_callback_and_frequency_samples,
    process_speaker_group_with_callback_and_frequency_samples,
    process_speaker_topology_with_callback_and_frequency_samples,
};
use log::info;
use roomeq_engine::group_processing::GroupProcessingResult;
use roomeq_engine::pipeline::{PipelineStepId, PipelineStepStatus};
use roomeq_model::Result;
use roomeq_model::{RoomConfig, SpeakerConfig};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

fn with_empty_veto(result: Result<GroupProcessingResult>) -> Result<MixedModeResult> {
    result.map(
        |(
            chain,
            pre_score,
            post_score,
            initial_curve,
            final_curve,
            biquads,
            mean_spl,
            arrival_time_ms,
            fir_coeffs,
            optimizer_evidence,
        )| {
            (
                chain,
                pre_score,
                post_score,
                initial_curve,
                final_curve,
                biquads,
                mean_spl,
                arrival_time_ms,
                fir_coeffs,
                optimizer_evidence,
                Vec::new(),
                None,
                None,
                // Group processing has no per-channel segment report; the
                // engine still enforces single-band behavior unchanged.
                None,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn process_generic_channels(
    channels_to_process: Vec<(String, SpeakerConfig)>,
    config: &RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    shared_mean_spl: Option<f64>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    observer_shared: &SharedPipelineObserver,
    frequency_samples: usize,
    recovery: Option<&crate::room_recovery::RoomRecoverySession>,
) -> Result<Vec<SpeakerProcessResult>> {
    let total_speakers = channels_to_process.len();

    send_progress(
        observer_shared,
        PipelineStepId::GenericChannelOptimization,
        PipelineStepStatus::Started,
        &RoomOptimizationProgress {
            current_speaker: String::new(),
            speaker_index: 0,
            total_speakers,
            iteration: 0,
            max_iterations: 0,
            loss: 0.0,
            overall_progress: 0.0,
            message: Some(format!(
                "Starting optimization for {} channels",
                total_speakers
            )),
            epa_preference: None,
            step_id: None,
            step_status: None,
        },
    )?;

    // Compute actual DE generation budget for accurate progress display.
    // The DE callback reports generation numbers, not function evals.
    // Formula mirrors optim_de::derive_de_budget.
    let max_iterations = generic_channel_progress_iterations(config);

    // For a single-channel RME ADI-2 run, dual_eq is inapplicable so allow
    // the full 7-band (5 PEQ + Bass/Treble) profile when use_bass_treble is enabled.
    let mut mono_adi2_config;
    let effective_config = if total_speakers == 1
        && config
            .optimizer
            .hardware_target
            .as_ref()
            .and_then(roomeq_model::HardwareTargetConfig::adi2_settings)
            == Some((true, true))
    {
        mono_adi2_config = config.clone();
        mono_adi2_config.optimizer.hardware_target = mono_adi2_config
            .optimizer
            .hardware_target
            .as_ref()
            .map(|t| t.with_adi2_dual_eq(false));
        &mono_adi2_config
    } else {
        config
    };

    use rayon::prelude::*;
    let results: Vec<SpeakerProcessResult> = channels_to_process
        .into_par_iter()
        .enumerate()
        .map(|(speaker_idx, (channel_name, speaker_config))| {
            info!("Processing channel: {}", channel_name);

            send_progress(
                observer_shared,
                PipelineStepId::GenericChannelOptimization,
                PipelineStepStatus::InProgress,
                &RoomOptimizationProgress {
                    current_speaker: channel_name.clone(),
                    speaker_index: speaker_idx,
                    total_speakers,
                    iteration: 0,
                    max_iterations: 0,
                    loss: 0.0,
                    overall_progress: speaker_idx as f64 / total_speakers as f64,
                    message: Some(format!("Processing channel: {}", channel_name)),
                    epa_preference: None,
                    step_id: None,
                    step_status: None,
                },
            )?;

            let eq_callback: Option<roomeq_engine::OptimProgressCallback> = {
                let observer = Arc::clone(observer_shared);
                let name = channel_name.clone();
                let si = speaker_idx;
                let ts = total_speakers;
                let mi = max_iterations;
                Some(Box::new(move |iter: usize, loss: f64, epa: Option<f64>| {
                    let base_progress = si as f64 / ts as f64;
                    let speaker_progress = if mi > 0 { iter as f64 / mi as f64 } else { 0.0 };
                    let overall = (base_progress + speaker_progress / ts as f64).min(1.0);

                    match send_progress(
                        &observer,
                        PipelineStepId::GenericChannelOptimization,
                        PipelineStepStatus::InProgress,
                        &RoomOptimizationProgress {
                            current_speaker: name.clone(),
                            speaker_index: si,
                            total_speakers: ts,
                            iteration: iter,
                            max_iterations: mi,
                            loss,
                            overall_progress: overall,
                            message: None,
                            epa_preference: epa,
                            step_id: None,
                            step_status: None,
                        },
                    ) {
                        Ok(()) => roomeq_engine::CallbackAction::Continue,
                        Err(_) => roomeq_engine::CallbackAction::Stop,
                    }
                }))
            };

            let result = process_speaker_internal(
                &channel_name,
                &speaker_config,
                effective_config,
                sample_rate,
                output_dir,
                eq_callback,
                shared_mean_spl,
                probe_arrival_overrides,
                frequency_samples,
                recovery,
            );

            match result {
                Ok((
                    chain,
                    pre_score,
                    post_score,
                    initial_curve,
                    final_curve,
                    biquads,
                    mean_spl,
                    arrival_time_ms,
                    fir_coeffs,
                    optimizer_evidence,
                    audibility_veto,
                    veto_adjudication,
                    measurement_conditioning,
                    _segment_support,
                )) => {
                    send_progress(
                        observer_shared,
                        PipelineStepId::GenericChannelOptimization,
                        PipelineStepStatus::InProgress,
                        &RoomOptimizationProgress {
                            current_speaker: channel_name.clone(),
                            speaker_index: speaker_idx,
                            total_speakers,
                            iteration: 0,
                            max_iterations: 0,
                            loss: post_score,
                            overall_progress: (speaker_idx + 1) as f64 / total_speakers as f64,
                            message: Some(format!(
                                "Channel {}: {:.4} -> {:.4}",
                                channel_name, pre_score, post_score
                            )),
                            epa_preference: None,
                            step_id: None,
                            step_status: None,
                        },
                    )?;

                    Ok((
                        channel_name,
                        chain,
                        pre_score,
                        post_score,
                        initial_curve,
                        final_curve,
                        biquads,
                        mean_spl,
                        arrival_time_ms,
                        fir_coeffs,
                        optimizer_evidence,
                        audibility_veto,
                        veto_adjudication,
                        measurement_conditioning,
                    ))
                }
                Err(e) => Err(e),
            }
        })
        .collect();

    send_progress(
        observer_shared,
        PipelineStepId::GenericChannelOptimization,
        PipelineStepStatus::Completed,
        &RoomOptimizationProgress {
            current_speaker: String::new(),
            speaker_index: total_speakers,
            total_speakers,
            iteration: 0,
            max_iterations: 0,
            loss: 0.0,
            overall_progress: 0.90,
            message: Some(format!("Optimized {} channels", total_speakers)),
            epa_preference: None,
            step_id: None,
            step_status: None,
        },
    )?;

    Ok(results)
}

/// Process a single speaker (simple or group)
///
/// Returns: (DSP chain, pre_score, post_score, initial_curve, final_curve, biquads, mean_spl, arrival_time_ms)
///
/// `probe_arrival_overrides` — optional per-channel probe-based arrival times
/// (from the delay-detection UI step). When present and the channel name has a
/// matching entry, this overrides the WAV-onset fallback inside
/// the crate-owned single-channel workflow.
#[allow(clippy::too_many_arguments)]
pub(super) fn process_speaker_internal(
    channel_name: &str,
    speaker_config: &SpeakerConfig,
    room_config: &RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    callback: Option<roomeq_engine::OptimProgressCallback>,
    shared_mean_spl: Option<f64>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    frequency_samples: usize,
    recovery: Option<&crate::room_recovery::RoomRecoverySession>,
) -> Result<MixedModeResult> {
    let output_dir = output_dir.unwrap_or(Path::new("."));

    match speaker_config {
        SpeakerConfig::Single(source) => {
            let probe_arrival_ms =
                probe_arrival_overrides.and_then(|m| m.get(channel_name).copied());
            match recovery {
                Some(recovery) => crate::channel::process_single_channel_with_recovery(
                    channel_name,
                    source,
                    room_config,
                    sample_rate,
                    output_dir,
                    callback,
                    probe_arrival_ms,
                    shared_mean_spl,
                    frequency_samples,
                    recovery,
                ),
                None => process_single_channel_with_frequency_samples(
                    channel_name,
                    source,
                    room_config,
                    sample_rate,
                    output_dir,
                    callback,
                    probe_arrival_ms,
                    shared_mean_spl,
                    frequency_samples,
                ),
            }
        }
        SpeakerConfig::Group(group) => {
            if recovery.is_some() {
                return Err(roomeq_model::AutoeqError::InvalidConfiguration {
                    message: "exact recovery is unsupported for grouped channels".into(),
                });
            }
            with_empty_veto(process_speaker_group_with_callback_and_frequency_samples(
                channel_name,
                group,
                room_config,
                sample_rate,
                output_dir,
                callback,
                frequency_samples,
            ))
        }
        SpeakerConfig::Topology(topology) => {
            if recovery.is_some() {
                return Err(roomeq_model::AutoeqError::InvalidConfiguration {
                    message: "exact recovery is unsupported for topology channels".into(),
                });
            }
            with_empty_veto(
                process_speaker_topology_with_callback_and_frequency_samples(
                    channel_name,
                    topology,
                    room_config,
                    sample_rate,
                    output_dir,
                    callback,
                    frequency_samples,
                ),
            )
        }
        SpeakerConfig::MultiSub(group) => {
            if recovery.is_some() {
                return Err(roomeq_model::AutoeqError::InvalidConfiguration {
                    message: "exact recovery is unsupported for multi-sub channels".into(),
                });
            }
            with_empty_veto(process_multisub_group_with_callback_and_frequency_samples(
                channel_name,
                group,
                room_config,
                sample_rate,
                output_dir,
                callback,
                frequency_samples,
            ))
        }
        SpeakerConfig::Dba(config) => {
            if recovery.is_some() {
                return Err(roomeq_model::AutoeqError::InvalidConfiguration {
                    message: "exact recovery is unsupported for DBA channels".into(),
                });
            }
            with_empty_veto(process_dba_with_callback_and_frequency_samples(
                channel_name,
                config,
                room_config,
                sample_rate,
                output_dir,
                callback,
                frequency_samples,
            ))
        }
        SpeakerConfig::Cardioid(config) => {
            if recovery.is_some() {
                return Err(roomeq_model::AutoeqError::InvalidConfiguration {
                    message: "exact recovery is unsupported for cardioid channels".into(),
                });
            }
            with_empty_veto(process_cardioid_with_callback_and_frequency_samples(
                channel_name,
                config,
                room_config,
                sample_rate,
                output_dir,
                callback,
                frequency_samples,
            ))
        }
        SpeakerConfig::SupportingSource(_group) => {
            Err(roomeq_model::AutoeqError::InvalidConfiguration {
                message: format!(
                    "Supporting source channel '{}' must be processed by the supporting-source workflow, not the generic single-speaker path",
                    channel_name
                ),
            })
        }
    }
}
