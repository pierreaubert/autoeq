
use super::helpers::channels_for_generic_optimization;
use super::helpers::compute_shared_mean_spl_with_frequency_samples;
use super::helpers::optimizer_progress_iterations;
use super::process::process_generic_channels;
use super::room_optimization_progress::SharedPipelineObserver;
use super::room_optimization_progress::emit_pipeline_event;
use super::room_optimization_progress::send_progress;
pub use super::room_optimization_progress::*;
pub use super::room_optimization_result::*;
use super::types::GenericChannelCollection;
use super::types::collect_generic_channel_results;
pub use super::types::*;
use log::info;
use roomeq_engine::{PipelineEvent, PipelineStepId, PipelineStepStatus};
use roomeq_model::{AutoeqError, Result, RoomConfig, SystemConfig, SystemModel};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[cfg(test)]
pub(super) fn execute_topology_workflow(
    config: &RoomConfig,
    sys: &SystemConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    observer_shared: &SharedPipelineObserver,
    route: TopologyRoute,
) -> Result<RoomOptimizationResult> {
    execute_topology_workflow_with_probe_arrivals(
        config,
        sys,
        sample_rate,
        output_dir,
        None,
        observer_shared,
        route,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_topology_workflow_with_probe_arrivals(
    config: &RoomConfig,
    sys: &SystemConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    observer_shared: &SharedPipelineObserver,
    route: TopologyRoute,
    frequency_samples: usize,
) -> Result<RoomOptimizationResult> {
    let worker_count = config
        .optimizer
        .parallel_threads
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
        })
        .max(1);
    let executor = crate::executor::RoomEqExecutor::new(worker_count)?;
    executor.install(|| {
        execute_topology_workflow_on_pool(
            config,
            sys,
            sample_rate,
            output_dir,
            probe_arrival_overrides,
            observer_shared,
            route,
            frequency_samples,
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_topology_workflow_on_pool(
    config: &RoomConfig,
    sys: &SystemConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    observer_shared: &SharedPipelineObserver,
    route: TopologyRoute,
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

    // Send pre-workflow progress message
    if sys.model != SystemModel::Custom {
        send_progress(
            observer_shared,
            PipelineStepId::TopologyWorkflowExecution,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: String::new(),
                speaker_index: 0,
                total_speakers: sys.speakers.len(),
                iteration: 0,
                max_iterations: 0,
                loss: 0.0,
                overall_progress: 0.0,
                message: Some(format!(
                    "Starting {} workflow ({} channels)",
                    workflow_name,
                    sys.speakers.len()
                )),
                epa_preference: None,
                step_id: None,
                step_status: None,
            },
        )?;
        send_progress(
            observer_shared,
            PipelineStepId::GenericChannelOptimization,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: String::new(),
                speaker_index: 0,
                total_speakers: sys.speakers.len(),
                iteration: 0,
                max_iterations: 0,
                loss: 0.0,
                overall_progress: 0.0,
                message: Some(format!(
                    "Starting channel optimization for {} workflow",
                    workflow_name
                )),
                epa_preference: None,
                step_id: None,
                step_status: None,
            },
        )?;
    }

    let workflow_max_iterations = optimizer_progress_iterations(config);
    let workflow_time_budget = config
        .optimizer
        .time_budget_seconds
        .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
        .map(std::time::Duration::from_secs_f64);
    let workflow_cancelled = Arc::new(AtomicBool::new(false));
    let workflow_progress_factory = {
        let observer = Arc::clone(observer_shared);
        let workflow_cancelled = Arc::clone(&workflow_cancelled);
        move |channel_name: &str,
              speaker_idx: usize,
              total_speakers: usize,
              _max_iterations: usize|
              -> Option<crate::topology::WorkflowProgressCallback> {
            let observer = Arc::clone(&observer);
            let name = channel_name.to_string();
            let total = total_speakers.max(1);
            let max_iterations = workflow_max_iterations;
            let stopped = Arc::new(AtomicBool::new(false));
            let stopped_for_callback = Arc::clone(&stopped);
            let workflow_cancelled = Arc::clone(&workflow_cancelled);
            // Per-channel wall-clock budget (sotf#222): on slow
            // machines a fixed generation budget takes unbounded
            // time; stopping here keeps the best-so-far result.
            let channel_started = std::time::Instant::now();
            let callback: roomeq_engine::OptimProgressCallback = Box::new(
                move |iter: usize, loss: f64, epa: Option<f64>| {
                    if workflow_cancelled.load(Ordering::Relaxed) {
                        stopped_for_callback.store(true, Ordering::Relaxed);
                        return roomeq_engine::CallbackAction::Stop;
                    }
                    if let Some(budget) = workflow_time_budget
                        && channel_started.elapsed() > budget
                    {
                        log::info!(
                            "Channel '{name}' reached its {budget:?} time budget at generation {iter}; keeping best-so-far"
                        );
                        return roomeq_engine::CallbackAction::StopAcceptBest;
                    }
                    let base_progress = speaker_idx as f64 / total as f64;
                    let speaker_progress = if max_iterations > 0 {
                        iter as f64 / max_iterations as f64
                    } else {
                        0.0
                    };
                    let overall =
                        ((base_progress + speaker_progress / total as f64) * 0.90).min(0.90);

                    match send_progress(
                        &observer,
                        PipelineStepId::GenericChannelOptimization,
                        PipelineStepStatus::InProgress,
                        &RoomOptimizationProgress {
                            current_speaker: name.clone(),
                            speaker_index: speaker_idx,
                            total_speakers,
                            iteration: iter,
                            max_iterations,
                            loss,
                            overall_progress: overall,
                            message: None,
                            epa_preference: epa,
                            step_id: None,
                            step_status: None,
                        },
                    ) {
                        Ok(()) => roomeq_engine::CallbackAction::Continue,
                        Err(_) => {
                            stopped_for_callback.store(true, Ordering::Relaxed);
                            workflow_cancelled.store(true, Ordering::Relaxed);
                            roomeq_engine::CallbackAction::Stop
                        }
                    }
                },
            );
            Some(crate::topology::WorkflowProgressCallback { callback, stopped })
        }
    };
    let mut workflow_stage_callback = {
        let observer = Arc::clone(observer_shared);
        move |step_id: PipelineStepId,
              status: PipelineStepStatus,
              message: &str,
              overall_progress: f64|
              -> Result<()> {
            emit_pipeline_event(
                &observer,
                PipelineEvent::new(step_id, status)
                    .with_message(message)
                    .with_overall_progress(overall_progress),
            )
        }
    };

    match route {
        TopologyRoute::Stereo2_0 => {
            crate::topology::optimize_stereo_2_0_with_progress_and_probe_arrivals(
                config,
                sys,
                sample_rate,
                output_dir.unwrap_or(Path::new(".")),
                probe_arrival_overrides,
                Some(&workflow_progress_factory),
                Some(&mut workflow_stage_callback),
                frequency_samples,
            )
        }
        TopologyRoute::Stereo2_1 => {
            crate::topology::optimize_stereo_2_1_with_progress_and_probe_arrivals(
                config,
                sys,
                sample_rate,
                output_dir.unwrap_or(Path::new(".")),
                probe_arrival_overrides,
                Some(&workflow_progress_factory),
                Some(&mut workflow_stage_callback),
                frequency_samples,
            )
        }
        TopologyRoute::HomeCinema => {
            crate::topology::optimize_home_cinema_with_progress_and_probe_arrivals(
                config,
                sys,
                sample_rate,
                output_dir.unwrap_or(Path::new(".")),
                probe_arrival_overrides,
                Some(&workflow_progress_factory),
                Some(&mut workflow_stage_callback),
                frequency_samples,
            )
        }
        TopologyRoute::Generic => Err(AutoeqError::InvalidConfiguration {
            message: "execute_topology_workflow called with generic route".to_string(),
        }),
    }
}

#[cfg(test)]
pub(super) fn execute_generic_channels_with_frequency_samples(
    config: &RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    observer_shared: &SharedPipelineObserver,
    frequency_samples: usize,
) -> Result<(GenericChannelCollection, usize)> {
    execute_generic_channels_with_recovery_and_frequency_samples(
        config,
        sample_rate,
        output_dir,
        probe_arrival_overrides,
        observer_shared,
        frequency_samples,
        None,
    )
}

pub(super) fn execute_generic_channels_with_recovery_and_frequency_samples(
    config: &RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    observer_shared: &SharedPipelineObserver,
    frequency_samples: usize,
    recovery: Option<&crate::room_recovery::RoomRecoverySession>,
) -> Result<(GenericChannelCollection, usize)> {
    let channels_to_process = channels_for_generic_optimization(config);
    let total_speakers = channels_to_process.len();
    info!("Processing {} channels", total_speakers);

    let shared_mean_spl = compute_shared_mean_spl_with_frequency_samples(
        config,
        &channels_to_process,
        frequency_samples,
    );
    let results = process_generic_channels(
        channels_to_process,
        config,
        sample_rate,
        output_dir,
        shared_mean_spl,
        probe_arrival_overrides,
        observer_shared,
        frequency_samples,
        recovery,
    )?;

    let collection = collect_generic_channel_results(
        results,
        config,
        sample_rate,
        output_dir,
        total_speakers,
        observer_shared,
    )?;

    Ok((collection, total_speakers))
}
