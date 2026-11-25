//! Main optimization entry points for room EQ.
//!
//! This module provides the primary public API for room optimization.

use crate::fir;
use crate::pipeline::{RoomPipeline, RoomPipelineRequest};
use gd::*;
use log::{debug, info, warn};
use math_audio_dsp::analysis::compute_average_response;
use math_audio_iir_fir::Biquad;
use num_complex::Complex64;
use phase::*;
use reports::*;
use roomeq_engine::analysis::crossover_utils::check_group_consistency;
use roomeq_engine::{
    PipelineEvent, PipelineObserver, PipelineStepId, PipelineStepStatus, output, phase_alignment,
};
use roomeq_model::{
    AutoeqError, ChannelDspChain, Curve, MeasurementSource, OptimizationMetadata, OptimizerConfig,
    PerceptualMetrics, ProcessingMode, Result, RoomConfig, SpeakerConfig, StageCheck,
    StageCheckKind, StageOutcome, StageStatus, SystemConfig, SystemModel, TargetCurveConfig,
};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::Path;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

mod finalization;
mod gd;
mod hybrid_parts;
pub(crate) mod input_snapshot;
mod parallel_timing;
mod per_driver_fir;
mod phase;
mod reports;
mod routed_pruning;

mod misc;
mod process;
mod room_optimization_callback_observer;
mod room_optimization_progress;
mod room_optimization_result;
pub(crate) use room_optimization_result::{
    evaluate_preserved_target_passband, remove_routing_transfer,
};
pub mod seat_replay;
#[cfg(test)]
mod tests;
mod types;
mod validation_scorecard;

#[cfg(test)]
pub(crate) fn rebuild_routed_pruning_test_candidate(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    held_out: &HashMap<String, Vec<Curve>>,
    sample_rate: f64,
    directory: &Path,
) -> Result<()> {
    let baseline = result.clone();
    let captures = seat_replay::capture_training(config)?;
    finalization::rebuild(result, config, held_out, sample_rate, directory)?;
    match seat_replay::validate_candidate_final_seats(
        result,
        &baseline,
        &captures,
        held_out,
        config,
        sample_rate,
        directory,
    ) {
        Err(error @ AutoeqError::OptimizationFailed { .. }) => {
            // Native correction refusal still permits the production fallback
            // policy to publish an explicitly unaccepted structural baseline.
            let store = autoeq_artifacts::MemoryArtifactStore::new();
            finalization::publish_baseline(
                result,
                &captures,
                held_out,
                config,
                sample_rate,
                directory,
                &store,
                &error.to_string(),
                Vec::new(),
            )
        }
        verdict => verdict,
    }
}

#[cfg(test)]
pub(crate) fn run_full_strength_output_attenuation_trial_for_test(
    result: &RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    directory: &Path,
) -> Result<(
    RoomOptimizationResult,
    std::collections::BTreeMap<String, f64>,
)> {
    finalization::run_full_strength_output_attenuation_trial_for_test(
        result,
        config,
        sample_rate,
        directory,
    )
}

#[cfg(test)]
pub(crate) fn publish_structural_baseline_for_test(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    directory: &Path,
) -> Result<()> {
    let captures = seat_replay::capture_training(config)?;
    let store = autoeq_artifacts::MemoryArtifactStore::new();
    finalization::publish_baseline(
        result,
        &captures,
        &HashMap::new(),
        config,
        sample_rate,
        directory,
        &store,
        "test_structural_baseline",
        Vec::new(),
    )
}

#[cfg(test)]
pub(crate) fn apply_routed_pruning_for_test(
    result: &mut RoomOptimizationResult,
    captures: &[seat_replay::Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    sample_rate: f64,
    directory: &Path,
) {
    routed_pruning::apply(result, captures, held_out, config, sample_rate, directory);
}

pub use room_optimization_progress::*;
pub use room_optimization_result::*;
pub use types::*;

use misc::ARRIVAL_TIME_WARNING_THRESHOLD_MS;
use misc::LEVEL_DIFFERENCE_WARNING_THRESHOLD;
use misc::channels_for_generic_optimization;
use misc::compute_shared_mean_spl_with_frequency_samples;
use misc::find_sub_main_pairings;
use misc::generic_channel_progress_iterations;
use misc::identify_acoustic_groups;
use misc::is_subwoofer_channel;
use misc::optimizer_progress_iterations;
use misc::prepare_room_config_with_frequency_samples;
use misc::validate_room_config_or_fail_with_frequency_samples;
use process::process_generic_channels;
use process::process_speaker_internal;
use room_optimization_callback_observer::callback_pipeline_observer;
use room_optimization_progress::send_progress;
use room_optimization_result::apply_ctc_if_enabled;
use room_optimization_result::sanity_check_result;
use types::GenericChannelCollection;
use types::SharedPipelineObserver;

fn should_run_standalone_phase_correction(config: &RoomConfig) -> bool {
    config.optimizer.processing_mode != ProcessingMode::MixedPhase
        && config.optimizer.phase_correction.is_some()
}
use types::collect_generic_channel_results;
use types::emit_pipeline_event;

/// Optimize a complete room configuration
///
/// Processes all speakers in parallel and returns DSP chains for each channel.
///
/// # Arguments
/// * `config` - Complete room configuration
/// * `sample_rate` - Sample rate for filter design (e.g., 48000.0)
/// * `callback` - Optional progress callback
/// * `output_dir` - Optional directory for writing intermediate artifacts
///
/// # Returns
/// * `RoomOptimizationResult` containing DSP chains and optimization results
pub fn optimize_room(
    config: &RoomConfig,
    sample_rate: f64,
    callback: Option<RoomOptimizationCallback>,
    output_dir: Option<&Path>,
) -> Result<RoomOptimizationResult> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(roomeq_model::AutoeqError::InvalidConfiguration {
            message: format!("sample rate must be finite and positive, got {sample_rate}"),
        });
    }
    RoomPipeline::new(RoomPipelineRequest {
        config,
        sample_rate,
        output_dir,
        probe_arrival_overrides: None,
    })
    .run(callback.map(callback_pipeline_observer))
}

/// Same as [`optimize_room`] but accepts per-channel probe-based arrival times.
///
/// When the delay-detection UI step has measured arrival times with a tone
/// burst probe, pass them here so the channel workflow uses the measured
/// values instead of falling back to WAV-onset detection. Channels absent from
/// `probe_arrival_ms` still use the WAV-onset fallback.
pub fn optimize_room_with_probe_arrivals(
    config: &RoomConfig,
    sample_rate: f64,
    callback: Option<RoomOptimizationCallback>,
    output_dir: Option<&Path>,
    probe_arrival_ms: &HashMap<String, f64>,
) -> Result<RoomOptimizationResult> {
    RoomPipeline::new(RoomPipelineRequest {
        config,
        sample_rate,
        output_dir,
        probe_arrival_overrides: Some(probe_arrival_ms),
    })
    .run(callback.map(callback_pipeline_observer))
}

pub(super) fn optimize_room_pipeline_impl_with_frequency_samples(
    request: roomeq_engine::EngineRequest<'_>,
    context: &crate::WorkflowContext<'_>,
    observer: Option<Box<dyn PipelineObserver>>,
    frequency_samples: usize,
    finalization_diagnostic: Option<(
        crate::pipeline::FinalizationDiagnosticTrial,
        &dyn crate::pipeline::FinalizationDiagnosticSink,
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

pub(super) fn optimize_room_pipeline_impl_with_recovery(
    request: roomeq_engine::EngineRequest<'_>,
    context: &crate::WorkflowContext<'_>,
    observer: Option<Box<dyn PipelineObserver>>,
    frequency_samples: usize,
    recovery: &crate::room_recovery::RoomRecoverySession,
    finalization_diagnostic: Option<(
        crate::pipeline::FinalizationDiagnosticTrial,
        &dyn crate::pipeline::FinalizationDiagnosticSink,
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

fn optimize_room_pipeline_impl_with_optional_recovery(
    request: roomeq_engine::EngineRequest<'_>,
    context: &crate::WorkflowContext<'_>,
    observer: Option<Box<dyn PipelineObserver>>,
    frequency_samples: usize,
    recovery: Option<&crate::room_recovery::RoomRecoverySession>,
    finalization_diagnostic: Option<(
        crate::pipeline::FinalizationDiagnosticTrial,
        &dyn crate::pipeline::FinalizationDiagnosticSink,
    )>,
) -> Result<RoomOptimizationResult> {
    let (identity_config, identity_receipt) =
        input_snapshot::normalize_seat_identity(request.config);
    let snapshot = input_snapshot::freeze(&identity_config)?;
    let request = roomeq_engine::EngineRequest {
        config: &snapshot,
        ..request
    };
    let (seat_captures, input_receipt) =
        seat_replay::capture_with_receipt(request.config, context.validation_measurements)?;
    let replay = FrozenCandidateReplay {
        search_config: request.config,
        captures: &seat_captures,
        identity_receipt: &identity_receipt,
        input_receipt: &input_receipt,
    };
    let observers = hybrid_parts::Observers::new(observer);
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
        let comparison = seat_replay::ConfiguredComparison::new(
            &result,
            &seat_captures,
            context.validation_measurements,
            request.config,
            request.sample_rate,
            context.output_dir.unwrap_or_else(|| Path::new(".")),
        );
        let comparison_complete = hybrid_parts::select_with_reference(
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
                let part_context = crate::WorkflowContext {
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
                hybrid_parts::relocate_resources(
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
            finalization::publish_baseline(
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

/// Borrow one input snapshot across candidate search and final replay.
#[derive(Clone, Copy)]
struct FrozenCandidateReplay<'a> {
    search_config: &'a RoomConfig,
    captures: &'a [seat_replay::Capture],
    identity_receipt: &'a StageOutcome,
    input_receipt: &'a StageOutcome,
}

// Candidate evaluation deliberately does not publish a validation bundle.
// Every candidate retains the causal-delay, pruning, drive and ledger boundaries;
// the pipeline publishes only the selected, fully evaluated graph.
fn optimize_room_candidate(
    request: roomeq_engine::EngineRequest<'_>,
    context: &crate::WorkflowContext<'_>,
    observer: Option<Box<dyn PipelineObserver>>,
    frequency_samples: usize,
    recovery: Option<&crate::room_recovery::RoomRecoverySession>,
    finalization_diagnostic: Option<(
        crate::pipeline::FinalizationDiagnosticTrial,
        &dyn crate::pipeline::FinalizationDiagnosticSink,
    )>,
    replay: FrozenCandidateReplay<'_>,
) -> Result<RoomOptimizationResult> {
    let routed_pruning_requested =
        routed_pruning::requested(request.config, !context.validation_measurements.is_empty());
    let mut local_config = replay.search_config.clone();
    if routed_pruning_requested {
        // Routed nominations cannot authorize removal before the complete graph
        // exists. The final pass uses the original requested enforcement policy.
        if let Some(veto) = &mut local_config.optimizer.filter_audibility {
            veto.report_only = true;
        }
    }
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
    room_optimization_result::record_peq_candidates(&mut result, request.config);
    let decision_processing = crate::final_ledger::processing_snapshot(&result)
        .map_err(|message| AutoeqError::OptimizationFailed { message })?;
    per_driver_fir::distribute_routed_firs(
        &mut result,
        request.config,
        context.output_dir.unwrap_or_else(|| Path::new(".")),
        context.artifact_store,
    )?;
    validation_scorecard::attach_validation_scorecard(
        &mut result,
        context.validation_measurements,
        request.sample_rate,
        roomeq_model::auto_tune::resolved_schroeder_hz(&request.config.optimizer),
        request.config.optimizer.processing_mode.clone(),
    )?;
    if let Some(diagnostic) = finalization_diagnostic {
        finalization::select_with_diagnostic_sink(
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
        finalization::select(
            &mut result,
            replay.captures,
            context.validation_measurements,
            request.config,
            request.sample_rate,
            context.output_dir.unwrap_or_else(|| Path::new(".")),
            context.artifact_store,
        )?;
    }
    if routed_pruning_requested {
        routed_pruning::apply(
            &mut result,
            replay.captures,
            context.validation_measurements,
            request.config,
            request.sample_rate,
            context.output_dir.unwrap_or_else(|| Path::new(".")),
        );
    }
    // Routed pruning can alter physical demand after candidate selection.
    // Check the delivered controls, not a cached pre-pruning assessment.
    finalization::verify_declared_physical_drive(
        &mut result,
        request.config,
        request.sample_rate,
        context.output_dir.unwrap_or_else(|| Path::new(".")),
    )?;
    result
        .metadata
        .stage_outcomes
        .push(replay.identity_receipt.clone());
    seat_replay::attach_configured_comparison(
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

fn prepare_room_optimization_with_frequency_samples(
    config: &RoomConfig,
    observer: Option<Box<dyn PipelineObserver>>,
    frequency_samples: usize,
) -> Result<(SharedPipelineObserver, RoomConfig)> {
    let observer_shared: SharedPipelineObserver = Arc::new(Mutex::new(observer));

    emit_pipeline_event(
        &observer_shared,
        PipelineEvent::started(
            PipelineStepId::ConfigPreparation,
            "Preparing room optimization configuration",
        ),
    )?;

    // Validate the raw config before policy adaptation fills defaults:
    // adaptation helpers are NaN-sensitive and an explicit invalid value
    // (e.g. a NaN deadband with override_existing) must fail here instead
    // of being silently overwritten by a preset. The full production
    // validation still runs after preparation.
    let raw_validation = roomeq_model::validation_rules::validate_room_config(config);
    if !raw_validation.is_valid {
        return Err(AutoeqError::OptimizationFailed {
            message: format!(
                "Configuration validation failed with {} errors: {}",
                raw_validation.errors.len(),
                raw_validation.errors.join("; ")
            ),
        });
    }

    let config = prepare_room_config_with_frequency_samples(config, frequency_samples);

    emit_pipeline_event(
        &observer_shared,
        PipelineEvent::completed(
            PipelineStepId::ConfigPreparation,
            "Room optimization configuration prepared",
        ),
    )?;

    Ok((observer_shared, config))
}

fn validate_room_optimization_with_frequency_samples(
    config: &RoomConfig,
    observer_shared: &SharedPipelineObserver,
    frequency_samples: usize,
) -> Result<()> {
    emit_pipeline_event(
        observer_shared,
        PipelineEvent::started(PipelineStepId::Validation, "Validating room configuration"),
    )?;
    validate_room_config_or_fail_with_frequency_samples(config, frequency_samples)?;
    emit_pipeline_event(
        observer_shared,
        PipelineEvent::completed(PipelineStepId::Validation, "Room configuration validated"),
    )?;
    Ok(())
}

fn select_topology_route(
    config: &RoomConfig,
    observer_shared: &SharedPipelineObserver,
) -> Result<TopologyRoute> {
    emit_pipeline_event(
        observer_shared,
        PipelineEvent::started(
            PipelineStepId::TopologyRouteSelection,
            "Selecting Room EQ topology route",
        ),
    )?;

    let Some(sys) = &config.system else {
        return Ok(TopologyRoute::Generic);
    };

    // Multi-driver main channels use the generic topology-aware path. The
    // routed executors own their designated bass output and explicitly
    // support Single/MultiSub(/MSO)/cardioid/DBA preprocessing; treating that
    // output as an unsupported main group silently bypasses routed bass
    // management and leaves the published routing graph unrealized (stereo
    // 2.x with an MSO sub group must reach Stereo 2.1, not Generic).
    // Group/Topology/SupportingSource bass outputs stay on the generic path.
    let routed_bass_output = (matches!(sys.model, SystemModel::HomeCinema | SystemModel::Stereo)
        && sys.subwoofers.is_some())
    .then(|| roomeq_engine::home_cinema::bass_output_role(config, sys));
    let has_group = sys.speakers.iter().any(|(role, key)| {
        if routed_bass_output
            .as_ref()
            .is_some_and(|bass_output| role == bass_output)
        {
            if sys.model == SystemModel::HomeCinema {
                return false;
            }
            return !matches!(
                config.speakers.get(key),
                Some(
                    SpeakerConfig::Single(_)
                        | SpeakerConfig::MultiSub(_)
                        | SpeakerConfig::Cardioid(_)
                        | SpeakerConfig::Dba(_)
                )
            );
        }
        matches!(
            config.speakers.get(key),
            Some(
                SpeakerConfig::Group(_)
                    | SpeakerConfig::Topology(_)
                    | SpeakerConfig::MultiSub(_)
                    | SpeakerConfig::Cardioid(_)
                    | SpeakerConfig::Dba(_)
            )
        )
    });
    let has_unsupported_physical_sub = sys.subwoofers.as_ref().is_some_and(|subwoofers| {
        subwoofers.outputs.iter().any(|output| {
            matches!(
                config.speakers.get(&output.speaker),
                Some(
                    SpeakerConfig::Group(_)
                        | SpeakerConfig::Topology(_)
                        | SpeakerConfig::SupportingSource(_)
                )
            )
        })
    });

    if has_group || has_unsupported_physical_sub {
        return Ok(TopologyRoute::Generic);
    }

    match sys.model {
        SystemModel::Stereo => {
            let workflow_name = if sys.subwoofers.is_some() {
                "Stereo 2.1"
            } else {
                "Stereo 2.0"
            };
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::completed(
                    PipelineStepId::TopologyRouteSelection,
                    format!("Selected {} workflow", workflow_name),
                ),
            )?;
            if sys.subwoofers.is_some() {
                Ok(TopologyRoute::Stereo2_1)
            } else {
                Ok(TopologyRoute::Stereo2_0)
            }
        }
        SystemModel::HomeCinema => {
            emit_pipeline_event(
                observer_shared,
                PipelineEvent::completed(
                    PipelineStepId::TopologyRouteSelection,
                    "Selected Home Cinema workflow",
                ),
            )?;
            Ok(TopologyRoute::HomeCinema)
        }
        SystemModel::Custom => Ok(TopologyRoute::Generic),
    }
}

#[cfg(test)]
fn execute_topology_workflow(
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
fn execute_topology_workflow_with_probe_arrivals(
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
fn execute_topology_workflow_on_pool(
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
fn execute_generic_channels_with_frequency_samples(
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

fn execute_generic_channels_with_recovery_and_frequency_samples(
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

#[cfg(test)]
fn optimize_room_impl_with_frequency_samples(
    config: &RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    observer: Option<Box<dyn PipelineObserver>>,
    store: &dyn autoeq_artifacts::ArtifactStore,
    frequency_samples: usize,
) -> Result<RoomOptimizationResult> {
    optimize_room_impl_with_recovery_and_frequency_samples(
        config,
        sample_rate,
        output_dir,
        probe_arrival_overrides,
        observer,
        store,
        RoomOptimizationRecovery {
            frequency_samples,
            recovery: None,
        },
    )
}

struct RoomOptimizationRecovery<'a> {
    frequency_samples: usize,
    recovery: Option<&'a crate::room_recovery::RoomRecoverySession>,
}

fn optimize_room_impl_with_recovery_and_frequency_samples(
    config: &RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    observer: Option<Box<dyn PipelineObserver>>,
    store: &dyn autoeq_artifacts::ArtifactStore,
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

fn broadband_matching_within_correction_band(config: &RoomConfig) -> bool {
    let [low, high] = config.optimizer.active_correction_band();
    broadband_shelves_supported_by_band((low, high))
}

fn broadband_shelves_supported_by_band((low, high): (f64, f64)) -> bool {
    roomeq_engine::spectral_align::broadband_shelves_supported_by_band((low, high))
}

fn shared_alignment_fit_band(
    config: &RoomConfig,
    corrected_curves: &HashMap<String, Curve>,
) -> (f64, f64) {
    if !broadband_matching_within_correction_band(config) {
        // Level alignment needs an observation band, not the bass correction
        // band. Callers doing height alignment supply original measurements.
        let names = corrected_curves
            .keys()
            .filter(|name| !is_subwoofer_channel(config, name))
            .cloned()
            .collect::<Vec<_>>();
        let crossover = config.crossovers.as_ref().map_or(80.0, |crossovers| {
            crossovers
                .values()
                .filter_map(|crossover| {
                    crossover
                        .frequency
                        .or_else(|| crossover.frequency_range.map(|range| range.1))
                })
                .fold(80.0_f64, f64::max)
        });
        return crate::topology::main_level_alignment_band(corrected_curves, &names, crossover)
            .unwrap_or((f64::NAN, f64::NAN));
    }
    // Height/timbre fitting compares full-range channels. Including the routed
    // subwoofer band makes the intersection collapse at the crossover, which
    // triggers the full-band fallback and reintroduces intentional rolloff.
    let (min_freq, max_freq) = corrected_curves
        .keys()
        .filter(|channel_name| !is_subwoofer_channel(config, channel_name))
        .fold(
            (config.optimizer.min_freq, config.optimizer.max_freq),
            |(shared_min, shared_max), channel_name| {
                let (channel_min, channel_max) =
                    final_score_band_for_channel(config, channel_name, None);
                let (passband, _) =
                    roomeq_engine::analysis::response_metrics::detect_passband_and_mean(
                        &corrected_curves[channel_name],
                    );
                let Some((pass_low, pass_high)) = passband else {
                    return (f64::INFINITY, f64::NEG_INFINITY);
                };
                (
                    shared_min.max(channel_min).max(pass_low),
                    shared_max.min(channel_max).min(pass_high),
                )
            },
        );

    if max_freq > min_freq {
        (min_freq, max_freq)
    } else {
        (f64::NAN, f64::NAN)
    }
}

fn reported_curve_with_user_preferences(
    base_curve: &Curve,
    chain: &ChannelDspChain,
    sample_rate: f64,
) -> Curve {
    let preference_plugins = chain
        .plugins
        .iter()
        .filter(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("user_preference")
        })
        .cloned()
        .collect::<Vec<_>>();
    if preference_plugins.is_empty() {
        return base_curve.clone();
    }

    let mut preference_chain = chain.clone();
    preference_chain.plugins = preference_plugins;
    let mut no_convolution = roomeq_engine::dsp_realization::NoConvolutionIr;
    match roomeq_engine::dsp_realization::RealizedDsp::new(
        &preference_chain,
        sample_rate,
        &mut no_convolution,
    )
    .and_then(|mut realized| realized.apply_to_curve(base_curve))
    {
        Ok(curve) => curve,
        Err(error) => {
            warn!(
                "Could not include user-preference filters in reported curve for '{}': {}",
                chain.channel, error
            );
            base_curve.clone()
        }
    }
}

fn routed_target_underfill_db(curve: &Curve, chain: &ChannelDspChain) -> Option<f64> {
    let crossover_hz = chain
        .plugins
        .iter()
        .find(|plugin| plugin.plugin_type == "crossover")?
        .parameters
        .get("frequency")?
        .as_f64()?;
    let target = chain.target_curve.clone().map(Curve::from)?;
    roomeq_engine::topology::bass_management_max_underfill_db_with_target(
        Some(curve),
        Some(&target),
        crossover_hz,
    )
}

fn routed_correction_candidate_underfill_db(
    base_curve: &Curve,
    chain: &ChannelDspChain,
    plugins: &[roomeq_model::PluginConfigWrapper],
    sample_rate: f64,
) -> Option<f64> {
    let mut candidate_chain = chain.clone();
    candidate_chain.plugins = plugins.to_vec();
    let mut no_convolution = roomeq_engine::dsp_realization::NoConvolutionIr;
    let candidate_curve = roomeq_engine::dsp_realization::RealizedDsp::new(
        &candidate_chain,
        sample_rate,
        &mut no_convolution,
    )
    .and_then(|mut realized| realized.apply_to_curve(base_curve))
    .ok()?;

    routed_target_underfill_db(&candidate_curve, chain)
}

fn apply_inter_channel_timbre_matching_stage(
    config: &RoomConfig,
    sample_rate: f64,
    deployed_source_curves: &HashMap<String, Curve>,
    channel_results: &mut HashMap<String, ChannelOptimizationResult>,
    channel_chains: &mut HashMap<String, ChannelDspChain>,
) -> Option<StageOutcome> {
    let timbre_config = config
        .optimizer
        .inter_channel_timbre_matching
        .as_ref()
        .filter(|config| config.enabled)?;
    if !broadband_matching_within_correction_band(config) {
        return Some(StageOutcome {
            stage: "inter_channel_timbre_matching".into(),
            status: StageStatus::Skipped,
            advisories: vec!["broadband_shelves_outside_correction_band".into()],
            checks: Vec::new(),
        });
    }
    let corrected_curves: HashMap<String, Curve> = channel_results
        .iter()
        .filter(|(name, _)| !is_subwoofer_channel(config, name))
        .map(|(name, result)| {
            (
                name.clone(),
                deployed_source_curves
                    .get(name)
                    .cloned()
                    .unwrap_or_else(|| result.final_curve.clone()),
            )
        })
        .collect();
    let reference_curves = channel_results
        .iter()
        .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
        .collect();
    let (fit_min_freq, fit_max_freq) = shared_alignment_fit_band(config, &reference_curves);
    if !broadband_shelves_supported_by_band((fit_min_freq, fit_max_freq)) {
        return Some(StageOutcome {
            stage: "inter_channel_timbre_matching".into(),
            status: StageStatus::Skipped,
            advisories: vec!["broadband_shelves_outside_measured_passband".into()],
            checks: Vec::new(),
        });
    }

    Some(
        match roomeq_engine::inter_channel_timbre_matching::compute_inter_channel_timbre_matching_with_threshold(
            &corrected_curves,
            &timbre_config.reference_channel,
            sample_rate,
            fit_min_freq,
            fit_max_freq,
            timbre_config.min_improvement_db,
        ) {
        Ok(timbre_results) => {
                let applied_count = timbre_results
                    .values()
                    .filter(|result| {
                        result.status
                            == roomeq_engine::inter_channel_timbre_matching::TimbreMatchingChannelStatus::Applied
                    })
                    .count();
                let failed_count = timbre_results
                    .values()
                    .filter(|result| {
                        result.status
                            == roomeq_engine::inter_channel_timbre_matching::TimbreMatchingChannelStatus::Failed
                    })
                    .count();

            let mut routed_rejections = Vec::new();
            for (channel_name, timbre_result) in &timbre_results {
                let plugins =
                    roomeq_engine::inter_channel_timbre_matching::create_timbre_matching_plugins(
                        timbre_result,
                        sample_rate,
                    );
                let plugins = stage_logical_input_plugins(config, plugins);
                if let (Some(base_curve), Some(chain)) = (
                    deployed_source_curves.get(channel_name),
                    channel_chains.get(channel_name),
                ) && let Some(baseline_underfill_db) =
                    routed_target_underfill_db(base_curve, chain)
                    && let Some(underfill_db) = routed_correction_candidate_underfill_db(
                    base_curve,
                    chain,
                    &plugins,
                    sample_rate,
                ) && underfill_db > baseline_underfill_db + 1.0e-6
                {
                    routed_rejections.push(format!(
                        "{channel_name}: rejected timbre correction because routed target underfill would regress from {baseline_underfill_db:.3} to {underfill_db:.3} dB"
                    ));
                    continue;
                }
                if !plugins.is_empty()
                    && let Some(chain) = channel_chains.get_mut(channel_name)
                {
                        chain.plugins.extend(plugins);
                    }
                    if let Some(alignment) = &timbre_result.alignment {
                        let shelf_filters =
                            roomeq_engine::spectral_align::create_alignment_filters(alignment, sample_rate);
                        sync_reported_biquad_adjustment(
                            channel_name,
                            channel_results,
                            channel_chains,
                            &shelf_filters,
                            sample_rate,
                        );
                        if alignment.flat_gain_db.abs()
                            >= roomeq_engine::spectral_align::MIN_CORRECTION_DB
                        {
                            sync_reported_gain_adjustment(
                                channel_name,
                                channel_results,
                                channel_chains,
                alignment.flat_gain_db,
                false,
                sample_rate,
            );
                        }
                    }
                }

            let status = if !routed_rejections.is_empty()
                || (failed_count > 0 && applied_count > 0)
            {
                StageStatus::Degraded
                } else if failed_count > 0 {
                    StageStatus::Failed
                } else if applied_count > 0 {
                    StageStatus::Applied
                } else {
                    StageStatus::Skipped
                };
            let mut advisories = timbre_results
                    .values()
                    .flat_map(|result| result.advisories.iter().cloned())
                    .filter(|advisory| advisory != "reference_channel")
                .collect::<Vec<_>>();
            advisories.extend(routed_rejections);
                advisories.sort();
                advisories.dedup();
                StageOutcome {
                    checks: Vec::new(),
                    stage: "inter_channel_timbre_matching".to_string(),
                    status,
                    advisories,
                }
            }
            Err(error) => {
                warn!("Inter-channel timbre matching failed: {error}");
                StageOutcome {
                    checks: Vec::new(),
                    stage: "inter_channel_timbre_matching".to_string(),
                    status: StageStatus::Failed,
                    advisories: vec![format!("invalid_reference: {error}")],
                }
            }
        },
    )
}

/// True when logical inputs flow through the routed per-input bass-management
/// executor (per-driver sub filters, deployed splice acceptance). That is
/// HomeCinema and Stereo systems with subwoofers: stereo 2.x with a sub group
/// runs the same HomeCinemaExecutor path, so its post-route DSP (arrival
/// alignment delays, logical-input plugin staging, height residual delays)
/// needs the same pre-route staging, or a mains-only delay shifts just one
/// splice branch after the joint calibration and recreates a crossover
/// cancellation that the final replay then rejects.
fn uses_routed_home_cinema_inputs(config: &RoomConfig) -> bool {
    config.system.as_ref().is_some_and(|system| {
        matches!(system.model, SystemModel::HomeCinema | SystemModel::Stereo)
            && system.subwoofers.is_some()
    })
}

fn stage_logical_input_plugins(
    config: &RoomConfig,
    plugins: Vec<roomeq_model::PluginConfigWrapper>,
) -> Vec<roomeq_model::PluginConfigWrapper> {
    if uses_routed_home_cinema_inputs(config) {
        plugins
            .into_iter()
            .map(|plugin| roomeq_engine::topology::mark_plugin_stage(plugin, "pre_route"))
            .collect()
    } else {
        plugins
    }
}

const FINAL_CHANNEL_LEVEL_TOLERANCE_DB: f64 = 0.5;
/// Deepest permitted final level-alignment trim. Alignment beyond this is
/// level correction, not channel matching: deeper trims are capped and the
/// residual spread is accepted (reported Degraded) instead of discarding
/// an otherwise valid correction to chase exact broadband equality.
const FINAL_CHANNEL_LEVEL_MAX_TRIM_DB: f64 = 2.0;
const FINAL_CHANNEL_LEVEL_MIN_HZ: f64 = 100.0;
const FINAL_CHANNEL_LEVEL_MAX_HZ: f64 = 1_000.0;

/// Compute down-only gains which restore equal broadband level within each
/// role-compatible channel pair/group after all correction stages have run.
fn final_role_level_alignment_gains(
    config: &RoomConfig,
    curves: &HashMap<String, Curve>,
    reference_curves: &HashMap<String, Curve>,
) -> (HashMap<String, f64>, f64, (f64, f64)) {
    let matching_enabled = config
        .optimizer
        .channel_matching
        .clone()
        .unwrap_or_default()
        .enabled;
    if !matching_enabled {
        return (HashMap::new(), 0.0, (0.0, 0.0));
    }

    if uses_routed_home_cinema_inputs(config) {
        // Cinema calibration is shared by every main, not just left/right
        // pairs. A pair-only check misses whole groups shifted by 10 dB.
        let mains: HashMap<_, _> = curves
            .iter()
            .filter(|(name, _)| !is_subwoofer_channel(config, name))
            .map(|(name, curve)| (name.clone(), curve.clone()))
            .collect();
        if mains.len() < 2 {
            return (HashMap::new(), 0.0, (0.0, 0.0));
        }
        let crossover = config.crossovers.as_ref().map_or(80.0, |crossovers| {
            crossovers
                .values()
                .filter_map(|crossover| {
                    crossover
                        .frequency
                        .or_else(|| crossover.frequency_range.map(|range| range.1))
                })
                .fold(80.0_f64, f64::max)
        });
        let names = mains.keys().cloned().collect::<Vec<_>>();
        let Ok(band) =
            crate::topology::main_level_alignment_band(reference_curves, &names, crossover)
        else {
            return (HashMap::new(), f64::NAN, (0.0, 0.0));
        };
        let ranges = names.into_iter().map(|name| (name, band)).collect();
        let gains = roomeq_engine::topology::align_channels_to_lowest(&mains, &ranges);
        let spread = gains.values().map(|gain| -gain).fold(0.0_f64, f64::max);
        let gains = if spread > FINAL_CHANNEL_LEVEL_TOLERANCE_DB {
            gains
                .into_iter()
                .filter(|(_, gain)| *gain < -0.01)
                .collect()
        } else {
            HashMap::new()
        };
        return (gains, spread, band);
    }
    let fallback_max = config.optimizer.max_freq.min(FINAL_CHANNEL_LEVEL_MAX_HZ);
    let fallback_min = config
        .optimizer
        .min_freq
        .max(FINAL_CHANNEL_LEVEL_MIN_HZ)
        .min(fallback_max);
    let upper_min = config.optimizer.max_freq;
    let upper_max = curves
        .values()
        .filter_map(|curve| curve.freq.last().copied())
        .fold(20_000.0_f64, f64::min)
        .min(20_000.0);
    let use_upper_band = upper_min.is_finite()
        && upper_min > 0.0
        && upper_max.is_finite()
        && upper_max >= 2.0 * upper_min;
    let band = if use_upper_band {
        (upper_min, upper_max)
    } else {
        (fallback_min, fallback_max)
    };
    let mut gains = HashMap::new();
    let mut max_spread_db = 0.0_f64;

    for group in role_aware_channel_matching_groups_with_keys(curves) {
        let group_gains = if use_upper_band {
            let zero_targets = group
                .curves
                .iter()
                .map(|(name, curve)| {
                    (
                        name.clone(),
                        Curve {
                            freq: curve.freq.clone(),
                            spl: ndarray::Array1::zeros(curve.freq.len()),
                            ..Curve::default()
                        },
                    )
                })
                .collect::<HashMap<_, _>>();
            let levels = group
                .curves
                .iter()
                .map(|(name, curve)| {
                    roomeq_engine::spectral_align::upper_band_target_reference(
                        curve,
                        &zero_targets[name],
                        config.optimizer.max_freq,
                    )
                    .map(|level| (name.clone(), level))
                })
                .collect::<Option<Vec<_>>>();
            if let Some(levels) = levels {
                let quietest = levels
                    .iter()
                    .map(|(_, level)| *level)
                    .fold(f64::INFINITY, f64::min);
                levels
                    .into_iter()
                    .map(|(name, level)| (name, quietest - level))
                    .collect()
            } else {
                max_spread_db = f64::NAN;
                HashMap::new()
            }
        } else {
            let ranges = group
                .curves
                .keys()
                .map(|name| (name.clone(), band))
                .collect::<HashMap<_, _>>();
            roomeq_engine::topology::align_channels_to_lowest(&group.curves, &ranges)
        };
        let spread_db = group_gains
            .values()
            .map(|gain_db| (-gain_db).max(0.0))
            .fold(0.0_f64, f64::max);
        max_spread_db = max_spread_db.max(spread_db);

        if spread_db > FINAL_CHANNEL_LEVEL_TOLERANCE_DB {
            gains.extend(
                group_gains
                    .into_iter()
                    .filter(|(_, gain_db)| *gain_db < -0.01),
            );
        }
    }

    (gains, max_spread_db, band)
}

fn insert_final_level_gain(chain: &mut ChannelDspChain, gain_db: f64, routed_logical_input: bool) {
    let mut plugin = output::create_gain_plugin(gain_db);
    if routed_logical_input {
        plugin = roomeq_engine::topology::mark_plugin_stage(plugin, "pre_route");
    }
    if let Some(parameters) = plugin.parameters.as_object_mut() {
        parameters.insert(
            "label".to_string(),
            serde_json::Value::String("final_channel_level_alignment".to_string()),
        );
    }

    let insertion_index = if routed_logical_input {
        chain
            .plugins
            .iter()
            .position(|plugin| {
                plugin
                    .parameters
                    .get("room_eq_stage")
                    .and_then(serde_json::Value::as_str)
                    == Some("route_owned")
            })
            .unwrap_or(chain.plugins.len())
    } else {
        chain.plugins.len()
    };
    chain.plugins.insert(insertion_index, plugin);
}

fn refresh_deployed_inter_channel_deviation(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
) {
    let curves = result
        .deployed_source_curves
        .iter()
        .filter(|(name, _)| !is_subwoofer_channel(config, name))
        .map(|(name, curve)| (name.clone(), curve.clone()))
        .collect::<HashMap<_, _>>();
    if curves.len() <= 1 {
        result.metadata.inter_channel_deviation = None;
        return;
    }
    let f3 = curves
        .values()
        .filter_map(|curve| {
            roomeq_engine::excursion::detect_f3(curve, None)
                .ok()
                .map(|result| result.f3_hz)
        })
        .reduce(f64::min)
        .unwrap_or(50.0);
    result.metadata.inter_channel_deviation =
        Some(roomeq_engine::spectral_align::compute_inter_channel_deviation(&curves, f3));
}

/// Re-establish role-pair levels after the channel-local final safety gate.
/// The serialized pre-route gain scales both the main and redirected-bass
/// branches exactly once, and replay verifies the deployed result.
fn apply_final_channel_level_alignment(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> Result<StageOutcome> {
    apply_final_channel_level_alignment_with_evidence(
        result,
        config,
        sample_rate,
        sidecar_dir,
        &mut Vec::new(),
    )
}

fn apply_final_channel_level_alignment_with_evidence(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    sidecar_dir: &Path,
    refused_splices: &mut Vec<roomeq_model::CrossoverCancellationEvidence>,
) -> Result<StageOutcome> {
    // Generic groups do not populate deployed_source_curves. Recheck the final
    // reported group response against its explicit shared target after ICD and
    // safety replay, which can change the upper-band level after initial alignment.
    if result.deployed_source_curves.is_empty() {
        let trims: Vec<_> = result
            .channel_results
            .iter()
            .filter_map(|(name, channel)| {
                let chain = result.channels.get(name)?;
                chain.drivers.as_ref()?;
                let target: Curve = chain.target_curve.clone()?.into();
                let residual = roomeq_engine::spectral_align::upper_band_target_reference(
                    &channel.final_curve,
                    &target,
                    config.optimizer.max_freq,
                )?;
                Some((name.clone(), residual))
            })
            .collect();
        if !trims.is_empty() {
            for (name, residual) in &trims {
                let gain = (-residual).clamp(-12.0, 12.0);
                if gain.abs() > 1e-6 {
                    if let Some(chain) = result.channels.get_mut(name) {
                        insert_final_level_gain(chain, gain, false);
                    }
                    sync_reported_gain_adjustment(
                        name,
                        &mut result.channel_results,
                        &mut result.channels,
                        gain,
                        false,
                        sample_rate,
                    );
                }
            }
            let worst_residual = trims
                .iter()
                .map(|(name, _)| {
                    let target: Curve = result.channels[name].target_curve.clone().unwrap().into();
                    roomeq_engine::spectral_align::upper_band_target_reference(
                        &result.channel_results[name].final_curve,
                        &target,
                        config.optimizer.max_freq,
                    )
                    .map(f64::abs)
                    .unwrap_or(f64::INFINITY)
                })
                .fold(0.0_f64, f64::max);
            let mut check =
                StageCheck::pass("final_upper_band_target_error_db", StageCheckKind::Safety);
            check.observed = Some(worst_residual);
            check.limit = Some(FINAL_CHANNEL_LEVEL_TOLERANCE_DB);
            check.passed = worst_residual <= FINAL_CHANNEL_LEVEL_TOLERANCE_DB;
            return Ok(StageOutcome {
                checks: vec![check],
                stage: "final_channel_level_alignment".to_string(),
                status: if worst_residual <= FINAL_CHANNEL_LEVEL_TOLERANCE_DB {
                    StageStatus::Applied
                } else {
                    StageStatus::Degraded
                },
                advisories: Vec::new(),
            });
        }
    }
    let curves = result
        .deployed_source_curves
        .iter()
        .filter(|(name, _)| !is_subwoofer_channel(config, name))
        .map(|(name, curve)| (name.clone(), curve.clone()))
        .collect::<HashMap<_, _>>();
    // Freeze support from measurements, not the candidate being judged.
    // Otherwise a spectral correction can shrink the calibration band.
    let reference_curves = result
        .channel_results
        .iter()
        .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
        .collect::<HashMap<_, _>>();
    let (mut gains, spread_before_db, alignment_band) =
        final_role_level_alignment_gains(config, &curves, &reference_curves);
    // Re-anchor the aligned channels to their calibrated target level.
    // Down-only alignment preserves relative levels but can leave every
    // channel below the absolute target the native seat gate scores
    // against; a common restore keeps the spread the verification below
    // checks while removing that broadband penalty. The restore only
    // compensates attenuation the alignment itself applied: a candidate
    // may deliberately trade common level for lower electrical or
    // physical drive, and re-anchoring that trade away would silently
    // defeat the drive ranking that selected it. It never raises a
    // channel above its measured level in the alignment band, and the
    // final level gains elsewhere in this module bound trims to 12 dB;
    // electrical and replay gates still bound the delivered graph.
    let band_mean = |curve: &Curve| -> Option<f64> {
        let (mut sum, mut count) = (0.0_f64, 0usize);
        for (freq, level) in curve.freq.iter().zip(curve.spl.iter()) {
            if *freq >= alignment_band.0 && *freq <= alignment_band.1 {
                sum += level;
                count += 1;
            }
        }
        (count > 0).then(|| sum / count as f64)
    };
    let target_restore = curves
        .iter()
        .filter_map(|(name, curve)| {
            let target: Curve = result
                .channels
                .get(name)
                .and_then(|chain| chain.target_curve.clone())?
                .into();
            let (mut sum, mut count) = (0.0_f64, 0usize);
            for (freq, level) in curve.freq.iter().zip(curve.spl.iter()) {
                if *freq < alignment_band.0 || *freq > alignment_band.1 {
                    continue;
                }
                let target_level = target
                    .freq
                    .iter()
                    .zip(target.spl.iter())
                    .min_by(|a, b| {
                        (a.0 - freq)
                            .abs()
                            .partial_cmp(&(b.0 - freq).abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(_, value)| *value)?;
                sum += target_level - level;
                count += 1;
            }
            (count > 0).then(|| sum / count as f64)
        })
        .reduce(f64::min);
    let measured_restore = curves
        .iter()
        .filter_map(|(name, curve)| {
            let initial = reference_curves.get(name)?;
            Some(band_mean(initial)? - band_mean(curve)?)
        })
        .reduce(f64::min);
    let deepest_alignment_gain = gains.values().copied().fold(0.0_f64, f64::min);
    let level_reanchor_db = if deepest_alignment_gain < -0.01 {
        target_restore
            .map(|restore| {
                restore
                    .min(measured_restore.unwrap_or(restore))
                    .min(-deepest_alignment_gain)
            })
            .unwrap_or(0.0)
            .clamp(0.0, 12.0)
    } else {
        0.0
    };
    if level_reanchor_db > 0.01 {
        for name in curves.keys() {
            *gains.entry(name.clone()).or_insert(0.0) += level_reanchor_db;
        }
    }
    // Cap alignment trims (see FINAL_CHANNEL_LEVEL_MAX_TRIM_DB). Relative
    // alignment is preserved; any spread the cap leaves behind is accepted
    // at the verification below instead of rejecting the candidate.
    for gain in gains.values_mut() {
        *gain = (*gain).max(-FINAL_CHANNEL_LEVEL_MAX_TRIM_DB);
    }

    if !spread_before_db.is_finite() {
        return Err(AutoeqError::OptimizationFailed {
            message: "final channel level spread is non-finite".to_string(),
        });
    }

    if gains.is_empty() {
        let mut check = StageCheck::pass("final_channel_level_spread_db", StageCheckKind::Safety);
        check.observed = Some(spread_before_db);
        check.limit = Some(FINAL_CHANNEL_LEVEL_TOLERANCE_DB);
        return Ok(StageOutcome {
            checks: vec![check],
            stage: "final_channel_level_alignment".to_string(),
            status: StageStatus::Skipped,
            advisories: vec![format!(
                "alignment_band_hz={:.1}-{:.1}; spread_before_db={spread_before_db:.3}; spread_after_db={spread_before_db:.3}",
                alignment_band.0, alignment_band.1
            )],
        });
    }

    let snapshot = result.clone();
    let routed_sources = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|report| report.routing_graph.as_ref())
        .map(|graph| {
            graph
                .routes
                .iter()
                .map(|route| route.source_channel.clone())
                .collect::<std::collections::HashSet<_>>()
        })
        .unwrap_or_default();

    let mut applied = gains.iter().collect::<Vec<_>>();
    applied.sort_by_key(|(left, _)| *left);
    for (name, gain_db) in &applied {
        let routed = routed_sources.contains(*name);
        if let Some(chain) = result.channels.get_mut(*name) {
            insert_final_level_gain(chain, **gain_db, routed);
        }
        sync_reported_gain_adjustment(
            name,
            &mut result.channel_results,
            &mut result.channels,
            **gain_db,
            false,
            sample_rate,
        );
    }

    if let Some(graph) = result
        .metadata
        .bass_management
        .as_mut()
        .and_then(|report| report.routing_graph.as_mut())
    {
        for (name, gain_db) in &applied {
            *graph.input_trim_db.entry((*name).clone()).or_insert(0.0) += **gain_db;
        }
        graph
            .advisories
            .push("final_channel_levels_realigned_after_safety".to_string());
    }

    let replay = if let Some(report) = result.metadata.bass_management.as_ref()
        && let Some(graph) = report.routing_graph.as_ref()
    {
        let fir_coeffs = retained_fir_coeffs_by_channel(result);
        // Without calibrated main/sub timing the coherent splice verdict is
        // arbitrary: verify levels on unenforced curves instead of rejecting
        // the alignment on luck. Level matching itself is phase-independent.
        if crate::topology::crossover_timing_refused(report.optimization.as_ref()) {
            crate::topology::reconstruct_deployed_source_curves_unenforced(
                &result.channels,
                &fir_coeffs,
                graph,
                report.optimization.as_ref(),
                sample_rate,
                sidecar_dir,
            )
        } else {
            let (curves, splices) =
                crate::topology::reconstruct_deployed_source_curves_with_evidence(
                    &result.channels,
                    &fir_coeffs,
                    graph,
                    report.optimization.as_ref(),
                    sample_rate,
                    sidecar_dir,
                );
            if curves.is_err() {
                // Preserve observations on the trial before restoring its previous graph.
                refused_splices.extend(splices.into_iter().filter(|splice| !splice.accepted));
            }
            curves
        }
    } else {
        Ok(result
            .channel_results
            .iter()
            .map(|(name, channel)| (name.clone(), channel.final_curve.clone()))
            .collect())
    };
    result.deployed_source_curves = match replay {
        Ok(curves) => curves,
        Err(error) => {
            *result = snapshot;
            return Err(error);
        }
    };

    let verification_curves = result
        .deployed_source_curves
        .iter()
        .filter(|(name, _)| !is_subwoofer_channel(config, name))
        .map(|(name, curve)| (name.clone(), curve.clone()))
        .collect::<HashMap<_, _>>();
    let (_, spread_after_db, _) =
        final_role_level_alignment_gains(config, &verification_curves, &reference_curves);
    if !spread_after_db.is_finite() {
        *result = snapshot;
        return Err(AutoeqError::OptimizationFailed {
            message: format!(
                "final channel level spread {spread_after_db:.3} dB exceeds {:.3} dB",
                FINAL_CHANNEL_LEVEL_TOLERANCE_DB
            ),
        });
    }

    refresh_deployed_inter_channel_deviation(result, config);
    // Residual spread beyond tolerance is accepted as a Degraded outcome:
    // trims are capped (above), so exact broadband equality is no longer
    // chased at the cost of discarding the whole correction. The measured
    // spread stays on the check against its original limit.
    let spread_accepted = spread_after_db > FINAL_CHANNEL_LEVEL_TOLERANCE_DB;
    let mut check = if spread_accepted {
        StageCheck::fail(
            "final_channel_level_spread_db",
            StageCheckKind::Safety,
            "residual spread accepted after trim cap",
        )
    } else {
        StageCheck::pass("final_channel_level_spread_db", StageCheckKind::Safety)
    };
    check.observed = Some(spread_after_db);
    check.limit = Some(FINAL_CHANNEL_LEVEL_TOLERANCE_DB);
    Ok(StageOutcome {
        checks: vec![check],
        stage: "final_channel_level_alignment".to_string(),
        status: if spread_accepted {
            StageStatus::Degraded
        } else {
            StageStatus::Applied
        },
        advisories: std::iter::once(format!(
            "alignment_band_hz={:.1}-{:.1}; spread_before_db={spread_before_db:.3}; spread_after_db={spread_after_db:.3}",
            alignment_band.0, alignment_band.1
        ))
        .chain(
            applied
                .into_iter()
                .map(|(name, gain_db)| format!("{name}:{gain_db:.3}dB")),
        )
        .chain(
            spread_accepted.then(|| {
                format!(
                    "residual_spread_accepted_after_trim_cap:max_trim_db={FINAL_CHANNEL_LEVEL_MAX_TRIM_DB:.1}"
                )
            }),
        )
        .collect(),
    })
}

fn create_time_alignment_plugin(
    config: &RoomConfig,
    delay_ms: f64,
) -> roomeq_model::PluginConfigWrapper {
    let plugin = output::create_delay_plugin(delay_ms);
    if uses_routed_home_cinema_inputs(config) {
        // Arrival alignment is inserted at the beginning of the logical input
        // chain. Both its high-passed self route and redirected-bass route must
        // see the same delay or their already-optimized crossover phase is
        // destroyed during final workflow assembly.
        roomeq_engine::topology::mark_plugin_stage(plugin, "pre_route")
    } else {
        plugin
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_workflow_result_with_frequency_samples(
    mut result: RoomOptimizationResult,
    config: &RoomConfig,
    sys: &SystemConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    observer_shared: &SharedPipelineObserver,
    store: &dyn autoeq_artifacts::ArtifactStore,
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

/// The induced-group-delay budget an enabled GD-Opt stage is explicitly
/// allowed to spend: its configured `max_delay_ms`. `None` when group-delay
/// optimization is disabled, leaving the runtime acceptance policy's default
/// side-effect limit in force.
fn group_delay_budget_ms(config: &RoomConfig) -> Option<f64> {
    config
        .optimizer
        .group_delay
        .as_ref()
        .filter(|gd| gd.enabled)
        .map(|gd| gd.max_delay_ms)
}

fn retained_fir_coeffs_by_channel(result: &RoomOptimizationResult) -> HashMap<String, Vec<f64>> {
    result
        .channel_results
        .iter()
        .filter_map(|(name, channel)| {
            channel
                .fir_coeffs
                .as_ref()
                .map(|coeffs| (name.clone(), coeffs.clone()))
        })
        .collect()
}

fn commit_or_restore_routed_safety_replay(
    result: &mut RoomOptimizationResult,
    pre_safety_result: RoomOptimizationResult,
    pre_safety_deployed: HashMap<String, Curve>,
    post_safety_deployed: Result<HashMap<String, Curve>>,
) -> Result<()> {
    match post_safety_deployed {
        Ok(deployed) => result.deployed_source_curves = deployed,
        Err(error) => {
            let playback = |state: &RoomOptimizationResult| {
                let channels: std::collections::BTreeMap<_, _> = state
                    .channels
                    .iter()
                    .map(|(name, chain)| {
                        let drivers = chain.drivers.as_ref().map(|drivers| {
                            drivers.iter().map(|driver| {
                        serde_json::json!({"name": driver.name, "plugins": driver.plugins})
                    }).collect::<Vec<_>>()
                        });
                        (
                            name,
                            serde_json::json!({"plugins": chain.plugins, "drivers": drivers}),
                        )
                    })
                    .collect();
                serde_json::json!({
                    "channels": channels,
                    "fir": retained_fir_coeffs_by_channel(state),
                    "routing": state.metadata.bass_management.as_ref().and_then(|bass| bass.routing_graph.as_ref()),
                })
            };
            let safety_changed_playback = playback(result) != playback(&pre_safety_result);
            // The gate already evaluated and reported on its working copy;
            // restoring the pre-gate snapshot must not silently drop those
            // records, or the diagnostic DSP ends up with no acceptance report
            // at all. Carry the acceptance report and the gate-added stage
            // outcomes across, marked so readers know the described reverts
            // did not stick: the report documents what the gate found, and
            // the violation records that pre-gate DSP was restored.
            let mut acceptance = result.metadata.correction_acceptance.clone();
            if let Some(report) = acceptance.as_mut() {
                report.accepted = false;
                report.decision = roomeq_model::CorrectionDecision::Rejected;
                report
                    .violations
                    .push("safety_replay_rejected_pre_gate_dsp_restored".to_string());
                report.violations.sort();
                report.violations.dedup();
                report.refresh_outcome();
            }
            let pre_gate_outcomes = pre_safety_result.metadata.stage_outcomes.len();
            let mut gate_outcomes = std::mem::take(&mut result.metadata.stage_outcomes);
            let gate_added = gate_outcomes.split_off(pre_gate_outcomes.min(gate_outcomes.len()));
            *result = pre_safety_result;
            result.deployed_source_curves = pre_safety_deployed;
            if acceptance.is_some() {
                result.metadata.correction_acceptance = acceptance;
            }
            result.metadata.stage_outcomes.extend(gate_added);
            result.metadata.stage_outcomes.push(StageOutcome {
                checks: Vec::new(),
                stage: "final_correction_safety_routed_replay".to_string(),
                status: StageStatus::Degraded,
                advisories: vec![format!(
                    "post-safety routed replay rejected; safety_changed_playback={safety_changed_playback}: {error}"
                )],
            });
            warn!(
                "Final correction safety replay rejected; safety_changed_playback={safety_changed_playback}; restoring pre-gate DSP for diagnostics only: {error}"
            );
            return Err(AutoeqError::OptimizationFailed {
                message: format!(
                    "final correction safety routed replay failed; safety_changed_playback={safety_changed_playback}; restored pre-gate DSP is not accepted: {error}"
                ),
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
// Inner assembly may retain a rejected graph only as a refinement seed. The
// public pipeline must pass finalization::select before publishing any result.
fn prepare_cumulative_correction(
    result: &mut RoomOptimizationResult,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
    processing_mode: ProcessingMode,
    group_delay_budget_ms: Option<f64>,
) -> Result<()> {
    // Routed replay already retains its rejected pre-gate graph on failure.
    // Unrouted stage reversions also need their original kernels available to
    // finalization's bounded-strength search, rather than only an identity seed.
    let refinement_seed = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .is_none()
        .then(|| result.clone());
    let gate_result = apply_final_correction_safety_gate_preserving_routed_crossover(
        result,
        sample_rate,
        smoothing_n,
        evaluation_band,
        sidecar_dir,
        processing_mode,
        group_delay_budget_ms,
    );
    if gate_result.is_ok()
        && let Some(mut seed) = refinement_seed
        && !finalization::same_correction_kernels(&seed, result)
    {
        // The restored graph must have its own replayed carriers. Never keep
        // the gate's identity curves or revive an unreadable FIR resource.
        if let Err(error) =
            refresh_non_routed_deployed_source_curves(&mut seed, sample_rate, sidecar_dir)
        {
            result.metadata.stage_outcomes.push(StageOutcome {
                stage: "correction_refinement_seed_unavailable".into(),
                status: StageStatus::Degraded,
                advisories: vec![error.to_string()],
                checks: Vec::new(),
            });
        } else {
            let mut acceptance = result.metadata.correction_acceptance.take();
            if let Some(report) = acceptance.as_mut() {
                report.accepted = false;
                report.decision = roomeq_model::CorrectionDecision::Rejected;
                report.refresh_outcome();
            }
            let outcomes = std::mem::take(&mut result.metadata.stage_outcomes);
            *result = seed;
            result.metadata.correction_acceptance = acceptance;
            result.metadata.stage_outcomes = outcomes;
            result.metadata.stage_outcomes.push(StageOutcome {
                stage: "correction_seed_requires_final_refinement".into(),
                status: StageStatus::Degraded,
                advisories: vec![
                    "pre_gate_correction_kernels_retained_only_as_rejected_refinement_seed".into(),
                    "every_trial_requires_independent_final_safety_and_physical_seat_replay".into(),
                ],
                checks: Vec::new(),
            });
        }
    }
    if let Err(error) = gate_result {
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "correction_candidate_requires_final_refinement".into(),
            status: StageStatus::Degraded,
            advisories: vec![error.to_string()],
            checks: Vec::new(),
        });
    }
    Ok(())
}

/// Publish one shared target for every main channel after level alignment.
///
/// Per-channel design anchors each target to its own measured band, but the
/// topology level-alignment stages then move every final to a common level.
/// Without this step the serialized targets keep their pre-alignment levels
/// (one divergent line per speaker) even though the finals share one basis.
/// This mirrors the generic assembly's shared-target step. Subwoofer
/// channels keep their own targets.
fn share_main_target_curves(result: &mut RoomOptimizationResult, config: &RoomConfig) {
    let mut names: Vec<String> = result
        .channels
        .keys()
        .filter(|name| !is_subwoofer_channel(config, name))
        .cloned()
        .collect();
    names.sort();
    let targets: Option<Vec<Curve>> = names
        .iter()
        .map(|name| {
            result
                .channels
                .get(name)?
                .target_curve
                .clone()
                .map(Curve::from)
        })
        .collect();
    let Some(targets) = targets.filter(|targets| targets.len() > 1) else {
        return;
    };
    let mut shared = targets[0].clone();
    shared.spl.fill(0.0);
    for target in &targets {
        shared.spl += &autoeq_core::interpolate_log_space(&shared.freq, target).spl;
    }
    shared.spl /= targets.len() as f64;
    for name in &names {
        if let Some(chain) = result.channels.get_mut(name) {
            chain.target_curve = Some((&shared).into());
        }
    }
}

fn prepare_final_channel_level_alignment(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> StageOutcome {
    apply_final_channel_level_alignment(result, config, sample_rate, sidecar_dir).unwrap_or_else(
        |error| StageOutcome {
            stage: "channel_level_candidate_requires_final_refinement".into(),
            status: StageStatus::Degraded,
            advisories: vec![error.to_string()],
            checks: Vec::new(),
        },
    )
}

fn refresh_non_routed_deployed_source_curves(
    result: &mut RoomOptimizationResult,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> Result<()> {
    // Generic driver groups use an empty deployed map to signal that their
    // reported aggregate/target response, rather than a logical source replay,
    // owns final level validation.
    if result.deployed_source_curves.is_empty()
        && result
            .channels
            .values()
            .any(|chain| chain.drivers.is_some())
    {
        return Ok(());
    }
    let embedded_irs = retained_fir_coeffs_by_channel(result);
    let realized = result
        .channel_results
        .iter()
        .map(|(name, channel)| {
            let chain =
                result
                    .channels
                    .get(name)
                    .ok_or_else(|| AutoeqError::OptimizationFailed {
                        message: format!("missing serialized DSP chain for channel '{name}'"),
                    })?;
            let curve = crate::ctc::apply_channel_dsp_chain_to_curve_with_embedded_irs(
                chain,
                &channel.initial_curve,
                sample_rate,
                sidecar_dir,
                &embedded_irs,
            )?;
            Ok((name.clone(), curve))
        })
        .collect::<Result<HashMap<_, _>>>()?;
    result.deployed_source_curves = realized;
    Ok(())
}

fn apply_final_correction_safety_gate_preserving_routed_crossover(
    result: &mut RoomOptimizationResult,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
    processing_mode: ProcessingMode,
    group_delay_budget_ms: Option<f64>,
) -> Result<()> {
    let routed_snapshot = if let Some(report) = result.metadata.bass_management.as_ref()
        && let Some(graph) = report.routing_graph.clone()
    {
        let optimization = report.optimization.clone();
        let fir_coeffs = retained_fir_coeffs_by_channel(result);
        // An accepted joint-route residual must not fail the run here after
        // surviving every correction stage: snapshot best-effort curves with
        // a degraded advisory instead. Anything else keeps the hard error.
        // Without calibrated main/sub timing there is no coherent verdict to
        // snapshot: use unenforced curves directly instead of rejecting the
        // safety replay on luck.
        let mut splice_degraded = Vec::new();
        let deployed = if crate::topology::crossover_timing_refused(optimization.as_ref()) {
            crate::topology::reconstruct_deployed_source_curves_unenforced(
                &result.channels,
                &fir_coeffs,
                &graph,
                optimization.as_ref(),
                sample_rate,
                sidecar_dir,
            )?
        } else {
            crate::topology::reconstruct_deployed_snapshot_best_effort(
                &result.channels,
                &fir_coeffs,
                &graph,
                optimization.as_ref(),
                sample_rate,
                sidecar_dir,
                &mut splice_degraded,
            )?
        };
        for entry in &splice_degraded {
            result.metadata.stage_outcomes.push(StageOutcome {
                checks: Vec::new(),
                stage: "routed_splice_final_replay".to_string(),
                status: StageStatus::Degraded,
                advisories: vec![format!("splice_cancellation_reverted_{entry}")],
            });
        }
        Some((result.clone(), deployed, graph, optimization))
    } else {
        None
    };

    room_optimization_result::apply_final_correction_safety_gate(
        result,
        sample_rate,
        smoothing_n,
        evaluation_band,
        sidecar_dir,
        processing_mode,
        group_delay_budget_ms,
    );

    // The safety gate may serialize per-output gain changes after the deployed
    // curves were captured. For non-routed results, publish the newly realized
    // channel curves before final role-pair alignment. An empty map is the
    // intentional sentinel for generic driver groups and must remain empty.
    if routed_snapshot.is_none() {
        refresh_non_routed_deployed_source_curves(result, sample_rate, sidecar_dir)?;
    }

    if let Some((pre_safety_result, pre_safety_deployed, graph, optimization)) = routed_snapshot {
        let fir_coeffs = retained_fir_coeffs_by_channel(result);
        // Without calibrated main/sub timing the coherent splice verdict is
        // arbitrary: replay unenforced instead of restoring pre-gate DSP on
        // luck. Structural replay failures still restore and fail.
        let post_safety_deployed =
            if crate::topology::crossover_timing_refused(optimization.as_ref()) {
                crate::topology::reconstruct_deployed_source_curves_unenforced(
                    &result.channels,
                    &fir_coeffs,
                    &graph,
                    optimization.as_ref(),
                    sample_rate,
                    sidecar_dir,
                )
            } else {
                crate::topology::reconstruct_deployed_source_curves(
                    &result.channels,
                    &fir_coeffs,
                    &graph,
                    optimization.as_ref(),
                    sample_rate,
                    sidecar_dir,
                )
            };
        commit_or_restore_routed_safety_replay(
            result,
            pre_safety_result,
            pre_safety_deployed,
            post_safety_deployed,
        )?;
    }

    Ok(())
}

/// Record an explicit degradation when a FIR-bearing mode delivers no FIR.
///
/// MixedPhase always owes its excess-phase FIR; Hybrid owes its residual
/// FIR only when FIR processing was configured. Accepting an IIR-only
/// result under either label would misstate the delivered processing,
/// so missing taps revert the affected stage instead of passing silent.
fn record_missing_fir_reversions(
    result: &mut RoomOptimizationResult,
    processing_mode: ProcessingMode,
    fir_requested: bool,
) {
    let (violation, stage_name) = match processing_mode {
        ProcessingMode::MixedPhase => (
            "mixed_phase_fir_safety_reverted",
            "mixed_phase_fir_generation",
        ),
        ProcessingMode::Hybrid if fir_requested => {
            ("hybrid_fir_safety_reverted", "hybrid_fir_generation")
        }
        ProcessingMode::Hybrid
        | ProcessingMode::LowLatency
        | ProcessingMode::PhaseLinear
        | ProcessingMode::WarpedIir
        | ProcessingMode::KautzModal => return,
    };

    let mut reverted_stages = result
        .channel_results
        .iter()
        .filter(|(_, channel)| channel.fir_coeffs.as_ref().is_none_or(Vec::is_empty))
        .map(|(name, _)| format!("{name}:fir"))
        .collect::<Vec<_>>();
    reverted_stages.sort();
    reverted_stages.dedup();
    if reverted_stages.is_empty() {
        return;
    }

    if let Some(report) = result.metadata.correction_acceptance.as_mut() {
        report.accepted = false;
        report.decision = roomeq_model::CorrectionDecision::RevertedStage;
        report.violations.push(violation.to_string());
        report
            .reverted_stages
            .extend(reverted_stages.iter().cloned());
        report.reverted_stages.sort();
        report.reverted_stages.dedup();
        report.violations.sort();
        report.violations.dedup();
        report.refresh_outcome();
    }

    result
        .metadata
        .stage_outcomes
        .push(roomeq_model::StageOutcome {
            checks: Vec::new(),
            stage: stage_name.to_string(),
            status: roomeq_model::StageStatus::Degraded,
            advisories: reverted_stages
                .into_iter()
                .map(|stage| format!("{stage}: candidate rejected or unavailable"))
                .collect(),
        });
}

fn phase_arrivals_for_channels_with_frequency_samples(
    config: &RoomConfig,
    channel_results: &HashMap<String, roomeq_engine::room_result::ChannelOptimizationResult>,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    frequency_samples: usize,
) -> HashMap<String, f64> {
    let primary_seat = config
        .optimizer
        .multi_seat
        .as_ref()
        .map(|policy| policy.primary_seat)
        .unwrap_or(0);
    channel_results
        .keys()
        .filter_map(|channel_name| {
            if let Some(arrival_ms) =
                probe_arrival_overrides.and_then(|overrides| overrides.get(channel_name).copied())
            {
                return Some((channel_name.clone(), arrival_ms));
            }
            let source = gd::source_for_output_channel(config, channel_name)?;
            let curves = crate::measurement::load_source_individual_with_frequency_samples(
                source,
                frequency_samples,
            )
            .ok()?;
            let curve = curves.get(primary_seat)?;
            let (phase_min, phase_max) =
                roomeq_engine::analysis::time_align::phase_arrival_regression_band(
                    curve, 200.0, 2_000.0,
                )?;
            let arrival =
                roomeq_engine::analysis::time_align::estimate_arrival_from_phase_detailed(
                    curve, phase_min, phase_max,
                )
                .ok()?;
            Some((channel_name.clone(), arrival))
        })
        .collect()
}

fn routed_topology_owns_phase_alignment(channel_chains: &HashMap<String, ChannelDspChain>) -> bool {
    channel_chains.values().any(|chain| {
        chain.plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("room_eq_stage")
                .and_then(|value| value.as_str())
                == Some("route_owned")
        })
    })
}

fn apply_topology_phase_alignment(
    config: &RoomConfig,
    channel_results: &mut HashMap<String, roomeq_engine::room_result::ChannelOptimizationResult>,
    channel_chains: &mut HashMap<String, ChannelDspChain>,
    observer_shared: &SharedPipelineObserver,
    sample_rate: f64,
) -> Result<bool> {
    let Some(phase_config) = config
        .optimizer
        .phase_alignment
        .as_ref()
        .filter(|phase| phase.enabled && config.optimizer.allow_delay())
    else {
        return Ok(false);
    };

    // Routed topologies already optimize main/sub relative delay and polarity
    // per logical source. Adding a physical-output delay here would shift every
    // sub route after that optimization and recreate a crossover cancellation.
    if routed_topology_owns_phase_alignment(channel_chains) {
        debug!("Skipping standalone phase alignment for route-owned topology");
        return Ok(false);
    }

    let curves = collect_current_final_curves(channel_results);
    let pairings = find_sub_main_pairings(config, &curves);
    if pairings.is_empty() {
        return Ok(false);
    }
    send_progress(
        observer_shared,
        PipelineStepId::PhaseAlignment,
        PipelineStepStatus::Started,
        &RoomOptimizationProgress {
            current_speaker: String::new(),
            speaker_index: 0,
            total_speakers: pairings.len(),
            iteration: 0,
            max_iterations: 0,
            loss: 0.0,
            overall_progress: 0.0,
            message: Some("Running topology phase alignment...".to_string()),
            epa_preference: None,
            step_id: None,
            step_status: None,
        },
    )?;
    let mut results = HashMap::new();
    for (sub_name, main_name) in pairings {
        let Some(sub_curve) = curves.get(&sub_name) else {
            continue;
        };
        let Some(main_curve) = curves.get(&main_name) else {
            continue;
        };
        if sub_curve.phase.is_none() || main_curve.phase.is_none() {
            continue;
        }
        match phase_alignment::optimize_phase_alignment(sub_curve, main_curve, phase_config) {
            Ok(result) => {
                results.insert(
                    main_name,
                    (result.delay_ms, result.invert_polarity, sub_name),
                );
            }
            Err(error) => warn!("Topology phase alignment failed: {error}"),
        }
    }
    for (main_name, (_, invert, _)) in &results {
        if *invert && let Some(chain) = channel_chains.get_mut(main_name) {
            chain
                .plugins
                .insert(0, output::create_gain_plugin_with_invert(0.0, true));
            sync_reported_phase_adjustment(
                main_name,
                channel_results,
                channel_chains,
                0.0,
                true,
                sample_rate,
            );
        }
    }
    apply_phase_alignment_delay_schedule(&results, channel_results, channel_chains, sample_rate);
    if !results.is_empty() {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(
                PipelineStepId::PhaseAlignment,
                "Topology phase alignment complete",
            ),
        )?;
    }
    Ok(!results.is_empty())
}

fn insert_topology_height_residual_delay(
    chain: &mut ChannelDspChain,
    delay_ms: f64,
    allow_delay: bool,
    routed_inputs: bool,
) -> bool {
    if !allow_delay || delay_ms <= 0.01 {
        return false;
    }
    let plugin = output::create_delay_plugin(delay_ms);
    let plugin = if routed_inputs {
        roomeq_engine::topology::mark_plugin_stage(plugin, "pre_route")
    } else {
        plugin
    };
    chain.plugins.insert(0, plugin);
    true
}

fn apply_topology_height_alignment_with_frequency_samples(
    result: &mut RoomOptimizationResult,
    height_config: &roomeq_model::HeightChannelAlignmentConfig,
    config: &RoomConfig,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    sample_rate: f64,
    frequency_samples: usize,
) -> StageOutcome {
    let mut timbre_outside_band =
        height_config.match_timbre && !broadband_matching_within_correction_band(config);
    let mut height_config = height_config.clone();
    if timbre_outside_band {
        height_config.match_timbre = false;
    }
    let mut channel_arrivals = phase_arrivals_for_channels_with_frequency_samples(
        config,
        &result.channel_results,
        probe_arrival_overrides,
        frequency_samples,
    );
    for (channel_name, arrival_ms) in &mut channel_arrivals {
        if let Some(chain) = result.channels.get(channel_name) {
            *arrival_ms += total_chain_delay_ms(chain);
        }
    }
    let corrected_curves = collect_current_final_curves(&result.channel_results);
    let reference_curves = result
        .channel_results
        .iter()
        .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
        .collect();
    let (fit_min_freq, fit_max_freq) = shared_alignment_fit_band(config, &reference_curves);
    if height_config.match_timbre
        && !broadband_shelves_supported_by_band((fit_min_freq, fit_max_freq))
    {
        timbre_outside_band = true;
        height_config.match_timbre = false;
    }
    let mut height_results =
        match roomeq_engine::height_channel_alignment::compute_height_channel_alignment_with_coherence_threshold(
            &corrected_curves,
            &channel_arrivals,
        &height_config,
            sample_rate,
            fit_min_freq,
            fit_max_freq,
            config
                .recording_config
                .as_ref()
                .and_then(|recording| recording.coherence_threshold)
                .map(f64::from)
                .unwrap_or(roomeq_engine::bass_phase_confidence::DEFAULT_COHERENCE_THRESHOLD),
        ) {
            Ok(results) => results,
            Err(error) => {
                return StageOutcome {
                    checks: Vec::new(),
                    stage: "height_channel_alignment".to_string(),
                    status: StageStatus::Failed,
                    advisories: vec![format!("height_alignment_failed: {error}")],
                };
            }
        };

    let failed_count = height_results
        .values()
        .filter(|height| {
            height.status == roomeq_engine::height_channel_alignment::HeightAlignmentStatus::Failed
        })
        .count();
    let mut applied_count = 0;
    for (channel_name, height_result) in &mut height_results {
        let mut applied = false;
        if let Some(alignment) = &height_result.alignment {
            let (eq_plugin, gain_plugin) =
                roomeq_engine::spectral_align::create_alignment_plugins(alignment, sample_rate);
            let plugins = stage_logical_input_plugins(
                config,
                eq_plugin.into_iter().chain(gain_plugin).collect(),
            );
            if let (Some(base_curve), Some(chain)) = (
                result.deployed_source_curves.get(channel_name),
                result.channels.get(channel_name),
            ) && let Some(baseline_underfill_db) = routed_target_underfill_db(base_curve, chain)
                && let Some(candidate_underfill_db) = routed_correction_candidate_underfill_db(
                    base_curve,
                    chain,
                    &plugins,
                    sample_rate,
                )
                && candidate_underfill_db > baseline_underfill_db + 1.0e-6
            {
                height_result.advisories.push(format!(
                    "{channel_name}: rejected height spectral alignment because routed target underfill would regress from {baseline_underfill_db:.3} to {candidate_underfill_db:.3} dB"
                ));
                continue;
            }
            if let Some(chain) = result.channels.get_mut(channel_name) {
                chain.plugins.extend(plugins);
            }
            let filters =
                roomeq_engine::spectral_align::create_alignment_filters(alignment, sample_rate);
            sync_reported_biquad_adjustment(
                channel_name,
                &mut result.channel_results,
                &mut result.channels,
                &filters,
                sample_rate,
            );
            if alignment.flat_gain_db.abs() >= roomeq_engine::spectral_align::MIN_CORRECTION_DB {
                sync_reported_gain_adjustment(
                    channel_name,
                    &mut result.channel_results,
                    &mut result.channels,
                    alignment.flat_gain_db,
                    false,
                    sample_rate,
                );
            }
            applied = true;
        }
        // `channel_arrivals` already includes every delay currently present
        // in the chain. A positive residual is therefore additional delay,
        // even when an earlier alignment stage inserted another delay plugin.
        let delay_applied = result.channels.get_mut(channel_name).is_some_and(|chain| {
            insert_topology_height_residual_delay(
                chain,
                height_result.delay_ms,
                config.optimizer.allow_delay(),
                uses_routed_home_cinema_inputs(config),
            )
        });
        if delay_applied {
            sync_reported_phase_adjustment(
                channel_name,
                &mut result.channel_results,
                &mut result.channels,
                height_result.delay_ms,
                false,
                sample_rate,
            );
            applied = true;
        }
        applied_count += usize::from(applied);
    }

    let mut advisories = height_results
        .values()
        .flat_map(|height| height.advisories.iter().cloned())
        .collect::<Vec<_>>();
    if height_results.is_empty() {
        advisories.push("no_height_channels".to_string());
    }
    if timbre_outside_band {
        advisories.push("broadband_shelves_outside_correction_band".into());
    }
    advisories.sort();
    advisories.dedup();
    let degraded = advisories.iter().any(|advisory| {
        advisory.ends_with("_missing")
            || advisory.ends_with("_untrustworthy")
            || advisory == "height_objective_acceptance_failed"
            || advisory == "height_arrives_after_reference"
            || advisory == "height_delay_limit_exceeded"
            || advisory.contains("rejected height spectral alignment")
    });
    let status = if applied_count > 0 && (failed_count > 0 || degraded) {
        StageStatus::Degraded
    } else if failed_count > 0 {
        StageStatus::Failed
    } else if applied_count > 0 {
        StageStatus::Applied
    } else {
        StageStatus::Skipped
    };
    StageOutcome {
        checks: Vec::new(),
        stage: "height_channel_alignment".to_string(),
        status,
        advisories,
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_generic_result_with_frequency_samples(
    generic: GenericChannelCollection,
    total_speakers: usize,
    config: &RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    observer_shared: &SharedPipelineObserver,
    store: &dyn autoeq_artifacts::ArtifactStore,
    frequency_samples: usize,
) -> Result<RoomOptimizationResult> {
    let GenericChannelCollection {
        mut channel_chains,
        mut channel_results,
        pre_scores,
        post_scores,
        mut curves,
        channel_means,
        mut channel_arrivals,
        provisional_decisions,
    } = generic;
    let mut stage_outcomes = Vec::new();

    // Auto IR sync: if no WAV-based arrivals were collected, estimate from phase data.
    // Runs unconditionally (does not require allow_delay = true).
    let phase_ir_sync = channel_arrivals.is_empty() && channel_results.len() > 1;
    if phase_ir_sync {
        for (channel_name, result) in &channel_results {
            // Multi-measurement aggregation intentionally drops phase because
            // averaging wrapped complex arrival across seats is not physical.
            // Use the configured primary seat for channel timing instead.
            let primary_seat = config
                .optimizer
                .multi_seat
                .as_ref()
                .map(|policy| policy.primary_seat)
                .unwrap_or(0);
            let primary_curve = gd::source_for_output_channel(config, channel_name)
                .and_then(|source| {
                    crate::measurement::load_source_individual_with_frequency_samples(
                        source,
                        frequency_samples,
                    )
                    .ok()
                })
                .and_then(|curves| curves.get(primary_seat).cloned());
            let phase_curve = primary_curve.as_ref().unwrap_or(&result.initial_curve);
            let Some((phase_min, phase_max)) =
                roomeq_engine::analysis::time_align::phase_arrival_regression_band(
                    phase_curve,
                    200.0,
                    2000.0,
                )
            else {
                debug!(
                    "Auto IR sync: channel '{}' has no usable phase-arrival regression band",
                    channel_name
                );
                continue;
            };

            match roomeq_engine::analysis::time_align::estimate_arrival_from_phase_detailed(
                phase_curve,
                phase_min,
                phase_max,
            ) {
                Ok(arrival_ms) => {
                    channel_arrivals.insert(channel_name.clone(), arrival_ms);
                }
                Err(roomeq_engine::analysis::time_align::PhaseArrivalError::MissingPhase)
                | Err(roomeq_engine::analysis::time_align::PhaseArrivalError::InsufficientBandPoints { .. }) => {
                    debug!(
                        "Auto IR sync: channel '{}' lacks usable phase data in {:.1}-{:.1} Hz",
                        channel_name, phase_min, phase_max
                    );
                }
                Err(err) => {
                    warn!(
                        "Auto IR sync: rejected phase-derived arrival for channel '{}' in {:.1}-{:.1} Hz: {:?}",
                        channel_name, phase_min, phase_max, err
                    );
                }
            }
        }
        if channel_arrivals.len() > 1 {
            info!(
                "Auto IR sync: phase-estimated arrival times for {} channels",
                channel_arrivals.len()
            );
            for (name, arrival) in &channel_arrivals {
                info!(
                    "  Channel '{}': phase-estimated arrival = {:.2} ms",
                    name, arrival
                );
            }
        } else {
            // Clear partial arrivals — not enough channels have phase data
            channel_arrivals.clear();
        }
    }

    // Time alignment: add delay plugins to align all channels to the slowest one
    // This is done PRE-EQ by inserting at the beginning of the plugin chain
    if (config.optimizer.allow_delay() || phase_ir_sync) && channel_arrivals.len() > 1 {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::started(PipelineStepId::TimeAlignment, "Aligning channel timing"),
        )?;
        let arrivals: Vec<f64> = channel_arrivals.values().copied().collect();
        let min_arrival = arrivals.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_arrival = arrivals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let arrival_spread = max_arrival - min_arrival;

        // Warn if arrival time differences are significant (might indicate measurement issues)
        if arrival_spread > ARRIVAL_TIME_WARNING_THRESHOLD_MS {
            warn!(
                "Channel arrival times differ by {:.1} ms (threshold: {:.1} ms). \
                This may indicate measurement issues or very different speaker distances.",
                arrival_spread, ARRIVAL_TIME_WARNING_THRESHOLD_MS
            );
            for (name, arrival) in &channel_arrivals {
                info!("  Channel '{}': arrival time = {:.2} ms", name, arrival);
            }
        }

        // Calculate alignment delays (slowest channel = reference, others get delays)
        let alignment_delays =
            roomeq_engine::analysis::time_align::calculate_alignment_delays(&channel_arrivals);

        // Add delay plugins at the BEGINNING of the chain (pre-EQ)
        for (channel_name, delay_ms) in &alignment_delays {
            // Only add delay plugin if the adjustment is significant (> 0.01 ms = ~0.5 samples at 48kHz)
            let applied = if *delay_ms > 0.01
                && let Some(chain) = channel_chains.get_mut(channel_name)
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
                    &mut channel_results,
                    &mut channel_chains,
                    *delay_ms,
                    false,
                    sample_rate,
                );
                info!(
                    "  Channel '{}': added {:.3} ms delay for time alignment",
                    channel_name, delay_ms
                );
            }
        }
        curves = collect_current_final_curves(&channel_results);
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(PipelineStepId::TimeAlignment, "Channel timing aligned"),
        )?;
    } else if channel_arrivals.is_empty() && config.speakers.len() > 1 {
        info!("No arrival time data (WAV or phase) available for time alignment. Skipping.");
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::TimeAlignment,
                "No arrival time data available for time alignment",
            ),
        )?;
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(PipelineStepId::TimeAlignment, "Time alignment not needed"),
        )?;
    }

    // Spectral channel alignment: fit low-shelf + high-shelf + flat gain to each
    // channel's deviation from the average post-EQ curve. This corrects both broadband
    // level differences and frequency-dependent tilt between channels.
    let spectral_curves: HashMap<String, Curve> = curves
        .iter()
        .filter(|(name, _)| !is_subwoofer_channel(config, name))
        .map(|(name, curve)| (name.clone(), curve.clone()))
        .collect();
    let spectral_reference_curves = channel_results
        .iter()
        .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
        .collect();
    let spectral_band = shared_alignment_fit_band(config, &spectral_reference_curves);
    let broadband_timbre_supported = broadband_matching_within_correction_band(config)
        && broadband_shelves_supported_by_band(spectral_band);
    if spectral_curves.len() > 1 && broadband_timbre_supported {
        // Group EQ has anchored each target to its measured upper band. Use
        // one shared absolute target when applying inter-channel level trims.
        let targets: Option<Vec<Curve>> = spectral_curves
            .keys()
            .map(|name| {
                channel_chains
                    .get(name)?
                    .target_curve
                    .clone()
                    .map(Curve::from)
            })
            .collect();
        if let Some(targets) = targets {
            let mut shared = targets[0].clone();
            shared.spl.fill(0.0);
            for target in &targets {
                shared.spl += &autoeq_core::interpolate_log_space(&shared.freq, target).spl;
            }
            shared.spl /= targets.len() as f64;
            for name in spectral_curves.keys() {
                if let Some(chain) = channel_chains.get_mut(name) {
                    chain.target_curve = Some((&shared).into());
                }
            }
        }
        send_progress(
            observer_shared,
            PipelineStepId::SpectralAlignment,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: "Spectral alignment".to_string(),
                speaker_index: 0,
                total_speakers,
                iteration: 0,
                max_iterations: 0,
                loss: 0.0,
                overall_progress: 0.92,
                message: Some("Spectral channel alignment...".to_string()),
                epa_preference: None,
                step_id: None,
                step_status: None,
            },
        )?;
        let (min_freq, max_freq) = spectral_band;
        // Compute post-EQ mean SPL per channel for the level spread warning
        let mut post_eq_means: HashMap<String, f64> = HashMap::new();
        for (channel_name, final_curve) in &spectral_curves {
            let freqs_f32: Vec<f32> = final_curve.freq.iter().map(|&f| f as f32).collect();
            let spl_f32: Vec<f32> = final_curve.spl.iter().map(|&s| s as f32).collect();
            let post_mean = compute_average_response(
                &freqs_f32,
                &spl_f32,
                Some((min_freq as f32, max_freq as f32)),
            ) as f64;
            post_eq_means.insert(channel_name.clone(), post_mean);
        }

        let means: Vec<f64> = post_eq_means.values().copied().collect();
        let min_mean = means.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_mean = means.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let level_spread = max_mean - min_mean;

        info!(
            "Post-EQ spectral alignment: level spread = {:.2} dB across {} channels",
            level_spread,
            post_eq_means.len()
        );
        for (name, mean) in &post_eq_means {
            info!("  Channel '{}': post-EQ mean SPL = {:.1} dB", name, mean);
        }

        // Warn if level differences are significant (might indicate measurement issues)
        if level_spread > LEVEL_DIFFERENCE_WARNING_THRESHOLD {
            warn!(
                "Channel levels differ by {:.1} dB (threshold: {:.1} dB). \
                This may indicate measurement issues (mic placement, cable problems, etc.).",
                level_spread, LEVEL_DIFFERENCE_WARNING_THRESHOLD
            );
        }

        // Compute spectral alignment (shelf + gain) for each channel
        let alignment_results = roomeq_engine::spectral_align::compute_spectral_alignment(
            &spectral_curves,
            sample_rate,
            min_freq,
            max_freq,
        );
        roomeq_engine::spectral_align::log_spectral_alignment(&alignment_results);

        // Insert alignment plugins after the per-channel PEQ.
        //
        // Shelves and flat-gain are gated independently: a constant SPL shift
        // can never change flatness (the score normalizes by mean), so a
        // legitimate inter-channel level correction must not be discarded just
        // because the shelves would regress flatness.
        for (channel_name, result) in &alignment_results {
            let shelf_filters =
                roomeq_engine::spectral_align::create_alignment_filters(result, sample_rate);

            let (apply_shelves, apply_gain) = if channel_results.contains_key(channel_name) {
                // No topology result yet at this stage: the applied crossover
                // is unknown, so fall back to the configured static value.
                let (score_min, score_max) =
                    final_score_band_for_channel(config, channel_name, None);
                let shelves_ok = should_apply_spectral_shelves(
                    &curves,
                    channel_name,
                    &shelf_filters,
                    sample_rate,
                    score_min,
                    score_max,
                );

                let gain_ok =
                    result.flat_gain_db.abs() >= roomeq_engine::spectral_align::MIN_CORRECTION_DB;
                (shelves_ok, gain_ok)
            } else {
                (false, false)
            };

            if !apply_shelves && !apply_gain {
                continue;
            }

            if let Some(chain) = channel_chains.get_mut(channel_name) {
                let (eq_plugin, gain_plugin) =
                    roomeq_engine::spectral_align::create_alignment_plugins(result, sample_rate);
                if apply_shelves && let Some(eq) = eq_plugin {
                    chain.plugins.push(eq);
                }
                if apply_gain && let Some(gain) = gain_plugin {
                    chain.plugins.push(gain);
                }
            }

            if apply_shelves {
                sync_reported_biquad_adjustment(
                    channel_name,
                    &mut channel_results,
                    &mut channel_chains,
                    &shelf_filters,
                    sample_rate,
                );
            }
            if apply_gain {
                sync_reported_gain_adjustment(
                    channel_name,
                    &mut channel_results,
                    &mut channel_chains,
                    result.flat_gain_db,
                    false,
                    sample_rate,
                );
            }
        }
        curves = collect_current_final_curves(&channel_results);
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(
                PipelineStepId::SpectralAlignment,
                "Spectral channel alignment complete",
            ),
        )?;
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::SpectralAlignment,
                "Spectral channel alignment not needed",
            ),
        )?;
    }

    // ========================================================================
    // Inter-channel timbre matching
    // ========================================================================
    let timbre_config = config.optimizer.inter_channel_timbre_matching.as_ref();
    if let Some(timbre_config) = timbre_config
        && timbre_config.enabled
        && broadband_timbre_supported
    {
        send_progress(
            observer_shared,
            PipelineStepId::InterChannelTimbreMatching,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: "Inter-channel timbre matching".to_string(),
                speaker_index: 0,
                total_speakers,
                iteration: 0,
                max_iterations: 0,
                loss: 0.0,
                overall_progress: 0.93,
                message: Some(format!(
                    "Inter-channel timbre matching (ref: '{}')...",
                    timbre_config.reference_channel
                )),
                epa_preference: None,
                step_id: None,
                step_status: None,
            },
        )?;
        info!(
            "Running inter-channel timbre matching (reference: '{}')...",
            timbre_config.reference_channel
        );

        // Build corrected curves from the current channel results
        let corrected_curves: HashMap<String, Curve> = channel_results
            .iter()
            .filter(|(name, _)| !is_subwoofer_channel(config, name))
            .map(|(name, result)| (name.clone(), result.final_curve.clone()))
            .collect();
        let (fit_min_freq, fit_max_freq) = spectral_band;

        let stage_outcome = match roomeq_engine::inter_channel_timbre_matching::compute_inter_channel_timbre_matching_with_threshold(
            &corrected_curves,
            &timbre_config.reference_channel,
            sample_rate,
            fit_min_freq,
            fit_max_freq,
            timbre_config.min_improvement_db,
        ) {
            Ok(timbre_results) => {
                let applied_count = timbre_results
                    .values()
                    .filter(|result| {
                        result.status == roomeq_engine::inter_channel_timbre_matching::TimbreMatchingChannelStatus::Applied
                    })
                    .count();
                let failed_count = timbre_results
                    .values()
                    .filter(|result| result.status == roomeq_engine::inter_channel_timbre_matching::TimbreMatchingChannelStatus::Failed)
                    .count();
                for (channel_name, timbre_result) in &timbre_results {
                    let plugins = roomeq_engine::inter_channel_timbre_matching::create_timbre_matching_plugins(timbre_result, sample_rate);
                    if !plugins.is_empty()
                        && let Some(chain) = channel_chains.get_mut(channel_name)
                    {
                        for plugin in plugins {
                            chain.plugins.push(plugin);
                        }
                    }
                    if let Some(alignment) = &timbre_result.alignment {
                        let shelf_filters =
                            roomeq_engine::spectral_align::create_alignment_filters(alignment, sample_rate);
                        sync_reported_biquad_adjustment(
                            channel_name,
                            &mut channel_results,
                            &mut channel_chains,
                            &shelf_filters,
                            sample_rate,
                        );
                        if alignment.flat_gain_db.abs() >= roomeq_engine::spectral_align::MIN_CORRECTION_DB
                        {
                            sync_reported_gain_adjustment(
                                channel_name,
                                &mut channel_results,
                                &mut channel_chains,
                                alignment.flat_gain_db,
                                false,
                                sample_rate,
                            );
                        }
                    }
                }
                curves = collect_current_final_curves(&channel_results);
                let status = if failed_count > 0 && applied_count > 0 {
                    StageStatus::Degraded
                } else if failed_count > 0 {
                    StageStatus::Failed
                } else if applied_count > 0 {
                    StageStatus::Applied
                } else {
                    StageStatus::Skipped
                };
                let mut advisories = timbre_results
                    .values()
                    .flat_map(|result| result.advisories.iter().cloned())
                    .filter(|advisory| advisory != "reference_channel")
                    .collect::<Vec<_>>();
                advisories.sort();
                advisories.dedup();
                StageOutcome {
                    checks: Vec::new(),
                    stage: "inter_channel_timbre_matching".to_string(),
                    status,
                    advisories,
                }
            }
            Err(e) => {
                warn!("Inter-channel timbre matching failed: {}", e);
                StageOutcome {
                    checks: Vec::new(),
                    stage: "inter_channel_timbre_matching".to_string(),
                    status: StageStatus::Failed,
                    advisories: vec![format!("invalid_reference: {e}")],
                }
            }
        };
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
        emit_pipeline_event(observer_shared, event)?;
        stage_outcomes.push(stage_outcome);
    }
    if !timbre_config.is_some_and(|config| config.enabled) || !broadband_timbre_supported {
        if timbre_config.is_some_and(|config| config.enabled) {
            stage_outcomes.push(StageOutcome {
                stage: "inter_channel_timbre_matching".into(),
                status: StageStatus::Skipped,
                advisories: vec!["broadband_shelves_outside_supported_band".into()],
                checks: Vec::new(),
            });
        }
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::InterChannelTimbreMatching,
                "Inter-channel timbre matching disabled or outside correction band",
            ),
        )?;
    }

    // ========================================================================
    // Role-aware height-channel alignment
    // ========================================================================
    if let Some(height_config) = config
        .optimizer
        .height_channel_alignment
        .as_ref()
        .filter(|config| config.enabled)
    {
        send_progress(
            observer_shared,
            PipelineStepId::HeightChannelAlignment,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: "Height-channel alignment".to_string(),
                speaker_index: 0,
                total_speakers,
                iteration: 0,
                max_iterations: 0,
                loss: 0.0,
                overall_progress: 0.935,
                message: Some("Aligning overhead channels to role-aware references...".to_string()),
                epa_preference: None,
                step_id: None,
                step_status: None,
            },
        )?;
        let mut height_config = height_config.clone();
        height_config.match_timbre &= broadband_timbre_supported;
        let corrected_curves = collect_current_final_curves(&channel_results);
        let reference_curves = channel_results
            .iter()
            .map(|(name, channel)| (name.clone(), channel.initial_curve.clone()))
            .collect();
        let (fit_min_freq, fit_max_freq) = shared_alignment_fit_band(config, &reference_curves);
        let stage_outcome =
            match roomeq_engine::height_channel_alignment::compute_height_channel_alignment_with_coherence_threshold(
                &corrected_curves,
                &channel_arrivals,
            &height_config,
            sample_rate,
            fit_min_freq,
            fit_max_freq,
            config
                .recording_config
                .as_ref()
                .and_then(|recording| recording.coherence_threshold)
                .map(f64::from)
                .unwrap_or(roomeq_engine::bass_phase_confidence::DEFAULT_COHERENCE_THRESHOLD),
        ) {
                Ok(mut height_results) => {
                    let mut applied_count = 0;
                    let failed_count = height_results
                    .values()
                    .filter(|result| {
                        result.status
                            == roomeq_engine::height_channel_alignment::HeightAlignmentStatus::Failed
                    })
                    .count();
                    for (channel_name, height_result) in &mut height_results {
                        let mut applied = false;
                        if let Some(alignment) = &height_result.alignment {
                            let (eq_plugin, gain_plugin) =
                                roomeq_engine::spectral_align::create_alignment_plugins(
                                    alignment,
                                    sample_rate,
                                );
                            if let Some(chain) = channel_chains.get_mut(channel_name) {
                                if let Some(eq) = eq_plugin {
                                    chain.plugins.push(eq);
                                }
                                if let Some(gain) = gain_plugin {
                                    chain.plugins.push(gain);
                                }
                            }
                            let shelf_filters =
                                roomeq_engine::spectral_align::create_alignment_filters(
                                    alignment,
                                    sample_rate,
                                );
                            sync_reported_biquad_adjustment(
                                channel_name,
                                &mut channel_results,
                                &mut channel_chains,
                                &shelf_filters,
                                sample_rate,
                            );
                            if alignment.flat_gain_db.abs()
                                >= roomeq_engine::spectral_align::MIN_CORRECTION_DB
                            {
                                sync_reported_gain_adjustment(
                                    channel_name,
                                    &mut channel_results,
                                    &mut channel_chains,
                                alignment.flat_gain_db,
                                false,
                                sample_rate,
                            );
                            }
                            applied = true;
                        }
        let delay_applied = config.optimizer.allow_delay()
            && height_result.delay_ms > 0.01
                            && channel_chains.get_mut(channel_name).is_some_and(|chain| {
                                if chain
                                    .plugins
                                    .iter()
                                    .any(|plugin| plugin.plugin_type == "delay")
                                {
                                    height_result
                                        .advisories
                                        .push("height_arrival_already_aligned".to_string());
                                    false
                                } else {
                                    chain.plugins.insert(
                                        0,
                                        output::create_delay_plugin(height_result.delay_ms),
                                    );
                                    true
                                }
                            });
                        if delay_applied {
                            sync_reported_phase_adjustment(
                                channel_name,
                                &mut channel_results,
                                &mut channel_chains,
                                height_result.delay_ms,
                                false,
                                sample_rate,
                            );
                            applied = true;
                        }
                        if applied {
                            applied_count += 1;
                        }
                    }
                    curves = collect_current_final_curves(&channel_results);
                    let mut advisories = height_results
                        .values()
                        .flat_map(|result| result.advisories.iter().cloned())
                        .collect::<Vec<_>>();
                    if height_results.is_empty() {
                        advisories.push("no_height_channels".to_string());
                    }
                    advisories.sort();
                    advisories.dedup();
                    let degraded = advisories.iter().any(|advisory| {
                        advisory.ends_with("_missing")
                            || advisory.ends_with("_untrustworthy")
                            || advisory == "height_objective_acceptance_failed"
                            || advisory == "height_arrives_after_reference"
                            || advisory == "height_delay_limit_exceeded"
                    });
                    let status = if applied_count > 0 && (failed_count > 0 || degraded) {
                        StageStatus::Degraded
                    } else if failed_count > 0 {
                        StageStatus::Failed
                    } else if applied_count > 0 {
                        StageStatus::Applied
                    } else {
                        StageStatus::Skipped
                    };
                    StageOutcome {
                        checks: Vec::new(),
                        stage: "height_channel_alignment".to_string(),
                        status,
                        advisories,
                    }
                }
                Err(error) => StageOutcome {
                    checks: Vec::new(),
                    stage: "height_channel_alignment".to_string(),
                    status: StageStatus::Failed,
                    advisories: vec![format!("height_alignment_failed: {error}")],
                },
            };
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
        emit_pipeline_event(observer_shared, event)?;
        stage_outcomes.push(stage_outcome);
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::HeightChannelAlignment,
                "Height-channel alignment not enabled",
            ),
        )?;
    }

    // ========================================================================
    // Phase Alignment Optimization (Scenario A: WITH Subwoofers)
    // ========================================================================
    // Phase alignment maximizes energy sum in the crossover region by optimizing
    // delay and polarity. This runs BEFORE group delay optimization.
    // Uses the same sub-main pairing logic as GD-Opt v2 (system config or heuristic).
    // (delay_ms, invert_polarity, sub_name) keyed by main speaker name
    let mut phase_alignment_results: HashMap<String, (f64, bool, String)> = HashMap::new();

    if !should_run_standalone_phase_correction(config)
        && config.optimizer.allow_delay()
        && let Some(phase_config) = &config.optimizer.phase_alignment
        && phase_config.enabled
    {
        let pairings = find_sub_main_pairings(config, &curves);

        if pairings.is_empty() {
            warn!("Phase alignment enabled but no valid sub-main pairings found.");
        } else {
            info!("Running phase alignment optimization...");
            send_progress(
                observer_shared,
                PipelineStepId::PhaseAlignment,
                PipelineStepStatus::Started,
                &RoomOptimizationProgress {
                    current_speaker: String::new(),
                    speaker_index: 0,
                    total_speakers: pairings.len(),
                    iteration: 0,
                    max_iterations: 0,
                    loss: 0.0,
                    overall_progress: 0.0,
                    message: Some("Running phase alignment...".to_string()),
                    epa_preference: None,
                    step_id: None,
                    step_status: None,
                },
            )?;

            for (sub_name, main_name) in &pairings {
                let sub_curve = match curves.get(sub_name) {
                    Some(c) => c,
                    None => {
                        warn!(
                            "Subwoofer channel '{}' not found for phase alignment",
                            sub_name
                        );
                        continue;
                    }
                };

                if let Some(speaker_curve) = curves.get(main_name) {
                    // Phase alignment requires phase data
                    if sub_curve.phase.is_some() && speaker_curve.phase.is_some() {
                        match phase_alignment::optimize_phase_alignment(
                            sub_curve,
                            speaker_curve,
                            phase_config,
                        ) {
                            Ok(result) => {
                                info!(
                                    "  Phase alignment '{}' with '{}': delay={:.2}ms, invert={}, improvement={:.2}dB",
                                    main_name,
                                    sub_name,
                                    result.delay_ms,
                                    result.invert_polarity,
                                    result.improvement_db
                                );
                                if phase_alignment_results
                                    .insert(
                                        main_name.clone(),
                                        (result.delay_ms, result.invert_polarity, sub_name.clone()),
                                    )
                                    .is_some()
                                {
                                    warn!(
                                        "Multiple subwoofers mapped to main '{}'; retaining the latest phase-alignment result",
                                        main_name
                                    );
                                }
                            }
                            Err(e) => {
                                warn!("  Phase alignment failed for '{}': {}", main_name, e);
                            }
                        }
                    } else {
                        debug!(
                            "  Skipping phase alignment for '{}': no phase data available",
                            main_name
                        );
                    }
                }
            }
        }
    }

    // Apply phase alignment results. The optimizer returns pairwise relative
    // delays, so resolve all pairs into one absolute non-negative delay schedule
    // before inserting DSP plugins.
    for (speaker_name, (delay_ms, invert, sub_name)) in &phase_alignment_results {
        if *invert {
            let applied = if let Some(chain) = channel_chains.get_mut(speaker_name) {
                // Insert polarity inversion at the beginning of the chain
                let invert_plugin = output::create_gain_plugin_with_invert(0.0, true);
                chain.plugins.insert(0, invert_plugin);
                true
            } else {
                false
            };

            if applied {
                sync_reported_phase_adjustment(
                    speaker_name,
                    &mut channel_results,
                    &mut channel_chains,
                    0.0,
                    true,
                    sample_rate,
                );
                info!("  Applied polarity inversion to '{}'", speaker_name);
            }
        }

        debug!(
            "  Phase alignment constraint: delay('{}') - delay('{}') = {:.3} ms",
            speaker_name, sub_name, delay_ms
        );
    }

    apply_phase_alignment_delay_schedule(
        &phase_alignment_results,
        &mut channel_results,
        &mut channel_chains,
        sample_rate,
    );
    if !phase_alignment_results.is_empty() {
        curves = collect_current_final_curves(&channel_results);
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(PipelineStepId::PhaseAlignment, "Phase alignment complete"),
        )?;
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::PhaseAlignment,
                "Phase alignment not applied",
            ),
        )?;
    }

    // Group Delay Optimization v1 was removed in the 2.0 simplification pass.
    // The redesigned v2 integration runs below, after phase correction and
    // before IR/EPA/metadata generation.

    // Standalone phase correction (rePhase-style)
    if should_run_standalone_phase_correction(config) {
        send_progress(
            observer_shared,
            PipelineStepId::PhaseCorrection,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: "Phase correction".to_string(),
                speaker_index: 0,
                total_speakers,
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
    // Evidence intake runs on every assembly: per-channel operation
    // boundaries are evaluated from declared provenance and attached to the
    // result whether or not phase correction is enabled.
    let mut phase_names: Vec<String> = channel_results.keys().cloned().collect();
    // Canonical order: HashMap iteration is per-process random; sort so
    // `operation_gates` (and hashes over it) are deterministic across runs.
    phase_names.sort();
    let gate_inputs: Vec<crate::evidence_intake::ChannelGateInput<'_>> = phase_names
        .iter()
        .filter_map(|name| {
            channel_results.get(name.as_str()).map(|ch| {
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
    let mut phase_refusals = provisional_decisions;
    if should_run_standalone_phase_correction(config)
        && let Some(ref pc_config) = config.optimizer.phase_correction
    {
        for name in &phase_names {
            if let Some(ch) = channel_results.get_mut(name.as_str())
                && let Some(chain) = channel_chains.get_mut(name.as_str())
                && let Some(gate) = phase_gates.iter().find(|gate| gate.channel == *name)
            {
                phase_refusals.extend(apply_phase_correction(
                    name,
                    ch,
                    chain,
                    pc_config,
                    sample_rate,
                    output_dir,
                    gate,
                    config.optimizer.target_response.as_ref(),
                    config
                        .optimizer
                        .schroeder_split
                        .as_ref()
                        .filter(|split| split.enabled)
                        .map(|split| split.schroeder_freq),
                ));
            }
        }
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(PipelineStepId::PhaseCorrection, "Phase correction complete"),
        )?;
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::PhaseCorrection,
                "Phase correction not enabled",
            ),
        )?;
    }

    if should_run_standalone_phase_correction(config)
        && apply_topology_phase_alignment(
            config,
            &mut channel_results,
            &mut channel_chains,
            observer_shared,
            sample_rate,
        )?
    {
        curves = collect_current_final_curves(&channel_results);
    }

    // ─── GD-Opt v2 integration (Phase GD-5) ──────────────────────────────
    // Run after all earlier phase/EQ stages have updated final_curve, but
    // before IR/EPA/metadata so exported reports reflect the audible chain.
    emit_pipeline_event(
        observer_shared,
        PipelineEvent::started(
            PipelineStepId::GroupDelayOptimization,
            "Running GD optimization",
        ),
    )?;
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
        ),
    )?;
    let group_delay_summary = if config.optimizer.processing_mode == ProcessingMode::PhaseLinear {
        try_run_phase_linear_fir_gd(
            config,
            &mut channel_results,
            &mut channel_chains,
            sample_rate,
            output_dir,
        )
    } else {
        try_run_gd_opt_with_frequency_samples(
            config,
            &mut channel_results,
            &mut channel_chains,
            sample_rate,
            frequency_samples,
        )
    };
    emit_pipeline_event(
        observer_shared,
        PipelineEvent::completed(
            PipelineStepId::GroupDelayOptimization,
            "GD optimization complete",
        ),
    )?;
    if group_delay_summary
        .as_ref()
        .is_some_and(|summary| summary.applied)
    {
        curves = collect_current_final_curves(&channel_results);
    }

    // Compute IR waveforms (pre- and post-correction) for each channel
    send_progress(
        observer_shared,
        PipelineStepId::ImpulseResponseComputation,
        PipelineStepStatus::Started,
        &RoomOptimizationProgress {
            current_speaker: "IR computation".to_string(),
            speaker_index: 0,
            total_speakers,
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
    let ir_total = channel_results.len();
    for (ir_index, (channel_name, result)) in channel_results.iter().enumerate() {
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
        let delay_ms = channel_chains
            .get(channel_name)
            .map(total_chain_delay_ms)
            .unwrap_or(0.0);

        if let Some((pre_ir, post_ir)) =
            roomeq_engine::analysis::ir_waveform::compute_channel_ir_waveforms(
                &result.initial_curve,
                &result.biquads,
                result.fir_coeffs.as_deref(),
                delay_ms,
                sample_rate,
            )
            && let Some(chain) = channel_chains.get_mut(channel_name)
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
        ),
    )?;

    // Aggregate scores
    let avg_pre_score = if !pre_scores.is_empty() {
        pre_scores.iter().sum::<f64>() / pre_scores.len() as f64
    } else {
        0.0
    };
    let avg_post_score = if !post_scores.is_empty() {
        post_scores.iter().sum::<f64>() / post_scores.len() as f64
    } else {
        0.0
    };

    info!(
        "Average pre-score: {:.4}, post-score: {:.4}",
        avg_pre_score, avg_post_score
    );

    // Identify acoustic groups for consistency checks
    let acoustic_groups = identify_acoustic_groups(config);
    for (group_name, group_channels) in &acoustic_groups {
        if group_channels.len() > 1 {
            debug!("Acoustic Group '{}': {:?}", group_name, group_channels);

            // Perform consistency checks between speakers in the same group
            check_group_consistency(group_name, group_channels, &channel_means, &curves);
        }
    }

    let epa_cfg = config.optimizer.epa_config.clone().unwrap_or_default();
    let epa_per_channel = roomeq_engine::output::compute_epa_per_channel(&channel_chains, &epa_cfg);
    let epa_multichannel =
        roomeq_engine::output::compute_epa_multichannel(&channel_chains, &epa_cfg);
    let mixed_phase_per_channel =
        roomeq_engine::output::take_mixed_phase_reports(&mut channel_chains);

    let metadata = OptimizationMetadata {
        final_convolution_sha256: None,
        pre_score: avg_pre_score,
        post_score: avg_post_score,
        algorithm: config.optimizer.algorithm.clone(),
        loss_type: Some(config.optimizer.loss_type.clone()),
        iterations: config.optimizer.max_iter,
        timestamp: chrono::Utc::now().to_rfc3339(),
        inter_channel_deviation: None,
        epa_per_channel,
        epa_multichannel,
        group_delay: group_delay_summary,
        mixed_phase_per_channel,
        perceptual_metrics: None,
        home_cinema_layout: None,
        multi_seat_coverage: None,
        multi_seat_correction: None,
        bass_management: None,
        timing_diagnostics: build_timing_diagnostics(config, &channel_arrivals, &channel_chains),
        ctc: None,
        perceptual_policy: None,
        bootstrap_uncertainty: None,
        validation_bundle: None,
        supporting_source: None,
        correction_acceptance: None,
        audibility_veto: None,
        veto_adjudication: None,
        optimizer_evidence: None,
        stage_outcomes,
        qa_seed_distribution: None,
        effective_config: None,
        t60_flatness_tolerance_s: config.report_t60_tolerance_s(),
        operation_gates: None,

        provisional_decisions: phase_refusals,
        epa_provenance: None,
        playback_summary: None,
    };

    let mut result = RoomOptimizationResult {
        finalized_decisions: None,
        channels: channel_chains,
        channel_results,
        deployed_source_curves: HashMap::new(),
        combined_pre_score: avg_pre_score,
        combined_post_score: avg_post_score,
        metadata,
    };
    result.metadata.operation_gates = Some(phase_gates);

    // Compute inter-channel deviation and optionally correct it
    if curves.len() > 1 {
        send_progress(
            observer_shared,
            PipelineStepId::ChannelMatching,
            PipelineStepStatus::Started,
            &RoomOptimizationProgress {
                current_speaker: "Channel matching".to_string(),
                speaker_index: 0,
                total_speakers,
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
        compute_and_correct_icd(&mut result, config, sample_rate);
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::completed(PipelineStepId::ChannelMatching, "Channel matching complete"),
        )?;
    } else {
        emit_pipeline_event(
            observer_shared,
            PipelineEvent::skipped(
                PipelineStepId::ChannelMatching,
                "Channel matching not needed",
            ),
        )?;
    }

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
    result.metadata.stage_outcomes.push(level_alignment);

    emit_pipeline_event(
        observer_shared,
        PipelineEvent::started(PipelineStepId::MetadataRefresh, "Refreshing reports"),
    )?;
    refresh_final_reports(&mut result, config, sample_rate, sidecar_dir);
    apply_ctc_if_enabled(&mut result, config, sample_rate, output_dir)?;
    crate::export::bind_final_convolution_artifacts(&mut result, sidecar_dir, store, sample_rate)?;
    emit_pipeline_event(
        observer_shared,
        PipelineEvent::completed(PipelineStepId::MetadataRefresh, "Reports refreshed"),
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
