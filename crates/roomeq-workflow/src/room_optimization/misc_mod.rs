
use log::warn;
use roomeq_engine::{PipelineEvent, PipelineStepId, output};
use roomeq_model::{
    AutoeqError, ChannelDspChain, Curve, ProcessingMode, Result, RoomConfig, SpeakerConfig,
    StageOutcome, StageStatus, SystemModel,
};
use std::collections::HashMap;
#[cfg(test)]
use std::path::Path;

use super::helpers::is_subwoofer_channel;
use super::helpers::validate_room_config_or_fail_with_frequency_samples;
use super::room_optimization_progress::SharedPipelineObserver;
use super::room_optimization_progress::emit_pipeline_event;
pub use super::room_optimization_result::*;
pub use super::types::*;

#[cfg(test)]
pub(crate) fn rebuild_routed_pruning_test_candidate(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    held_out: &HashMap<String, Vec<Curve>>,
    sample_rate: f64,
    directory: &Path,
) -> Result<()> {
    let baseline = result.clone();
    let captures = super::seat_replay::capture_training(config)?;
    super::finalization::rebuild(result, config, held_out, sample_rate, directory)?;
    match super::seat_replay::validate_candidate_final_seats(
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
            let store = crate::artifacts::MemoryArtifactStore::new();
            super::finalization::publish_baseline(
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
    super::finalization::run_full_strength_output_attenuation_trial_for_test(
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
    let captures = super::seat_replay::capture_training(config)?;
    let store = crate::artifacts::MemoryArtifactStore::new();
    super::finalization::publish_baseline(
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

pub(super) fn should_run_standalone_phase_correction(config: &RoomConfig) -> bool {
    config.optimizer.processing_mode != ProcessingMode::MixedPhase
        && config.optimizer.phase_correction.is_some()
}

pub(super) fn validate_room_optimization_with_frequency_samples(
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

pub(super) fn select_topology_route(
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

pub(super) fn reported_curve_with_user_preferences(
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

/// True when logical inputs flow through the routed per-input bass-management
/// executor (per-driver sub filters, deployed splice acceptance). That is
/// HomeCinema and Stereo systems with subwoofers: stereo 2.x with a sub group
/// runs the same HomeCinemaExecutor path, so its post-route DSP (arrival
/// alignment delays, logical-input plugin staging, height residual delays)
/// needs the same pre-route staging, or a mains-only delay shifts just one
/// splice branch after the joint calibration and recreates a crossover
/// cancellation that the final replay then rejects.
pub(super) fn uses_routed_home_cinema_inputs(config: &RoomConfig) -> bool {
    config.system.as_ref().is_some_and(|system| {
        matches!(system.model, SystemModel::HomeCinema | SystemModel::Stereo)
            && system.subwoofers.is_some()
    })
}

pub(super) fn stage_logical_input_plugins(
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

pub(super) fn create_time_alignment_plugin(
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

/// The induced-group-delay budget an enabled GD-Opt stage is explicitly
/// allowed to spend: its configured `max_delay_ms`. `None` when group-delay
/// optimization is disabled, leaving the runtime acceptance policy's default
/// side-effect limit in force.
pub(super) fn group_delay_budget_ms(config: &RoomConfig) -> Option<f64> {
    config
        .optimizer
        .group_delay
        .as_ref()
        .filter(|gd| gd.enabled)
        .map(|gd| gd.max_delay_ms)
}

pub(super) fn retained_fir_coeffs_by_channel(
    result: &RoomOptimizationResult,
) -> HashMap<String, Vec<f64>> {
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

pub(super) fn commit_or_restore_routed_safety_replay(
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

/// Publish one shared target for every main channel after level alignment.
///
/// Per-channel design anchors each target to its own measured band, but the
/// topology level-alignment stages then move every final to a common level.
/// Without this step the serialized targets keep their pre-alignment levels
/// (one divergent line per speaker) even though the finals share one basis.
/// This mirrors the generic assembly's shared-target step. Subwoofer
/// channels keep their own targets.
pub(super) fn share_main_target_curves(result: &mut RoomOptimizationResult, config: &RoomConfig) {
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

/// Record an explicit degradation when a FIR-bearing mode delivers no FIR.
///
/// MixedPhase always owes its excess-phase FIR; Hybrid owes its residual
/// FIR only when FIR processing was configured. Accepting an IIR-only
/// result under either label would misstate the delivered processing,
/// so missing taps revert the affected stage instead of passing silent.
pub(super) fn record_missing_fir_reversions(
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

pub(super) fn phase_arrivals_for_channels_with_frequency_samples(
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
            let source = super::gd::source_for_output_channel(config, channel_name)?;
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
