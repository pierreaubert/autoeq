use super::types::{CallbackAction, ChannelOptimizationResult, GenericChannelCollection};
use super::*;
use crate::pipeline::{
    RoomPipeline, RoomPipelineRequest, optimize_room,
};
use crate::room_optimization::apply::apply_final_channel_level_alignment;
use crate::room_optimization::apply::apply_final_correction_safety_gate_preserving_routed_crossover;
use crate::room_optimization::assemble::assemble_generic_result_with_frequency_samples;
use crate::room_optimization::assemble::assemble_workflow_result_with_frequency_samples;
use crate::room_optimization::misc_mod::record_missing_fir_reversions;
use crate::room_optimization::misc_mod::select_topology_route;
use crate::room_optimization::misc_mod::share_main_target_curves;
use crate::room_optimization::misc_mod::validate_room_optimization_with_frequency_samples;
use crate::room_optimization::prepare::prepare_room_optimization_with_frequency_samples;
use crate::room_optimization::refresh::refresh_non_routed_deployed_source_curves;
use crate::room_optimization::routed::routed_topology_owns_phase_alignment;
use crate::test_fixtures::{empty_metadata, single_channel_room_result};
use ndarray::Array1;
use roomeq_engine::pipeline::{
    PipelineControl, PipelineEvent, PipelineStepId, PipelineStepStatus,
};
use roomeq_model::MeasurementSource;
use roomeq_model::TargetCurveConfig;
use roomeq_model::{
    BassManagementConfig, ChannelDspChain, CrossoverConfig, MultiMeasurementConfig,
    MultiMeasurementStrategy, OptimizerConfig, ProcessingMode, RoomConfig, SpeakerConfig, SpeakerGroup, SubwooferStrategy,
    SubwooferSystemConfig, SystemConfig, SystemModel,
};
use std::collections::HashMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

include!("tests/topology.rs");
include!("tests/pipeline.rs");
include!("tests/processing_modes.rs");
include!("tests/observers.rs");
include!("tests/workflows.rs");

#[path = "tests/helpers.rs"]
mod helpers;

use helpers::base_room_config;
use helpers::flat_curve;
use helpers::observer_none;
use helpers::stereo_speakers;

#[test]
fn generic_group_final_level_uses_target_without_deployed_source_curves() {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let target = result.channel_results["L"].initial_curve.clone();
    result.channel_results.get_mut("L").unwrap().final_curve.spl += 5.0;
    let chain = result.channels.get_mut("L").unwrap();
    chain.drivers = Some(Vec::new());
    chain.target_curve = Some((&target).into());
    let mut config = RoomConfig::default();
    config.optimizer.max_freq = 200.0;
    let outcome =
        apply_final_channel_level_alignment(&mut result, &config, 48_000.0, Path::new("."))
            .unwrap();
    assert_eq!(outcome.status, StageStatus::Applied);
    assert!((result.channel_results["L"].final_curve.spl[10] - target.spl[10]).abs() < 1e-9);
    assert!(
        result.channels["L"]
            .plugins
            .iter()
            .any(|plugin| plugin.plugin_type == "gain"
                && plugin.parameters["gain_db"].as_f64() == Some(-5.0))
    );
}

#[test]
fn mixed_phase_missing_fir_is_scoped_degradation() {
    for has_phase in [false, true] {
        for taps in [None, Some(Vec::new()), Some(vec![1.0])] {
            let mut result = crate::test_fixtures::single_channel_room_result("left");
            let channel = result.channel_results.get_mut("left").unwrap();
            channel.initial_curve.phase =
                has_phase.then(|| ndarray::Array1::zeros(channel.initial_curve.freq.len()));
            channel.fir_coeffs = taps.clone();
            let curve = channel.initial_curve.clone();
            let mut acceptance = roomeq_engine::quality::evaluate_correction_acceptance(
                &curve,
                &curve,
                &curve,
                None,
                roomeq_model::CorrectionAcceptancePolicy::RuntimeSafety,
            )
            .unwrap();
            acceptance.accepted = true;
            acceptance.decision = roomeq_model::CorrectionDecision::Accepted;
            acceptance.refresh_outcome();
            result.metadata.correction_acceptance = Some(acceptance);
            let before_channels = serde_json::to_value(&result.channels).unwrap();
            record_missing_fir_reversions(&mut result, ProcessingMode::LowLatency, false);
            assert!(result.metadata.stage_outcomes.is_empty());
            record_missing_fir_reversions(&mut result, ProcessingMode::MixedPhase, false);
            let report = result.metadata.correction_acceptance.as_ref().unwrap();
            let missing = taps.as_ref().is_none_or(Vec::is_empty);
            assert_eq!(
                report.accepted, !missing,
                "mixed-phase acceptance must reflect whether a FIR was delivered"
            );
            if missing {
                assert_eq!(
                    report.decision,
                    roomeq_model::CorrectionDecision::RevertedStage
                );
                assert_eq!(report.reverted_stages, vec!["left:fir"]);
                assert!(
                    report
                        .violations
                        .contains(&"mixed_phase_fir_safety_reverted".into())
                );
                let stage = result.metadata.stage_outcomes.last().unwrap();
                assert_eq!(stage.stage, "mixed_phase_fir_generation");
                assert_eq!(stage.status, roomeq_model::StageStatus::Degraded);
                assert!(stage.advisories.iter().any(|v| v.contains("left:fir")));
            } else {
                assert!(result.metadata.stage_outcomes.is_empty());
            }
            assert_eq!(
                serde_json::to_value(&result.channels).unwrap(),
                before_channels
            );
        }
    }
}

#[test]
fn hybrid_missing_fir_is_scoped_degradation_only_when_fir_requested() {
    // Regression: Hybrid accepted an IIR-only result with no recorded FIR
    // stage (medium_stereo_2_0 mixed coverage case).
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    result.channel_results.get_mut("left").unwrap().fir_coeffs = None;
    let curve = result.channel_results["left"].initial_curve.clone();
    let mut acceptance = roomeq_engine::quality::evaluate_correction_acceptance(
        &curve,
        &curve,
        &curve,
        None,
        roomeq_model::CorrectionAcceptancePolicy::RuntimeSafety,
    )
    .unwrap();
    acceptance.accepted = true;
    acceptance.decision = roomeq_model::CorrectionDecision::Accepted;
    acceptance.refresh_outcome();
    result.metadata.correction_acceptance = Some(acceptance);

    record_missing_fir_reversions(&mut result, ProcessingMode::Hybrid, false);
    assert!(result.metadata.stage_outcomes.is_empty());
    assert!(
        result
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .accepted
    );

    record_missing_fir_reversions(&mut result, ProcessingMode::Hybrid, true);
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert!(!report.accepted);
    assert_eq!(
        report.decision,
        roomeq_model::CorrectionDecision::RevertedStage
    );
    assert_eq!(report.reverted_stages, vec!["left:fir"]);
    assert!(
        report
            .violations
            .contains(&"hybrid_fir_safety_reverted".into())
    );
    let stage = result.metadata.stage_outcomes.last().unwrap();
    assert_eq!(stage.stage, "hybrid_fir_generation");
    assert_eq!(stage.status, roomeq_model::StageStatus::Degraded);
}

#[test]
fn route_owned_topology_owns_main_sub_phase_alignment() {
    let mut route_plugin = output::create_gain_plugin(0.0);
    route_plugin.parameters["room_eq_stage"] = serde_json::json!("route_owned");
    let routed_chain = ChannelDspChain {
        physical_correction_target: None,
        channel: "LFE".to_string(),
        plugins: vec![route_plugin],
        drivers: None,
        initial_curve: None,
        final_curve: None,
        eq_response: None,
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
        target_curve: None,
        early_late_curves: None,
    };
    let routed = HashMap::from([("LFE".to_string(), routed_chain)]);

    assert!(routed_topology_owns_phase_alignment(&routed));
    assert!(!routed_topology_owns_phase_alignment(&HashMap::new()));
}

#[test]
fn final_channel_level_refreshes_non_routed_curves_but_preserves_generic_sentinel() {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let stale = result.channel_results["L"].final_curve.clone();
    result.deployed_source_curves = HashMap::from([("L".to_string(), stale)]);
    result
        .channels
        .get_mut("L")
        .unwrap()
        .plugins
        .push(output::create_gain_plugin(3.0));
    refresh_non_routed_deployed_source_curves(&mut result, 48_000.0, Path::new(".")).unwrap();
    for (realized, initial) in result.deployed_source_curves["L"]
        .spl
        .iter()
        .zip(result.channel_results["L"].initial_curve.spl.iter())
    {
        assert!((realized - initial - 3.0).abs() < 1.0e-9);
    }

    let mut generic = crate::test_fixtures::single_channel_room_result("L");
    generic.channels.get_mut("L").unwrap().drivers = Some(Vec::new());
    assert!(generic.deployed_source_curves.is_empty());
    refresh_non_routed_deployed_source_curves(&mut generic, 48_000.0, Path::new(".")).unwrap();
    assert!(generic.deployed_source_curves.is_empty());
}

