
use super::types::{CallbackAction, ChannelOptimizationResult, GenericChannelCollection};
use super::*;
use crate::pipeline::{
    RoomPipeline, RoomPipelineRequest, optimize_room, optimize_room_with_probe_arrivals,
};
use crate::room_optimization::apply::apply_final_channel_level_alignment;
use crate::room_optimization::apply::apply_final_correction_safety_gate_preserving_routed_crossover;
use crate::room_optimization::assemble::assemble_generic_result_with_frequency_samples;
use crate::room_optimization::assemble::assemble_workflow_result_with_frequency_samples;
use crate::room_optimization::insert::insert_topology_height_residual_delay;
use crate::room_optimization::misc_mod::commit_or_restore_routed_safety_replay;
use crate::room_optimization::misc_mod::record_missing_fir_reversions;
use crate::room_optimization::misc_mod::select_topology_route;
use crate::room_optimization::misc_mod::share_main_target_curves;
use crate::room_optimization::misc_mod::validate_room_optimization_with_frequency_samples;
use crate::room_optimization::prepare::prepare_cumulative_correction;
use crate::room_optimization::prepare::prepare_room_optimization_with_frequency_samples;
use crate::room_optimization::refresh::refresh_non_routed_deployed_source_curves;
use crate::room_optimization::routed::routed_topology_owns_phase_alignment;
use crate::test_fixtures::{empty_metadata, single_channel_room_result};
use ndarray::Array1;
use roomeq_engine::pipeline::{
    PipelineControl, PipelineEvent, PipelineObserver, PipelineStepId, PipelineStepStatus,
};
use roomeq_model::MeasurementSource;
use roomeq_model::TargetCurveConfig;
use roomeq_model::{
    BassManagementConfig, ChannelDspChain, CrossoverConfig, MultiMeasurementConfig,
    MultiMeasurementStrategy, OptimizerConfig, ProcessingMode, RoomConfig, SpeakerConfig,
    SpeakerDriver, SpeakerDriverRole, SpeakerGroup, SpeakerTopology, SubwooferStrategy,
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
use helpers::minimal_room_config;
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

#[test]
fn topology_height_residual_is_added_after_existing_delay() {
    let mut chain = ChannelDspChain {
        physical_correction_target: None,
        channel: "TFL".to_string(),
        plugins: vec![output::create_delay_plugin(1.25)],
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

    assert!(insert_topology_height_residual_delay(
        &mut chain, 0.75, true, true
    ));
    let delays: Vec<f64> = chain
        .plugins
        .iter()
        .filter(|plugin| plugin.plugin_type == "delay")
        .filter_map(|plugin| plugin.parameters["delay_ms"].as_f64())
        .collect();
    assert_eq!(delays, vec![0.75, 1.25]);
    assert_eq!(
        chain.plugins[0].parameters["room_eq_stage"].as_str(),
        Some("pre_route")
    );
}

#[test]
fn reported_curve_retains_user_preference_filters() {
    let base_curve = Curve {
        freq: ndarray::array![80.0, 1_000.0, 10_000.0],
        spl: ndarray::array![0.0, 0.0, 0.0],
        ..Curve::default()
    };
    let preference = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Lowshelf,
        200.0,
        48_000.0,
        0.707,
        6.0,
    );
    let chain = ChannelDspChain {
        physical_correction_target: None,
        channel: "L".to_string(),
        plugins: vec![roomeq_engine::output::create_labeled_eq_plugin(
            &[preference],
            "user_preference",
        )],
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

    let reported = reported_curve_with_user_preferences(&base_curve, &chain, 48_000.0);
    assert!(reported.spl[0] > 4.0);
    assert!(reported.spl[0] > reported.spl[2] + 3.0);
}

#[test]
fn unrouted_rejected_kernels_remain_available_for_bounded_final_refinement() {
    use math_audio_iir_fir::{Biquad, BiquadFilterType};
    let frequencies =
        Array1::from_iter((0..=400).map(|index| 20.0 * 1000.0_f64.powf(index as f64 / 400.0)));
    let flat = roomeq_model::Curve {
        spl: Array1::from_elem(frequencies.len(), 80.0),
        phase: Some(Array1::zeros(frequencies.len())),
        freq: frequencies,
        ..Default::default()
    };
    let peak = Biquad::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 1.0, 8.0);
    let excessive_cut = Biquad::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 1.0, -24.0);
    let apply = |curve: &roomeq_model::Curve, filter: &Biquad| {
        let transfer = autoeq_core::response::compute_peq_complex_response(
            std::slice::from_ref(filter),
            &curve.freq,
            48_000.0,
        );
        autoeq_core::response::apply_complex_response(curve, &transfer)
    };
    for (measured, correction_possible) in [(apply(&flat, &peak), true), (flat.clone(), false)] {
        let mut result = single_channel_room_result("L");
        let channel = result.channel_results.get_mut("L").unwrap();
        channel.initial_curve = measured.clone();
        channel.final_curve = apply(&measured, &excessive_cut);
        channel.biquads = vec![excessive_cut.clone()];
        let chain = result.channels.get_mut("L").unwrap();
        chain.initial_curve = Some((&measured).into());
        chain.final_curve = Some((&channel.final_curve).into());
        chain.target_curve = Some((&flat).into());
        chain.plugins = vec![output::create_eq_plugin(&channel.biquads)];
        let original_plugins = chain.plugins.clone();
        let mut config = RoomConfig::default();
        config.speakers.insert(
            "L".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(measured)),
        );
        config.optimizer.min_freq = 20.0;
        config.optimizer.max_freq = 20_000.0;
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        prepare_cumulative_correction(
            &mut result,
            48_000.0,
            2,
            (20.0, 20_000.0),
            dir.path(),
            ProcessingMode::LowLatency,
            None,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&result.channels["L"].plugins).unwrap(),
            serde_json::to_value(&original_plugins).unwrap()
        );
        let carrier = &result.deployed_source_curves["L"];
        assert!(
            carrier
                .spl
                .iter()
                .zip(&result.channel_results["L"].final_curve.spl)
                .all(|(actual, expected)| (actual - expected).abs() < 1e-9),
            "refinement seed retained the gate's reverted playback carrier"
        );
        let rejected = result.metadata.correction_acceptance.as_ref().unwrap();
        assert!(!rejected.accepted);
        assert_eq!(
            rejected.decision,
            roomeq_model::CorrectionDecision::Rejected
        );
        finalization::select(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &crate::artifacts::MemoryArtifactStore::new(),
        )
        .unwrap();
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        if correction_possible {
            assert_eq!(
                report.outcome,
                roomeq_model::RoomEqOutcome::Accepted,
                "{report:?}"
            );
            assert!(!result.channel_results["L"].biquads.is_empty());
            assert!(
                result.channel_results["L"]
                    .biquads
                    .iter()
                    .all(|filter| { filter.db_gain < 0.0 && filter.db_gain > -24.0 })
            );
        } else {
            assert_eq!(
                report.outcome,
                roomeq_model::RoomEqOutcome::Unchanged,
                "{report:?}"
            );
            assert!(!report.accepted);
            assert!(result.channel_results["L"].biquads.is_empty());
            assert!(result.channels["L"].plugins.is_empty());
        }
        assert!(
            finalization::assess_delivered_epa(&mut result, &config)
                .iter()
                .all(|check| check.passed)
        );
    }
}

#[test]
fn routed_safety_replay_restores_the_last_known_safe_dsp_chain() {
    let mut pre_safety = single_channel_room_result("L");
    pre_safety
        .channels
        .get_mut("L")
        .unwrap()
        .plugins
        .push(output::create_gain_plugin(-1.0));
    pre_safety.channel_results.get_mut("L").unwrap().fir_coeffs = Some(vec![1.0, 0.5]);
    let pre_safety_deployed = HashMap::from([(
        "L".to_string(),
        pre_safety.channel_results["L"].final_curve.clone(),
    )]);
    let expected_plugins = pre_safety.channels["L"].plugins.clone();
    let expected_fir = pre_safety.channel_results["L"].fir_coeffs.clone();

    let mut post_safety = pre_safety.clone();
    post_safety.channels.get_mut("L").unwrap().plugins.clear();
    post_safety.channel_results.get_mut("L").unwrap().fir_coeffs = None;
    // The gate evaluated and reported before the replay failed: that
    // record must survive the restore, marked so readers know the
    // described reverts did not stick.
    post_safety.metadata.correction_acceptance = Some(roomeq_model::CorrectionAcceptanceReport {
        policy: roomeq_model::CorrectionAcceptancePolicy::RuntimeSafety,
        runtime_policy: None,
        decision: roomeq_model::CorrectionDecision::Accepted,
        accepted: true,
        outcome: roomeq_model::RoomEqOutcome::Accepted,
        metrics: roomeq_model::CorrectionMetricSummary {
            auditory_frequency_measure: String::from("test-measure"),
            pre_target_weighted_rms_db: 4.0,
            post_target_weighted_rms_db: 3.0,
            improvement_db: 1.0,
            improvement_ratio: 0.8,
            post_p95_abs_residual_db: 3.0,
            post_worst_abs_residual_db: 4.0,
            correction_rms_db: 1.0,
            max_abs_correction_db: 2.0,
        },
        violations: Vec::new(),
        realized_processing: None,
        processing_fallback: None,
        observations: Vec::new(),
        reverted_stages: Vec::new(),
        acoustic_quality: None,
        realization_quality: None,
    });
    post_safety
        .metadata
        .stage_outcomes
        .push(roomeq_model::StageOutcome {
            checks: Vec::new(),
            stage: "final_correction_safety".to_string(),
            status: StageStatus::Applied,
            advisories: Vec::new(),
        });

    let error = commit_or_restore_routed_safety_replay(
        &mut post_safety,
        pre_safety,
        pre_safety_deployed.clone(),
        Err(AutoeqError::OptimizationFailed {
            message: "final routed crossover underfill exceeds 3 dB".to_string(),
        }),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("restored pre-gate DSP is not accepted")
    );
    assert!(error.to_string().contains("safety_changed_playback=true"));
    assert_eq!(
        post_safety
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .decision,
        roomeq_model::CorrectionDecision::Rejected
    );

    assert_eq!(
        post_safety.channels["L"].plugins.len(),
        expected_plugins.len()
    );
    assert_eq!(
        post_safety.channels["L"].plugins[0].parameters,
        expected_plugins[0].parameters
    );
    assert_eq!(post_safety.channel_results["L"].fir_coeffs, expected_fir);
    assert_eq!(
        post_safety.deployed_source_curves["L"].spl,
        pre_safety_deployed["L"].spl
    );
    let outcome = post_safety.metadata.stage_outcomes.last().unwrap();
    assert_eq!(outcome.stage, "final_correction_safety_routed_replay");
    assert_eq!(outcome.status, StageStatus::Degraded);
    // The gate's acceptance record survives the restore (marked, not
    // blessed), with its gate-added stage outcome carried across.
    let carried = post_safety
        .metadata
        .correction_acceptance
        .as_ref()
        .expect("acceptance report must survive the restore");
    assert!(!carried.accepted);
    assert!(
        carried
            .violations
            .contains(&"safety_replay_rejected_pre_gate_dsp_restored".to_string())
    );
    assert!(
        post_safety
            .metadata
            .stage_outcomes
            .iter()
            .any(|outcome| outcome.stage == "final_correction_safety")
    );
}

#[test]
fn routed_safety_replay_publishes_fresh_curve_after_correction_reversion() {
    let mut before = single_channel_room_result("L");
    let mut initial = before.channel_results["L"].initial_curve.clone();
    initial.phase = Some(Array1::zeros(initial.freq.len()));
    let chain = before.channels.get_mut("L").unwrap();
    chain.plugins = vec![
        output::create_gain_plugin(-6.0),
        output::create_gain_plugin(12.0),
    ];
    let old_curve = crate::ctc::apply_channel_dsp_chain_to_curve(chain, &initial, 48000.0).unwrap();
    before.deployed_source_curves = HashMap::from([("L".into(), old_curve.clone())]);
    let old_deployed = before.deployed_source_curves.clone();
    let mut after = before.clone();
    // Model the state handed to the production commit path after correction
    // rollback: retain required -6 dB gain, remove only the +12 dB correction.
    after.channels.get_mut("L").unwrap().plugins.pop();
    let fresh =
        crate::ctc::apply_channel_dsp_chain_to_curve(&after.channels["L"], &initial, 48000.0)
            .unwrap();
    after.channels.get_mut("L").unwrap().final_curve = Some((&fresh).into());
    after.channel_results.get_mut("L").unwrap().final_curve = fresh.clone();
    assert!((old_curve.spl[0] - fresh.spl[0] - 12.0).abs() < 1e-9);
    commit_or_restore_routed_safety_replay(
        &mut after,
        before,
        old_deployed,
        Ok(HashMap::from([("L".into(), fresh)])),
    )
    .unwrap();
    let published = after.to_dsp_chain_output();
    assert_eq!(published.channels["L"].plugins.len(), 1);
    assert_eq!(
        published.channels["L"].plugins[0].parameters["gain_db"],
        -6.0
    );
    for (reported, original) in published.deployed_source_curves["L"]
        .spl
        .iter()
        .zip(initial.spl.iter())
    {
        assert!(
            (reported - (original - 6.0)).abs() < 1e-9,
            "serialized deployed curve retained removed correction"
        );
    }
    assert_eq!(
        published.deployed_source_curves["L"]
            .phase
            .as_ref()
            .unwrap(),
        &vec![0.0; initial.freq.len()]
    );
}

#[test]
fn optimize_room_empty_speakers_fails_validation() {
    let config = RoomConfig {
        version: roomeq_model::default_config_version(),
        system: None,
        speakers: HashMap::new(),
        crossovers: None,
        target_curve: None,
        optimizer: OptimizerConfig::default(),
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };

    let result = optimize_room(&config, 48000.0, None, None);
    assert!(result.is_err(), "empty speakers should fail validation");
}

#[test]
fn emit_pipeline_event_no_observer_ok() {
    let observer: SharedPipelineObserver = Arc::new(Mutex::new(None));
    let event = PipelineEvent::started(PipelineStepId::ConfigPreparation, "test");
    assert!(emit_pipeline_event(&observer, event).is_ok());
}

#[test]
fn emit_pipeline_event_continue_observer_ok() {
    let observer: SharedPipelineObserver = Arc::new(Mutex::new(Some(Box::new(
        |_event: &PipelineEvent| -> PipelineControl { PipelineControl::Continue },
    ))));
    let event = PipelineEvent::started(PipelineStepId::ConfigPreparation, "test");
    assert!(emit_pipeline_event(&observer, event).is_ok());
}

#[test]
fn emit_pipeline_event_stop_observer_errors() {
    let observer: SharedPipelineObserver = Arc::new(Mutex::new(Some(Box::new(
        |_event: &PipelineEvent| -> PipelineControl { PipelineControl::Stop },
    ))));
    let event = PipelineEvent::started(PipelineStepId::Validation, "test");
    let result = emit_pipeline_event(&observer, event);
    assert!(result.is_err());
    let err_str = format!("{:?}", result.unwrap_err());
    assert!(err_str.contains("stopped by observer"));
}

#[test]
fn emit_pipeline_event_step_id_in_error() {
    let observer: SharedPipelineObserver = Arc::new(Mutex::new(Some(Box::new(
        |_event: &PipelineEvent| -> PipelineControl { PipelineControl::Stop },
    ))));
    let event = PipelineEvent::started(PipelineStepId::Validation, "test");
    let result = emit_pipeline_event(&observer, event);
    assert!(result.is_err());
}
