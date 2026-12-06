
use crate::chain_realization::CorrectionStage;
use crate::chain_realization::align_target_level;
use crate::chain_realization::apply_logical_channel_chain;
use crate::chain_realization::correction_stages;
use crate::chain_realization::evaluate_passband_correction_acceptance;
use crate::chain_realization::mean_channel_scores;
use crate::chain_realization::remove_correction_stage;
use crate::chain_realization::route_passband;
use std::path::Path;

use super::apply::apply_ctc_if_enabled;
use super::apply::apply_final_correction_safety_gate;
use super::helpers::reconcile_group_delay_summary;
use super::helpers::sanity_check_result;
use super::helpers::scale_positive_eq_plugin_gains;
use super::helpers::sync_chain_reported_curve;
use super::refresh::refresh_optimizer_evidence;
use super::runtime::runtime_acceptance_evidence;
use super::runtime::runtime_temporal_quality_evidence;

#[test]
fn routing_removal_preserves_all_original_support_before_residual_fir() {
    let mut initial = autoeq_core::Curve {
        freq: ndarray::Array1::from_vec(vec![20.0, 40.0, 80.0, 160.0, 200.0]),
        spl: ndarray::Array1::from_elem(5, 80.0),
        phase: Some(ndarray::Array1::zeros(5)),
        ..Default::default()
    };
    initial.resolution = initial
        .retained_resolution()
        .with_smoothing(vec![(20.0, 4.0), (200.0, 4.0)]);
    let grid = ndarray::Array1::linspace(20.0, 200.0, 128);
    let initial = autoeq_core::interpolate_response(&grid, &initial);
    // These derived operands intentionally have no original annotation;
    // their dense axes must not erase the retained initial support.
    let baseline = autoeq_core::Curve {
        freq: grid.clone(),
        spl: ndarray::Array1::from_elem(128, 77.0),
        phase: Some(ndarray::Array1::from_elem(128, -30.0)),
        ..Default::default()
    };
    let realized = autoeq_core::Curve {
        freq: grid,
        spl: ndarray::Array1::from_elem(128, 76.0),
        phase: Some(ndarray::Array1::from_elem(128, -45.0)),
        ..Default::default()
    };
    let corrected = super::remove_routing_transfer(&initial, &baseline, &realized).unwrap();
    assert_eq!(
        corrected.retained_resolution().width_octaves(80.0),
        Some(4.0)
    );
    assert!(
        corrected
            .spl
            .iter()
            .all(|level| (level - 79.0).abs() < 1e-10)
    );
    assert!(
        corrected
            .phase
            .unwrap()
            .iter()
            .all(|phase| (phase + 15.0).abs() < 1e-10)
    );
}

use super::*;
use crate::test_fixtures::{empty_metadata, single_channel_room_result};
use roomeq_engine::OptimizerRunEvidence;
use roomeq_engine::quality::CorrectionDecision;
use roomeq_model::{CtcConfig, RoomConfig, SystemConfig, SystemModel};
use std::collections::HashMap;

#[test]
fn six_channel_score_is_identical_for_opposite_accumulation_orders() {
    let names = ["C", "L", "R", "SL", "SR", "Sub1"];
    let values = [3.8_f64, 4.7, 5.3, 6.9, 7.1, 12.6];
    let forward = values.iter().sum::<f64>() / values.len() as f64;
    let reverse = values.iter().rev().sum::<f64>() / values.len() as f64;
    assert_ne!(forward.to_bits(), reverse.to_bits());

    let template = single_channel_room_result("L")
        .channel_results
        .remove("L")
        .unwrap();
    let mut channels = Vec::new();
    for (i, name) in names.into_iter().enumerate() {
        let mut channel = template.clone();
        channel.name = name.to_owned();
        channel.pre_score = values[i];
        channel.post_score = values[values.len() - 1 - i];
        channels.push(channel);
    }
    let entries = channels.iter().map(|ch| (&ch.name, ch));
    assert_eq!(mean_channel_scores(entries.clone()), (forward, reverse));
    assert_eq!(mean_channel_scores(entries.rev()), (forward, reverse));
}

#[test]
fn sole_physical_target_keeps_absolute_plane_through_final_safety_gate() {
    let mut raw = crate::test_fixtures::flat_curve();
    raw.spl.fill(80.0);
    let mut calibrated_initial = raw.clone();
    calibrated_initial.spl.fill(82.0);
    let mut target = raw.clone();
    target.spl.fill(85.0);
    let directory = tempfile::tempdir().unwrap();
    for (gain, expected_post_rms, expected_accepted) in [(4.0, 1.0, true), (8.0, 5.0, false)] {
        let mut result = single_channel_room_result("left");
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.initial_curve = raw.clone();
        channel.final_curve = raw.clone();
        channel.final_curve.spl.fill(80.0 + gain);
        channel.pre_score = 0.0;
        channel.post_score = 0.0;
        let chain = result.channels.get_mut("left").unwrap();
        chain.target_curve = None;
        chain.physical_correction_target = Some(roomeq_model::PhysicalCorrectionTarget {
            curve: (&target).into(),
            measurement_alignment_gain_db: 2.0,
        });
        let mut correction = roomeq_engine::output::create_gain_plugin(gain);
        correction.parameters["room_eq_correction_gain"] = serde_json::json!(true);
        chain.plugins = vec![correction];
        let mut calibrated_post = calibrated_initial.clone();
        calibrated_post.spl.fill(82.0 + gain);
        let direct = evaluate_passband_correction_acceptance(
            chain,
            &calibrated_initial,
            &calibrated_post,
            &target,
            3,
            (100.0, 500.0),
        )
        .unwrap();
        // Constant spectra independently give |82-85|=3 and |82+gain-85|.
        assert!((direct.metrics.pre_target_weighted_rms_db - 3.0).abs() < 1e-9);
        assert!((direct.metrics.post_target_weighted_rms_db - expected_post_rms).abs() < 1e-9);
        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (100.0, 500.0),
            directory.path(),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );
        let actual = result.metadata.correction_acceptance.as_ref().unwrap();
        assert!(
            (actual.metrics.pre_target_weighted_rms_db - 3.0).abs() < 1e-9,
            "{actual:?}"
        );
        assert!(
            (actual.metrics.post_target_weighted_rms_db - expected_post_rms).abs() < 1e-9,
            "{actual:?}"
        );
        assert_eq!(actual.accepted, expected_accepted, "{actual:?}");
        assert!(result.channels["left"].target_curve.is_none());
        assert_eq!(
            result.channels["left"]
                .physical_correction_target
                .as_ref()
                .unwrap()
                .curve
                .spl,
            vec![85.0; target.freq.len()]
        );
    }
}

#[test]
fn routed_post_eq_main_gate_protects_response_above_the_splice_window() {
    let room = single_channel_room_result("L");
    let mut chain = room.channels["L"].clone();
    chain.plugins = vec![roomeq_engine::topology::mark_route_owned_plugin(
        roomeq_engine::output::create_crossover_plugin("LR24", 80.0, "high"),
    )];
    let initial = roomeq_model::Curve {
        freq: ndarray::array![20.0, 40.0, 80.0, 120.0, 160.0, 300.0, 1000.0, 2000.0],
        spl: ndarray::Array1::from_elem(8, 80.0),
        ..Default::default()
    };
    chain.target_curve = Some((&initial).into());
    let mut post = initial.clone();
    post.spl[3] += 10.0;
    assert_eq!(
        route_passband(&chain, &initial, (20.0, 2000.0)),
        Some((100.0, 2000.0))
    );
    let ordinary = evaluate_passband_correction_acceptance(
        &chain,
        &initial,
        &post,
        &initial,
        12,
        (20.0, 2000.0),
    )
    .unwrap();
    assert!(
        ordinary.metrics.post_target_weighted_rms_db > ordinary.metrics.pre_target_weighted_rms_db
    );
    chain
        .plugins
        .push(roomeq_engine::topology::mark_plugin_stage(
            roomeq_engine::output::create_labeled_eq_plugin(&[], "post_eq"),
            "pre_route",
        ));
    assert_eq!(
        route_passband(&chain, &initial, (20.0, 2000.0)),
        Some((160.0, 2000.0))
    );
    let splice = evaluate_passband_correction_acceptance(
        &chain,
        &initial,
        &post,
        &initial,
        12,
        (20.0, 2000.0),
    )
    .unwrap();
    assert!(splice.metrics.post_target_weighted_rms_db < 1e-9);
    post.spl[6] += 10.0;
    let outside = evaluate_passband_correction_acceptance(
        &chain,
        &initial,
        &post,
        &initial,
        12,
        (20.0, 2000.0),
    )
    .unwrap();
    assert!(
        outside.metrics.post_target_weighted_rms_db > outside.metrics.pre_target_weighted_rms_db
    );
    chain.plugins[1].parameters["room_eq_stage"] = serde_json::json!("post_route");
    assert_eq!(
        route_passband(&chain, &initial, (20.0, 2000.0)),
        Some((100.0, 2000.0))
    );
}

#[test]
fn baseline_restoration_strips_marked_padding_but_keeps_structural_delays() {
    let mut padding = roomeq_engine::output::create_delay_plugin(4.86);
    padding
        .parameters
        .as_object_mut()
        .expect("delay parameters are an object")
        .insert(
            "label".to_string(),
            serde_json::json!(crate::delay_compile::COMPILE_PADDING_LABEL),
        );
    assert!(super::is_baseline_correction(&padding));
    let structural = roomeq_engine::output::create_delay_plugin(4.86);
    assert!(!super::is_baseline_correction(&structural));
}

#[test]
fn baseline_restoration_keeps_deployed_safety_but_strips_correction() {
    // Tagged safety gains stay: deployment headroom is not correction.
    let mut safety = roomeq_engine::output::create_gain_plugin(-5.0);
    safety.parameters["room_eq_correction_gain"] = serde_json::json!(true);
    safety.parameters["room_eq_safety_gain"] = serde_json::json!(true);
    assert!(!super::is_baseline_correction(&safety));
    // Labeled post-DSP headroom safety has no flag; still deployment.
    let mut post_dsp = roomeq_engine::output::create_gain_plugin(-5.89);
    post_dsp.parameters["label"] = serde_json::json!("post_dsp_output_headroom_safety");
    assert!(!super::is_baseline_correction(&post_dsp));
    // Untagged correction gains and alignment still strip.
    let mut correction_gain = roomeq_engine::output::create_gain_plugin(-2.0);
    correction_gain.parameters["room_eq_correction_gain"] = serde_json::json!(true);
    assert!(super::is_baseline_correction(&correction_gain));
    let mut alignment = roomeq_engine::output::create_gain_plugin(-0.5);
    alignment.parameters["label"] = serde_json::json!("final_channel_level_alignment");
    assert!(super::is_baseline_correction(&alignment));
}

#[test]
fn sync_chain_reported_curve_replaces_stale_eq_response() {
    let mut result = single_channel_room_result("left");
    let initial = result.channel_results["left"].initial_curve.clone();
    let mut deployed = initial.clone();
    deployed.spl.mapv_inplace(|spl| spl - 1.25);

    let chain = result.channels.get_mut("left").unwrap();
    chain.initial_curve = Some((&initial).into());
    chain.eq_response = chain.initial_curve.clone();
    sync_chain_reported_curve(chain, &deployed);

    let final_curve = chain.final_curve.as_ref().unwrap();
    assert_eq!(final_curve.spl, deployed.spl.to_vec());
    assert!(
        chain
            .eq_response
            .as_ref()
            .unwrap()
            .spl
            .iter()
            .all(|gain| (*gain + 1.25).abs() < 1.0e-12)
    );
}

#[test]
fn final_chain_boost_limiter_scales_only_positive_eq_gains() {
    let mut result = single_channel_room_result("L");
    let chain = result.channels.get_mut("L").unwrap();
    chain.plugins = vec![roomeq_model::PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: serde_json::json!({
            "filters": [
                {"filter_type": "peak", "freq": 1000.0, "q": 1.0, "db_gain": 8.0},
                {"filter_type": "peak", "freq": 2000.0, "q": 1.0, "db_gain": -4.0}
            ]
        }),
    }];

    assert!(scale_positive_eq_plugin_gains(chain, 0.5));
    let filters = chain.plugins[0].parameters["filters"].as_array().unwrap();
    assert_eq!(filters[0]["db_gain"].as_f64(), Some(4.0));
    assert_eq!(filters[1]["db_gain"].as_f64(), Some(-4.0));
}

#[test]
fn target_level_alignment_ignores_a_band_limited_stopband() {
    let reference = roomeq_model::Curve {
        freq: ndarray::array![20.0, 80.0, 120.0, 1_000.0],
        spl: ndarray::array![80.0, 79.0, 76.0, 20.0],
        ..Default::default()
    };
    let mut target = roomeq_model::Curve {
        freq: reference.freq.clone(),
        spl: ndarray::array![0.0, -1.0, -2.0, -3.0],
        ..Default::default()
    };

    align_target_level(&reference, &mut target);

    assert!(
        target.spl[0] > 75.0,
        "deep stopband must not pull the target down: {:?}",
        target.spl
    );
}

#[test]
fn passband_acceptance_preserves_an_explicit_design_target_level() {
    let room = single_channel_room_result("L");
    let mut chain = room.channels["L"].clone();
    let initial = roomeq_model::Curve {
        freq: ndarray::array![100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 220.0],
        spl: ndarray::array![81.0, 81.1, 81.2, 81.3, 81.4, 81.5, 81.6, 75.0],
        ..Default::default()
    };
    let mut target = initial.clone();
    target.spl.fill(80.0);
    chain.target_curve = Some((&target).into());
    let report = evaluate_passband_correction_acceptance(
        &chain,
        &initial,
        &target,
        &target,
        12,
        (100.0, 160.0),
    )
    .unwrap();
    assert!(
        report.metrics.post_target_weighted_rms_db < 1e-10,
        "cropping must not redefine the calibrated design target: {:?}",
        report.metrics
    );
}

#[test]
fn passband_acceptance_aligns_an_explicit_target_grid() {
    let room = single_channel_room_result("L");
    let mut chain = room.channels["L"].clone();
    let initial = roomeq_model::Curve {
        freq: ndarray::array![100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0],
        spl: ndarray::array![81.0, 81.1, 81.2, 81.3, 81.4, 81.5, 81.6],
        ..Default::default()
    };
    let target = roomeq_model::Curve {
        freq: ndarray::array![100.0, 125.0, 160.0],
        spl: ndarray::array![80.0, 80.0, 80.0],
        ..Default::default()
    };
    let mut post = initial.clone();
    post.spl.fill(80.0);
    chain.target_curve = Some((&target).into());
    let report = evaluate_passband_correction_acceptance(
        &chain,
        &initial,
        &post,
        &target,
        12,
        (100.0, 160.0),
    )
    .expect("explicit targets may retain their native grid");
    assert!(report.metrics.post_target_weighted_rms_db < 1e-10);
    let mut unsupported = target.clone();
    unsupported.freq[0] = 105.0;
    assert!(
        evaluate_passband_correction_acceptance(
            &chain,
            &initial,
            &post,
            &unsupported,
            12,
            (100.0, 160.0),
        )
        .is_none(),
        "do not extrapolate missing low-frequency target support"
    );
    unsupported = target.clone();
    unsupported.freq[2] = 155.0;
    assert!(
        evaluate_passband_correction_acceptance(
            &chain,
            &initial,
            &post,
            &unsupported,
            12,
            (100.0, 160.0),
        )
        .is_none(),
        "do not narrow the band to missing high-frequency target support"
    );
}

#[test]
fn veto_metadata_round_trips_through_dsp_chain_output() {
    let mut result = single_channel_room_result("left");
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.audibility_veto = vec![roomeq_model::FilterVetoVerdict {
        index: 2,
        center_hz: 1_000.0,
        q: 0.8,
        gain_db: 1.5,
        peak_delta_db: 1.5,
        affected_erb_width: 1.2,
        loudness_delta_sones: 0.1,
        loudness_basis: roomeq_model::LoudnessBasis::LevelMatchedShape,
        decision: roomeq_model::VetoDecision::Keep,
        reason: roomeq_model::VetoReason::Audible,
        enforced: false,
        acceptance: Default::default(),
    }];
    channel.veto_adjudication = Some(roomeq_model::VetoAdjudicationReport {
        f0_reference_id: "f0-round-trip".into(),
        removed_filter_indices: vec![0],
        cumulative_loudness_delta_sones: 0.1,
        max_local_deviation_db: 0.2,
        enforced: false,
    });
    refresh_optimizer_evidence(&mut result);

    let output = result.to_dsp_chain_output();
    let encoded = serde_json::to_value(&output).expect("serialize DSP graph");
    let decoded: roomeq_model::DspChainOutput =
        serde_json::from_value(encoded).expect("deserialize DSP graph");
    let metadata = decoded.metadata.expect("metadata");
    assert_eq!(
        metadata.audibility_veto.as_ref().unwrap()["left"][0].reason,
        roomeq_model::VetoReason::Audible
    );
    assert_eq!(
        metadata.veto_adjudication.as_ref().unwrap()["left"].f0_reference_id,
        "f0-round-trip"
    );
}

#[test]
fn to_dsp_chain_output_includes_channels_and_metadata() {
    let result = single_channel_room_result("left");
    let output = result.to_dsp_chain_output();
    assert!(output.channels.contains_key("left"));
    assert!(output.metadata.is_some());
}

#[test]
fn group_delay_summary_tracks_the_final_exported_graph() {
    let mut result = single_channel_room_result("left");
    result.metadata.group_delay = Some(roomeq_model::GroupDelayOptSummary {
        band: (20.0, 300.0),
        channel_names: vec!["left".to_string()],
        per_channel_delay_ms: vec![3.0],
        per_channel_polarity_inverted: vec![true],
        per_channel_ap_count: vec![1],
        sum_gd_pre_rms_ms: 2.0,
        sum_gd_post_rms_ms: 1.0,
        mean_coherence: 0.9,
        improvement_db: 6.0,
        advisory: "success".to_string(),
        applied: true,
    });
    result.channels.get_mut("left").unwrap().plugins = vec![];

    reconcile_group_delay_summary(&mut result);

    let summary = result.metadata.group_delay.unwrap();
    assert!(!summary.applied);
    assert_eq!(summary.per_channel_delay_ms, [0.0]);
    assert_eq!(summary.per_channel_polarity_inverted, [false]);
    assert_eq!(summary.per_channel_ap_count, [0]);
}

#[test]
fn group_delay_summary_reads_phase_linear_fir_metadata() {
    let mut result = single_channel_room_result("left");
    result.metadata.group_delay = Some(roomeq_model::GroupDelayOptSummary {
        band: (20.0, 300.0),
        channel_names: vec!["left".to_string()],
        per_channel_delay_ms: vec![0.0],
        per_channel_polarity_inverted: vec![false],
        per_channel_ap_count: vec![0],
        sum_gd_pre_rms_ms: 2.0,
        sum_gd_post_rms_ms: 1.0,
        mean_coherence: 0.9,
        improvement_db: 6.0,
        advisory: "success".to_string(),
        applied: false,
    });
    let mut plugin = roomeq_engine::output::create_convolution_plugin("left_fir.wav");
    plugin.parameters["label"] = serde_json::json!("group_delay_phase_linear");
    plugin.parameters["delay_ms"] = serde_json::json!(4.25);
    plugin.parameters["polarity_inverted"] = serde_json::json!(true);
    result.channels.get_mut("left").unwrap().plugins = vec![plugin];

    reconcile_group_delay_summary(&mut result);

    let summary = result.metadata.group_delay.unwrap();
    assert!(summary.applied);
    assert_eq!(summary.per_channel_delay_ms, [4.25]);
    assert_eq!(summary.per_channel_polarity_inverted, [true]);
}

/// A GD-Opt alignment stage adds group delay on purpose, within its
/// configured `max_delay_ms` budget. The runtime acceptance gate's default
/// induced-GD limit guards against *unintentional* correction side
/// effects and must not revert an enabled alignment stage that stays
/// inside its own budget (previously the fixed-all-pass QA profile saw its
/// AP/delay plugins stripped and its summary reconciled to applied=false).
#[test]
fn final_safety_gate_keeps_group_delay_stage_within_configured_budget() {
    fn delayed_result(channel_name: &str, delay_ms: f64) -> RoomOptimizationResult {
        let mut result = single_channel_room_result(channel_name);
        let tau_s = delay_ms * 1e-3;
        let channel = result.channel_results.get_mut(channel_name).unwrap();
        channel.pre_score = 0.0002;
        channel.post_score = 0.0002;
        let n_freq = channel.initial_curve.freq.len();
        channel.initial_curve.phase = Some(ndarray::Array1::zeros(n_freq));
        channel.final_curve.phase = Some(channel.initial_curve.freq.mapv(|f| -360.0 * f * tau_s));
        let chain = result.channels.get_mut(channel_name).unwrap();
        let mut plugin = roomeq_engine::output::create_delay_plugin(delay_ms);
        plugin
            .parameters
            .as_object_mut()
            .unwrap()
            .insert("label".to_string(), serde_json::json!("group_delay_delay"));
        chain.plugins = vec![plugin];
        chain.final_curve = Some((&channel.final_curve).into());
        result
    }

    // Without a GD-Opt budget the default 5 ms LowLatencyIir side-effect
    // limit still reverts the stage (existing behavior preserved).
    // Note: the gate evaluates 1/3-octave-smoothed curves, which
    // attenuate the measured phase slope; 12 ms of true delay shows up
    // as ~8 ms of induced GD.
    let mut reverted = delayed_result("left", 12.0);
    apply_final_correction_safety_gate(
        &mut reverted,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );
    let report = reverted.metadata.correction_acceptance.as_ref().unwrap();
    assert!(
        report
            .violations
            .contains(&"induced_group_delay_limit_exceeded".to_string()),
        "12 ms delay without a GD budget must trip the default limit: {report:?}"
    );
    assert!(reverted.channels["left"].plugins.is_empty());

    // With GD-Opt enabled (max_delay_ms = 25), the same stage is inside
    // its explicit budget and must be kept.
    let mut kept = delayed_result("left", 12.0);
    apply_final_correction_safety_gate(
        &mut kept,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        Some(25.0),
    );
    let report = kept.metadata.correction_acceptance.as_ref().unwrap();
    assert!(
        !report
            .violations
            .contains(&"induced_group_delay_limit_exceeded".to_string()),
        "12 ms delay within a 25 ms GD budget must not trip the limit: {report:?}"
    );
    assert_eq!(kept.channels["left"].plugins.len(), 1);
    let policy = report.runtime_policy.as_ref().unwrap();
    assert_eq!(policy.max_induced_group_delay_rms_ms, 25.0);
}

#[test]
fn final_safety_gate_reports_selected_best_effort_optimizer_evidence() {
    let mut result = single_channel_room_result("left");
    let evidence = OptimizerRunEvidence::from_backend_result(
        "autoeq:de",
        Ok((
            "not converged: maximum evaluation budget reached (nfev=40)".to_string(),
            0.5,
        )),
        &[0.0],
        &[-1.0],
        &[1.0],
        40,
        Some(7),
    );
    result
        .channel_results
        .get_mut("left")
        .unwrap()
        .optimizer_evidence = vec![evidence];

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    let report = result
        .metadata
        .optimizer_evidence
        .as_ref()
        .expect("optimizer evidence must be serialized in production metadata");
    assert_eq!(report.confidence, roomeq_model::OptimizerConfidence::Low);
    assert_eq!(report.runs_by_channel["left"][0].evaluation_count, Some(40));
    assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
        outcome.stage == "optimizer_confidence"
            && outcome
                .advisories
                .contains(&"optimizer_best_effort_selected:left".to_string())
    }));
}

#[test]
fn final_safety_gate_serializes_native_cobyla_budget_exhaustion() {
    let mut result = single_channel_room_result("left");
    let evidence = OptimizerRunEvidence::from_backend_result(
        "autoeq:cobyla",
        Ok(("AutoEQ COBYLA: MaxevalReached".to_string(), 0.5)),
        &[0.0],
        &[-1.0],
        &[1.0],
        40,
        Some(7),
    );
    result
        .channel_results
        .get_mut("left")
        .unwrap()
        .optimizer_evidence = vec![evidence];

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    let report = result
        .metadata
        .optimizer_evidence
        .as_ref()
        .expect("optimizer evidence must be serialized in production metadata");
    assert_eq!(report.confidence, roomeq_model::OptimizerConfidence::Low);
    assert_eq!(report.runs_by_channel["left"][0].evaluation_count, None);
    let serialized = serde_json::to_value(report).unwrap();
    let run = &serialized["runs_by_channel"]["left"][0];
    assert_eq!(run["termination"], "evaluation_limit");
    assert_eq!(run["converged"], false);
    assert_eq!(run["best_effort"], true);
    assert_eq!(run["confidence"], "low");
    assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
        outcome.stage == "optimizer_confidence"
            && outcome
                .advisories
                .contains(&"optimizer_best_effort_selected:left".to_string())
    }));
}

#[test]
fn final_safety_gate_rejects_selected_unusable_optimizer_evidence() {
    let mut result = single_channel_room_result("left");
    let evidence = OptimizerRunEvidence::from_backend_result(
        "autoeq:de",
        Ok(("converged with invalid vector".to_string(), 0.5)),
        &[2.0],
        &[-1.0],
        &[1.0],
        40,
        Some(7),
    );
    result
        .channel_results
        .get_mut("left")
        .unwrap()
        .optimizer_evidence = vec![evidence];

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert!(!report.accepted);
    assert!(
        report
            .violations
            .contains(&"optimizer_confidence_unusable".to_string())
    );
    assert_eq!(
        result
            .metadata
            .optimizer_evidence
            .as_ref()
            .unwrap()
            .confidence,
        roomeq_model::OptimizerConfidence::Unusable
    );
}

#[test]
fn final_safety_gate_rejects_selected_stopped_candidate() {
    let mut result = single_channel_room_result("left");
    let evidence = OptimizerRunEvidence::from_backend_result(
        "autoeq:de",
        Ok(("stopped by callback".to_string(), 0.5)),
        &[0.0],
        &[-1.0],
        &[1.0],
        40,
        Some(7),
    );
    // The optimizer crate tests that run control creates this typed result.
    // This workflow test consumes the serialized boundary without taking
    // a test-only dependency on the optimizer implementation.
    let mut evidence_json =
        serde_json::to_value(evidence).expect("serialize optimizer evidence fixture");
    evidence_json["termination"] = serde_json::json!("user_stopped");
    evidence_json["confidence"] = serde_json::json!("unusable");
    let evidence = serde_json::from_value(evidence_json)
        .expect("deserialize typed stopped optimizer evidence");
    result
        .channel_results
        .get_mut("left")
        .unwrap()
        .optimizer_evidence = vec![evidence];

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert!(!report.accepted);
    assert!(
        report
            .violations
            .contains(&"optimizer_confidence_unusable".to_string())
    );
    assert_eq!(
        result
            .metadata
            .optimizer_evidence
            .as_ref()
            .unwrap()
            .confidence,
        roomeq_model::OptimizerConfidence::Unusable
    );
}

#[test]
fn rejected_optimizer_attempts_are_not_deployed_correction_dependencies() {
    let mut result = single_channel_room_result("left");
    let mut rejected = OptimizerRunEvidence::from_backend_result(
        "autoeq:de",
        Ok(("invalid candidate rejected by Post-EQ".to_string(), 0.5)),
        &[2.0],
        &[-1.0],
        &[1.0],
        40,
        Some(7),
    );
    rejected.selected_for_output = false;
    result
        .channel_results
        .get_mut("left")
        .unwrap()
        .optimizer_evidence = vec![rejected];
    assert_eq!(refresh_optimizer_evidence(&mut result), None);
    let recorded = result.metadata.optimizer_evidence.as_ref().unwrap();
    assert_eq!(recorded.runs_by_channel["left"].len(), 1);
    assert!(!recorded.runs_by_channel["left"][0].selected_for_output);
    assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
        outcome
            .advisories
            .iter()
            .any(|advisory| advisory == "optimizer_no_selected_run")
    }));
    // Selecting the exact same invalid candidate must still reject it.
    result
        .channel_results
        .get_mut("left")
        .unwrap()
        .optimizer_evidence[0]
        .selected_for_output = true;
    assert_eq!(
        refresh_optimizer_evidence(&mut result),
        Some(roomeq_engine::OptimizerConfidence::Unusable)
    );
}

#[test]
fn refresh_optimizer_evidence_preserves_veto_reports_by_channel() {
    let mut result = single_channel_room_result("left");
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.audibility_veto = vec![roomeq_model::FilterVetoVerdict {
        index: 0,
        center_hz: 500.0,
        q: 1.0,
        gain_db: 2.0,
        peak_delta_db: 2.0,
        affected_erb_width: 1.0,
        loudness_delta_sones: 0.2,
        loudness_basis: roomeq_model::LoudnessBasis::LevelMatchedShape,
        decision: roomeq_model::VetoDecision::Remove,
        reason: roomeq_model::VetoReason::ModeProximityBan,
        enforced: false,
        acceptance: Default::default(),
    }];
    channel.veto_adjudication = Some(roomeq_model::VetoAdjudicationReport {
        f0_reference_id: "f0-test".to_string(),
        removed_filter_indices: Vec::new(),
        cumulative_loudness_delta_sones: 0.0,
        max_local_deviation_db: 0.0,
        enforced: false,
    });

    refresh_optimizer_evidence(&mut result);
    assert_eq!(
        result.metadata.audibility_veto.as_ref().unwrap()["left"][0].reason,
        roomeq_model::VetoReason::ModeProximityBan
    );
    assert_eq!(
        result.metadata.veto_adjudication.as_ref().unwrap()["left"].f0_reference_id,
        "f0-test"
    );
}

#[test]
fn temporal_evidence_does_not_treat_unresolved_convolution_as_iir() {
    let mut result = single_channel_room_result("left");
    result.channel_results.get_mut("left").unwrap().fir_coeffs = None;
    let chain = result.channels.get_mut("left").unwrap();
    chain.fir_temporal_masking = None;
    chain.plugins = vec![roomeq_model::PluginConfigWrapper {
        plugin_type: "convolution".into(),
        parameters: serde_json::json!({"ir_file": "unresolved.wav"}),
    }];
    let evidence = runtime_temporal_quality_evidence(
        &result,
        &["left".into()],
        &[],
        &[],
        48_000.0,
        roomeq_model::ProcessingMode::PhaseLinear,
    );
    assert!(!evidence.temporal_evidence_available);
    assert!(evidence.pre_ringing_audible_db.is_none());
    assert!(evidence.latency_ms.is_none());
}

#[test]
fn temporal_evidence_preserves_measured_precursor_across_modes() {
    // F11: the same FIR/evidence must retain the same measured precursor
    // value across mode labels. Policy decisions may differ transparently;
    // measured facts must not.
    let mut result = single_channel_room_result("left");
    result
        .channels
        .get_mut("left")
        .unwrap()
        .fir_temporal_masking = Some(roomeq_model::TemporalIrMaskingMetrics {
        main_index: 10,
        main_time_ms: 0.21,
        pre_ringing_peak_db: -6.0,
        post_ringing_peak_db: -30.0,
        pre_ringing_audible_db: -8.7,
        post_ringing_audible_db: -40.0,
        pre_energy_ratio_db: -9.5,
        penalty: 1.0,
        taps: 64,
        sample_rate_hz: 48_000.0,
        masking_profile: "mixed".to_string(),
        pre_mask_ms: 2.0,
        post_mask_ms: 20.0,
        audibility_threshold_db: -20.0,
    });
    result.channel_results.get_mut("left").unwrap().fir_coeffs = Some(vec![0.0; 64]);

    let names = vec!["left".to_string()];
    for mode in [
        roomeq_model::ProcessingMode::MixedPhase,
        roomeq_model::ProcessingMode::PhaseLinear,
        roomeq_model::ProcessingMode::Hybrid,
    ] {
        let label = format!("{mode:?}");
        let evidence = runtime_temporal_quality_evidence(&result, &names, &[], &[], 48_000.0, mode);
        assert_eq!(
            evidence.pre_ringing_audible_db,
            Some(-8.7),
            "mode {label} must preserve the measured precursor"
        );
    }
}

#[test]
fn runtime_acceptance_dealiases_each_channels_fir_latency() {
    let mut result = single_channel_room_result("left");
    let latency_ms = 2048.0 / 48.0;
    let channel = result.channel_results.get_mut("left").unwrap();
    let frequencies = channel.initial_curve.freq.clone();
    channel.initial_curve.phase = Some(ndarray::Array1::zeros(frequencies.len()));
    channel.final_curve.phase = Some(ndarray::Array1::from_iter(frequencies.iter().map(
        |frequency| {
            let phase_deg = -360.0 * frequency * latency_ms / 1000.0;
            (phase_deg + 180.0).rem_euclid(360.0) - 180.0
        },
    )));
    channel.fir_coeffs = Some(vec![0.0; 4096]);
    result
        .channels
        .get_mut("left")
        .unwrap()
        .fir_temporal_masking = Some(roomeq_model::TemporalIrMaskingMetrics {
        main_index: 2048,
        main_time_ms: latency_ms,
        pre_ringing_peak_db: -80.0,
        post_ringing_peak_db: -80.0,
        pre_ringing_audible_db: -80.0,
        post_ringing_audible_db: -80.0,
        pre_energy_ratio_db: -80.0,
        penalty: 0.0,
        taps: 4096,
        sample_rate_hz: 48_000.0,
        masking_profile: "mixed".to_string(),
        pre_mask_ms: 2.0,
        post_mask_ms: 20.0,
        audibility_threshold_db: -20.0,
    });

    let (acoustic, _, _) = runtime_acceptance_evidence(
        &result,
        48_000.0,
        1,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::PhaseLinear,
        None,
    )
    .expect("runtime acoustic evidence");

    assert_eq!(acoustic.temporal.latency_ms, Some(latency_ms));
    assert!(
        acoustic.induced_group_delay_rms_ms.unwrap() < 1e-6,
        "pure FIR bulk latency must not be reported as dispersion: {:?}",
        acoustic.induced_group_delay_rms_ms
    );
}

#[test]
fn hybrid_alignment_delay_is_removed_with_fir_stage() {
    let mut result = single_channel_room_result("left");
    let chain = result.channels.get_mut("left").unwrap();
    chain.plugins = vec![
        roomeq_model::PluginConfigWrapper {
            plugin_type: "convolution".to_string(),
            parameters: serde_json::json!({"ir_file": "left_band_fir.wav"}),
        },
        roomeq_model::PluginConfigWrapper {
            plugin_type: "delay".to_string(),
            parameters: serde_json::json!({
                "delay_ms": 42.666666666666664,
                "channels": [2, 3],
                "label": "hybrid_fir_latency_alignment",
            }),
        },
    ];

    remove_correction_stage(chain, CorrectionStage::Fir);

    assert!(chain.plugins.is_empty());
}

#[test]
fn hybrid_crossover_processors_are_one_atomic_correction_stage() {
    let mixed_config = roomeq_model::MixedModeConfig {
        crossover_freq: 300.0,
        crossover_type: "LR24".to_string(),
        fir_band: "low".to_string(),
    };
    let filter = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        1_000.0,
        48_000.0,
        0.7,
        -2.0,
    );
    let mut chain = roomeq_engine::output::build_mixed_mode_crossover_chain(
        "left",
        &mixed_config,
        &[filter],
        "left_band_fir.wav",
        true,
        42.0,
        None,
    );
    chain.plugins.push(roomeq_model::PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: serde_json::json!({
            "label": "post_eq",
            "filters": [],
            "room_eq_stage": "post_route",
        }),
    });

    let stages = correction_stages(&chain);
    assert!(stages.contains(&CorrectionStage::Hybrid));
    assert!(stages.contains(&CorrectionStage::Peq));
    assert!(!stages.contains(&CorrectionStage::Fir));

    remove_correction_stage(&mut chain, CorrectionStage::Hybrid);

    assert_eq!(chain.plugins.len(), 1);
    assert_eq!(chain.plugins[0].parameters["label"], "post_eq");
}

#[test]
fn hybrid_revert_releases_fir_coefficients_and_temporal_masking() {
    let mut result = single_channel_room_result("left");
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.pre_score = 1.0;
    channel.post_score = 2.0;
    for (index, spl) in channel.final_curve.spl.iter_mut().enumerate() {
        if index % 2 == 0 {
            *spl += 12.0;
        }
    }
    channel.fir_coeffs = Some(vec![0.5; 64]);
    // A readable band-FIR sidecar keeps the gate on its selective
    // revert path (a missing IR would fall back to all-stage removal).
    let dir = tempfile::tempdir().unwrap();
    let mut taps = vec![0.0; 64];
    taps[0] = 1.0;
    math_audio_iir_fir::save_fir_to_wav(&taps, 48_000, &dir.path().join("left_band_fir.wav"))
        .unwrap();
    let mixed_config = roomeq_model::MixedModeConfig {
        crossover_freq: 300.0,
        crossover_type: "LR24".to_string(),
        fir_band: "low".to_string(),
    };
    let filter = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        1_000.0,
        48_000.0,
        0.7,
        -2.0,
    );
    let chain = result.channels.get_mut("left").unwrap();
    chain.plugins = roomeq_engine::output::build_mixed_mode_crossover_chain(
        "left",
        &mixed_config,
        &[filter],
        "left_band_fir.wav",
        true,
        42.0,
        None,
    )
    .plugins;
    chain.fir_temporal_masking = Some(roomeq_model::TemporalIrMaskingMetrics {
        main_index: 2048,
        main_time_ms: 42.666666666666664,
        pre_ringing_peak_db: -30.0,
        post_ringing_peak_db: -30.0,
        pre_ringing_audible_db: -32.0,
        post_ringing_audible_db: -40.0,
        pre_energy_ratio_db: -31.0,
        penalty: 0.0,
        taps: 4096,
        sample_rate_hz: 48_000.0,
        masking_profile: "mixed".to_string(),
        pre_mask_ms: 2.0,
        post_mask_ms: 20.0,
        audibility_threshold_db: -20.0,
    });

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        dir.path(),
        roomeq_model::ProcessingMode::Hybrid,
        None,
    );

    // The hybrid stage carries the FIR: a revert must not orphan the
    // coefficients (unresolvable FIR evidence downstream) or the
    // masking (a bulk-delay prior for a branch with no delay left).
    assert!(result.channel_results["left"].fir_coeffs.is_none());
    assert!(
        result.channels["left"].fir_temporal_masking.is_none(),
        "hybrid revert must release temporal masking"
    );
    assert!(
        !result.channels["left"]
            .plugins
            .iter()
            .any(|plugin| plugin.plugin_type == "convolution"),
        "hybrid revert must remove the band FIR"
    );
}

#[test]
fn realignment_rejoins_reverted_branch_to_surviving_bulk() {
    fn alignment(delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
        // Marked original: a crossover-block member with real bulk.
        roomeq_model::PluginConfigWrapper {
            plugin_type: "delay".to_string(),
            parameters: serde_json::json!({
                "delay_ms": delay_ms,
                "label": "hybrid_fir_latency_alignment",
                "room_eq_correction_stage": "hybrid_crossover",
            }),
        }
    }
    fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "convolution".to_string(),
            parameters: serde_json::json!({
                "ir_file": "band.wav",
                "correction_design_delay_ms": design_delay_ms,
            }),
        }
    }
    // Mixed-mode pairing: partial-band FIR (no bulk of its own) plus
    // a 42.67 ms latency-alignment plugin.
    let mut result = single_channel_room_result("L");
    for name in ["L", "R"] {
        let chain = if name == "L" {
            result.channels.get_mut("L").unwrap()
        } else {
            let template = result.channels["L"].clone();
            result.channels.insert("R".to_string(), template);
            result.channels.get_mut("R").unwrap()
        };
        chain.plugins = vec![conv(0.0), alignment(42.67)];
    }
    let captured = super::capture_branch_latency(&result);

    // A branch whose revert preserves bulk within rounding rejoins
    // silently: no second alignment copy on top of converted bulk.
    let chain = result.channels.get_mut("R").unwrap();
    chain.plugins = vec![conv(42.666666666666664)];
    super::remove_correction_stage(chain, super::CorrectionStage::Fir);
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);
    assert!(
        !result.channels["R"]
            .plugins
            .iter()
            .any(super::is_latency_alignment_plugin),
        "converted bulk must not gain a second alignment copy"
    );

    // A hybrid revert drops bulk delay entirely: the branch rejoins
    // the surviving 42.67 ms exactly once, with matching timing.
    let chain = result.channels.get_mut("R").unwrap();
    chain.plugins.clear();
    chain.fir_temporal_masking = None;
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);
    let installed: Vec<f64> = result.channels["R"]
        .plugins
        .iter()
        .filter(|plugin| super::is_latency_alignment_plugin(plugin))
        .filter_map(|plugin| plugin.parameters.get("delay_ms").and_then(|v| v.as_f64()))
        .collect();
    assert_eq!(installed.len(), 1);
    assert!((installed[0] - 42.67).abs() < 1e-9);
    assert_eq!(
        result.channels["R"]
            .fir_temporal_masking
            .as_ref()
            .unwrap()
            .main_time_ms,
        42.67
    );
    // Standalone bulk: no hybrid block marker (block validation must
    // ignore it), still FIR correction by label (stripped with FIR).
    let reinstalled = result.channels["R"]
        .plugins
        .iter()
        .find(|plugin| super::is_latency_alignment_plugin(plugin))
        .unwrap();
    assert!(
        reinstalled
            .parameters
            .get(roomeq_engine::topology::CORRECTION_STAGE_PARAMETER)
            .is_none()
    );
    assert_eq!(
        super::correction_stage(reinstalled),
        Some(super::CorrectionStage::Fir)
    );

    // A fully reverted graph (no surviving bulk) stays at zero latency.
    let chain = result.channels.get_mut("L").unwrap();
    chain.plugins.clear();
    let chain = result.channels.get_mut("R").unwrap();
    chain.plugins.clear();
    chain.fir_temporal_masking = None;
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);
    assert!(result.channels["R"].plugins.is_empty());

    // Captured masking is restored (not synthesized) with its timing
    // retargeted to the surviving bulk.
    fn masking(main_time_ms: f64) -> roomeq_model::TemporalIrMaskingMetrics {
        roomeq_model::TemporalIrMaskingMetrics {
            main_index: 2048,
            main_time_ms,
            pre_ringing_peak_db: -30.0,
            post_ringing_peak_db: -30.0,
            pre_ringing_audible_db: -32.0,
            post_ringing_audible_db: -40.0,
            pre_energy_ratio_db: -31.0,
            penalty: 0.0,
            taps: 4096,
            sample_rate_hz: 48_000.0,
            masking_profile: "mixed".to_string(),
            pre_mask_ms: 2.0,
            post_mask_ms: 20.0,
            audibility_threshold_db: -20.0,
        }
    }
    let chain = result.channels.get_mut("L").unwrap();
    chain.plugins = vec![conv(0.0), alignment(42.67)];
    let chain = result.channels.get_mut("R").unwrap();
    chain.plugins = vec![conv(0.0), alignment(42.67)];
    chain.fir_temporal_masking = Some(masking(40.0));
    let captured = super::capture_branch_latency(&result);
    let chain = result.channels.get_mut("R").unwrap();
    chain.plugins.clear();
    chain.fir_temporal_masking = None;
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);
    let restored = result.channels["R"].fir_temporal_masking.as_ref().unwrap();
    assert_eq!(restored.main_time_ms, 42.67);
    assert_eq!(restored.masking_profile, "mixed");
}

#[test]
fn realignment_targets_crossover_partner_bulk() {
    fn alignment(delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
        // Marked original: a crossover-block member with real bulk.
        roomeq_model::PluginConfigWrapper {
            plugin_type: "delay".to_string(),
            parameters: serde_json::json!({
                "delay_ms": delay_ms,
                "label": "hybrid_fir_latency_alignment",
                "room_eq_correction_stage": "hybrid_crossover",
            }),
        }
    }
    fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "convolution".to_string(),
            parameters: serde_json::json!({
                "ir_file": "band.wav",
                "correction_design_delay_ms": design_delay_ms,
            }),
        }
    }
    fn sub_crossover() -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "crossover".to_string(),
            parameters: serde_json::json!({
                "type": "LR24",
                "frequency": 120.0,
                "output": "low",
                "room_eq_stage": "route_owned",
                "label": "room_eq_route_owned",
            }),
        }
    }
    let mut result = single_channel_room_result("L");
    result.channels.get_mut("L").unwrap().plugins = vec![conv(0.0), alignment(42.67)];
    let mut sub = result.channels["L"].clone();
    sub.plugins = vec![sub_crossover(), conv(0.0), alignment(42.67)];
    result.channels.insert("Sub1".to_string(), sub);
    let captured = super::capture_branch_latency(&result);

    // A reverted main rejoins its sub's bulk, not the global max.
    let chain = result.channels.get_mut("L").unwrap();
    chain.plugins.clear();
    chain.fir_temporal_masking = None;
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);
    let installed: Vec<f64> = result.channels["L"]
        .plugins
        .iter()
        .filter(|plugin| super::is_latency_alignment_plugin(plugin))
        .filter_map(|plugin| plugin.parameters.get("delay_ms").and_then(|v| v.as_f64()))
        .collect();
    assert_eq!(installed, vec![42.67]);

    // A bulk-less sub is already aligned with the reverted main:
    // nothing to reinstall (and no global-max invention).
    let chain = result.channels.get_mut("Sub1").unwrap();
    chain.plugins = vec![sub_crossover()];
    let chain = result.channels.get_mut("L").unwrap();
    chain.plugins.clear();
    chain.fir_temporal_masking = None;
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);
    assert!(result.channels["L"].plugins.is_empty());

    // A reverted sub rejoins its mains' bulk in the other direction.
    let chain = result.channels.get_mut("L").unwrap();
    chain.plugins = vec![conv(0.0), alignment(42.67)];
    let chain = result.channels.get_mut("Sub1").unwrap();
    chain.plugins = vec![sub_crossover()];
    chain.fir_temporal_masking = None;
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);
    let installed: Vec<f64> = result.channels["Sub1"]
        .plugins
        .iter()
        .filter(|plugin| super::is_latency_alignment_plugin(plugin))
        .filter_map(|plugin| plugin.parameters.get("delay_ms").and_then(|v| v.as_f64()))
        .collect();
    assert_eq!(installed, vec![42.67]);
}

#[test]
fn realignment_reconciles_stale_install_when_partner_bulk_drops() {
    fn alignment(delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "delay".to_string(),
            parameters: serde_json::json!({
                "delay_ms": delay_ms,
                "label": "hybrid_fir_latency_alignment",
                "room_eq_correction_stage": "hybrid_crossover",
            }),
        }
    }
    fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "convolution".to_string(),
            parameters: serde_json::json!({
                "ir_file": "band.wav",
                "correction_design_delay_ms": design_delay_ms,
            }),
        }
    }
    fn sub_crossover() -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "crossover".to_string(),
            parameters: serde_json::json!({
                "type": "LR24",
                "frequency": 120.0,
                "output": "low",
                "room_eq_stage": "route_owned",
                "label": "room_eq_route_owned",
            }),
        }
    }
    let mut result = single_channel_room_result("L");
    result.channels.get_mut("L").unwrap().plugins = vec![conv(0.0), alignment(42.67)];
    let mut sub = result.channels["L"].clone();
    sub.plugins = vec![sub_crossover(), conv(42.67)];
    result.channels.insert("Sub1".to_string(), sub);
    let captured = super::capture_branch_latency(&result);

    // Gate 1: the main reverts while the sub keeps its FIR.
    let chain = result.channels.get_mut("L").unwrap();
    chain.plugins.clear();
    chain.fir_temporal_masking = None;
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);
    let installed: Vec<f64> = result.channels["L"]
        .plugins
        .iter()
        .filter(|plugin| super::is_latency_alignment_plugin(plugin))
        .filter_map(|plugin| plugin.parameters.get("delay_ms").and_then(|v| v.as_f64()))
        .collect();
    assert_eq!(installed, vec![42.67]);

    // Gate 2: the sub loses its FIR after the install. The stale
    // install must go (with its synthesized masking), and the sub
    // must not install against the main's own install (ghost).
    let chain = result.channels.get_mut("Sub1").unwrap();
    chain.plugins = vec![sub_crossover()];
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);
    assert!(
        !result.channels["L"]
            .plugins
            .iter()
            .any(super::is_latency_alignment_plugin),
        "stale install must track the live gap down to zero"
    );
    assert!(
        result.channels["L"].fir_temporal_masking.is_none(),
        "synthesized masking must go with its stale delay"
    );
    assert!(
        !result.channels["Sub1"]
            .plugins
            .iter()
            .any(super::is_latency_alignment_plugin),
        "a partner install is not real bulk: no ghost target"
    );
}

#[test]
fn realignment_updates_install_when_gap_changes() {
    fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "convolution".to_string(),
            parameters: serde_json::json!({
                "ir_file": "band.wav",
                "correction_design_delay_ms": design_delay_ms,
            }),
        }
    }
    // No-sub pair: two mains align to the surviving global bulk.
    let mut result = single_channel_room_result("L");
    let template = result.channels["L"].clone();
    result.channels.insert("R".to_string(), template);
    result.channels.get_mut("L").unwrap().plugins = vec![conv(42.67)];
    result.channels.get_mut("R").unwrap().plugins = vec![conv(42.67)];
    let captured = super::capture_branch_latency(&result);
    let chain = result.channels.get_mut("R").unwrap();
    chain.plugins.clear();
    chain.fir_temporal_masking = None;
    // A captured alignment template is required for the install.
    let mut captured = captured;
    captured.get_mut("R").unwrap().alignment = vec![roomeq_model::PluginConfigWrapper {
        plugin_type: "delay".to_string(),
        parameters: serde_json::json!({
            "delay_ms": 42.67,
            "label": "hybrid_fir_latency_alignment",
            "room_eq_correction_stage": "hybrid_crossover",
        }),
    }];
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);

    // The survivor's bulk halves: the install tracks it in place.
    result.channels.get_mut("L").unwrap().plugins = vec![conv(21.33)];
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);
    let installed: Vec<f64> = result.channels["R"]
        .plugins
        .iter()
        .filter(|plugin| super::is_latency_alignment_plugin(plugin))
        .filter_map(|plugin| plugin.parameters.get("delay_ms").and_then(|v| v.as_f64()))
        .collect();
    assert_eq!(installed.len(), 1);
    assert!((installed[0] - 21.33).abs() < 1e-9);
    assert!(
        (result.channels["R"]
            .fir_temporal_masking
            .as_ref()
            .unwrap()
            .main_time_ms
            - 21.33)
            .abs()
            < 1e-9
    );
}

#[test]
fn realignment_leaves_no_mutual_ghost_lock() {
    fn alignment(delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "delay".to_string(),
            parameters: serde_json::json!({
                "delay_ms": delay_ms,
                "label": "hybrid_fir_latency_alignment",
                "room_eq_correction_stage": "hybrid_crossover",
            }),
        }
    }
    fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "convolution".to_string(),
            parameters: serde_json::json!({
                "ir_file": "band.wav",
                "correction_design_delay_ms": design_delay_ms,
            }),
        }
    }
    fn sub_crossover() -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "crossover".to_string(),
            parameters: serde_json::json!({
                "type": "LR24",
                "frequency": 120.0,
                "output": "low",
                "room_eq_stage": "route_owned",
                "label": "room_eq_route_owned",
            }),
        }
    }
    let mut result = single_channel_room_result("L");
    result.channels.get_mut("L").unwrap().plugins = vec![conv(0.0), alignment(42.67)];
    let mut sub = result.channels["L"].clone();
    sub.plugins = vec![sub_crossover(), conv(0.0), alignment(42.67)];
    result.channels.insert("Sub1".to_string(), sub);
    let captured = super::capture_branch_latency(&result);

    // Both branches revert; the main carries an install from an
    // earlier gate. Neither side has real bulk, so both must end
    // with no alignment (no mutual ghost-lock).
    let chain = result.channels.get_mut("L").unwrap();
    chain.plugins = vec![roomeq_model::PluginConfigWrapper {
        plugin_type: "delay".to_string(),
        parameters: serde_json::json!({
            "delay_ms": 42.67,
            "label": "hybrid_fir_latency_alignment",
        }),
    }];
    let chain = result.channels.get_mut("Sub1").unwrap();
    chain.plugins = vec![sub_crossover()];
    chain.fir_temporal_masking = None;
    super::reinstall_orphaned_latency_alignment(&mut result, &captured);
    for name in ["L", "Sub1"] {
        assert!(
            !result.channels[name]
                .plugins
                .iter()
                .any(super::is_latency_alignment_plugin),
            "{name} must not hold alignment without real partner bulk"
        );
    }
}

#[test]
fn branch_bulk_maxes_parallel_bands_and_sums_serial_stages() {
    fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "convolution".to_string(),
            parameters: serde_json::json!({
                "ir_file": "band.wav",
                "correction_design_delay_ms": design_delay_ms,
            }),
        }
    }
    fn bulk_delay(delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: "delay".to_string(),
            parameters: serde_json::json!({
                "delay_ms": delay_ms,
                "label": "hybrid_fir_latency_alignment",
            }),
        }
    }
    fn plain(plugin_type: &str) -> roomeq_model::PluginConfigWrapper {
        roomeq_model::PluginConfigWrapper {
            plugin_type: plugin_type.to_string(),
            parameters: serde_json::json!({}),
        }
    }
    let mut result = single_channel_room_result("left");
    let chain = result.channels.get_mut("left").unwrap();
    // Crossover bands run in parallel: the slower band wins, not the sum.
    chain.plugins = vec![
        plain("band_split"),
        conv(42.666666666666664),
        bulk_delay(42.67),
        plain("band_merge"),
    ];
    assert!((super::branch_fir_bulk_ms(chain) - 42.67).abs() < 1e-9);
    // Serial convolutions without a split add.
    chain.plugins = vec![conv(10.0), conv(20.0)];
    assert!((super::branch_fir_bulk_ms(chain) - 30.0).abs() < 1e-9);
    // Drivers are parallel outputs: the slowest path wins.
    chain.plugins = vec![conv(10.0)];
    chain.drivers = Some(vec![roomeq_model::DriverDspChain {
        measured_acoustics: None,
        name: "Sub1".into(),
        index: 0,
        initial_curve: None,
        measured_band_hz: None,
        plugins: vec![conv(50.0)],
    }]);
    assert!((super::branch_fir_bulk_ms(chain) - 50.0).abs() < 1e-9);
}

#[test]
fn masking_survives_only_with_fir_bulk() {
    fn masking() -> roomeq_model::TemporalIrMaskingMetrics {
        roomeq_model::TemporalIrMaskingMetrics {
            main_index: 2048,
            main_time_ms: 42.666666666666664,
            pre_ringing_peak_db: -30.0,
            post_ringing_peak_db: -30.0,
            pre_ringing_audible_db: -32.0,
            post_ringing_audible_db: -40.0,
            pre_energy_ratio_db: -31.0,
            penalty: 0.0,
            taps: 4096,
            sample_rate_hz: 48_000.0,
            masking_profile: "mixed".to_string(),
            pre_mask_ms: 2.0,
            post_mask_ms: 20.0,
            audibility_threshold_db: -20.0,
        }
    }
    fn plugin(plugin_type: &str, label: Option<&str>) -> roomeq_model::PluginConfigWrapper {
        let mut parameters = serde_json::json!({});
        if let Some(label) = label {
            parameters["label"] = serde_json::json!(label);
        }
        roomeq_model::PluginConfigWrapper {
            plugin_type: plugin_type.to_string(),
            parameters,
        }
    }
    // A surviving convolution keeps its masking prior.
    let mut result = single_channel_room_result("left");
    let chain = result.channels.get_mut("left").unwrap();
    chain.plugins = vec![plugin("convolution", None)];
    chain.fir_temporal_masking = Some(masking());
    super::release_masking_without_fir_bulk(chain);
    assert!(chain.fir_temporal_masking.is_some());
    // So does a converted FIR bulk-delay plugin.
    chain.plugins = vec![plugin("delay", Some("fir_design_delay"))];
    chain.fir_temporal_masking = Some(masking());
    super::release_masking_without_fir_bulk(chain);
    assert!(chain.fir_temporal_masking.is_some());
    // A bare EQ chain (hybrid revert drops bulk delay entirely)
    // releases it.
    chain.plugins = vec![plugin("eq", None)];
    chain.fir_temporal_masking = Some(masking());
    super::release_masking_without_fir_bulk(chain);
    assert!(chain.fir_temporal_masking.is_none());
    // An unrelated structural delay is not FIR bulk.
    chain.plugins = vec![plugin("delay", Some("time_alignment"))];
    chain.fir_temporal_masking = Some(masking());
    super::release_masking_without_fir_bulk(chain);
    assert!(chain.fir_temporal_masking.is_none());
}

#[test]
fn apply_ctc_if_enabled_disabled_leaves_none() {
    let mut result = single_channel_room_result("left");
    let config = RoomConfig {
        version: roomeq_model::default_config_version(),
        system: None,
        speakers: HashMap::new(),
        crossovers: None,
        target_curve: None,
        optimizer: roomeq_model::OptimizerConfig::default(),
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };
    apply_ctc_if_enabled(&mut result, &config, 48000.0, None).unwrap();
    assert!(result.metadata.ctc.is_none());
}

#[test]
fn apply_ctc_if_enabled_disabled_explicitly_leaves_none() {
    let mut result = single_channel_room_result("left");
    let mut config = RoomConfig {
        version: roomeq_model::default_config_version(),
        system: None,
        speakers: HashMap::new(),
        crossovers: None,
        target_curve: None,
        optimizer: roomeq_model::OptimizerConfig::default(),
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: Some(CtcConfig::default()),
        reporting: None,
        cea2034_cache: None,
    };
    config.ctc.as_mut().unwrap().enabled = false;
    apply_ctc_if_enabled(&mut result, &config, 48000.0, None).unwrap();
    assert!(result.metadata.ctc.is_none());
}

#[test]
fn apply_ctc_if_enabled_without_system_errors() {
    let mut result = single_channel_room_result("left");
    let mut config = RoomConfig {
        version: roomeq_model::default_config_version(),
        system: None,
        speakers: HashMap::new(),
        crossovers: None,
        target_curve: None,
        optimizer: roomeq_model::OptimizerConfig::default(),
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: Some(CtcConfig::default()),
        reporting: None,
        cea2034_cache: None,
    };
    config.ctc.as_mut().unwrap().enabled = true;
    let err = apply_ctc_if_enabled(&mut result, &config, 48000.0, None).unwrap_err();
    let err_str = format!("{:?}", err);
    assert!(err_str.contains("ctc.enabled requires system"));
}

#[test]
fn apply_ctc_if_enabled_with_system_runs() {
    let mut result = single_channel_room_result("left");
    let mut config = RoomConfig {
        version: roomeq_model::default_config_version(),
        system: Some(SystemConfig {
            model: SystemModel::Stereo,
            speakers: HashMap::from([("Left".to_string(), "left".to_string())]),
            subwoofers: None,
            bass_management: None,
            ..Default::default()
        }),
        speakers: HashMap::new(),
        crossovers: None,
        target_curve: None,
        optimizer: roomeq_model::OptimizerConfig::default(),
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: Some(CtcConfig::default()),
        reporting: None,
        cea2034_cache: None,
    };
    config.ctc.as_mut().unwrap().enabled = true;
    // CTC may generate a report or return None depending on configuration.
    // The important part is that the enabled + system branch does not error
    // on configuration validation.
    let _ = apply_ctc_if_enabled(&mut result, &config, 48000.0, None);
}

#[test]
fn sanity_check_result_non_empty_ok() {
    let result = single_channel_room_result("left");
    assert!(sanity_check_result(&result).is_ok());
}

#[test]
fn sanity_check_result_empty_errors() {
    let result = RoomOptimizationResult {
        finalized_decisions: None,
        channels: HashMap::new(),
        channel_results: HashMap::new(),
        deployed_source_curves: HashMap::new(),
        combined_pre_score: 0.0,
        combined_post_score: 0.0,
        metadata: empty_metadata(),
    };
    assert!(sanity_check_result(&result).is_err());
}

#[test]
fn sanity_check_result_rejects_partial_hybrid_crossover_block() {
    let mut result = single_channel_room_result("left");
    let mark_hybrid = |plugin| {
        roomeq_engine::topology::mark_plugin_correction_stage(
            plugin,
            roomeq_engine::topology::HYBRID_CROSSOVER_CORRECTION_STAGE,
        )
    };
    result.channels.get_mut("left").unwrap().plugins = vec![
        mark_hybrid(roomeq_engine::output::create_band_split_plugin(
            300.0, "LR24",
        )),
        mark_hybrid(roomeq_engine::output::create_band_merge_plugin(2)),
    ];

    let error = sanity_check_result(&result).unwrap_err().to_string();

    assert!(error.contains("incomplete Hybrid crossover block"));
}

#[test]
fn sanity_check_result_accepts_complete_hybrid_crossover_block() {
    let mut result = single_channel_room_result("left");
    let mixed_config = roomeq_model::MixedModeConfig {
        crossover_freq: 300.0,
        crossover_type: "LR24".to_string(),
        fir_band: "low".to_string(),
    };
    let filter = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        1_000.0,
        48_000.0,
        0.7,
        -2.0,
    );
    result.channels.get_mut("left").unwrap().plugins =
        roomeq_engine::output::build_mixed_mode_crossover_chain(
            "left",
            &mixed_config,
            &[filter],
            "left_band_fir.wav",
            true,
            42.0,
            None,
        )
        .plugins;

    assert!(sanity_check_result(&result).is_ok());
}

#[test]
fn final_safety_gate_keeps_group_target_level_correction() {
    let mut result = single_channel_room_result("left");
    let target = result.channel_results["left"].initial_curve.clone();
    let filter = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Lowshelf,
        200.0,
        48_000.0,
        0.707,
        -6.0,
    );
    let response =
        roomeq_engine::response::compute_peq_complex_response(&[filter], &target.freq, 48_000.0);
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.initial_curve.spl = &target.spl
        - &ndarray::Array1::from_iter(response.iter().map(|value| 20.0 * value.norm().log10()));
    channel.final_curve = target.clone();
    // Old mixed score bases falsely said the correction regressed.
    channel.pre_score = 0.1;
    channel.post_score = 3.0;
    let chain = result.channels.get_mut("left").unwrap();
    chain.drivers = Some(Vec::new());
    chain.target_curve = Some((&target).into());
    chain
        .plugins
        .push(roomeq_engine::output::create_gain_plugin(0.0));
    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 200.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );
    assert!(result.channel_results["left"].pre_score > 4.0);
    assert!(result.channel_results["left"].post_score < 1e-6);
    assert_eq!(result.channel_results["left"].final_curve.spl, target.spl);
}

#[test]
fn final_safety_gate_reverts_only_corrective_plugins() {
    let mut result = single_channel_room_result("left");
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.pre_score = 1.0;
    channel.post_score = 2.0;
    for (index, spl) in channel.final_curve.spl.iter_mut().enumerate() {
        if index % 2 == 0 {
            *spl += 12.0;
        }
    }
    let chain = result.channels.get_mut("left").unwrap();
    chain.plugins = vec![roomeq_model::PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: serde_json::json!({"filters": []}),
    }];
    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );
    assert_eq!(result.channel_results["left"].post_score, 1.0);
    assert!(result.channels["left"].plugins.is_empty());
    assert_eq!(
        result
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .decision,
        CorrectionDecision::IdentityFallback
    );
    let quality = result
        .metadata
        .correction_acceptance
        .as_ref()
        .and_then(|report| report.acoustic_quality.as_ref())
        .expect("final safety gate should attach the shared quality scorecard");
    assert!(quality.finite);
    assert_eq!(quality.training.curve_count, 1);
    assert_eq!(quality.temporal.pre_ringing_audible_db, Some(-300.0));
    assert_eq!(quality.temporal.latency_ms, Some(0.0));
    assert!(quality.temporal.available_headroom_db.is_some());
}

#[test]
fn final_safety_gate_ignores_legacy_score_regression_when_canonical_curve_is_safe() {
    let mut result = single_channel_room_result("left");
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.pre_score = 1.0;
    channel.post_score = 2.0;
    channel.final_curve = channel.initial_curve.clone();
    result.channels.get_mut("left").unwrap().final_curve = Some((&channel.final_curve).into());

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    assert!(
        result
            .metadata
            .stage_outcomes
            .iter()
            .all(|outcome| !outcome.stage.starts_with("final_correction_safety_"))
    );
}

#[test]
fn final_safety_gate_reverts_changed_curve_when_topology_score_regresses() {
    let mut result = single_channel_room_result("left");
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.pre_score = 1.0;
    channel.post_score = 2.0;
    channel.initial_curve.spl[0] += 1.0;
    channel.final_curve = channel.initial_curve.clone();
    // Improve the presentation-only target-weighted RMS while the
    // configured topology objective reports a substantive regression.
    channel.final_curve.spl[0] -= 0.5;

    let chain = result.channels.get_mut("left").unwrap();
    chain.plugins = vec![roomeq_model::PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: serde_json::json!({"filters": []}),
    }];
    chain.final_curve = Some((&channel.final_curve).into());

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    assert_eq!(result.channel_results["left"].post_score, 1.0);
    assert!(result.channels["left"].plugins.is_empty());
    assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
        outcome.stage == "final_correction_safety_left"
            && outcome.status == roomeq_model::StageStatus::Degraded
    }));
}

#[test]
fn final_safety_gate_reconciles_bounded_tradeoff_report() {
    // A slight target-weighted RMS regression is deliberately kept when
    // the configured topology objective improved (bounded tradeoff). The
    // published acceptance report must reflect that deployment decision
    // instead of claiming a rejection with no reverted stage.
    let mut result = single_channel_room_result("left");
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.pre_score = 2.0;
    channel.post_score = 1.0;
    // No target curve: target falls back to the initial curve's mean
    // level. Give the initial curve a mild one-bin deviation and the
    // final curve a slightly larger one (well within the 5% tradeoff
    // band) so the runtime-safety policy flags target-weighted RMS.
    channel.initial_curve.spl[0] += 1.0;
    channel.final_curve = channel.initial_curve.clone();
    channel.final_curve.spl[0] += 0.0177;
    result.channels.get_mut("left").unwrap().final_curve = Some((&channel.final_curve).into());

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    let report = result
        .metadata
        .correction_acceptance
        .as_ref()
        .expect("acceptance report");
    assert!(report.metrics.post_target_weighted_rms_db > report.metrics.pre_target_weighted_rms_db);
    assert!(
        report.accepted,
        "bounded tradeoff must stay accepted: {report:?}"
    );
    assert_eq!(report.decision, CorrectionDecision::Accepted);
    assert!(
        !report
            .violations
            .iter()
            .any(|violation| violation == "target_weighted_rms_regressed")
    );
    assert!(report.reverted_stages.is_empty());
    // The kept correction must still be deployed.
    assert_eq!(result.channel_results["left"].post_score, 1.0);
    assert!(
        result
            .metadata
            .stage_outcomes
            .iter()
            .all(|outcome| !outcome.stage.starts_with("final_correction_safety_"))
    );
}

#[test]
fn final_safety_gate_reverts_graph_routed_bass_topology_regression() {
    let mut result = single_channel_room_result("lfe");
    let channel = result.channel_results.get_mut("lfe").unwrap();
    channel.pre_score = 1.0;
    channel.post_score = 2.0;
    channel.final_curve = channel.initial_curve.clone();
    let chain = result.channels.get_mut("lfe").unwrap();
    chain.drivers = Some(Vec::new());
    chain.plugins = vec![roomeq_model::PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: serde_json::json!({
            "label": "room_eq_correction",
            "filters": [],
        }),
    }];

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    assert_eq!(result.channel_results["lfe"].post_score, 1.0);
    assert!(result.channels["lfe"].plugins.is_empty());
    assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
        outcome.stage == "final_correction_safety_lfe"
            && outcome
                .advisories
                .contains(&"topology_regression_reverted_lfe:peq".to_string())
    }));
}

#[test]
fn final_safety_gate_does_not_score_route_lowpass_as_correction_regression() {
    let mut result = single_channel_room_result("lfe");
    // The physical sub's stopband must not dominate the topology veto
    // while the target acceptance checks only its routed passband.
    let raw = &mut result.channel_results.get_mut("lfe").unwrap().initial_curve;
    for (frequency, spl) in raw.freq.iter().zip(raw.spl.iter_mut()) {
        *spl = if *frequency > 120.0 { 40.0 } else { 80.0 };
    }
    let initial = result.channel_results["lfe"].initial_curve.clone();
    let chain = result.channels.get_mut("lfe").unwrap();
    chain.plugins = vec![
        roomeq_model::PluginConfigWrapper {
            plugin_type: "eq".to_string(),
            parameters: serde_json::json!({
                "label": "room_eq_correction",
                "filters": [],
            }),
        },
        roomeq_engine::topology::mark_route_owned_plugin(
            roomeq_engine::output::create_crossover_plugin("LR24", 120.0, "low"),
        ),
    ];
    let final_curve = apply_logical_channel_chain(chain, &initial, 48_000.0, Path::new("."))
        .expect("route-owned low-pass must be reconstructible");
    chain.final_curve = Some((&final_curve).into());
    let channel = result.channel_results.get_mut("lfe").unwrap();
    channel.pre_score = 1.0;
    channel.post_score = 2.0;
    channel.final_curve = final_curve;

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    assert!(
        result.channels["lfe"]
            .plugins
            .iter()
            .any(|plugin| plugin.plugin_type == "eq")
    );
    assert!(result.metadata.stage_outcomes.iter().all(|outcome| {
        outcome.stage != "final_correction_safety_lfe"
            || outcome
                .advisories
                .iter()
                .all(|advisory| !advisory.starts_with("topology_regression_reverted_lfe"))
    }));
    let check = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "final_correction_candidate_assessment_lfe")
        .unwrap()
        .checks
        .iter()
        .find(|check| check.id == "candidate_topology_score_regression")
        .unwrap();
    assert!(
        check.limit.unwrap() < 1e-5,
        "out-of-band sub rolloff entered veto: {check:?}"
    );
    let channel = &result.channel_results["lfe"];
    assert!(
        (channel.pre_score - channel.post_score).abs() < 1e-10,
        "route-only transfer must not manufacture published correction regression"
    );
    assert!(
        channel.pre_score < 1e-5,
        "flat-loss numerical floor: {}",
        channel.pre_score
    );
    assert_eq!(result.combined_pre_score, channel.pre_score);
    assert_eq!(result.combined_post_score, channel.post_score);
    assert_eq!(result.metadata.pre_score, channel.pre_score);
    assert_eq!(result.metadata.post_score, channel.post_score);
}

#[test]
fn final_safety_gate_retains_improving_correction_with_routed_score_mismatch() {
    let mut result = single_channel_room_result("left");
    let flat = result.channel_results["left"].initial_curve.clone();
    let peak = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        1000.0,
        48_000.0,
        0.7,
        6.0,
    );
    let cut = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        1000.0,
        48_000.0,
        0.7,
        -6.0,
    );
    let chain = result.channels.get_mut("left").unwrap();
    chain.plugins = vec![roomeq_engine::output::create_eq_plugin(&[peak])];
    let initial = apply_logical_channel_chain(chain, &flat, 48_000.0, Path::new(".")).unwrap();
    chain.plugins = vec![
        roomeq_engine::output::create_eq_plugin(&[cut]),
        roomeq_engine::topology::mark_route_owned_plugin(
            roomeq_engine::output::create_crossover_plugin("LR24", 160.0, "high"),
        ),
    ];
    let final_curve =
        apply_logical_channel_chain(chain, &initial, 48_000.0, Path::new(".")).unwrap();
    chain.initial_curve = Some((&initial).into());
    chain.final_curve = Some((&final_curve).into());
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.initial_curve = initial;
    channel.final_curve = final_curve;
    // Legacy asymmetric topology scores must not override an improving
    // correction when only the post score includes intentional routing.
    channel.pre_score = 1.0;
    channel.post_score = 2.0;
    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );
    assert!(
        result.channels["left"]
            .plugins
            .iter()
            .any(|plugin| plugin.plugin_type == "eq")
    );
    assert!(
        result
            .metadata
            .stage_outcomes
            .iter()
            .all(|outcome| outcome.stage != "final_correction_safety_left")
    );
}

#[test]
fn fir_reversion_preserves_only_explicit_design_delay() {
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        for taps in [221usize, 882, 1920] {
            let mut result = single_channel_room_result("left");
            let chain = result.channels.get_mut("left").unwrap();
            let delay = (taps / 2) as f64 * 1000.0 / rate;
            let mut known = roomeq_engine::output::create_convolution_plugin("known.wav");
            known.parameters["correction_design_delay_ms"] = serde_json::json!(delay);
            known.parameters["room_eq_stage"] = serde_json::json!("post_route");
            chain.plugins = vec![
                known,
                roomeq_engine::output::create_convolution_plugin("unknown.wav"),
            ];
            remove_correction_stage(chain, CorrectionStage::Fir);
            assert_eq!(chain.plugins.len(), 1);
            assert_eq!(chain.plugins[0].plugin_type, "delay");
            assert_eq!(chain.plugins[0].parameters["room_eq_stage"], "post_route");
            assert_eq!(
                chain.plugins[0].parameters["delay_ms"],
                serde_json::json!(delay)
            );
            let once = serde_json::to_value(&chain.plugins).unwrap();
            remove_correction_stage(chain, CorrectionStage::Fir);
            assert_eq!(serde_json::to_value(&chain.plugins).unwrap(), once);
        }
    }
}

#[test]
fn final_safety_gate_reverts_mso_driver_alignment_regression() {
    let mut result = single_channel_room_result("lfe");
    let channel = result.channel_results.get_mut("lfe").unwrap();
    channel.pre_score = 1.0;
    channel.post_score = 2.0;
    channel.final_curve = channel.initial_curve.clone();
    result.channels.get_mut("lfe").unwrap().drivers = Some(vec![roomeq_model::DriverDspChain {
        measured_acoustics: None,
        name: "subs_1".to_string(),
        index: 0,
        plugins: vec![
            roomeq_engine::output::create_gain_plugin(2.0),
            roomeq_engine::output::create_delay_plugin(2.0),
        ],
        initial_curve: None,
        measured_band_hz: None,
    }]);

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    assert_eq!(result.channel_results["lfe"].post_score, 1.0);
    assert!(
        result.channels["lfe"].drivers.as_ref().unwrap()[0]
            .plugins
            .is_empty()
    );
    assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
        outcome.stage == "final_correction_safety_lfe"
            && outcome
                .advisories
                .contains(&"topology_regression_reverted_lfe:mso".to_string())
    }));
}

#[test]
fn final_safety_gate_preserves_routed_array_controls_when_lowpass_changes_flatness() {
    let mut result = single_channel_room_result("lfe");
    let initial = result.channel_results["lfe"].initial_curve.clone();
    let chain = result.channels.get_mut("lfe").unwrap();
    chain.plugins = vec![roomeq_engine::topology::mark_route_owned_plugin(
        roomeq_engine::output::create_crossover_plugin("LR24", 120.0, "low"),
    )];
    chain.drivers = Some(vec![roomeq_model::DriverDspChain {
        measured_acoustics: None,
        name: "sub1".into(),
        index: 0,
        plugins: vec![
            roomeq_engine::output::create_gain_plugin(-2.0),
            roomeq_engine::output::create_delay_plugin(2.0),
        ],
        initial_curve: Some((&initial).into()),
        measured_band_hz: match (initial.freq.first(), initial.freq.last()) {
            (Some(&low), Some(&high)) => Some([low, high]),
            _ => None,
        },
    }]);
    let drivers = chain.drivers.clone();
    let final_curve =
        apply_logical_channel_chain(chain, &initial, 48_000.0, Path::new(".")).unwrap();
    chain.final_curve = Some((&final_curve).into());
    let channel = result.channel_results.get_mut("lfe").unwrap();
    channel.pre_score = 1.0;
    channel.post_score = 2.0;
    channel.final_curve = final_curve;
    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );
    assert_eq!(
        serde_json::to_value(&result.channels["lfe"].drivers).unwrap(),
        serde_json::to_value(drivers).unwrap()
    );
    assert!(
        !result
            .metadata
            .stage_outcomes
            .iter()
            .flat_map(|stage| &stage.advisories)
            .any(|advisory| advisory.contains("reverted_lfe:mso"))
    );
}

#[test]
fn final_safety_gate_does_not_reject_stage_less_routing_residual() {
    let mut result = single_channel_room_result("left");
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.pre_score = 2.0;
    channel.post_score = 1.0;
    channel.final_curve.spl += 12.0;
    let chain = result.channels.get_mut("left").unwrap();
    chain.plugins = vec![roomeq_engine::output::create_gain_plugin(0.0)];
    chain.final_curve = Some((&channel.final_curve).into());

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    assert!(result.metadata.correction_acceptance.is_none());
    assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
        outcome.stage == "final_correction_safety_left"
            && outcome
                .advisories
                .contains(&"audibility_regression_has_no_revertible_correction_stage".to_string())
    }));
}

#[test]
fn final_safety_gate_reverts_peq_stage_without_removing_gain() {
    let mut result = single_channel_room_result("left");
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.pre_score = 0.0;
    channel.post_score = 6.0;
    let filter = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        1_000.0,
        48_000.0,
        0.7,
        12.0,
    );
    let chain = result.channels.get_mut("left").unwrap();
    chain.plugins = vec![
        roomeq_engine::output::create_gain_plugin(-3.0),
        roomeq_engine::output::create_labeled_eq_plugin(&[filter], "room_eq_correction"),
    ];

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    assert_eq!(result.channels["left"].plugins.len(), 1);
    assert_eq!(result.channels["left"].plugins[0].plugin_type, "gain");
    let report = result
        .metadata
        .correction_acceptance
        .as_ref()
        .expect("acceptance report");
    assert_eq!(report.decision, CorrectionDecision::RevertedStage);
    assert_eq!(report.reverted_stages, ["left:peq"]);
    let assessment = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "final_correction_candidate_assessment_left")
        .expect("pre-reversion candidate evidence");
    let check = assessment
        .checks
        .iter()
        .find(|check| check.id == "candidate_topology_score_regression")
        .unwrap();
    assert!(!check.passed);
    assert_eq!(check.observed, Some(6.0));
    assert_eq!(result.channel_results["left"].post_score, 0.0);
}

#[test]
fn final_safety_gate_enforces_canonical_realization_error() {
    let mut result = single_channel_room_result("left");
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.pre_score = 4.0;
    channel.post_score = 1.0;
    channel.final_curve = channel.initial_curve.clone();
    let filter = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        1_000.0,
        48_000.0,
        0.7,
        12.0,
    );
    result.channels.get_mut("left").unwrap().plugins =
        vec![roomeq_engine::output::create_labeled_eq_plugin(
            &[filter],
            "room_eq_correction",
        )];

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    assert!(result.channels["left"].plugins.is_empty());
    let report = result
        .metadata
        .correction_acceptance
        .as_ref()
        .expect("acceptance report");
    assert!(!report.accepted);
    assert!(
        report
            .violations
            .iter()
            .any(|value| value == "realization_error_limit_exceeded")
    );
    assert_eq!(report.decision, CorrectionDecision::RevertedStage);
    assert_eq!(report.reverted_stages, ["left:peq"]);
    let refusal = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "final_runtime_acceptance")
        .unwrap();
    let check = refusal
        .checks
        .iter()
        .find(|check| check.id == "realization_error_limit_exceeded")
        .unwrap();
    assert!(check.observed.unwrap() > check.limit.unwrap());
    assert!(
        report
            .realization_quality
            .as_ref()
            .unwrap()
            .max_abs_error_db
            .unwrap()
            < check.observed.unwrap()
    );
}

#[test]
fn runtime_acceptance_retains_acoustic_evidence_without_dsp_chain() {
    let mut result = single_channel_room_result("left");
    result.channels.remove("left");

    let (acoustic, realization, _) = runtime_acceptance_evidence(
        &result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    )
    .expect("missing graph assembly must not suppress runtime evidence");

    assert!(acoustic.finite);
    assert_eq!(realization.evaluated_channels, 0);
    assert_eq!(realization.failed_channels, ["left"]);
}

#[test]
fn final_safety_gate_skips_supporting_source_outputs() {
    // The support chain is *designed* to deviate from the support
    // speaker's own initial response (even down to near-silence) to fill
    // the primary's notches; it is not a correction of the support
    // speaker toward a target. The audibility safety gate must not
    // "revert" it — the convolution plugin IS the feature.
    let mut result = single_channel_room_result("WideLeft");
    let support_initial = crate::test_fixtures::flat_curve();
    let mut support_final = support_initial.clone();
    support_final.spl -= 130.0;
    result.channels.insert(
        "WideLeft_support".to_string(),
        roomeq_model::ChannelDspChain {
            physical_correction_target: None,
            channel: "WideLeft_support".to_string(),
            plugins: vec![
                roomeq_engine::output::create_gain_plugin(-140.0),
                roomeq_engine::output::create_convolution_plugin("WideLeft_support_fir.wav"),
            ],
            drivers: None,
            initial_curve: Some((&support_initial).into()),
            final_curve: Some((&support_final).into()),
            eq_response: None,
            target_curve: None,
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
        },
    );
    result.channel_results.insert(
        "WideLeft_support".to_string(),
        roomeq_engine::room_result::ChannelOptimizationResult {
            measurement_conditioning: None,
            name: "WideLeft_support".to_string(),
            pre_score: 0.0,
            post_score: 0.0,
            initial_curve: support_initial,
            final_curve: support_final,
            biquads: Vec::new(),
            fir_coeffs: None,
            optimizer_evidence: Vec::new(),
            audibility_veto: Vec::new(),
            veto_adjudication: None,
        },
    );
    result.metadata.supporting_source = Some(HashMap::from([(
        "WideLeft".to_string(),
        roomeq_model::SupportingSourceReport {
            summation_model: "power_average_design".into(),
            propagation_relative_arrival_ms: None,
            coherent_sum: None,
            max_coherent_cancellation_db: None,
            enabled: true,
            primary_output: "WideLeft".to_string(),
            support_output: "WideLeft_support".to_string(),
            delay_ms: 0.0,
            fir_length: 256,
            compensation_band_hz: (70.0, 20_000.0),
            drr_before_db: None,
            drr_after_db: None,
            target_constraints_active: true,
            precedence_limit_hits: 0,
            advisories: Vec::new(),
        },
    )]));

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    let plugins = &result.channels["WideLeft_support"].plugins;
    assert!(
        plugins.iter().any(|p| p.plugin_type == "convolution"),
        "safety gate must not strip the supporting-source convolution"
    );
    assert!(result.metadata.stage_outcomes.iter().all(|outcome| {
        outcome.stage != "final_correction_safety_WideLeft_support"
            && outcome.stage != "final_correction_safety_WideLeft"
    }));
}

#[test]
fn runtime_acceptance_skips_supporting_source_outputs() {
    // A silent-by-design support output must not pollute the runtime
    // acceptance evidence: its convolution marks the output as having
    // FIR evidence (triggering `pre_ringing_evidence_missing`) and its
    // deliberate deviation from its own initial curve trips the residual
    // limits. The acceptance gate must evaluate only real correction
    // channels and must never revert the support's convolution.
    let mut result = single_channel_room_result("Left");
    let channel = result.channel_results.get_mut("Left").unwrap();
    channel.pre_score = 0.5;
    channel.post_score = 0.1;
    result.channels.get_mut("Left").unwrap().plugins = vec![roomeq_model::PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: serde_json::json!({"filters": []}),
    }];

    let support_initial = crate::test_fixtures::flat_curve();
    let mut support_final = support_initial.clone();
    support_final.spl -= 130.0;
    result.channels.insert(
        "WideLeft_support".to_string(),
        roomeq_model::ChannelDspChain {
            physical_correction_target: None,
            channel: "WideLeft_support".to_string(),
            plugins: vec![
                roomeq_engine::output::create_gain_plugin(-140.0),
                roomeq_engine::output::create_convolution_plugin("WideLeft_support_fir.wav"),
            ],
            drivers: None,
            initial_curve: Some((&support_initial).into()),
            final_curve: Some((&support_final).into()),
            eq_response: None,
            target_curve: None,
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
        },
    );
    result.channel_results.insert(
        "WideLeft_support".to_string(),
        roomeq_engine::room_result::ChannelOptimizationResult {
            measurement_conditioning: None,
            name: "WideLeft_support".to_string(),
            pre_score: 0.0,
            post_score: 0.0,
            initial_curve: support_initial,
            final_curve: support_final,
            biquads: Vec::new(),
            fir_coeffs: None,
            optimizer_evidence: Vec::new(),
            audibility_veto: Vec::new(),
            veto_adjudication: None,
        },
    );
    result.metadata.supporting_source = Some(HashMap::from([(
        "WideLeft".to_string(),
        roomeq_model::SupportingSourceReport {
            summation_model: "power_average_design".into(),
            propagation_relative_arrival_ms: None,
            coherent_sum: None,
            max_coherent_cancellation_db: None,
            enabled: true,
            primary_output: "WideLeft".to_string(),
            support_output: "WideLeft_support".to_string(),
            delay_ms: 0.0,
            fir_length: 256,
            compensation_band_hz: (70.0, 20_000.0),
            drr_before_db: None,
            drr_after_db: None,
            target_constraints_active: true,
            precedence_limit_hits: 0,
            advisories: Vec::new(),
        },
    )]));

    apply_final_correction_safety_gate(
        &mut result,
        48_000.0,
        3,
        (20.0, 20_000.0),
        Path::new("."),
        roomeq_model::ProcessingMode::LowLatency,
        None,
    );

    let plugins = &result.channels["WideLeft_support"].plugins;
    assert!(
        plugins.iter().any(|p| p.plugin_type == "convolution"),
        "runtime acceptance must not strip the supporting-source convolution"
    );
    assert!(
        result
            .metadata
            .stage_outcomes
            .iter()
            .all(|outcome| outcome.stage != "final_runtime_acceptance"),
        "runtime acceptance must not fire on supporting-source evidence: {:?}",
        result.metadata.stage_outcomes
    );
    let violations = result
        .metadata
        .correction_acceptance
        .as_ref()
        .map(|report| report.violations.clone())
        .unwrap_or_default();
    assert!(
        !violations
            .iter()
            .any(|v| v == "pre_ringing_evidence_missing"),
        "support convolution is minimum-phase by construction and must not \
             demand pre-ringing evidence: {violations:?}"
    );
}

// In debug builds `sanity_check_result` panics on invariant violations via
// `debug_assert!`; the error-return branch is only reachable in release.
#[cfg(not(debug_assertions))]
#[test]
fn sanity_check_result_detects_non_finite_spl() {
    let mut result = single_channel_room_result("left");
    result
        .channel_results
        .get_mut("left")
        .unwrap()
        .final_curve
        .spl[0] = f64::NAN;
    assert!(sanity_check_result(&result).is_err());
}

#[cfg(test)]
pub(super) mod per_driver_latency_tests {

    use super::super::*;
    #[test]
    fn per_driver_fir_safety_reversion_keeps_common_causal_support() {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins.clear();
        chain.drivers = Some(
            (0..2)
                .map(|index| {
                    let mut plugin = roomeq_engine::output::create_convolution_plugin(&format!(
                        "driver{index}.wav"
                    ));
                    plugin.parameters["room_eq_fir_placement"] = serde_json::json!("per_driver");
                    plugin.parameters["correction_design_delay_ms"] = serde_json::json!(42.6666667);
                    roomeq_model::DriverDspChain {
                        measured_acoustics: None,
                        index,
                        name: format!("driver{index}"),
                        plugins: vec![plugin],
                        initial_curve: chain.initial_curve.clone(),
                        measured_band_hz: chain.initial_curve.as_ref().and_then(|curve| {
                            match (curve.freq.first(), curve.freq.last()) {
                                (Some(&low), Some(&high)) => Some([low, high]),
                                _ => None,
                            }
                        }),
                    }
                })
                .collect(),
        );
        remove_correction_stage(chain, CorrectionStage::Fir);
        remove_correction_stage(chain, CorrectionStage::Mso);
        for driver in chain.drivers.as_ref().unwrap() {
            assert_eq!(driver.plugins.len(), 1);
            assert_eq!(driver.plugins[0].plugin_type, "delay");
            assert_eq!(driver.plugins[0].parameters["delay_ms"], 42.6666667);
        }
        assert!(crate::chain_realization::has_physical_fir(chain));
    }
}
