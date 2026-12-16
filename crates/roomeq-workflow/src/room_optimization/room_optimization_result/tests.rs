use crate::chain_realization::apply_logical_channel_chain;
use crate::chain_realization::evaluate_passband_correction_acceptance;
use crate::chain_realization::mean_channel_scores;
use crate::chain_realization::route_passband;
use std::path::Path;

use super::apply::apply_final_correction_safety_gate;
use super::helpers::sync_chain_reported_curve;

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
use crate::test_fixtures::single_channel_room_result;
use roomeq_engine::OptimizerRunEvidence;
use roomeq_engine::quality::CorrectionDecision;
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

// In debug builds `sanity_check_result` panics on invariant violations via
// `debug_assert!`; the error-return branch is only reachable in release.

#[cfg(test)]
pub(super) mod per_driver_latency_tests {

    
}
