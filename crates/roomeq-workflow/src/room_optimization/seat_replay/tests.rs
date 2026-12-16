

use super::validate::validate_candidate_final_seats;

use super::*;

#[test]
fn transplant_matches_post_route_safety_but_not_common_input_safety() {
    fn safety_gain(gain_db: f64, stage: &str) -> PluginConfigWrapper {
        let mut plugin = roomeq_engine::output::create_gain_plugin(gain_db);
        plugin.parameters["room_eq_safety_gain"] = serde_json::json!(true);
        plugin.parameters["room_eq_stage"] = serde_json::json!(stage);
        plugin
    }
    let mut baseline = crate::test_fixtures::single_channel_room_result("L");
    baseline
        .channels
        .get_mut("L")
        .unwrap()
        .plugins
        .push(safety_gain(-2.0, "post_route"));
    let mut trial = baseline.clone();
    // Trial preparation strips stale safety, then installs recomputed
    // post-route safety plus blunt common input safety.
    trial.channels.get_mut("L").unwrap().plugins.clear();
    trial
        .channels
        .get_mut("L")
        .unwrap()
        .plugins
        .push(safety_gain(-5.0, "post_route"));
    trial
        .channels
        .get_mut("L")
        .unwrap()
        .plugins
        .push(safety_gain(-5.5, "pre_route"));
    let matched = super::transplant_trial_safety(&baseline, &trial);
    let gains: Vec<f64> = matched.channels["L"]
        .plugins
        .iter()
        .filter_map(|plugin| plugin.parameters["gain_db"].as_f64())
        .collect();
    // Baseline's stale -2.0 replaced by trial's -5.0; pre-route -5.5 refused.
    assert_eq!(gains, vec![-5.0]);
    // Trial itself untouched.
    assert_eq!(trial.channels["L"].plugins.len(), 2);
}

#[test]
fn replay_scorecard_temporal_carries_branch_fir_latency_prior() {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    result.channels.get_mut("L").unwrap().fir_temporal_masking =
        Some(roomeq_model::TemporalIrMaskingMetrics {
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
    result.channel_results.get_mut("L").unwrap().fir_coeffs = Some(vec![0.0; 4096]);
    let curve = crate::test_fixtures::flat_curve();
    let temporal = super::replay_scorecard_temporal(
        &result,
        "L",
        &curve,
        &curve,
        48_000.0,
        roomeq_model::ProcessingMode::Hybrid,
    );
    // The induced-GD unwrap prior must see the realized 4096-tap delay,
    // not a zero prior that reads ~10 ms of spurious dispersion.
    assert_eq!(temporal.latency_ms, Some(42.666666666666664));
    assert!(temporal.temporal_evidence_available);
    let (mut routed, _, _, _) = lfe_to_sub_fixture(false);
    routed
        .channels
        .get_mut("Sub1")
        .unwrap()
        .fir_temporal_masking = result.channels["L"].fir_temporal_masking.clone();
    routed.channel_results.get_mut("Sub1").unwrap().fir_coeffs = Some(vec![0.0; 4096]);
    let lfe_temporal = super::replay_scorecard_temporal(
        &routed,
        "LFE",
        &curve,
        &curve,
        48_000.0,
        roomeq_model::ProcessingMode::Hybrid,
    );
    assert_eq!(lfe_temporal.latency_ms, temporal.latency_ms);
    assert!(lfe_temporal.temporal_evidence_available);
    // Inputs without optimizer evidence keep the zero prior.
    let missing = super::replay_scorecard_temporal(
        &result,
        "Sub1",
        &curve,
        &curve,
        48_000.0,
        roomeq_model::ProcessingMode::Hybrid,
    );
    assert_eq!(missing, roomeq_model::TemporalQualityEvidence::default());
}

#[test]
fn native_lfe_detects_correction_changes_on_its_physical_owner() {
    let (mut result, _, _, _) = lfe_to_sub_fixture(false);
    let baseline = result.clone();
    assert!(!super::correction_differs(&result, &baseline, "LFE"));
    let filter = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        55.0,
        48_000.0,
        1.0,
        -6.0,
    );
    result.channels.get_mut("Sub1").unwrap().plugins.push(
        roomeq_engine::output::create_labeled_eq_plugin(&[filter], "room_eq_correction"),
    );
    assert!(super::correction_differs(&result, &baseline, "LFE"));
    assert!(!super::correction_differs(
        &result,
        &baseline,
        "unrouted_input"
    ));
}

#[test]
fn transplant_matches_driver_safety_by_driver_name() {
    let mut safety = roomeq_engine::output::create_gain_plugin(-4.3);
    safety.parameters["room_eq_safety_gain"] = serde_json::json!(true);
    let mut baseline = crate::test_fixtures::single_channel_room_result("Sub1");
    baseline.channels.get_mut("Sub1").unwrap().drivers = Some(vec![roomeq_model::DriverDspChain {
        measured_acoustics: None,
        name: "Sub1".into(),
        index: 0,
        initial_curve: None,
        measured_band_hz: None,
        plugins: Vec::new(),
    }]);
    for stage in [None, Some("post_route"), Some("pre_route")] {
        let mut gain = safety.clone();
        if let Some(stage) = stage {
            gain.parameters["room_eq_stage"] = serde_json::json!(stage);
        }
        let mut trial = baseline.clone();
        // The same untagged gain on a shared logical input is not a
        // physical-output safety control and must remain judged.
        trial
            .channels
            .get_mut("Sub1")
            .unwrap()
            .plugins
            .push(gain.clone());
        trial
            .channels
            .get_mut("Sub1")
            .unwrap()
            .drivers
            .as_mut()
            .unwrap()[0]
            .plugins
            .push(gain);
        let matched = super::transplant_trial_safety(&baseline, &trial);
        let driver = &matched.channels["Sub1"].drivers.as_ref().unwrap()[0];
        let gains: Vec<f64> = driver
            .plugins
            .iter()
            .filter_map(|plugin| plugin.parameters["gain_db"].as_f64())
            .collect();
        assert_eq!(
            gains,
            if stage == Some("pre_route") {
                vec![]
            } else {
                vec![-4.3]
            }
        );
        assert_eq!(
            matched.channels["Sub1"].plugins.len(),
            usize::from(stage == Some("post_route"))
        );
    }
}

#[test]
fn native_routed_acceptance_recomputes_identity_and_refuses_in_band_damage() {
    let mut baseline = crate::test_fixtures::single_channel_room_result("left");
    let initial = baseline.channel_results["left"].initial_curve.clone();
    let chain = baseline.channels.get_mut("left").unwrap();
    chain.target_curve = Some((&initial).into());
    chain
        .plugins
        .push(roomeq_engine::topology::mark_route_owned_plugin(
            roomeq_engine::output::create_crossover_plugin("LR24", 80.0, "high"),
        ));
    let routed = crate::chain_realization::apply_logical_channel_chain(
        chain,
        &initial,
        48_000.0,
        Path::new("."),
    )
    .unwrap();
    baseline
        .channel_results
        .get_mut("left")
        .unwrap()
        .final_curve = routed;
    let captures = vec![Capture {
        channel: "left".into(),
        driver: None,
        curves: vec![initial.clone()],
        seat_labels: None,
    }];
    let mut config = RoomConfig::default();
    config.optimizer.min_freq = 60.0;
    config.optimizer.max_freq = 500.0;
    let mut identity = baseline.clone();
    super::super::room_optimization_result::apply_final_correction_safety_gate(
        &mut identity,
        48_000.0,
        config.optimizer.smooth_n,
        (60.0, 500.0),
        Path::new("."),
        config.optimizer.processing_mode.clone(),
        None,
    );
    identity
        .metadata
        .correction_acceptance
        .as_mut()
        .unwrap()
        .violations
        .push("audibility_regression_reverted".into());
    super::super::validation_scorecard::attach_validation_scorecard(
        &mut identity,
        &HashMap::from([("left".into(), vec![initial])]),
        48_000.0,
        None,
        config.optimizer.processing_mode.clone(),
    )
    .unwrap();
    assert!(
        !identity
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .accepted
    );
    validate_candidate_final_seats(
        &mut identity,
        &baseline,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        Path::new("."),
    )
    .unwrap();
    let report = identity.metadata.correction_acceptance.as_ref().unwrap();
    assert!(report.accepted, "{:?}", report.violations);
    assert!(report.metrics.improvement_db.abs() < 1e-10);
    assert!(identity.metadata.stage_outcomes.iter().any(|stage| {
        stage.stage == "previous_graph_acceptance_history"
            && stage
                .advisories
                .iter()
                .any(|reason| reason == "audibility_regression_reverted")
    }));
    let mut strict = identity.clone();
    strict
        .metadata
        .correction_acceptance
        .as_mut()
        .unwrap()
        .runtime_policy
        .as_mut()
        .unwrap()
        .min_available_headroom_db = 1.0;
    super::super::validation_scorecard::defer_native_routed_acceptance(&mut strict);
    super::super::room_optimization_result::refresh_configured_native_acceptance(
        &mut strict,
        &config,
        48_000.0,
        Path::new("."),
    )
    .unwrap();
    let strict_report = strict.metadata.correction_acceptance.as_ref().unwrap();
    assert!(
        !strict_report.accepted,
        "preserved stricter policy must be evaluated"
    );
    assert!(
        strict_report
            .violations
            .iter()
            .any(|reason| reason == "headroom_limit_exceeded")
    );
    assert_eq!(
        strict_report
            .runtime_policy
            .as_ref()
            .unwrap()
            .min_available_headroom_db,
        1.0
    );
    let mut damaged = identity.clone();
    damaged.channels.get_mut("left").unwrap().plugins.push(
        roomeq_engine::output::create_eq_plugin(&[math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            200.0,
            48_000.0,
            0.7,
            -6.0,
        )]),
    );
    damaged.metadata.correction_acceptance = None;
    let graph_before = serde_json::to_value(&damaged.channels).unwrap();
    super::super::finalization::initialize_pending_native_acceptance(
        &mut damaged,
        &config,
        48_000.0,
        Path::new("."),
    )
    .unwrap();
    assert_eq!(
        serde_json::to_value(&damaged.channels).unwrap(),
        graph_before
    );
    let pending = damaged.metadata.correction_acceptance.as_ref().unwrap();
    assert!(!pending.accepted);
    assert_eq!(
        pending.outcome,
        roomeq_model::RoomEqOutcome::InsufficientEvidence
    );
    assert!(pending.runtime_policy.is_some());
    assert!(
        pending
            .observations
            .iter()
            .any(|value| value == "native_routed_acceptance_pending")
    );
    let error = validate_candidate_final_seats(
        &mut damaged,
        &baseline,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        Path::new("."),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("fresh configured acceptance would change the candidate graph"),
        "{error}"
    );
    if let Some(report) = &damaged.metadata.correction_acceptance {
        assert!(!report.accepted);
    }
}

use roomeq_model::{CorrectionAcceptancePolicy, RuntimeAcceptancePolicy, RuntimeOutputClass};

fn fixture() -> (RoomOptimizationResult, Curve, Curve) {
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    let mut flat = result.channel_results["left"].initial_curve.clone();
    flat.spl.fill(80.0);
    let mut peak = flat.clone();
    for (f, level) in peak.freq.iter().zip(peak.spl.iter_mut()) {
        *level += 6.0 * (-((*f - 120.0) / 25.0).powi(2)).exp();
    }
    let channel = result.channel_results.get_mut("left").unwrap();
    channel.initial_curve = peak.clone();
    channel.final_curve = flat.clone();
    result.channels.get_mut("left").unwrap().plugins = vec![
        roomeq_engine::output::create_eq_plugin(&[math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            120.0,
            48_000.0,
            1.0,
            -6.0,
        )]),
    ];
    let mut acceptance = roomeq_engine::quality::evaluate_correction_acceptance(
        &peak,
        &flat,
        &flat,
        None,
        CorrectionAcceptancePolicy::RuntimeSafety,
    )
    .unwrap();
    acceptance.runtime_policy = Some(RuntimeAcceptancePolicy::for_output_class(
        RuntimeOutputClass::LowLatencyIir,
    ));
    result.metadata.correction_acceptance = Some(acceptance);
    (result, peak, flat)
}

fn routed_fixture() -> (RoomOptimizationResult, RoomConfig, Curve) {
    use roomeq_model::{
        BassManagementRoute, BassManagementRoutingGraph, SystemConfig, SystemModel,
    };
    let (mut result, _, mut flat) = fixture();
    flat.phase = Some(ndarray::Array1::zeros(flat.freq.len()));
    let sub_result = crate::test_fixtures::single_channel_room_result("sub");
    result
        .channels
        .insert("sub".into(), sub_result.channels["sub"].clone());
    result
        .channel_results
        .insert("sub".into(), sub_result.channel_results["sub"].clone());
    result.channels.get_mut("left").unwrap().plugins.clear();
    let mut post = roomeq_engine::output::create_gain_plugin(-3.0);
    post.parameters["room_eq_stage"] = serde_json::json!("post_route");
    result.channels.get_mut("sub").unwrap().plugins = vec![post];
    let config = RoomConfig {
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: HashMap::from([("L".into(), "left".into()), ("LFE".into(), "sub".into())]),
            subwoofers: Some(roomeq_model::SubwooferSystemConfig {
                config: Default::default(),
                crossover: None,
                routing: Default::default(),
                outputs: Vec::new(),
            }),
            bass_management: Some(roomeq_model::BassManagementConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut report =
        roomeq_engine::home_cinema::bass_management_report(&config, None, false).unwrap();
    let route = |dest: &str, gain: f64, delay: f64| BassManagementRoute {
        group_id: None,
        source_channel: "left".into(),
        source_index: 0,
        destination: dest.into(),
        destination_index: if dest == "left" { 0 } else { 1 },
        pre_chain_channel: Some("left".into()),
        post_chain_channel: Some(dest.into()),
        route_kind: if dest == "left" {
            "main_highpass"
        } else {
            "redirected_bass_lowpass_to_sub"
        }
        .into(),
        crossover_type: "LR24".into(),
        high_pass_hz: None,
        low_pass_hz: None,
        gain_db: gain,
        gain_linear: 10.0_f64.powf(gain / 20.0),
        matrix_gain: 10.0_f64.powf(gain / 20.0),
        delay_ms: delay,
        polarity_inverted: false,
    };
    report.routing_graph = Some(BassManagementRoutingGraph {
        physical_sub_output: "sub".into(),
        physical_sub_outputs: Vec::new(),
        stereo_routing: None,
        input_channels: vec!["left".into()],
        output_channels: vec!["left".into(), "sub".into()],
        routes: vec![route("left", 0.0, 0.0), route("sub", -6.0, 2.0)],
        matrix: None,
        input_trim_db: HashMap::new(),
        post_dsp_main_alignment_band_hz: None,
        advisories: Vec::new(),
    });
    result.metadata.bass_management = Some(report);
    (result, config, flat)
}

fn lfe_to_sub_fixture(
    add_second_sub: bool,
) -> (RoomOptimizationResult, RoomConfig, Curve, Vec<Capture>) {
    let (mut result, config, flat) = routed_fixture();
    let sub_chain = result.channels.remove("sub").unwrap();
    let sub_response = result.channel_results.remove("sub").unwrap();
    result.channels.insert("Sub1".into(), sub_chain);
    result.channel_results.insert("Sub1".into(), sub_response);
    let mut config = config;
    config
        .system
        .as_mut()
        .unwrap()
        .speakers
        .insert("LFE".into(), "Sub1".into());
    let graph = result
        .metadata
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap();
    let mut lfe_route = graph.routes[1].clone();
    lfe_route.source_channel = "LFE".into();
    lfe_route.source_index = 0;
    lfe_route.pre_chain_channel = None;
    lfe_route.destination = "Sub1".into();
    lfe_route.post_chain_channel = Some("Sub1".into());
    lfe_route.route_kind = "lfe_lowpass_to_sub".into();
    lfe_route.low_pass_hz = Some(120.0);
    graph.input_channels = vec!["LFE".into()];
    graph.routes = vec![lfe_route.clone()];
    if add_second_sub {
        let sub_result = crate::test_fixtures::single_channel_room_result("Sub2");
        result
            .channels
            .insert("Sub2".into(), sub_result.channels["Sub2"].clone());
        result
            .channel_results
            .insert("Sub2".into(), sub_result.channel_results["Sub2"].clone());
        let mut second_route = lfe_route;
        second_route.destination = "Sub2".into();
        second_route.destination_index = 2;
        second_route.post_chain_channel = Some("Sub2".into());
        second_route.gain_db = 0.0;
        second_route.gain_linear = 1.0;
        second_route.matrix_gain = 1.0;
        graph.routes.push(second_route);
        graph.output_channels = vec!["Sub1".into(), "Sub2".into()];
        graph.physical_sub_output = "Sub1".into();
        graph.physical_sub_outputs = vec!["Sub1".into(), "Sub2".into()];
    }
    let outputs = if add_second_sub {
        vec!["Sub1", "Sub2"]
    } else {
        vec!["Sub1"]
    };
    let captures = outputs
        .into_iter()
        .map(|channel| Capture {
            channel: channel.into(),
            driver: None,
            curves: vec![if channel == "Sub2" {
                let mut curve = flat.clone();
                curve.spl.mapv_inplace(|level| level - 3.0);
                curve
                    .phase
                    .as_mut()
                    .unwrap()
                    .mapv_inplace(|phase| phase + 17.0);
                curve
            } else {
                flat.clone()
            }],
            seat_labels: None,
        })
        .collect();
    (result, config, flat, captures)
}

