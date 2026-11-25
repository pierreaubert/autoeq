use super::types::{CallbackAction, ChannelOptimizationResult, GenericChannelCollection};
use super::*;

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
fn mixed_phase_owns_phase_correction_stage() {
    let mut config = minimal_room_config(ProcessingMode::MixedPhase);
    config.optimizer.phase_correction = Some(roomeq_model::MixedPhaseSerdeConfig {
        max_fir_length_ms: 10.0,
        pre_ringing_threshold_db: -30.0,
        min_spatial_depth: 0.5,
        phase_smoothing_octaves: 1.0 / 6.0,
        assessment: Default::default(),
        max_correction_latency_ms: None,
    });
    assert!(!should_run_standalone_phase_correction(&config));

    config.optimizer.processing_mode = ProcessingMode::LowLatency;
    assert!(should_run_standalone_phase_correction(&config));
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

fn routed_test_chain(target: &Curve) -> ChannelDspChain {
    ChannelDspChain {
        physical_correction_target: None,
        channel: "L".to_string(),
        plugins: vec![output::create_crossover_plugin("LR24", 100.0, "high")],
        drivers: None,
        initial_curve: None,
        final_curve: None,
        eq_response: None,
        target_curve: Some(target.into()),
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
    }
}

#[test]
fn routed_correction_candidate_detects_crossover_target_regression() {
    let curve = Curve {
        freq: ndarray::array![50.0, 70.0, 100.0, 140.0, 200.0, 400.0, 800.0],
        spl: ndarray::Array1::zeros(7),
        phase: Some(ndarray::Array1::zeros(7)),
        ..Curve::default()
    };
    let chain = routed_test_chain(&curve);
    let baseline = routed_target_underfill_db(&curve, &chain).unwrap();
    let shelf = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Lowshelf,
        200.0,
        48_000.0,
        0.707,
        -6.0,
    );
    let candidate = routed_correction_candidate_underfill_db(
        &curve,
        &chain,
        &[output::create_eq_plugin(&[shelf])],
        48_000.0,
    )
    .unwrap();

    assert!(baseline < 1.0e-9);
    assert!(candidate > baseline + 3.0);
}

#[test]
fn routed_correction_candidate_accepts_crossover_target_improvement() {
    let curve = Curve {
        freq: ndarray::array![50.0, 70.0, 100.0, 140.0, 200.0, 400.0, 800.0],
        spl: ndarray::array![-4.0, -3.0, -2.0, -1.0, 0.0, 0.0, 0.0],
        phase: Some(ndarray::Array1::zeros(7)),
        ..Curve::default()
    };
    let target = Curve {
        freq: curve.freq.clone(),
        spl: ndarray::Array1::zeros(7),
        phase: None,
        ..Curve::default()
    };
    let chain = routed_test_chain(&target);
    let baseline = routed_target_underfill_db(&curve, &chain).unwrap();
    let shelf = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Lowshelf,
        200.0,
        48_000.0,
        0.707,
        3.0,
    );
    let candidate = routed_correction_candidate_underfill_db(
        &curve,
        &chain,
        &[output::create_eq_plugin(&[shelf])],
        48_000.0,
    )
    .unwrap();

    assert!(candidate < baseline);
}

#[test]
fn home_cinema_input_alignment_delay_is_staged_before_routing() {
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    config.system = Some(SystemConfig {
        model: SystemModel::HomeCinema,
        subwoofers: Some(SubwooferSystemConfig {
            config: SubwooferStrategy::Single,
            crossover: None,
            routing: Default::default(),
            outputs: Vec::new(),
        }),
        ..SystemConfig::default()
    });

    let plugin = create_time_alignment_plugin(&config, 2.5);

    assert_eq!(
        plugin.parameters["room_eq_stage"],
        serde_json::json!("pre_route")
    );

    let matching_plugins =
        stage_logical_input_plugins(&config, vec![output::create_gain_plugin(4.0)]);
    assert_eq!(
        matching_plugins[0].parameters["room_eq_stage"],
        serde_json::json!("pre_route")
    );
}

#[test]
fn shared_alignment_fit_band_excludes_subwoofer_and_crossover_rolloff() {
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 20_000.0;
    config.crossovers = Some(HashMap::from([(
        "main_sub".to_string(),
        CrossoverConfig {
            crossover_type: "LR24".to_string(),
            frequency: Some(100.0),
            frequencies: None,
            frequency_range: None,
        },
    )]));
    config.system = Some(SystemConfig {
        model: SystemModel::HomeCinema,
        speakers: HashMap::from([
            ("L".to_string(), "left".to_string()),
            ("TopFrontLeft".to_string(), "TFL".to_string()),
        ]),
        subwoofers: Some(SubwooferSystemConfig {
            config: SubwooferStrategy::Single,
            crossover: Some(roomeq_model::SubwooferCrossoverRef::PerSub(vec![
                "main_sub".to_string(),
            ])),
            routing: Default::default(),
            outputs: Vec::new(),
        }),
        bass_management: None,
        ..SystemConfig::default()
    });
    let curves = HashMap::from([
        ("left".to_string(), flat_curve()),
        ("TFL".to_string(), flat_curve()),
        ("sub".to_string(), flat_curve()),
    ]);

    assert_eq!(
        shared_alignment_fit_band(&config, &curves),
        (100.0, 20_000.0)
    );
}

#[test]
fn bass_only_matching_preserves_upper_band_and_skips_broadband_shelves() {
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    config.optimizer.max_freq = 200.0;
    config.optimizer.inter_channel_timbre_matching =
        Some(roomeq_model::InterChannelTimbreMatchingConfig {
            enabled: true,
            reference_channel: "L".into(),
            ..Default::default()
        });
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let main = flat_curve();
    let mut height = main.clone();
    for (&f, spl) in height.freq.iter().zip(height.spl.iter_mut()) {
        if f < 200.0 {
            *spl += 10.0;
        }
    }
    for (name, curve) in [("L", main), ("TFL", height)] {
        config.speakers.insert(
            name.into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(curve.clone())),
        );
        let mut channel = result.channel_results["L"].clone();
        channel.initial_curve = curve.clone();
        channel.final_curve = curve.clone();
        result.channel_results.insert(name.into(), channel);
        let mut chain = result.channels["L"].clone();
        chain.channel = name.into();
        chain.plugins.clear();
        chain.initial_curve = Some((&curve).into());
        chain.final_curve = Some((&curve).into());
        result.channels.insert(name.into(), chain);
        result.deployed_source_curves.insert(name.into(), curve);
    }
    let stage = apply_inter_channel_timbre_matching_stage(
        &config,
        48_000.0,
        &result.deployed_source_curves,
        &mut result.channel_results,
        &mut result.channels,
    )
    .unwrap();
    assert_eq!(stage.status, StageStatus::Skipped);
    assert!(
        stage
            .advisories
            .contains(&"broadband_shelves_outside_correction_band".into())
    );
    let height_config = roomeq_model::HeightChannelAlignmentConfig {
        enabled: true,
        match_arrival_time: false,
        reference_channels: HashMap::from([("TFL".into(), "L".into())]),
        ..Default::default()
    };
    let stage = apply_topology_height_alignment_with_frequency_samples(
        &mut result,
        &height_config,
        &config,
        None,
        48_000.0,
        256,
    );
    assert_ne!(stage.status, StageStatus::Failed, "{:?}", stage.advisories);
    assert!(
        result.channels["TFL"].plugins.is_empty(),
        "bass mismatch must not cause broadband gain or shelves"
    );
}

#[test]
fn cinema_alignment_detects_whole_group_offsets_outside_bass_eq_band() {
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    config.optimizer.max_freq = 200.0;
    config.system = Some(SystemConfig {
        model: SystemModel::HomeCinema,
        subwoofers: Some(SubwooferSystemConfig {
            config: SubwooferStrategy::Single,
            crossover: None,
            routing: Default::default(),
            outputs: Vec::new(),
        }),
        ..SystemConfig::default()
    });
    let mut quiet_surround = flat_curve();
    quiet_surround.spl -= 10.0;
    let curves = HashMap::from([
        ("L".into(), flat_curve()),
        ("R".into(), flat_curve()),
        ("SL".into(), quiet_surround.clone()),
        ("SR".into(), quiet_surround),
    ]);
    let (gains, spread, band) = final_role_level_alignment_gains(&config, &curves, &curves);
    assert!(
        (spread - 10.0).abs() < 0.01,
        "equal L/R pairs are not equal cinema levels"
    );
    assert_eq!(band, (500.0, 2_000.0));
    assert!((gains["L"] + 10.0).abs() < 0.01);
    assert!((gains["R"] + 10.0).abs() < 0.01);
    assert!(!gains.contains_key("SL"));

    let mut damaged = curves.clone();
    let left = damaged.get_mut("L").unwrap();
    for (&frequency, level) in left.freq.iter().zip(left.spl.iter_mut()) {
        *level += if frequency < 200.0 { 30.0 } else { -30.0 };
    }
    let (_, damaged_spread, frozen_band) =
        final_role_level_alignment_gains(&config, &damaged, &curves);
    assert_eq!(frozen_band, band, "candidate EQ must not redefine support");
    assert!((damaged_spread - 30.0).abs() < 0.01);
}

#[test]
fn final_role_level_alignment_corrects_broadband_lr_offset_down_only() {
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 1_000.0;
    let curve = |level| Curve {
        freq: ndarray::array![100.0, 200.0, 500.0, 1_000.0],
        spl: ndarray::Array1::from_elem(4, level),
        phase: Some(ndarray::Array1::zeros(4)),
        ..Curve::default()
    };
    let curves = HashMap::from([
        ("L".to_string(), curve(70.0)),
        ("R".to_string(), curve(66.5)),
        ("LFE".to_string(), curve(80.0)),
    ]);

    let (gains, spread_db, band) = final_role_level_alignment_gains(&config, &curves, &curves);
    assert_eq!(band, (100.0, 1_000.0));

    assert!((spread_db - 3.5).abs() < 1.0e-9);
    assert!((gains["L"] + 3.5).abs() < 1.0e-9);
    assert!(!gains.contains_key("R"));
    assert!(!gains.contains_key("LFE"));

    let mut aligned = curves.clone();
    for (name, gain_db) in gains {
        aligned
            .get_mut(&name)
            .unwrap()
            .spl
            .mapv_inplace(|value| value + gain_db);
    }
    let (remaining_gains, remaining_spread_db, _) =
        final_role_level_alignment_gains(&config, &aligned, &curves);
    assert!(remaining_gains.is_empty());
    assert!(remaining_spread_db <= FINAL_CHANNEL_LEVEL_TOLERANCE_DB);
}

#[test]
fn final_channel_level_caps_trim_and_accepts_residual_spread() {
    // Agreed policy: alignment trims cap at 2 dB and residual spread above
    // the 0.5 dB tolerance is accepted as Degraded instead of discarding
    // the candidate. A 3.5 dB spread must therefore apply a -2 dB trim,
    // keep the candidate, and report the residual spread on the check.
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 200.0;
    let curve = |level| Curve {
        freq: ndarray::Array1::logspace(10.0, f64::log10(20.0), f64::log10(20_000.0), 96),
        spl: ndarray::Array1::from_elem(96, level),
        phase: Some(ndarray::Array1::zeros(96)),
        ..Curve::default()
    };
    let curves = HashMap::from([
        ("L".to_string(), curve(80.0)),
        ("R".to_string(), curve(76.5)),
    ]);
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let mut right_chain = result.channels["L"].clone();
    right_chain.channel = "R".to_string();
    result.channels.insert("R".to_string(), right_chain);
    let mut right_result = result.channel_results["L"].clone();
    right_result.name = "R".to_string();
    result.channel_results.insert("R".to_string(), right_result);
    for (name, realized) in &curves {
        result.channel_results.get_mut(name).unwrap().final_curve = realized.clone();
    }
    result.deployed_source_curves = curves;

    let outcome =
        apply_final_channel_level_alignment(&mut result, &config, 48_000.0, Path::new("."))
            .unwrap();
    assert_eq!(outcome.status, StageStatus::Degraded);
    assert!(!outcome.checks[0].passed);
    assert!((outcome.checks[0].observed.unwrap() - 1.5).abs() < 1.0e-9);
    assert!(
        outcome
            .advisories
            .iter()
            .any(|advisory| advisory.contains("residual_spread_accepted_after_trim_cap"))
    );
    assert!(result.channels["L"].plugins.iter().any(|plugin| {
        plugin.parameters["label"] == "final_channel_level_alignment"
            && (plugin.parameters["gain_db"].as_f64().unwrap() + 2.0).abs() < 1.0e-9
    }));
}

#[test]
fn final_channel_level_uses_upper_band_after_unequal_headroom_gains() {
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 200.0;
    let curve = |level| Curve {
        freq: ndarray::Array1::logspace(10.0, f64::log10(20.0), f64::log10(20_000.0), 96),
        spl: ndarray::Array1::from_elem(96, level),
        phase: Some(ndarray::Array1::zeros(96)),
        ..Curve::default()
    };
    // The correction band remains bass-only. These realized curves model an
    // unequal final per-output headroom attenuation after initially matched
    // upper-band responses.
    let curves = HashMap::from([
        ("L".to_string(), curve(80.0)),
        ("R".to_string(), curve(77.65)),
    ]);

    let (gains, spread_before_db, band) =
        final_role_level_alignment_gains(&config, &curves, &curves);
    assert_eq!(band, (200.0, 20_000.0));
    assert!((spread_before_db - 2.35).abs() < 1.0e-9);
    assert!((gains["L"] + 2.35).abs() < 1.0e-9);
    assert!(!gains.contains_key("R"));

    let mut aligned = curves.clone();
    for (name, gain_db) in gains {
        aligned
            .get_mut(&name)
            .unwrap()
            .spl
            .mapv_inplace(|value| value + gain_db);
    }
    let (_, spread_after_db, _) = final_role_level_alignment_gains(&config, &aligned, &curves);
    assert!(spread_after_db <= FINAL_CHANNEL_LEVEL_TOLERANCE_DB);

    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let mut right_chain = result.channels["L"].clone();
    right_chain.channel = "R".to_string();
    result.channels.insert("R".to_string(), right_chain);
    let mut right_result = result.channel_results["L"].clone();
    right_result.name = "R".to_string();
    result.channel_results.insert("R".to_string(), right_result);
    for (name, realized) in &curves {
        result.channel_results.get_mut(name).unwrap().final_curve = realized.clone();
    }
    result.deployed_source_curves = curves;

    let outcome =
        apply_final_channel_level_alignment(&mut result, &config, 48_000.0, Path::new("."))
            .unwrap();
    assert_eq!(outcome.status, StageStatus::Applied);
    assert!(outcome.advisories[0].contains("spread_before_db=2.350"));
    // The 2.35 dB trim is capped at the 2 dB alignment limit; the residual
    // 0.35 dB spread stays within tolerance, so the outcome remains Applied.
    assert!(outcome.advisories[0].contains("spread_after_db=0.350"));
    assert!(result.channels["L"].plugins.iter().any(|plugin| {
        plugin.parameters["label"] == "final_channel_level_alignment"
            && (plugin.parameters["gain_db"].as_f64().unwrap() + 2.0).abs() < 1.0e-9
    }));
    assert!(
        !result.channels["R"]
            .plugins
            .iter()
            .any(|plugin| { plugin.parameters["label"] == "final_channel_level_alignment" })
    );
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
use crate::test_fixtures::{empty_metadata, single_channel_room_result};
use ndarray::Array1;
use roomeq_engine::pipeline::{
    PipelineControl, PipelineEvent, PipelineObserver, PipelineStepId, PipelineStepStatus,
};
use roomeq_model::MeasurementSource;
use roomeq_model::{
    BassManagementConfig, ChannelDspChain, CrossoverConfig, MultiMeasurementConfig,
    MultiMeasurementStrategy, MultiSubGroup, OptimizerConfig, ProcessingMode, RoomConfig,
    SpeakerConfig, SpeakerDriver, SpeakerDriverRole, SpeakerGroup, SpeakerTopology,
    SubwooferStrategy, SubwooferSystemConfig, SystemConfig, SystemModel,
};
use std::collections::HashMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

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
            &autoeq_artifacts::MemoryArtifactStore::new(),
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

fn flat_curve() -> roomeq_model::Curve {
    roomeq_model::Curve {
        freq: Array1::logspace(10.0, f64::log10(20.0), f64::log10(20000.0), 96),
        spl: Array1::from_elem(96, 80.0),
        phase: None,
        ..Default::default()
    }
}

fn minimal_room_config(processing_mode: ProcessingMode) -> RoomConfig {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );

    RoomConfig {
        version: roomeq_model::default_config_version(),
        system: None,
        speakers,
        crossovers: None,
        target_curve: None,
        optimizer: OptimizerConfig {
            processing_mode,
            num_filters: 1,
            max_iter: 20,
            population: 6,
            min_freq: 20.0,
            max_freq: 500.0,
            psychoacoustic: false,
            refine: false,
            ..Default::default()
        },
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    }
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
fn optimize_room_single_speaker_low_latency_succeeds() {
    let config = minimal_room_config(ProcessingMode::LowLatency);
    let result = optimize_room(&config, 48000.0, None, None);
    assert!(
        result.is_ok(),
        "single speaker low-latency optimization should succeed: {:?}",
        result.err()
    );
}

#[test]
fn optimize_room_height_alignment_records_structured_stage() {
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    config.speakers.insert(
        "TFL".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    config.optimizer.height_channel_alignment = Some(roomeq_model::HeightChannelAlignmentConfig {
        enabled: true,
        min_timbre_improvement_db: 0.0,
        ..Default::default()
    });

    let result = optimize_room(&config, 48_000.0, None, None).unwrap();
    let outcome = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|outcome| outcome.stage == "height_channel_alignment")
        .expect("height-alignment stage outcome");
    assert_ne!(outcome.status, roomeq_model::StageStatus::Failed);
}

#[test]
fn height_arrival_delay_updates_exported_chain_and_reported_phase() {
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    let mut phased = flat_curve();
    phased.phase = Some(Array1::zeros(phased.freq.len()));
    config.speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(phased.clone())),
    );
    config.speakers.insert(
        "TFL".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(phased)),
    );
    config.optimizer.height_channel_alignment = Some(roomeq_model::HeightChannelAlignmentConfig {
        enabled: true,
        match_timbre: false,
        match_level: false,
        match_arrival_time: true,
        ..Default::default()
    });
    config.optimizer.allow_delay = Some(true);
    let arrivals = HashMap::from([("left".to_string(), 5.0), ("TFL".to_string(), 3.0)]);

    let result =
        optimize_room_with_probe_arrivals(&config, 48_000.0, None, None, &arrivals).unwrap();

    assert!(result.channels["TFL"].plugins.iter().any(|plugin| {
        plugin.plugin_type == "delay"
            && plugin
                .parameters
                .get("delay_ms")
                .and_then(serde_json::Value::as_f64)
                .is_some_and(|delay| (delay - 2.0).abs() < 1e-9)
    }));
    assert!(
        result.channel_results["TFL"]
            .final_curve
            .phase
            .as_ref()
            .is_some_and(|phase| phase.iter().any(|value| value.abs() > 1e-6))
    );
}

#[test]
fn phase_correction_precedes_downstream_phase_alignment_for_multisub() {
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    let mut phased = flat_curve();
    phased.phase = Some(Array1::zeros(phased.freq.len()));
    config.speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(phased.clone())),
    );
    config.speakers.insert(
        "sub".to_string(),
        SpeakerConfig::MultiSub(MultiSubGroup {
            name: "subs".to_string(),
            speaker_name: None,
            subwoofers: vec![
                MeasurementSource::InMemory(phased.clone()),
                MeasurementSource::InMemory(phased),
            ],
            allpass_optimization: false,
            joint_optimization: false,
        }),
    );
    config.optimizer.phase_alignment = Some(Default::default());
    config.optimizer.phase_correction = Some(roomeq_model::MixedPhaseSerdeConfig {
        max_fir_length_ms: 5.0,
        pre_ringing_threshold_db: -30.0,
        min_spatial_depth: 0.5,
        phase_smoothing_octaves: 1.0 / 6.0,
        assessment: Default::default(),
        max_correction_latency_ms: None,
    });
    config.optimizer.allow_delay = Some(true);

    let events = Arc::new(Mutex::new(Vec::new()));
    let observed = Arc::clone(&events);
    let observer = Box::new(move |event: &PipelineEvent| {
        observed.lock().unwrap().push((event.step_id, event.status));
        PipelineControl::Continue
    });
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(Some(observer));

    assert!(
        result.is_ok(),
        "phase-complete multi-sub run failed: {result:?}"
    );
    let events = events.lock().unwrap();
    let phase_correction_index = events
        .iter()
        .position(|(step, status)| {
            *step == PipelineStepId::PhaseCorrection && *status == PipelineStepStatus::Started
        })
        .expect("phase correction must start");
    let phase_alignment_index = events
        .iter()
        .rposition(|(step, status)| {
            *step == PipelineStepId::PhaseAlignment && *status == PipelineStepStatus::Started
        })
        .expect("phase alignment must start");
    assert!(phase_correction_index < phase_alignment_index);
}

#[test]
fn optimize_room_with_probe_arrivals_uses_overrides() {
    let config = minimal_room_config(ProcessingMode::LowLatency);
    let mut probe = HashMap::new();
    probe.insert("left".to_string(), 5.0);
    let result = optimize_room_with_probe_arrivals(&config, 48000.0, None, None, &probe);
    assert!(
        result.is_ok(),
        "optimization with probe arrivals should succeed: {:?}",
        result.err()
    );
}

#[test]
fn refreshed_topology_pre_score_uses_raw_curve_not_intermediate_score() {
    let config = minimal_room_config(ProcessingMode::LowLatency);
    let mut result = single_channel_room_result("left");
    let channel = result.channel_results.get_mut("left").unwrap();
    let mut raw = flat_curve();
    let middle = raw.spl.len() / 2;
    raw.spl[middle] += 12.0;
    channel.initial_curve = raw.clone();
    channel.final_curve = flat_curve();
    // Simulate a topology intermediate that was already made perfectly flat.
    channel.pre_score = 0.0;
    channel.post_score = 0.0;

    super::refresh_final_reports(&mut result, &config, 48_000.0, Path::new("."));
    let expected = super::recompute_curve_flatness_score(
        &raw,
        config.optimizer.min_freq,
        config.optimizer.max_freq,
    );
    let refreshed = result.channel_results["left"].pre_score;
    assert!((refreshed - expected).abs() < 1e-12);
    assert!(
        refreshed > 0.0,
        "raw deviation must remain visible in pre_score"
    );
}

#[test]
fn refresh_builds_multi_seat_correction_report_when_missing() {
    // Generic topology routes (e.g. multi-sub) run the multi-seat objective
    // but never populate `multi_seat_correction`; the final refresh must
    // synthesize the report from the optimized channel results.
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    config.optimizer.multi_seat = Some(roomeq_model::MultiSeatConfig::default());
    let mut result = single_channel_room_result("left");
    assert!(result.metadata.multi_seat_correction.is_none());

    super::refresh_final_reports(&mut result, &config, 48_000.0, Path::new("."));

    assert!(result.metadata.multi_seat_correction.is_some());
}

#[test]
fn refresh_leaves_multi_seat_correction_absent_without_config() {
    let config = minimal_room_config(ProcessingMode::LowLatency);
    let mut result = single_channel_room_result("left");

    super::refresh_final_reports(&mut result, &config, 48_000.0, Path::new("."));

    assert!(result.metadata.multi_seat_correction.is_none());
}

#[test]
fn topology_stereo_route_records_probe_arrival_overrides() {
    let mut config = minimal_room_config(ProcessingMode::LowLatency);
    config.speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    config.system = Some(SystemConfig {
        model: SystemModel::Stereo,
        speakers: HashMap::from([
            ("L".to_string(), "left".to_string()),
            ("R".to_string(), "right".to_string()),
        ]),
        ..Default::default()
    });
    let arrivals = HashMap::from([("L".to_string(), 5.0), ("R".to_string(), 8.0)]);

    let result =
        optimize_room_with_probe_arrivals(&config, 48_000.0, None, None, &arrivals).unwrap();
    let timing = result
        .metadata
        .timing_diagnostics
        .expect("topology route must retain supplied probe arrivals");
    assert_eq!(timing.channels.len(), 2);
    assert!(timing.channels.iter().any(|channel| {
        channel.name == "L" && (channel.measured_arrival_ms - 5.0).abs() < 1e-9
    }));
    assert!(timing.channels.iter().any(|channel| {
        channel.name == "R" && (channel.measured_arrival_ms - 8.0).abs() < 1e-9
    }));
    assert!(
        result.channels.values().all(|chain| {
            !chain
                .plugins
                .iter()
                .any(|plugin| plugin.plugin_type == "delay")
        }),
        "probe-arrival topology alignment must respect allow_delay=false"
    );
}

#[test]
fn optimize_room_pipeline_events_are_emitted() {
    let config = minimal_room_config(ProcessingMode::LowLatency);
    let event_count = Arc::new(AtomicUsize::new(0));
    let count_clone = Arc::clone(&event_count);

    let observer = Box::new(move |_event: &PipelineEvent| -> PipelineControl {
        count_clone.fetch_add(1, Ordering::SeqCst);
        PipelineControl::Continue
    });

    let _result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(Some(observer));

    assert!(
        event_count.load(Ordering::SeqCst) > 0,
        "observer should have received at least one event"
    );
}

#[test]
fn optimize_room_pipeline_stop_request_halts() {
    let config = minimal_room_config(ProcessingMode::LowLatency);

    let observer = Box::new(|_event: &PipelineEvent| -> PipelineControl { PipelineControl::Stop });

    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48000.0,
        output_dir: None,
        probe_arrival_overrides: None,
    })
    .run(Some(observer));

    assert!(
        result.is_err(),
        "pipeline should return error when observer requests stop"
    );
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

#[test]
fn optimize_room_stereo_2_0_workflow() {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );

    let config = RoomConfig {
        version: roomeq_model::default_config_version(),
        system: Some(SystemConfig {
            model: SystemModel::Stereo,
            speakers: HashMap::from([
                ("L".to_string(), "left".to_string()),
                ("R".to_string(), "right".to_string()),
            ]),
            subwoofers: None,
            bass_management: None,
            ..Default::default()
        }),
        speakers,
        crossovers: None,
        target_curve: None,
        optimizer: OptimizerConfig {
            processing_mode: ProcessingMode::LowLatency,
            num_filters: 1,
            max_iter: 20,
            population: 6,
            min_freq: 20.0,
            max_freq: 500.0,
            psychoacoustic: false,
            refine: false,
            ..Default::default()
        },
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };

    let result = optimize_room(&config, 48000.0, None, None);
    assert!(
        result.is_ok(),
        "stereo 2.0 workflow should succeed: {:?}",
        result.err()
    );
}

#[test]
fn optimize_room_result_has_channel_results() {
    let config = minimal_room_config(ProcessingMode::LowLatency);
    let result = optimize_room(&config, 48000.0, None, None).unwrap();
    assert!(
        !result.channel_results.is_empty(),
        "result should contain at least one channel result"
    );
}

#[test]
fn optimize_room_progress_callback_receives_updates() {
    let config = minimal_room_config(ProcessingMode::LowLatency);
    let call_count = Arc::new(AtomicUsize::new(0));
    let count_clone = Arc::clone(&call_count);

    let callback: RoomOptimizationCallback =
        Box::new(move |_progress: &RoomOptimizationProgress| {
            count_clone.fetch_add(1, Ordering::SeqCst);
            CallbackAction::Continue
        });

    let _result = optimize_room(&config, 48000.0, Some(callback), None);

    assert!(
        call_count.load(Ordering::SeqCst) > 0,
        "progress callback should have been called"
    );
}

#[test]
fn optimize_room_progress_callback_stop_halts() {
    let config = minimal_room_config(ProcessingMode::LowLatency);

    let callback: RoomOptimizationCallback =
        Box::new(|_progress: &RoomOptimizationProgress| CallbackAction::Stop);

    let result = optimize_room(&config, 48000.0, Some(callback), None);
    assert!(
        result.is_err(),
        "optimization should stop when callback returns Stop"
    );
}

fn base_room_config(
    speakers: HashMap<String, SpeakerConfig>,
    system: Option<SystemConfig>,
) -> RoomConfig {
    RoomConfig {
        version: roomeq_model::default_config_version(),
        system,
        speakers,
        crossovers: None,
        target_curve: None,
        optimizer: OptimizerConfig::default(),
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    }
}

fn stereo_speakers() -> HashMap<String, SpeakerConfig> {
    HashMap::from([
        (
            "left".to_string(),
            SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
        ),
        (
            "right".to_string(),
            SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
        ),
    ])
}

fn observer_none() -> SharedPipelineObserver {
    Arc::new(Mutex::new(None))
}

include!("tests/topology.rs");
include!("tests/pipeline.rs");
include!("tests/processing_modes.rs");
include!("tests/observers.rs");
include!("tests/workflows.rs");
