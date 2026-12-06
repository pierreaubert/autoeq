
use super::validate::validate_candidate_final_seats_with_diagnostic_trace;

use roomeq_model::FinalSeatEvaluation;

use super::capture::capture_with_receipt;
use super::helpers::excursion_supported_min_frequency;
use super::helpers::final_seat_overlap;
use super::helpers::independent_input_channels;
use super::helpers::measured;
use super::helpers::passband_observation_config;
#[cfg(test)]
use super::helpers::sum;
use super::physical::physical_captures;
use super::physical::physical_main_quality;
use super::replay::replay;
use super::replay::replay_final_physical_seat;
use super::replay::replay_output;
use super::restore::restore_structural_baseline;
use super::types::FinalSeatReplayContext;
use super::types::PhysicalMainReplayContext;
use super::types::ReplayContext;
use super::types::UsefulOutputReplayCapture;
use super::validate::validate_candidate_final_seats;
#[cfg(test)]
use super::validate::validate_final_seats;
use super::validate::validate_final_seats_impl;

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

#[test]
fn physical_and_native_target_consumers_preserve_nonzero_calibration_planes() {
    use roomeq_engine::topology::{mark_plugin_stage, mark_route_owned_plugin};
    let fs = 48_000.0;
    let dir = Path::new(".");
    let mut desired = crate::test_fixtures::flat_curve();
    desired.spl = desired
        .freq
        .mapv(|frequency| 80.0 - 2.0 * (frequency / 200.0).log2());
    desired.phase = Some(
        desired
            .freq
            .mapv(|frequency| 17.0 - 360.0 * frequency * 0.0007),
    );
    let peak = |gain| {
        roomeq_engine::output::create_eq_plugin(&[math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            220.0,
            fs,
            0.9,
            gain,
        )])
    };
    let mut measurement_chain =
        crate::test_fixtures::single_channel_room_result("left").channels["left"].clone();
    measurement_chain.plugins = vec![peak(4.0)];
    let measured = crate::chain_realization::apply_logical_channel_chain(
        &measurement_chain,
        &desired,
        fs,
        dir,
    )
    .unwrap();
    let captures = vec![Capture {
        channel: "left".into(),
        driver: None,
        curves: vec![measured.clone()],
        seat_labels: None,
    }];
    let mut config = RoomConfig::default();
    config.optimizer.min_freq = 100.0;
    config.optimizer.max_freq = 500.0;
    for alignment in [-3.0, 3.0] {
        let mut baseline = crate::test_fixtures::single_channel_room_result("left");
        let chain = baseline.channels.get_mut("left").unwrap();
        chain.plugins = vec![
            mark_route_owned_plugin(roomeq_engine::output::create_gain_plugin(alignment)),
            mark_route_owned_plugin(roomeq_engine::output::create_delay_plugin(1.7)),
            mark_route_owned_plugin(roomeq_engine::output::create_crossover_plugin(
                "LR24", 60.0, "high",
            )),
        ];
        let coherent_target =
            crate::chain_realization::apply_logical_channel_chain(chain, &desired, fs, dir)
                .unwrap();
        chain.target_curve = Some((&coherent_target).into());
        let mut calibrated_target = desired.clone();
        calibrated_target
            .spl
            .mapv_inplace(|level| level + alignment);
        chain.physical_correction_target = Some(roomeq_model::PhysicalCorrectionTarget {
            curve: (&calibrated_target).into(),
            measurement_alignment_gain_db: alignment,
        });
        let routed =
            crate::chain_realization::apply_logical_channel_chain(chain, &measured, fs, dir)
                .unwrap();
        chain.initial_curve = Some((&measured).into());
        chain.final_curve = Some((&routed).into());
        let channel = baseline.channel_results.get_mut("left").unwrap();
        channel.initial_curve = measured.clone();
        channel.final_curve = routed;
        for (gain, good) in [(-4.0, true), (4.0, false)] {
            let mut candidate = baseline.clone();
            let chain = candidate.channels.get_mut("left").unwrap();
            chain
                .plugins
                .push(mark_plugin_stage(peak(gain), "post_route"));
            let realized =
                crate::chain_realization::apply_logical_channel_chain(chain, &measured, fs, dir)
                    .unwrap();
            chain.final_curve = Some((&realized).into());
            candidate
                .channel_results
                .get_mut("left")
                .unwrap()
                .final_curve = realized;
            let original_plugins = serde_json::to_value(&chain.plugins).unwrap();
            super::super::room_optimization_result::apply_final_correction_safety_gate(
                &mut candidate,
                fs,
                config.optimizer.smooth_n,
                (100.0, 500.0),
                dir,
                config.optimizer.processing_mode.clone(),
                None,
            );
            let physical = candidate.metadata.correction_acceptance.as_ref().unwrap();
            if good {
                assert!(
                    physical.metrics.post_target_weighted_rms_db
                        < physical.metrics.pre_target_weighted_rms_db,
                    "alignment={alignment}, physical={physical:?}"
                );
                assert_eq!(
                    serde_json::to_value(&candidate.channels["left"].plugins).unwrap(),
                    original_plugins
                );
                // Coherent target remains in its original full-routed plane.
                assert_eq!(
                    serde_json::to_value(&candidate.channels["left"].target_curve).unwrap(),
                    serde_json::to_value(&baseline.channels["left"].target_curve).unwrap()
                );
                super::super::validation_scorecard::defer_native_routed_acceptance(&mut candidate);
                validate_candidate_final_seats(
                    &mut candidate,
                    &baseline,
                    &captures,
                    &HashMap::new(),
                    &config,
                    fs,
                    dir,
                )
                .unwrap();
                let native = candidate.metadata.correction_acceptance.as_ref().unwrap();
                assert!(native.accepted, "alignment={alignment}, native={native:?}");
                assert!(
                    native.metrics.post_target_weighted_rms_db
                        < native.metrics.pre_target_weighted_rms_db
                );
                for invalid_grid in [false, true] {
                    let mut invalid = candidate.clone();
                    let carrier = invalid
                        .channels
                        .get_mut("left")
                        .unwrap()
                        .physical_correction_target
                        .as_mut()
                        .unwrap();
                    if invalid_grid {
                        carrier.curve.freq[1] = carrier.curve.freq[0];
                    } else {
                        carrier.measurement_alignment_gain_db = f64::NAN;
                    }
                    let error = validate_candidate_final_seats(
                        &mut invalid,
                        &baseline,
                        &captures,
                        &HashMap::new(),
                        &config,
                        fs,
                        dir,
                    )
                    .unwrap_err();
                    assert!(
                        error
                            .to_string()
                            .contains("insufficient physical target evidence")
                    );
                    assert!(
                        !invalid
                            .metadata
                            .correction_acceptance
                            .as_ref()
                            .unwrap()
                            .accepted
                    );
                }
            } else {
                assert_ne!(
                    serde_json::to_value(&candidate.channels["left"].plugins).unwrap(),
                    original_plugins,
                    "actual physical gate must reject worsening correction at alignment={alignment}"
                );
                let mut bad_native = baseline.clone();
                bad_native
                    .channels
                    .get_mut("left")
                    .unwrap()
                    .plugins
                    .push(mark_plugin_stage(peak(gain), "post_route"));
                super::super::validation_scorecard::defer_native_routed_acceptance(&mut bad_native);
                assert!(
                    validate_candidate_final_seats(
                        &mut bad_native,
                        &baseline,
                        &captures,
                        &HashMap::new(),
                        &config,
                        fs,
                        dir
                    )
                    .is_err()
                );
            }
        }
    }
}

fn phased_curve(level_db: f64, phase_deg: f64) -> Curve {
    let mut curve = crate::test_fixtures::flat_curve();
    curve.spl.fill(level_db);
    curve.phase = Some(ndarray::Array1::from_elem(curve.freq.len(), phase_deg));
    curve
}

fn concealment_seat(
    partition: &str,
    lower_bound_db: f64,
    bands: Option<roomeq_model::BandImprovement>,
) -> FinalSeatEvaluation {
    FinalSeatEvaluation {
        partition: partition.into(),
        logical_input: "L".into(),
        seat_index: 0,
        seat_label: None,
        physical_outputs: vec!["L".into()],
        pre_summation_support: Vec::new(),
        post_summation_support: Vec::new(),
        unassessed_bands_hz: Vec::new(),
        evaluated_band_hz: [20.0, 20_000.0],
        pre_weighted_rms_db: 5.0,
        post_weighted_rms_db: 4.0,
        improvement_db: 1.0,
        improvement_lower_bound_db: lower_bound_db,
        band_improvement_db: bands,
    }
}

fn bands(
    bass: Option<f64>,
    crossover: Option<f64>,
    upper: Option<f64>,
) -> roomeq_model::BandImprovement {
    roomeq_model::BandImprovement {
        schroeder_hz: 200.0,
        bass_band_hz: [20.0, 200.0],
        bass_improvement_db: bass,
        crossover_band_hz: Some([40.0, 160.0]),
        crossover_improvement_db: crossover,
        upper_band_hz: [200.0, 20_000.0],
        upper_improvement_db: upper,
    }
}

#[test]
fn band_concealment_flags_only_passing_broadband_with_regressed_band() {
    // Broadband gain with a regressed upper band: concealed.
    let seats = vec![concealment_seat(
        "training",
        1.0,
        Some(bands(Some(2.0), Some(0.5), Some(-0.5))),
    )];
    let findings = super::band_concealment_findings(&seats, 0.0, 0.25);
    assert_eq!(findings.len(), 1);
    assert!(
        findings[0].contains("band_concealment:L:0:upper")
            && findings[0].contains("band_improvement_db=-0.500"),
        "unexpected finding: {}",
        findings[0]
    );
    // Broadband itself failing benefit: no concealment question.
    let seats = vec![concealment_seat(
        "training",
        -0.1,
        Some(bands(Some(2.0), Some(0.5), Some(-0.5))),
    )];
    assert!(super::band_concealment_findings(&seats, 0.0, 0.25).is_empty());
    // Clean bands, held-out partition, and absent bands: silent.
    let seats = vec![
        concealment_seat(
            "training",
            1.0,
            Some(bands(Some(2.0), Some(0.5), Some(0.1))),
        ),
        concealment_seat(
            "held_out",
            1.0,
            Some(bands(Some(2.0), Some(0.5), Some(-5.0))),
        ),
        concealment_seat("training", 1.0, None),
    ];
    assert!(super::band_concealment_findings(&seats, 0.0, 0.25).is_empty());
}

#[test]
fn mono_bass_sums_report_coherent_buildup_and_refuse_without_phase() {
    // Identical in-phase inputs: coherent +6.02 dB, buildup +3.01 dB
    // over the incoherent power sum at every mono bin.
    let pair = vec![phased_curve(80.0, 0.0), phased_curve(80.0, 0.0)];
    let assessed = super::assess_mono_bass_sums(&pair, 300.0).unwrap();
    assert_eq!(assessed.inputs, 2);
    assert!((assessed.peak_coherent_db - 86.0206).abs() < 1e-3);
    assert!((assessed.max_buildup_db - 3.0103).abs() < 1e-3);
    assert!(assessed.band_hz[0] <= 20.0 + 1e-6 && assessed.band_hz[1] <= 300.0);
    // Opposite phase cancels instead of building up; the ratio stays
    // finite and deeply negative rather than NaN.
    let opposed = vec![phased_curve(80.0, 0.0), phased_curve(80.0, 180.0)];
    let assessed = super::assess_mono_bass_sums(&opposed, 300.0).unwrap();
    assert!(assessed.max_buildup_db < -100.0);
    // Missing phase refuses rather than invents a coherent sum.
    let mut phaseless = pair.clone();
    phaseless[1].phase = None;
    assert!(
        super::assess_mono_bass_sums(&phaseless, 300.0)
            .unwrap_err()
            .contains("no measured phase")
    );
    // Grid mismatch and single inputs refuse likewise.
    let mut shifted = pair.clone();
    shifted[1].freq[0] += 1.0;
    assert!(
        super::assess_mono_bass_sums(&shifted, 300.0)
            .unwrap_err()
            .contains("common grid")
    );
    assert!(super::assess_mono_bass_sums(&pair[..1], 300.0).is_err());
}

#[test]
fn grouped_physical_output_captures_keep_declared_branch_order() {
    let source = |level| {
        let mut curve = crate::test_fixtures::flat_curve();
        curve.spl.fill(level);
        MeasurementSource::InMemory(curve)
    };
    let groups = [
        SpeakerConfig::MultiSub(roomeq_model::MultiSubGroup {
            name: String::from("subs"),
            speaker_name: None,
            subwoofers: vec![source(70.0), source(80.0)],
            allpass_optimization: false,
            joint_optimization: false,
        }),
        SpeakerConfig::Cardioid(Box::new(roomeq_model::CardioidConfig {
            name: String::from("subs"),
            speaker_name: None,
            front: source(70.0),
            rear: source(80.0),
            separation_meters: 1.0,
        })),
        SpeakerConfig::Dba(roomeq_model::DBAConfig {
            name: String::from("subs"),
            speaker_name: None,
            front: vec![source(70.0)],
            rear: vec![source(80.0)],
        }),
    ];
    for group in groups {
        let mut config = RoomConfig::default();
        config.speakers.insert(String::from("subs"), group);
        config.system = Some(roomeq_model::SystemConfig {
            subwoofers: Some(roomeq_model::SubwooferSystemConfig {
                config: Default::default(),
                crossover: None,
                routing: Default::default(),
                // Reverse lexical order: mapping follows declaration order.
                outputs: ["Sub2", "Sub1"]
                    .into_iter()
                    .map(|id| roomeq_model::SubwooferOutput {
                        id: String::from(id),
                        speaker: String::from("subs"),
                    })
                    .collect(),
            }),
            ..Default::default()
        });
        let captures = capture_training(&config).unwrap();
        assert_eq!(captures.len(), 2);
        // Only the common first-output channel exists. The second output
        // is a physical branch, not another logical driver-group owner.
        let result = crate::test_fixtures::single_channel_room_result("Sub2");
        let physical = physical_captures(&captures, &result).unwrap();
        assert_eq!(physical.len(), 2);
        assert!(physical["Sub2"][0].spl.iter().all(|value| *value == 70.0));
        assert!(physical["Sub1"][0].spl.iter().all(|value| *value == 80.0));
        config
            .system
            .as_mut()
            .unwrap()
            .subwoofers
            .as_mut()
            .unwrap()
            .outputs
            .push(roomeq_model::SubwooferOutput {
                id: String::from("Sub3"),
                speaker: String::from("subs"),
            });
        assert!(capture_training(&config).is_err());
    }
}

#[test]
fn standalone_subwoofer_replay_uses_measured_band_not_full_range_limit() {
    let input = "Two subs";
    let mut result = crate::test_fixtures::single_channel_room_result(input);
    let chain = result.channels.get_mut(input).unwrap();
    chain.plugins.clear();
    chain.drivers = Some(
        (0..2)
            .map(|index| roomeq_model::DriverDspChain {
                measured_acoustics: None,
                name: format!("Two subs_{}", index + 1),
                index,
                plugins: vec![],
                initial_curve: None,
                measured_band_hz: None,
            })
            .collect(),
    );
    let physical = (0..2)
        .map(|index| {
            let high = if index == 0 { 199.951172 } else { 200.0 };
            let curve = Curve {
                freq: ndarray::Array1::from_vec(vec![20.0, 40.0, 80.0, 120.0, high]),
                spl: ndarray::Array1::from_elem(5, 70.0),
                phase: Some(ndarray::Array1::zeros(5)),
                ..Default::default()
            };
            (format!("Two subs_{}", index + 1), vec![curve])
        })
        .collect();
    let mut config = RoomConfig::default();
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 16_000.0;
    config.speakers.insert(
        input.into(),
        SpeakerConfig::MultiSub(roomeq_model::MultiSubGroup {
            name: input.into(),
            speaker_name: None,
            subwoofers: vec![],
            allpass_optimization: false,
            joint_optimization: false,
        }),
    );
    let playback = replay_final_physical_seat(
        &result,
        &physical,
        input,
        0,
        &config,
        48_000.0,
        Path::new("."),
        "training",
    )
    .expect("a standalone subwoofer needs evidence only in its measured band");
    assert_eq!(*playback.baseline.freq.last().unwrap(), 199.951172);
    assert_eq!(playback.baseline.freq, playback.delivered.freq);
    assert!(
        playback
            .baseline
            .spl
            .iter()
            .all(|spl| (*spl - 76.0206).abs() < 0.001)
    );

    // The same short captures must not silently narrow a full-range sum.
    config.speakers.clear();
    let error = replay_final_physical_seat(
        &result,
        &physical,
        input,
        0,
        &config,
        48_000.0,
        Path::new("."),
        "training",
    )
    .expect_err("full-range driver sums still require full-band evidence");
    assert!(
        error
            .to_string()
            .contains("insufficient summation evidence")
    );
}
#[test]
fn training_labels_follow_source_and_original_index_without_inference() {
    let captures = vec![
        Capture {
            channel: "left".into(),
            driver: None,
            curves: vec![],
            seat_labels: Some(vec!["front".into(), "rear".into()]),
        },
        Capture {
            channel: "right".into(),
            driver: None,
            curves: vec![],
            seat_labels: None,
        },
    ];
    assert_eq!(
        training_seat_label(&captures, "left", 1).as_deref(),
        Some("rear")
    );
    assert_eq!(
        training_seat_label(&captures, "left", 0).as_deref(),
        Some("front")
    );
    assert_eq!(training_seat_label(&captures, "left", 2), None);
    assert_eq!(training_seat_label(&captures, "right", 0), None);
    assert_eq!(training_seat_label(&captures, "missing", 0), None);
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

#[test]
fn final_training_seat_replay_rejects_hidden_regression_after_post_pass() {
    let (mut result, peak, flat) = fixture();
    let captures = vec![Capture {
        channel: "left".into(),
        driver: None,
        seat_labels: None,
        curves: vec![peak, flat],
    }];
    let error = validate_final_seats(
        &mut result,
        &captures,
        &HashMap::new(),
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
    )
    .unwrap_err();
    assert!(error.to_string().contains("seat 1"), "{error}");
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert!(!report.accepted);
    assert_eq!(report.decision, roomeq_model::CorrectionDecision::Rejected);
    assert_eq!(
        serde_json::to_value(report).unwrap()["decision"],
        "rejected"
    );
    let seats = &report.acoustic_quality.as_ref().unwrap().final_seats;
    assert_eq!(seats.len(), 2);
    assert_eq!(seats[1].physical_outputs, vec!["left"]);
    assert!(seats[1].improvement_db < 0.0);
}

#[test]
fn completed_routed_rejection_retains_native_gate_evidence() {
    let (mut result, mut peak, flat) = fixture();
    let filter = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        120.0,
        48_000.0,
        1.0,
        -6.0,
    );
    let transfer =
        roomeq_engine::response::compute_peq_complex_response(&[filter], &peak.freq, 48_000.0);
    peak.spl = ndarray::Array1::from_iter(
        flat.spl
            .iter()
            .zip(transfer.iter())
            .map(|(level, value)| level - 20.0 * value.norm().log10()),
    );
    result
        .channel_results
        .get_mut("left")
        .unwrap()
        .initial_curve = peak.clone();
    result.channels.get_mut("left").unwrap().initial_curve = Some((&peak).into());
    result.channels.get_mut("left").unwrap().target_curve = Some((&flat).into());
    result.channels.get_mut("left").unwrap().plugins.push(
        roomeq_engine::topology::mark_route_owned_plugin(
            roomeq_engine::output::create_crossover_plugin("LR24", 5.0, "high"),
        ),
    );
    super::super::validation_scorecard::defer_native_routed_acceptance(&mut result);
    let captures = vec![Capture {
        channel: "left".into(),
        driver: None,
        seat_labels: None,
        curves: vec![peak, flat],
    }];
    let error = validate_final_seats(
        &mut result,
        &captures,
        &HashMap::new(),
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
    )
    .unwrap_err();
    assert!(error.to_string().contains("seat 1"), "{error}");
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert!(!report.accepted);
    assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::Rejected);
    assert!(
        report
            .observations
            .contains(&"native_routed_acceptance_rejected".into())
    );
    assert!(
        !report
            .observations
            .contains(&"native_routed_acceptance_pending".into())
    );
    assert_eq!(
        report.acoustic_quality.as_ref().unwrap().final_seats.len(),
        2
    );
    let checks = roomeq_model::quality::runtime_acceptance_failure_checks(report);
    assert!(
        checks
            .iter()
            .any(|check| check.id == "worst_position_regressed"
                && check.observed.is_some()
                && check.limit == Some(-0.25))
    );
    restore_structural_baseline(&mut result);
    super::super::validation_scorecard::defer_native_routed_acceptance(&mut result);
    validate_final_seats(
        &mut result,
        &captures,
        &HashMap::new(),
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
    )
    .unwrap();
    assert!(
        !result
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .observations
            .contains(&"native_routed_acceptance_rejected".into())
    );
}

#[test]
fn independent_group_replays_declared_physical_outputs_under_their_owner() {
    let (mut result, _, mut flat) = fixture();
    flat.phase = Some(ndarray::Array1::zeros(flat.freq.len()));
    let chain = result.channels.get_mut("left").unwrap();
    chain.plugins.clear();
    chain.drivers = Some(
        ["Sub1", "Sub2"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| roomeq_model::DriverDspChain {
                measured_acoustics: None,
                name: name.into(),
                index,
                plugins: vec![],
                initial_curve: None,
                measured_band_hz: None,
            })
            .collect(),
    );
    let captures: Vec<_> = ["Sub1", "Sub2"]
        .into_iter()
        .map(|name| Capture {
            channel: name.into(),
            driver: None,
            seat_labels: None,
            curves: vec![flat.clone(), flat.clone()],
        })
        .collect();
    let baseline = result.clone();
    validate_final_seats_impl(
        &mut result,
        &captures,
        &HashMap::new(),
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
        FinalSeatReplayContext {
            baseline: Some(&baseline),
            trace: None,
            baseline_cache: None,
        },
    )
    .unwrap();
    let seats = &result
        .metadata
        .correction_acceptance
        .as_ref()
        .unwrap()
        .acoustic_quality
        .as_ref()
        .unwrap()
        .final_seats;
    assert_eq!(seats.len(), 2);
    for seat in seats {
        assert_eq!(seat.physical_outputs, vec!["Sub1", "Sub2"]);
        assert!(seat.improvement_db.abs() < 1e-8);
    }

    let mut incomplete = captures;
    incomplete[1].curves.pop();
    let error = validate_final_seats_impl(
        &mut result,
        &incomplete,
        &HashMap::new(),
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
        FinalSeatReplayContext {
            baseline: Some(&baseline),
            trace: None,
            baseline_cache: None,
        },
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("singleton captures are not broadcast")
    );

    let duplicate = result.channels["left"].clone();
    result.channels.insert("duplicate".into(), duplicate);
    assert!(
        independent_input_channels(&incomplete, &result)
            .unwrap_err()
            .to_string()
            .contains("ambiguous DSP owners")
    );
    result.channels.clear();
    assert!(
        independent_input_channels(&incomplete, &result)
            .unwrap_err()
            .to_string()
            .contains("no DSP owner")
    );
}

#[test]
fn final_seat_overlap_preserves_per_input_support_and_reports_disjoint_inputs() {
    let seat = |input: &str, index, band| FinalSeatEvaluation {
        partition: "training".into(),
        logical_input: input.into(),
        seat_index: index,
        seat_label: None,
        physical_outputs: vec![input.into()],
        pre_summation_support: vec![],
        post_summation_support: vec![],
        unassessed_bands_hz: vec![],
        evaluated_band_hz: band,
        pre_weighted_rms_db: 0.0,
        post_weighted_rms_db: 0.0,
        improvement_db: 0.0,
        improvement_lower_bound_db: 0.0,
        band_improvement_db: None,
    };
    let mut seats = vec![
        seat("sub", 0, [20.0, 150.0]),
        seat("sub", 1, [25.0, 140.0]),
        seat("main", 0, [200.0, 20000.0]),
        seat("main", 1, [250.0, 18000.0]),
    ];
    assert_eq!(final_seat_overlap(&seats).unwrap(), None);
    assert_eq!(
        final_seat_overlap(&seats[..2]).unwrap(),
        Some([25.0, 140.0])
    );

    // A held-out seat of the SAME input still needs common support.
    seats[1].partition = "held_out".into();
    seats[1].evaluated_band_hz = [160.0, 200.0];
    assert!(
        final_seat_overlap(&seats)
            .unwrap_err()
            .to_string()
            .contains("input 'sub' has no common supported frequency band")
    );
    seats[1].evaluated_band_hz = [f64::NAN, 200.0];
    assert!(final_seat_overlap(&seats).is_err());
    assert!(final_seat_overlap(&[]).is_err());

    let (mut result, _, flat) = fixture();
    result.channels.get_mut("left").unwrap().plugins.clear();
    let baseline = result.clone();
    validate_final_seats_impl(
        &mut result,
        &[Capture {
            channel: "left".into(),
            driver: None,
            seat_labels: None,
            curves: vec![flat.clone(), flat],
        }],
        &HashMap::new(),
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
        FinalSeatReplayContext {
            baseline: Some(&baseline),
            trace: None,
            baseline_cache: None,
        },
    )
    .unwrap();
    let mut sub = result
        .metadata
        .correction_acceptance
        .unwrap()
        .acoustic_quality
        .unwrap();
    sub.measurement_overlap_hz = Some([20.0, 150.0]);
    let mut main = sub.clone();
    main.measurement_overlap_hz = Some([200.0, 20000.0]);
    let aggregate = super::super::room_optimization_result::aggregate_runtime_quality(
        &[sub.clone(), main],
        Default::default(),
        20.0,
        20000.0,
    )
    .unwrap();
    assert_eq!(aggregate.measurement_overlap_hz, None);
    assert_eq!(aggregate.training.frozen_grid_residual.len(), 4);
    assert_eq!(aggregate.training.curve_count, 4);
    assert_eq!(
        aggregate
            .training
            .frozen_grid_residual
            .iter()
            .map(|receipt| receipt.curve_index)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert!(
        aggregate
            .training
            .frozen_grid_residual
            .iter()
            .all(|receipt| receipt.logical_input.as_deref() == Some("left"))
    );
    let json = serde_json::to_value(&aggregate).unwrap();
    assert!(json.get("measurement_overlap_hz").is_none());
    let decoded: roomeq_model::AcousticQualityScorecard = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.measurement_overlap_hz, None);
    let legacy = serde_json::to_value(&sub).unwrap();
    assert_eq!(
        legacy["measurement_overlap_hz"],
        serde_json::json!([20.0, 150.0])
    );
    let decoded: roomeq_model::AcousticQualityScorecard = serde_json::from_value(legacy).unwrap();
    assert_eq!(decoded.measurement_overlap_hz, Some([20.0, 150.0]));
}

#[test]
fn final_seat_rejection_retains_both_shape_and_output_failures() {
    let (mut result, _, flat) = fixture();
    result.channels.get_mut("left").unwrap().plugins = vec![
        roomeq_engine::output::create_eq_plugin(&[math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            120.0,
            48_000.0,
            0.5,
            -30.0,
        )]),
    ];
    let captures = vec![Capture {
        channel: "left".into(),
        driver: None,
        seat_labels: None,
        curves: vec![flat.clone(), flat],
    }];
    let error = validate_final_seats(
        &mut result,
        &captures,
        &HashMap::new(),
        &RoomConfig::default(),
        48_000.0,
        Path::new("."),
    )
    .unwrap_err();
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    for reason in ["worst_position_regressed", "unexplained_useful_output_loss"] {
        assert!(
            report.violations.iter().any(|v| v == reason),
            "missing {reason}: {report:?}"
        );
    }
    assert!(error.to_string().contains("regressed"));
    assert!(error.to_string().contains("useful output"));
    assert!(error.to_string().contains("seat 0"));
    assert!(error.to_string().contains("seat 1"));
    assert_eq!(report.decision, roomeq_model::CorrectionDecision::Rejected);
}

#[test]
fn final_seat_replay_rejects_sidecar_conflicting_with_retained_fir() {
    let directory = tempfile::tempdir().unwrap();
    let (mut result, _, flat) = fixture();
    let plugins = vec![roomeq_engine::output::create_convolution_plugin(
        "retained.wav",
    )];
    result.channels.get_mut("left").unwrap().plugins = plugins.clone();
    let tap = 0.123456789_f64;
    result.channel_results.get_mut("left").unwrap().fir_coeffs = Some(vec![tap]);
    let write = |value: f32| {
        let mut writer = hound::WavWriter::create(
            directory.path().join("retained.wav"),
            hound::WavSpec {
                channels: 1,
                sample_rate: 48000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )
        .unwrap();
        writer.write_sample(value).unwrap();
        writer.finalize().unwrap();
    };
    write(tap as f32);
    assert!(
        super::apply(
            &result,
            "left",
            plugins.clone(),
            &flat,
            false,
            48000.0,
            directory.path()
        )
        .is_ok(),
        "normal float32 serialization rounding must remain valid"
    );
    write(0.5);
    let outcome = super::apply(
        &result,
        "left",
        plugins,
        &flat,
        false,
        48000.0,
        directory.path(),
    );
    assert!(
        outcome.is_err(),
        "stale sidecar silently replaced retained FIR evidence"
    );
    assert!(
        outcome
            .unwrap_err()
            .to_string()
            .contains("retained FIR coefficients")
    );
}

#[test]
fn final_seat_output_loss_requires_an_explicit_gain_allowance() {
    for gain in [-40.0, -12.0, -6.0] {
        for authorized in [false, true] {
            let (mut result, _, flat) = fixture();
            result.channels.get_mut("left").unwrap().plugins =
                vec![roomeq_engine::output::create_convolution_plugin(
                    "useful-output-test.wav",
                )];
            result.channel_results.get_mut("left").unwrap().fir_coeffs =
                Some(vec![10.0_f64.powf(gain / 20.0)]);
            let captures = vec![Capture {
                channel: "left".into(),
                driver: None,
                seat_labels: None,
                curves: vec![flat.clone(), flat.clone()],
            }];
            let held = HashMap::from([("left".into(), vec![flat])]);
            let mut config = RoomConfig::default();
            if authorized {
                config
                    .optimizer
                    .permitted_output_gain_db
                    .insert("left".into(), gain);
            }
            let outcome = validate_final_seats(
                &mut result,
                &captures,
                &held,
                &config,
                48_000.0,
                Path::new("."),
            );
            assert_eq!(
                outcome.is_ok(),
                authorized,
                "{gain} {authorized}: {outcome:?}"
            );
            let report = result.metadata.correction_acceptance.as_ref().unwrap();
            let evidence = &report.acoustic_quality.as_ref().unwrap().useful_output;
            assert_eq!(evidence.len(), 3);
            assert_eq!(evidence[1].seat_index, 1);
            assert_eq!(evidence[2].partition, "held_out");
            for seat in evidence {
                assert!((seat.mean_level_change_db - gain).abs() < 1e-8);
                assert!(
                    (seat.unexplained_loss_rms_db - if authorized { 0.0 } else { -gain }).abs()
                        < 1e-8
                );
            }
            if !authorized {
                assert!(!report.accepted);
                assert_eq!(report.decision, roomeq_model::CorrectionDecision::Rejected);
                assert_eq!(
                    serde_json::to_value(report).unwrap()["decision"],
                    "rejected"
                );
                assert!(
                    report
                        .violations
                        .contains(&"unexplained_useful_output_loss".into())
                );
            }
        }
    }
}

#[test]
fn useful_output_budget_does_not_waive_residual_regression() {
    for budget in [3.0, 5.0] {
        let (mut result, _, flat) = fixture();
        result.channels.get_mut("left").unwrap().plugins =
            vec![roomeq_engine::output::create_convolution_plugin(
                "output-budget.wav",
            )];
        result.channel_results.get_mut("left").unwrap().fir_coeffs =
            Some(vec![10.0_f64.powf(-4.0 / 20.0)]);
        let captures = vec![Capture {
            channel: "left".into(),
            driver: None,
            seat_labels: None,
            curves: vec![flat.clone(), flat],
        }];
        let mut config = RoomConfig::default();
        config.optimizer.finalization.max_useful_output_loss_db = budget;
        let outcome = validate_final_seats(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            Path::new("."),
        );
        assert!(outcome.is_err(), "budget={budget}: {outcome:?}");
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        assert!(
            report
                .violations
                .contains(&"worst_position_regressed".into())
        );
        assert_eq!(
            report
                .violations
                .contains(&"unexplained_useful_output_loss".into()),
            budget < 4.0,
        );
        assert_eq!(config.optimizer.finalization.default_input_peak, 1.0);
    }
}

#[test]
fn subwoofer_useful_output_exemption_does_not_waive_residual_regression() {
    for name in ["LFE", "Sub1", "L", "R", "SL", "TFL"] {
        let (mut result, _, flat) = fixture();
        let mut channel = result.channels.remove("left").unwrap();
        channel.channel = name.into();
        channel.plugins = vec![roomeq_engine::output::create_convolution_plugin("loss.wav")];
        result.channels.insert(name.into(), channel);
        let mut channel_result = result.channel_results.remove("left").unwrap();
        channel_result.name = name.into();
        channel_result.fir_coeffs = Some(vec![10.0_f64.powf(-10.0 / 20.0)]);
        result.channel_results.insert(name.into(), channel_result);
        let captures = vec![Capture {
            channel: name.into(),
            driver: None,
            seat_labels: None,
            curves: vec![flat.clone(), flat],
        }];
        let outcome = validate_final_seats(
            &mut result,
            &captures,
            &HashMap::new(),
            &RoomConfig::default(),
            48_000.0,
            Path::new("."),
        );
        assert!(outcome.is_err(), "{name}: {outcome:?}");
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        assert!(
            report
                .violations
                .contains(&"worst_position_regressed".into())
        );
        assert_eq!(
            report
                .violations
                .contains(&"unexplained_useful_output_loss".into()),
            !matches!(name, "LFE" | "Sub1"),
        );
        let evidence = result
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .acoustic_quality
            .as_ref()
            .unwrap();
        assert_eq!(evidence.useful_output.len(), 2);
        assert!(
            evidence
                .useful_output
                .iter()
                .all(|seat| (seat.unexplained_loss_rms_db - 10.0).abs() < 1e-5)
        );
    }
}

#[test]
fn independent_bass_only_correction_still_checks_the_speaker_passband() {
    let (mut result, _, flat) = fixture();
    let mut config = RoomConfig::default();
    config.optimizer.min_freq = 40.0;
    config.optimizer.max_freq = 200.0;
    let cut = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Highshelf,
        1_000.0,
        48_000.0,
        0.7,
        -12.0,
    );
    result.channels.get_mut("left").unwrap().plugins =
        vec![roomeq_engine::output::create_eq_plugin(&[cut])];
    let captures = vec![Capture {
        channel: "left".into(),
        driver: None,
        seat_labels: None,
        curves: vec![flat.clone(), flat],
    }];
    validate_final_seats(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        Path::new("."),
    )
    .expect_err("a bass-only request must not hide treble loss");
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    let quality = report.acoustic_quality.as_ref().unwrap();
    assert!(
        quality
            .final_seats
            .iter()
            .all(|seat| seat.evaluated_band_hz[1] > 1_000.0)
    );
    assert_eq!(quality.correction_band_hz, Some([40.0, 200.0]));
    assert!(
        report
            .violations
            .iter()
            .any(|v| v == "unexplained_useful_output_loss")
    );
}

#[test]
fn held_out_replay_uses_final_chain_and_preserves_partition_identity() {
    let (mut result, peak, flat) = fixture();
    let captures = vec![Capture {
        channel: "left".into(),
        driver: None,
        seat_labels: None,
        curves: vec![peak],
    }];
    let held = HashMap::from([("left".into(), vec![flat])]);
    assert!(
        validate_final_seats(
            &mut result,
            &captures,
            &held,
            &RoomConfig::default(),
            48_000.0,
            Path::new(".")
        )
        .is_err()
    );
    let score = result
        .metadata
        .correction_acceptance
        .as_ref()
        .unwrap()
        .acoustic_quality
        .as_ref()
        .unwrap();
    assert_eq!(score.final_seats[1].partition, "held_out");
    assert_eq!(score.held_out.as_ref().unwrap().curve_count, 1);
    assert_eq!(score.useful_output.len(), 2);
    assert_eq!(score.useful_output[0].partition, "training");
    assert_eq!(score.useful_output[1].partition, "held_out");
    assert_eq!(
        score.useful_output[1].logical_input.as_deref(),
        Some("left")
    );
}

#[test]
fn native_capture_preserves_distinct_grids_and_auxiliary_evidence() {
    let first = Curve {
        freq: vec![40.0, 80.0, 120.0].into(),
        spl: vec![80.0; 3].into(),
        ..Default::default()
    };
    let second = Curve {
        freq: vec![20.0, 40.0, 79.0, 80.0, 81.0, 120.0, 200.0].into(),
        spl: vec![80.0, 80.0, 80.0, 95.0, 80.0, 80.0, 80.0].into(),
        phase: Some(vec![0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0].into()),
        coherence: Some(vec![0.9; 7].into()),
        noise_floor_db: Some(vec![20.0; 7].into()),
        ..Default::default()
    };
    let originals = vec![first, second];
    let config = RoomConfig {
        speakers: HashMap::from([(
            "left".into(),
            SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(originals.clone())),
        )]),
        ..Default::default()
    };
    let (captured, receipt) = capture_with_receipt(&config, &HashMap::new()).unwrap();
    let payload: serde_json::Value =
        serde_json::from_str(receipt.checks[0].diagnostic.as_ref().unwrap()).unwrap();
    for (index, original) in originals.iter().enumerate() {
        assert_eq!(
            payload["takes"][index]["curve"],
            serde_json::to_value(original).unwrap()
        );
    }
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].curves.len(), originals.len());
    for (actual, original) in captured[0].curves.iter().zip(&originals) {
        assert_eq!(actual.freq, original.freq);
        assert_eq!(actual.spl, original.spl);
        assert_eq!(actual.phase, original.phase);
        assert_eq!(actual.coherence, original.coherence);
        assert_eq!(actual.noise_floor_db, original.noise_floor_db);
    }
}

#[test]
fn native_capture_is_not_reduced_and_missing_seats_are_not_broadcast() {
    let grid: Vec<_> = (0..=1000).map(|i| 20.0 + 0.18 * i as f64).collect();
    let flat = Curve {
        freq: grid.clone().into(),
        spl: grid
            .iter()
            .map(|f| 80.0 + 12.0 * (-0.5 * ((f - 82.0) / 0.5).powi(2)).exp())
            .collect(),
        ..Default::default()
    };
    let physical = BTreeMap::from([("sub".into(), vec![flat.clone()])]);
    assert!(measured(&physical, "sub", 1).is_err());
    let config = RoomConfig {
        system: None,
        speakers: HashMap::from([(
            "left".into(),
            SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(vec![
                flat.clone(),
                flat.clone(),
            ])),
        )]),
        ..Default::default()
    };
    let captured = capture_training(&config).unwrap();
    assert_eq!(captured[0].curves[1].freq, flat.freq);
    assert_eq!(captured[0].curves[1].spl, flat.spl);
    assert_eq!(captured[0].curves[1].freq.len(), 1001);
}

#[test]
fn named_seat_permutation_is_not_silently_coherently_summed() {
    let (result, _, flat) = fixture();
    let captures = vec![
        Capture {
            channel: "left".into(),
            driver: None,
            curves: vec![flat.clone(), flat.clone()],
            seat_labels: Some(vec!["front".into(), "rear".into()]),
        },
        Capture {
            channel: "left".into(),
            driver: None,
            curves: vec![flat.clone(), flat],
            seat_labels: Some(vec!["rear".into(), "front".into()]),
        },
    ];
    assert!(
        physical_captures(&captures, &result)
            .unwrap_err()
            .to_string()
            .contains("labels differ")
    );
}

#[test]
fn routed_single_position_captures_do_not_compare_measurement_names() {
    // Regression (measured 2.1_sigberg2): single-seat file captures are
    // labeled with their measurement names ("Left" vs "Sub"), which are
    // not seat orders. Routed replay must accept them.
    let (result, _, flat) = routed_fixture();
    let captures = vec![
        Capture {
            channel: "left".into(),
            driver: None,
            curves: vec![flat.clone()],
            seat_labels: Some(vec!["Left".into()]),
        },
        Capture {
            channel: "sub".into(),
            driver: None,
            curves: vec![flat],
            seat_labels: Some(vec!["Sub".into()]),
        },
    ];
    let physical =
        physical_captures(&captures, &result).expect("single-position routed captures must replay");
    assert!(physical.contains_key("left"));
    assert!(physical.contains_key("sub"));
}

#[test]
fn branch_sum_preserves_each_native_grid_and_rejects_unknown_phase() {
    let (_, _, mut flat) = fixture();
    flat.phase = Some(ndarray::Array1::zeros(flat.freq.len()));
    let mut other = flat.clone();
    for i in 1..other.freq.len() - 1 {
        other.freq[i] *= 1.001;
    }
    let combined = sum(&[flat.clone(), other.clone()]).unwrap();
    assert!(combined.freq.len() > flat.freq.len());
    other.phase = None;
    assert!(sum(&[flat, other]).is_err());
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

#[test]
fn seat_replay_preserves_subsample_route_delay() {
    let (mut result, config, flat) = routed_fixture();
    let routes = &mut result
        .metadata
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap()
        .routes;
    routes[0].delay_ms = 0.0005;
    let physical = BTreeMap::from([
        ("left".into(), vec![flat.clone()]),
        ("sub".into(), vec![flat]),
    ]);
    let dir = tempfile::tempdir().unwrap();
    for fs in [44_100.0, 48_000.0, 96_000.0] {
        let context = ReplayContext {
            config: &config,
            partition: "training",
            fs,
            dir: dir.path(),
        };
        let (actual, _) =
            replay_output(&result, &physical, "left", 0, false, &context, Some("left")).unwrap();
        for (index, frequency) in actual.curve.freq.iter().copied().enumerate() {
            let expected = -360.0 * frequency * 0.0005 / 1000.0;
            let phase = actual.curve.phase.as_ref().unwrap()[index];
            let error = (phase - expected + 180.0).rem_euclid(360.0) - 180.0;
            assert!(
                error.abs() < 1e-7,
                "rate={fs} frequency={frequency} phase={phase} expected={expected}"
            );
        }
    }
}

#[test]
fn native_main_target_isolated_from_shared_sub_and_preserves_calibration() {
    use num_complex::Complex64;
    use roomeq_engine::topology::{mark_plugin_stage, mark_route_owned_plugin};
    fn refresh_fixture(result: &mut RoomOptimizationResult, fs: f64, dir: &Path) {
        // Populate the same raw named-chain and full routed response planes
        // production refresh_responses freezes before native acceptance.
        for (name, channel) in &mut result.channel_results {
            let chain = result.channels.get_mut(name).unwrap();
            channel.final_curve = crate::chain_realization::apply_logical_channel_chain(
                chain,
                &channel.initial_curve,
                fs,
                dir,
            )
            .unwrap();
            chain.initial_curve = Some((&channel.initial_curve).into());
            chain.final_curve = Some((&channel.final_curve).into());
            chain.eq_response = None;
        }
        let bass = result.metadata.bass_management.as_ref().unwrap();
        result.deployed_source_curves =
            crate::topology::reconstruct_deployed_source_curves_unenforced(
                &result.channels,
                &HashMap::new(),
                bass.routing_graph.as_ref().unwrap(),
                bass.optimization.as_ref(),
                fs,
                dir,
            )
            .unwrap();
    }
    let fs = 48_000.0;
    let dir = Path::new(".");
    let mut desired = crate::test_fixtures::flat_curve();
    let mut frequencies = desired.freq.to_vec();
    frequencies.extend([100.0, 500.0]);
    frequencies.sort_by(f64::total_cmp);
    frequencies.dedup();
    desired.freq = frequencies.into();
    desired.spl = desired.freq.mapv(|f| 80.0 - 2.0 * (f / 200.0).log2());
    desired.phase = Some(desired.freq.mapv(|f| 17.0 - 360.0 * f * 0.0007));
    let mut sub = desired.clone();
    sub.spl.mapv_inplace(|level| level - 1.0);
    sub.phase = Some(sub.freq.mapv(|f| -31.0 - 360.0 * f * 0.0011));
    let peak = |gain| {
        roomeq_engine::output::create_eq_plugin(&[math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            220.0,
            fs,
            0.9,
            gain,
        )])
    };
    let mut measurement_chain =
        crate::test_fixtures::single_channel_room_result("left").channels["left"].clone();
    measurement_chain.plugins = vec![peak(4.0)];
    let measured = crate::chain_realization::apply_logical_channel_chain(
        &measurement_chain,
        &desired,
        fs,
        dir,
    )
    .unwrap();
    let delay = |f: f64, ms: f64| {
        Complex64::from_polar(1.0, -2.0 * std::f64::consts::PI * f * ms / 1_000.0)
    };
    // Independent LR24 coefficients: two Butterworth biquads, no route or
    // production crossover response helper contributes to this target.
    let crossover = |f: f64, high: bool| {
        let omega = 2.0 * std::f64::consts::PI * 60.0 / fs;
        let c = omega.cos();
        let a = omega.sin() / std::f64::consts::SQRT_2;
        let b = if high {
            [(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0]
        } else {
            [(1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0]
        };
        let z = Complex64::from_polar(1.0, -2.0 * std::f64::consts::PI * f / fs);
        let one = (b[0] + b[1] * z + b[2] * z * z) / (1.0 + a - 2.0 * c * z + (1.0 - a) * z * z);
        one * one
    };
    for alignment in [-3.0, 3.0] {
        let (mut baseline, mut config, _) = routed_fixture();
        config.optimizer.min_freq = 100.0;
        config.optimizer.max_freq = 500.0;
        let graph = baseline
            .metadata
            .bass_management
            .as_mut()
            .unwrap()
            .routing_graph
            .as_mut()
            .unwrap();
        graph.routes[0].gain_db = alignment - 6.0;
        graph.routes[0].gain_linear = 10.0_f64.powf((alignment - 6.0) / 20.0);
        graph.routes[0].matrix_gain = graph.routes[0].gain_linear;
        graph.routes[0].delay_ms = 0.65;
        graph.routes[0].high_pass_hz = Some(60.0);
        graph.routes[1].gain_db = alignment - 12.0;
        graph.routes[1].gain_linear = 10.0_f64.powf((alignment - 12.0) / 20.0);
        graph.routes[1].matrix_gain = graph.routes[1].gain_linear;
        graph.routes[1].delay_ms = 1.7;
        graph.routes[1].low_pass_hz = Some(60.0);
        graph.routes[1].polarity_inverted = true;
        let mut coherent_target = desired.clone();
        coherent_target.phase = None;
        for (i, f) in desired.freq.iter().copied().enumerate() {
            let main_pressure = Complex64::from_polar(
                10.0_f64.powf(desired.spl[i] / 20.0),
                desired.phase.as_ref().unwrap()[i].to_radians(),
            );
            let sub_pressure = Complex64::from_polar(
                10.0_f64.powf(sub.spl[i] / 20.0),
                sub.phase.as_ref().unwrap()[i].to_radians(),
            );
            let routed = delay(f, 0.9)
                * (main_pressure
                    * crossover(f, true)
                    * delay(f, 0.65)
                    * 10.0_f64.powf((alignment - 6.0) / 20.0)
                    - sub_pressure
                        * crossover(f, false)
                        * delay(f, 2.1)
                        * 10.0_f64.powf((alignment - 12.0) / 20.0));
            coherent_target.spl[i] = 20.0 * routed.norm().log10();
        }
        let main_chain = baseline.channels.get_mut("left").unwrap();
        main_chain.plugins = vec![
            mark_plugin_stage(roomeq_engine::output::create_delay_plugin(0.9), "pre_route"),
            mark_route_owned_plugin(roomeq_engine::output::create_gain_plugin(alignment)),
            mark_route_owned_plugin(roomeq_engine::output::create_gain_plugin(-6.0)),
            mark_route_owned_plugin(roomeq_engine::output::create_delay_plugin(0.65)),
            mark_route_owned_plugin(roomeq_engine::output::create_crossover_plugin(
                "LR24", 60.0, "high",
            )),
        ];
        let mut calibrated = desired.clone();
        calibrated.phase = None;
        calibrated.spl.mapv_inplace(|level| level + alignment);
        main_chain.physical_correction_target = Some(roomeq_model::PhysicalCorrectionTarget {
            curve: (&calibrated).into(),
            measurement_alignment_gain_db: alignment,
        });
        main_chain.target_curve = Some((&coherent_target).into());
        baseline.channels.get_mut("sub").unwrap().plugins = vec![mark_plugin_stage(
            roomeq_engine::output::create_delay_plugin(0.4),
            "post_route",
        )];
        for (name, curve) in [("left", measured.clone()), ("sub", sub.clone())] {
            let channel = baseline.channel_results.get_mut(name).unwrap();
            channel.initial_curve = curve.clone();
            channel.final_curve = curve.clone();
            let chain = baseline.channels.get_mut(name).unwrap();
            chain.initial_curve = Some((&curve).into());
            channel.final_curve =
                crate::chain_realization::apply_logical_channel_chain(chain, &curve, fs, dir)
                    .unwrap();
            chain.final_curve = Some((&channel.final_curve).into());
        }
        refresh_fixture(&mut baseline, fs, dir);
        let physical = BTreeMap::from([
            ("left".into(), vec![measured.clone()]),
            ("sub".into(), vec![sub.clone()]),
        ]);
        let captures = vec![
            Capture {
                channel: "left".into(),
                driver: None,
                curves: vec![measured.clone()],
                seat_labels: None,
            },
            Capture {
                channel: "sub".into(),
                driver: None,
                curves: vec![sub.clone()],
                seat_labels: None,
            },
        ];
        let context = ReplayContext {
            config: &config,
            partition: "training",
            fs,
            dir,
        };
        for (gain, good) in [(-4.0, true), (4.0, false)] {
            let mut candidate = baseline.clone();
            candidate
                .channels
                .get_mut("left")
                .unwrap()
                .plugins
                .push(mark_plugin_stage(peak(gain), "post_route"));
            refresh_fixture(&mut candidate, fs, dir);
            let mut trace = Vec::new();
            let score = physical_main_quality(
                &candidate,
                &baseline,
                &physical,
                "left",
                0,
                &context,
                PhysicalMainReplayContext {
                    target: Some(&coherent_target),
                    trace: Some(&mut trace),
                },
            )
            .unwrap()
            .unwrap();
            assert_eq!(trace[0].baseline_measurement_contributors.len(), 1);
            let target = trace[0].target_curve.as_ref().unwrap();
            assert!(
                target.phase.is_none(),
                "magnitude target cannot manufacture phase"
            );
            for (i, f) in target.freq.iter().copied().enumerate() {
                let expected = 80.0 - 2.0 * (f / 200.0).log2() + alignment - 6.0
                    + 20.0 * crossover(f, true).norm().log10();
                assert!(
                    (target.spl[i] - expected).abs() < 1e-7,
                    "isolated target includes wrong transfer at {f}: {} vs {expected}",
                    target.spl[i]
                );
            }
            assert_eq!(
                score.training.post_weighted_rms_median_db
                    < score.training.pre_weighted_rms_median_db,
                good
            );
            let mut louder_sub = physical.clone();
            louder_sub.get_mut("sub").unwrap()[0]
                .spl
                .mapv_inplace(|level| level + 20.0);
            let mut isolated_trace = Vec::new();
            physical_main_quality(
                &candidate,
                &baseline,
                &louder_sub,
                "left",
                0,
                &context,
                PhysicalMainReplayContext {
                    target: Some(&coherent_target),
                    trace: Some(&mut isolated_trace),
                },
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                serde_json::to_value(&isolated_trace[0].target_curve).unwrap(),
                serde_json::to_value(&trace[0].target_curve).unwrap()
            );
            let observation =
                passband_observation_config(&config, &baseline, &physical, "left", 0).unwrap();
            let native_context = ReplayContext {
                config: &observation,
                ..context
            };
            let (native_pre, _) =
                replay(&baseline, &physical, "left", 0, true, &native_context).unwrap();
            let (native_post, _) =
                replay(&candidate, &physical, "left", 0, false, &native_context).unwrap();
            let native_score =
                roomeq_engine::quality::evaluate_acoustic_quality_with_permitted_gain(
                    std::slice::from_ref(&native_pre.curve),
                    std::slice::from_ref(&native_post.curve),
                    &[],
                    &[],
                    Some(&coherent_target),
                    roomeq_engine::quality::QualityEvaluationConfig {
                        min_freq_hz: observation
                            .optimizer
                            .min_freq
                            .max(native_pre.curve.freq[0])
                            .max(native_post.curve.freq[0])
                            .max(excursion_supported_min_frequency(&observation).unwrap_or(0.0)),
                        max_freq_hz: observation
                            .optimizer
                            .max_freq
                            .min(*native_pre.curve.freq.last().unwrap())
                            .min(*native_post.curve.freq.last().unwrap()),
                        schroeder_hz: roomeq_model::auto_tune::resolved_schroeder_hz(
                            &observation.optimizer,
                        ),
                        normalize_level: false,
                    },
                    Default::default(),
                    observation
                        .optimizer
                        .permitted_output_gain_db
                        .get("left")
                        .copied()
                        .unwrap_or(0.0),
                )
                .unwrap();
            assert_eq!(
                native_score.training.post_weighted_rms_median_db
                    < native_score.training.pre_weighted_rms_median_db,
                good,
                "full native coherent metrics must distinguish restoring/worsening filters at calibration={alignment}"
            );
            if good {
                // Verify real native coherent replay against the independent
                // Main+Sub target before running its unchanged acceptance gates.
                let (actual, outputs) =
                    replay(&candidate, &physical, "left", 0, false, &context).unwrap();
                assert_eq!(outputs, vec!["left", "sub"]);
                let expected =
                    autoeq_core::interpolate_log_space(&actual.curve.freq, &coherent_target);
                assert!(
                    actual
                        .curve
                        .spl
                        .iter()
                        .zip(expected.spl)
                        .all(|(a, b)| (a - b).abs() < 1e-7)
                );
                super::super::validation_scorecard::defer_native_routed_acceptance(&mut candidate);
                validate_candidate_final_seats(
                    &mut candidate,
                    &baseline,
                    &captures,
                    &HashMap::new(),
                    &config,
                    fs,
                    dir,
                )
                .unwrap();
                assert!(
                    candidate
                        .metadata
                        .correction_acceptance
                        .as_ref()
                        .unwrap()
                        .accepted
                );
            } else {
                super::super::validation_scorecard::defer_native_routed_acceptance(&mut candidate);
                assert!(
                    validate_candidate_final_seats(
                        &mut candidate,
                        &baseline,
                        &captures,
                        &HashMap::new(),
                        &config,
                        fs,
                        dir
                    )
                    .is_err()
                );
                assert!(
                    !candidate
                        .metadata
                        .correction_acceptance
                        .as_ref()
                        .unwrap()
                        .accepted
                );
            }
        }
        let mut ambiguous = baseline.clone();
        let graph = ambiguous
            .metadata
            .bass_management
            .as_mut()
            .unwrap()
            .routing_graph
            .as_mut()
            .unwrap();
        graph.routes.push(graph.routes[0].clone());
        assert!(
            physical_main_quality(
                &ambiguous,
                &ambiguous,
                &physical,
                "left",
                0,
                &context,
                PhysicalMainReplayContext {
                    target: Some(&coherent_target),
                    trace: None,
                }
            )
            .is_err()
        );
        let mut truncated = baseline.clone();
        let target = truncated
            .channels
            .get_mut("left")
            .unwrap()
            .physical_correction_target
            .as_mut()
            .unwrap();
        target.curve.freq.remove(0);
        target.curve.spl.remove(0);
        assert!(
            physical_main_quality(
                &truncated,
                &baseline,
                &physical,
                "left",
                0,
                &context,
                PhysicalMainReplayContext {
                    target: Some(&coherent_target),
                    trace: None,
                }
            )
            .unwrap_err()
            .to_string()
            .contains("does not cover measured native support")
        );
    }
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

fn assert_trace_is_observational(
    result: RoomOptimizationResult,
    config: &RoomConfig,
    captures: &[Capture],
) -> (RoomOptimizationResult, Vec<UsefulOutputReplayCapture>) {
    let baseline = result.clone();
    let mut normal = result.clone();
    let mut traced = result;
    let normal_result = validate_candidate_final_seats(
        &mut normal,
        &baseline,
        captures,
        &HashMap::new(),
        config,
        48_000.0,
        Path::new("."),
    );
    let mut trace = Vec::new();
    let traced_result = validate_candidate_final_seats_with_diagnostic_trace(
        &mut traced,
        &baseline,
        captures,
        &HashMap::new(),
        config,
        48_000.0,
        Path::new("."),
        &mut trace,
    );
    assert_eq!(
        normal_result.as_ref().map_err(ToString::to_string),
        traced_result.as_ref().map_err(ToString::to_string),
        "diagnostic tracing changed validation outcome"
    );
    let normal_report = normal.metadata.correction_acceptance.as_ref().unwrap();
    let traced_report = traced.metadata.correction_acceptance.as_ref().unwrap();
    assert_eq!(
        serde_json::to_value(normal_report).unwrap(),
        serde_json::to_value(traced_report).unwrap(),
        "diagnostic tracing changed score or acceptance evidence"
    );
    (traced, trace)
}

#[test]
fn redirected_physical_lowpass_does_not_add_the_compatibility_lfe_filter() {
    for driver_owned in [false, true] {
        let (mut result, mut config, _) = routed_fixture();
        config.optimizer.min_freq = 20.0;
        config.optimizer.max_freq = 300.0;
        let raw = Curve {
            freq: ndarray::array![20.0, 40.0, 80.0, 120.0, 300.0],
            spl: ndarray::Array1::from_elem(5, 80.0),
            phase: Some(ndarray::Array1::zeros(5)),
            ..Default::default()
        };
        let mut physical_lp = roomeq_engine::output::create_crossover_plugin("LR24", 80.0, "low");
        physical_lp.parameters["room_eq_stage"] = serde_json::json!("post_route");
        let compatibility_lp = roomeq_engine::topology::mark_route_owned_plugin(
            roomeq_engine::output::create_crossover_plugin("LR24", 120.0, "low"),
        );
        let destination = if driver_owned { "physical" } else { "sub" };
        let chain = result.channels.get_mut("sub").unwrap();
        chain.plugins = vec![compatibility_lp];
        if driver_owned {
            chain.drivers = Some(vec![roomeq_model::DriverDspChain {
                name: destination.into(),
                index: 0,
                plugins: vec![physical_lp],
                initial_curve: Some((&raw).into()),
                measured_band_hz: Some([20.0, 300.0]),
                measured_acoustics: None,
            }]);
        } else {
            chain.plugins.push(physical_lp);
        }
        let graph = result
            .metadata
            .bass_management
            .as_mut()
            .unwrap()
            .routing_graph
            .as_mut()
            .unwrap();
        graph.routes[1].destination = destination.into();
        graph.routes[1].low_pass_hz = None;
        graph.output_channels = vec!["left".into(), destination.into()];
        graph.physical_sub_outputs = vec![destination.into()];
        let physical = BTreeMap::from([
            ("left".into(), vec![raw.clone()]),
            (destination.into(), vec![raw]),
        ]);
        let dir = tempfile::tempdir().unwrap();
        let context = ReplayContext {
            config: &config,
            partition: "training",
            fs: 48_000.0,
            dir: dir.path(),
        };
        let (replayed, outputs) = replay_output(
            &result,
            &physical,
            "left",
            0,
            false,
            &context,
            Some(destination),
        )
        .unwrap();
        assert_eq!(outputs, vec![destination]);
        let index = replayed
            .curve
            .freq
            .iter()
            .position(|f| (*f - 80.0).abs() < 1e-9)
            .unwrap();
        assert!((replayed.curve.spl[index] - (80.0 - 6.0 - 20.0 * 2.0_f64.log10())).abs() < 1e-7);
        let expected = -180.0 - 360.0 * 80.0 * 0.002;
        let phase_error = (replayed.curve.phase.as_ref().unwrap()[index] - expected + 180.0)
            .rem_euclid(360.0)
            - 180.0;
        assert!(
            phase_error.abs() < 1e-7,
            "driver_owned={driver_owned}: phase error {phase_error}"
        );
    }
}

#[test]
fn routed_replay_realizes_driver_gain_delay_polarity_once_via_route() {
    // The routing graph folds per-output gain, delay, and polarity into
    // every route. The serialized driver chain repeats the same controls
    // for non-routed consumers, so replay must not apply untagged driver
    // gain/delay plugins a second time (that cancels the selected
    // polarity and doubles the delay). Correction-tagged driver plugins
    // are residual processing and stay applied.
    for correction_tagged in [false, true] {
        let (mut result, mut config, _) = routed_fixture();
        config.optimizer.min_freq = 20.0;
        config.optimizer.max_freq = 300.0;
        let raw = Curve {
            freq: ndarray::array![20.0, 40.0, 80.0, 120.0, 300.0],
            spl: ndarray::Array1::from_elem(5, 80.0),
            phase: Some(ndarray::Array1::zeros(5)),
            ..Default::default()
        };
        let mut driver_gain = roomeq_engine::output::create_gain_plugin_with_invert(3.0, true);
        driver_gain.parameters["room_eq_stage"] = serde_json::json!("post_route");
        let mut driver_delay = roomeq_engine::output::create_delay_plugin(5.0);
        driver_delay.parameters["room_eq_stage"] = serde_json::json!("post_route");
        if correction_tagged {
            driver_gain.parameters["room_eq_correction_gain"] = serde_json::json!(true);
            driver_delay.parameters["room_eq_correction_delay"] = serde_json::json!(true);
        }
        let mut physical_lp = roomeq_engine::output::create_crossover_plugin("LR24", 80.0, "low");
        physical_lp.parameters["room_eq_stage"] = serde_json::json!("post_route");
        let chain = result.channels.get_mut("sub").unwrap();
        chain.plugins = Vec::new();
        chain.drivers = Some(vec![roomeq_model::DriverDspChain {
            name: "physical".into(),
            index: 0,
            plugins: vec![driver_gain, driver_delay, physical_lp],
            initial_curve: Some((&raw).into()),
            measured_band_hz: Some([20.0, 300.0]),
            measured_acoustics: None,
        }]);
        let graph = result
            .metadata
            .bass_management
            .as_mut()
            .unwrap()
            .routing_graph
            .as_mut()
            .unwrap();
        graph.routes[1].destination = "physical".into();
        graph.routes[1].low_pass_hz = None;
        graph.routes[1].polarity_inverted = true;
        graph.output_channels = vec!["left".into(), "physical".into()];
        graph.physical_sub_outputs = vec!["physical".into()];
        let physical = BTreeMap::from([
            ("left".into(), vec![raw.clone()]),
            ("physical".into(), vec![raw]),
        ]);
        let dir = tempfile::tempdir().unwrap();
        let context = ReplayContext {
            config: &config,
            partition: "training",
            fs: 48_000.0,
            dir: dir.path(),
        };
        let (replayed, outputs) = replay_output(
            &result,
            &physical,
            "left",
            0,
            false,
            &context,
            Some("physical"),
        )
        .unwrap();
        assert_eq!(outputs, vec!["physical"]);
        let index = replayed
            .curve
            .freq
            .iter()
            .position(|f| (*f - 80.0).abs() < 1e-9)
            .unwrap();
        // Route: -6 dB, 2 ms, inverted. Driver LP at its corner: -6.02 dB
        // and -180 degrees. Untagged driver controls (+3 dB, 5 ms,
        // inverted) must not reappear; tagged ones must.
        let driver_gain_db = if correction_tagged { 3.0 } else { 0.0 };
        let expected_spl = 80.0 - 6.0 - 20.0 * 2.0_f64.log10() + driver_gain_db;
        assert!(
            (replayed.curve.spl[index] - expected_spl).abs() < 1e-7,
            "correction_tagged={correction_tagged}: spl {} vs {expected_spl}",
            replayed.curve.spl[index]
        );
        let driver_delay_ms = if correction_tagged { 0.005 } else { 0.0 };
        let driver_polarity = if correction_tagged { 180.0 } else { 0.0 };
        let expected_phase =
            -180.0 + 180.0 - 360.0 * 80.0 * (0.002 + driver_delay_ms) + driver_polarity;
        let phase_error = (replayed.curve.phase.as_ref().unwrap()[index] - expected_phase + 180.0)
            .rem_euclid(360.0)
            - 180.0;
        assert!(
            phase_error.abs() < 1e-7,
            "correction_tagged={correction_tagged}: phase error {phase_error}"
        );
    }
}

#[test]
fn diagnostic_trace_uses_lfe_sub1_physical_capture_without_changing_validation() {
    let (result, config, raw_sub, captures) = lfe_to_sub_fixture(false);
    let (traced, trace) = assert_trace_is_observational(result, &config, &captures);
    assert_eq!(trace.len(), 1);
    let replay = &trace[0];
    assert_eq!(replay.logical_input, "LFE");
    assert_eq!(
        replay
            .baseline_measurement_contributors
            .iter()
            .map(|contributor| contributor.physical_output.as_str())
            .collect::<Vec<_>>(),
        ["Sub1"]
    );
    assert_eq!(
        replay
            .delivered_measurement_contributors
            .iter()
            .map(|contributor| contributor.physical_output.as_str())
            .collect::<Vec<_>>(),
        ["Sub1"]
    );
    for contributor in replay
        .baseline_measurement_contributors
        .iter()
        .chain(&replay.delivered_measurement_contributors)
    {
        assert_eq!(contributor.measured_curve.freq, raw_sub.freq);
        assert_eq!(contributor.measured_curve.spl, raw_sub.spl);
    }
    assert!(
        traced
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .acoustic_quality
            .is_some()
    );
}

#[test]
fn diagnostic_trace_records_every_physical_contributor_to_a_logical_sum() {
    let (result, config, _, captures) = lfe_to_sub_fixture(true);
    let (_, trace) = assert_trace_is_observational(result, &config, &captures);
    assert_eq!(trace.len(), 1);
    let replay = &trace[0];
    for contributors in [
        &replay.baseline_measurement_contributors,
        &replay.delivered_measurement_contributors,
    ] {
        assert_eq!(
            contributors
                .iter()
                .map(|contributor| contributor.physical_output.as_str())
                .collect::<Vec<_>>(),
            ["Sub1", "Sub2"]
        );
        for contributor in contributors {
            let expected = captures
                .iter()
                .find(|capture| capture.channel == contributor.physical_output)
                .unwrap()
                .curves
                .first()
                .unwrap();
            assert_eq!(contributor.measured_curve.freq, expected.freq);
            assert_eq!(contributor.measured_curve.spl, expected.spl);
            assert_eq!(contributor.measured_curve.phase, expected.phase);
        }
    }
}

#[test]
fn diagnostic_trace_does_not_turn_missing_routed_capture_into_acceptance() {
    let (result, config, flat, _) = lfe_to_sub_fixture(false);
    let missing_sub_capture = [Capture {
        channel: "left".into(),
        driver: None,
        curves: vec![flat],
        seat_labels: None,
    }];
    let baseline = result.clone();
    let mut normal = result.clone();
    let mut traced = result;
    let normal_error = validate_candidate_final_seats(
        &mut normal,
        &baseline,
        &missing_sub_capture,
        &HashMap::new(),
        &config,
        48_000.0,
        Path::new("."),
    )
    .unwrap_err()
    .to_string();
    let mut trace = Vec::new();
    let traced_error = validate_candidate_final_seats_with_diagnostic_trace(
        &mut traced,
        &baseline,
        &missing_sub_capture,
        &HashMap::new(),
        &config,
        48_000.0,
        Path::new("."),
        &mut trace,
    )
    .unwrap_err()
    .to_string();
    assert_eq!(normal_error, traced_error);
    assert!(
        normal_error.contains("physical output 'Sub1'"),
        "{normal_error}"
    );
    assert!(trace.is_empty());
    assert_eq!(
        serde_json::to_value(normal.metadata.correction_acceptance.as_ref().unwrap()).unwrap(),
        serde_json::to_value(traced.metadata.correction_acceptance.as_ref().unwrap()).unwrap()
    );
}

#[test]
fn routed_spl_budget_measures_main_output_not_redirected_sub_loss() {
    for main_loss in [0.0, 10.0] {
        let (mut result, mut config, flat) = routed_fixture();
        config.optimizer.min_freq = 40.0;
        config.optimizer.max_freq = 200.0;
        let graph = result
            .metadata
            .bass_management
            .as_mut()
            .unwrap()
            .routing_graph
            .as_mut()
            .unwrap();
        graph.routes[0].high_pass_hz = Some(80.0);
        graph.routes[1].low_pass_hz = Some(80.0);
        graph.routes[1].gain_db = 0.0;
        graph.routes[1].gain_linear = 1.0;
        graph.routes[1].matrix_gain = 1.0;
        graph.routes[1].delay_ms = 0.0;
        result.channels.get_mut("sub").unwrap().plugins.clear();
        for (output, loss) in [("sub", 18.0), ("left", main_loss)] {
            let mut gain = roomeq_engine::output::create_gain_plugin(-loss);
            gain.parameters["room_eq_stage"] = serde_json::json!("post_route");
            gain.parameters["room_eq_correction_gain"] = serde_json::json!(true);
            result.channels.get_mut(output).unwrap().plugins.push(gain);
        }
        let captures: Vec<_> = ["left", "sub"]
            .into_iter()
            .map(|channel| Capture {
                channel: channel.into(),
                driver: None,
                seat_labels: None,
                curves: vec![flat.clone(), flat.clone()],
            })
            .collect();
        let error = validate_final_seats(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            Path::new("."),
        )
        .unwrap_err();
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        let quality = report.acoustic_quality.as_ref().unwrap();
        assert_eq!(quality.useful_output.len(), 2);
        for output in &quality.useful_output {
            assert_eq!(output.logical_input.as_deref(), Some("left"));
            assert!(output.evaluated_band_hz[0] >= 80.0, "{output:?}");
            assert!(output.evaluated_band_hz[1] > 1000.0);
            assert!((output.unexplained_loss_rms_db - main_loss).abs() < 1e-6);
        }
        assert_eq!(
            report
                .violations
                .iter()
                .any(|v| v == "unexplained_useful_output_loss"),
            main_loss > 3.0,
            "{error}"
        );
        // Exempting sub SPL loss must not authorize a damaged bass response.
        assert!(
            report
                .violations
                .iter()
                .any(|v| v == "worst_position_regressed"),
            "{error}"
        );
        assert!(
            quality
                .final_seats
                .iter()
                .all(|seat| seat.evaluated_band_hz[0] < 80.0)
        );
    }
}

#[test]
fn routed_finalization_and_replay_reject_unowned_channel_stages() {
    for tag in [
        None,
        Some(serde_json::json!(null)),
        Some(serde_json::json!(42)),
        Some(serde_json::json!("post_rout")),
    ] {
        let (mut result, config, flat) = routed_fixture();
        let mut plugin = roomeq_engine::output::create_gain_plugin(-20.0);
        if let Some(tag) = tag {
            plugin.parameters["room_eq_stage"] = tag;
        }
        result
            .channels
            .get_mut("left")
            .unwrap()
            .plugins
            .push(plugin);
        let physical = BTreeMap::from([
            ("left".into(), vec![flat.clone()]),
            ("sub".into(), vec![flat]),
        ]);
        assert!(
            replay_final_physical_seat(
                &result,
                &physical,
                "left",
                0,
                &config,
                48_000.0,
                Path::new("."),
                "training",
            )
            .is_err(),
            "unowned gain disappeared from routed playback evidence"
        );
        let store = crate::artifacts::MemoryArtifactStore::new();
        assert!(
            crate::export::bind_final_convolution_artifacts(
                &mut result,
                Path::new("."),
                &store,
                48_000.0,
            )
            .is_err(),
            "malformed routed graph was finalized"
        );
    }
}

#[test]
fn channel_matching_is_applied_to_the_complete_routed_source() {
    let (mut result, config, flat) = routed_fixture();
    let physical = BTreeMap::from([
        ("left".into(), vec![flat.clone()]),
        ("sub".into(), vec![flat]),
    ]);
    let before = replay_final_physical_seat(
        &result,
        &physical,
        "left",
        0,
        &config,
        48_000.0,
        Path::new("."),
        "training",
    )
    .unwrap()
    .delivered;
    let filters = vec![math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        120.0,
        48_000.0,
        1.0,
        3.0,
    )];
    let correction = roomeq_engine::spectral_align::ChannelMatchingResult {
        channel_name: "left".into(),
        filters: filters.clone(),
    };
    super::super::reports::apply_channel_matching_correction(&mut result, &correction, 48_000.0);
    let after = replay_final_physical_seat(
        &result,
        &physical,
        "left",
        0,
        &config,
        48_000.0,
        Path::new("."),
        "training",
    )
    .unwrap()
    .delivered;
    let response =
        roomeq_engine::response::compute_peq_complex_response(&filters, &before.freq, 48_000.0);
    let expected = roomeq_engine::response::apply_complex_response(&before, &response);
    let maximum_error = after
        .spl
        .iter()
        .zip(expected.spl.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        maximum_error < 1e-8,
        "routed matching transfer differs by {maximum_error} dB"
    );
}

#[test]
fn routed_observation_respects_limited_main_and_lfe_passbands() {
    let (mut result, mut config, _) = routed_fixture();
    config.optimizer.min_freq = 40.0;
    config.optimizer.max_freq = 200.0;
    let mut main = Curve {
        freq: ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 192),
        spl: ndarray::Array1::from_elem(192, 80.0),
        ..Curve::default()
    };
    for (frequency, spl) in main.freq.iter().zip(main.spl.iter_mut()) {
        if *frequency > 4_000.0 {
            *spl -= 50.0;
        }
    }
    let sub = Curve {
        freq: ndarray::array![20.0, 40.0, 80.0, 160.0, 250.0],
        spl: ndarray::Array1::from_elem(5, 80.0),
        ..Curve::default()
    };
    let graph = result
        .metadata
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap();
    graph.routes[1].low_pass_hz = Some(80.0);
    let mut lfe = graph.routes[1].clone();
    lfe.source_channel = "LFE".into();
    graph.routes.push(lfe);
    let physical = BTreeMap::from([("left".into(), vec![main]), ("sub".into(), vec![sub])]);
    let observation = passband_observation_config(&config, &result, &physical, "left", 0).unwrap();
    assert!(observation.optimizer.max_freq > 2_000.0);
    assert!(
        observation.optimizer.max_freq < 10_000.0,
        "a measured main stopband is not useful playback support"
    );
    let lfe = passband_observation_config(&config, &result, &physical, "LFE", 0).unwrap();
    assert_eq!(lfe.optimizer.max_freq, 80.0);
    assert_eq!(
        config.optimizer.max_freq, 200.0,
        "observation must not change correction bounds"
    );
}

#[test]
fn bass_only_optimization_detects_out_of_band_damage_in_routed_playback() {
    let (mut result, mut config, _) = routed_fixture();
    config.optimizer.min_freq = 40.0;
    config.optimizer.max_freq = 200.0;
    let main = Curve {
        freq: ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 192),
        spl: ndarray::Array1::from_elem(192, 80.0),
        phase: Some(ndarray::Array1::zeros(192)),
        ..Curve::default()
    };
    let sub = Curve {
        freq: ndarray::array![20.0, 40.0, 80.0, 160.0, 250.0],
        spl: ndarray::Array1::from_elem(5, 50.0),
        phase: Some(ndarray::Array1::zeros(5)),
        ..Curve::default()
    };
    result
        .metadata
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap()
        .routes[1]
        .low_pass_hz = Some(80.0);
    let captures = vec![
        Capture {
            channel: "left".into(),
            driver: None,
            curves: vec![main.clone(), main],
            seat_labels: None,
        },
        Capture {
            channel: "sub".into(),
            driver: None,
            curves: vec![sub.clone(), sub],
            seat_labels: None,
        },
    ];
    let harmful = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Highshelf,
        1_000.0,
        48_000.0,
        0.7,
        -12.0,
    );
    let mut plugin = roomeq_engine::output::create_eq_plugin(&[harmful]);
    plugin.parameters["room_eq_stage"] = serde_json::json!("post_route");
    result
        .channels
        .get_mut("left")
        .unwrap()
        .plugins
        .push(plugin);

    let error = validate_final_seats(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        Path::new("."),
    )
    .expect_err("a bass-only EQ request must not hide treble damage");
    assert!(
        error.to_string().contains("regressed") || error.to_string().contains("useful output"),
        "{error}"
    );
    let score = result
        .metadata
        .correction_acceptance
        .as_ref()
        .unwrap()
        .acoustic_quality
        .as_ref()
        .unwrap();
    assert!(score.final_seats[0].evaluated_band_hz[1] > 10_000.0);
    assert_eq!(score.correction_band_hz, Some([40.0, 200.0]));
}

#[test]
fn routed_subwoofer_stopband_replays_full_main_band_without_declaration() {
    for per_driver in [false, true] {
        let (mut result, mut config, _) = routed_fixture();
        config.optimizer.min_freq = 20.0;
        config.optimizer.max_freq = 16_000.0;
        if per_driver {
            let mut low_pass = roomeq_engine::output::create_crossover_plugin("LR24", 80.0, "low");
            low_pass.parameters["room_eq_stage"] = serde_json::json!("post_route");
            result.channels.get_mut("sub").unwrap().drivers =
                Some(vec![roomeq_model::DriverDspChain {
                    measured_acoustics: None,
                    name: "sub".into(),
                    index: 0,
                    initial_curve: None,
                    measured_band_hz: None,
                    plugins: vec![low_pass],
                }]);
        } else {
            result
                .metadata
                .bass_management
                .as_mut()
                .unwrap()
                .routing_graph
                .as_mut()
                .unwrap()
                .routes[1]
                .low_pass_hz = Some(80.0);
        }
        let curve = |frequencies: Vec<f64>, level| {
            let len = frequencies.len();
            Curve {
                freq: frequencies.into(),
                spl: ndarray::Array1::from_elem(len, level),
                phase: Some(ndarray::Array1::zeros(len)),
                ..Default::default()
            }
        };
        let physical = BTreeMap::from([
            (
                "left".into(),
                vec![curve(vec![20.0, 100.0, 250.0, 1000.0, 16_000.0], 80.0)],
            ),
            ("sub".into(), vec![curve(vec![20.0, 100.0, 250.0], 50.0)]),
        ]);
        for partition in ["training", "held_out"] {
            for baseline in [false, true] {
                let (sum, _) = replay(
                    &result,
                    &physical,
                    "left",
                    0,
                    baseline,
                    &ReplayContext {
                        config: &config,
                        partition,
                        fs: 48_000.0,
                        dir: Path::new("."),
                    },
                )
                .unwrap();
                assert_eq!(*sum.curve.freq.last().unwrap(), 16_000.0);
                assert_eq!(sum.support.len(), 1);
                assert!(
                    serde_json::to_string(&sum.support)
                        .unwrap()
                        .contains("assumed_subwoofer_stopband_below_measured_tail")
                );
            }
        }
    }
}

#[test]
fn qualified_sub_bound_keeps_full_main_band_and_rejects_upper_midrange_regression() {
    let (mut result, _, _) = routed_fixture();
    let main = Curve {
        freq: ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 1001),
        spl: ndarray::Array1::from_elem(1001, 80.0),
        phase: Some(ndarray::Array1::zeros(1001)),
        ..Default::default()
    };
    let sub_grid = ndarray::Array1::linspace(20.0, 200.0, 1001);
    let sub = Curve {
        spl: sub_grid.mapv(|f: f64| 70.0 - 0.5 * (f - 100.0).max(0.0)),
        freq: sub_grid,
        phase: Some(ndarray::Array1::zeros(1001)),
        ..Default::default()
    };
    let captures = vec![
        Capture {
            channel: "left".into(),
            driver: None,
            curves: vec![main.clone(), main],
            seat_labels: Some(vec!["front".into(), "rear".into()]),
        },
        Capture {
            channel: "sub".into(),
            driver: None,
            curves: vec![sub.clone(), sub],
            seat_labels: Some(vec!["front".into(), "rear".into()]),
        },
    ];
    let mut config = RoomConfig::default();
    config.optimizer.upper_band_acoustic_bounds.insert(
        "sub".into(),
        (0..2)
            .map(|seat_index| roomeq_model::UpperBandAcousticBound {
                partition: "training".into(),
                seat_index,
                band_hz: [200.0, 20_000.0],
                max_spl_db: 20.0,
                rolloff_db_per_oct: None,
                evidence_id: format!("analytic-qualified-stopband-seat-{seat_index}"),
            })
            .collect(),
    );
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 20_000.0;
    config.optimizer.schroeder_split = Some(roomeq_model::SchroederSplitConfig {
        enabled: true,
        schroeder_freq: 200.0,
        ..Default::default()
    });
    validate_final_seats(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        Path::new("."),
    )
    .unwrap();
    let score = result
        .metadata
        .correction_acceptance
        .as_ref()
        .unwrap()
        .acoustic_quality
        .as_ref()
        .unwrap();
    assert_eq!(score.final_seats.len(), 2);
    assert_eq!(score.useful_output.len(), 2);
    assert_eq!(score.useful_output[0].seat_index, 0);
    assert_eq!(score.useful_output[1].seat_index, 1);
    assert!(
        score.training.upper_pre_weighted_rms_db.is_some()
            && score.training.upper_post_weighted_rms_db.is_some(),
        "final-seat replay must preserve the configured Schroeder split"
    );
    for seat in &score.final_seats {
        assert!((seat.evaluated_band_hz[0] - 20.0).abs() < 1e-9);
        assert_eq!(seat.evaluated_band_hz[1], 20_000.0);
        assert!(seat.unassessed_bands_hz.iter().all(|b| b[1] - b[0] < 1e-9));
        assert_eq!(seat.pre_summation_support[0].physical_output, "sub");
        assert!(seat.pre_summation_support[0].max_magnitude_uncertainty_db < 0.01);
        let evidence = &seat.pre_summation_support[0];
        assert!(evidence.max_phase_uncertainty_deg > 0.0);
        assert!(
            (evidence.max_phase_uncertainty_deg
                - evidence.max_sum_omitted_amplitude_ratio.asin().to_degrees())
            .abs()
                < 1e-12
        );
        let serialized = serde_json::to_value(seat).unwrap();
        assert!(serialized["pre_summation_support"][0]["max_phase_uncertainty_deg"].is_number());
        assert!(seat.improvement_lower_bound_db <= seat.improvement_db);
    }
    let mut harmful = roomeq_engine::output::create_eq_plugin(&[math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        2000.0,
        48_000.0,
        1.0,
        -12.0,
    )]);
    harmful.parameters["room_eq_stage"] = serde_json::json!("post_route");
    result
        .channels
        .get_mut("left")
        .unwrap()
        .plugins
        .push(harmful);
    let error = validate_final_seats(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        Path::new("."),
    )
    .unwrap_err();
    assert!(error.to_string().contains("regressed"), "{error}");
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert!(!report.accepted);
    assert_eq!(
        report.acoustic_quality.as_ref().unwrap().final_seats[0].evaluated_band_hz[1],
        20_000.0
    );
    result.channels.get_mut("left").unwrap().plugins.clear();
    let mut upper_boost =
        roomeq_engine::output::create_eq_plugin(&[math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Highshelf,
            2000.0,
            48_000.0,
            0.7,
            60.0,
        )]);
    upper_boost.parameters["room_eq_stage"] = serde_json::json!("post_route");
    result
        .channels
        .get_mut("sub")
        .unwrap()
        .plugins
        .push(upper_boost);
    let error = validate_final_seats(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        Path::new("."),
    )
    .unwrap_err();
    assert!(error.to_string().contains("uncertainty budget"), "{error}");
}

#[test]
fn significant_or_unqualified_unmeasured_sub_is_insufficient_evidence() {
    let (result, _, _) = routed_fixture();
    let main = Curve {
        freq: vec![20.0, 100.0, 200.0, 1000.0, 20_000.0].into(),
        spl: vec![80.0; 5].into(),
        phase: Some(vec![0.0; 5].into()),
        ..Default::default()
    };
    let sub = Curve {
        freq: vec![20.0, 100.0, 200.0].into(),
        spl: vec![80.0; 3].into(),
        phase: Some(vec![0.0; 3].into()),
        ..Default::default()
    };
    let physical = BTreeMap::from([("left".into(), vec![main]), ("sub".into(), vec![sub])]);
    let mut config = RoomConfig::default();
    let check = |config: &RoomConfig| {
        replay(
            &result,
            &physical,
            "left",
            0,
            false,
            &ReplayContext {
                config,
                partition: "training",
                fs: 48_000.0,
                dir: Path::new("."),
            },
        )
        .err()
        .unwrap()
        .to_string()
    };
    assert!(check(&config).contains("insufficient summation evidence"));
    config.optimizer.upper_band_acoustic_bounds.insert(
        "sub".into(),
        vec![roomeq_model::UpperBandAcousticBound {
            partition: "training".into(),
            seat_index: 0,
            band_hz: [200.0, 20_000.0],
            max_spl_db: 80.0,
            rolloff_db_per_oct: None,
            evidence_id: "analytic-energetic-tail".into(),
        }],
    );
    assert!(check(&config).contains("uncertainty budget"));
    config
        .optimizer
        .upper_band_acoustic_bounds
        .get_mut("sub")
        .unwrap()[0]
        .max_spl_db = 20.0;
    assert!(check(&config).contains("contradicts measured"));
}

#[test]
fn branch_sum_keeps_a_narrow_native_bass_cancellation() {
    let main = Curve {
        freq: vec![20.0, 100.0, 200.0].into(),
        spl: vec![80.0; 3].into(),
        phase: Some(vec![0.0; 3].into()),
        ..Default::default()
    };
    let freq = ndarray::Array1::linspace(20.0, 200.0, 1801);
    let mut phase = ndarray::Array1::zeros(freq.len());
    phase[633] = 180.0;
    let sub = Curve {
        freq,
        spl: ndarray::Array1::from_elem(1801, 80.0),
        phase: Some(phase),
        ..Default::default()
    };
    let combined = sum(&[main, sub]).unwrap();
    let index = combined
        .freq
        .iter()
        .position(|f| (*f - 83.3).abs() < 1e-9)
        .unwrap();
    assert!(combined.spl[index] < -100.0);
    assert_eq!(combined.freq.len(), 1801);
}

#[test]
fn routed_replay_uses_each_seat_and_applies_route_delay_gain_and_post_eq_once() {
    let (result, _, flat) = routed_fixture();
    let mut opposite = flat.clone();
    opposite.phase.as_mut().unwrap().fill(180.0);
    let physical = BTreeMap::from([
        ("left".into(), vec![flat.clone(), flat.clone()]),
        ("sub".into(), vec![flat.clone(), opposite]),
    ]);
    let config = RoomConfig::default();
    let context = ReplayContext {
        config: &config,
        partition: "training",
        fs: 48_000.0,
        dir: Path::new("."),
    };
    for seat in 0..2 {
        let (response, outputs) =
            replay(&result, &physical, "left", seat, false, &context).unwrap();
        let response = response.curve;
        assert_eq!(outputs, vec!["left", "sub"]);
        for (&f, &db) in response.freq.iter().zip(response.spl.iter()) {
            let sub = num_complex::Complex64::from_polar(
                10.0_f64.powf(-9.0 / 20.0),
                -2.0 * std::f64::consts::PI * f * 0.002 + seat as f64 * std::f64::consts::PI,
            );
            let expected =
                80.0 + 20.0 * (num_complex::Complex64::new(1.0, 0.0) + sub).norm().log10();
            assert!(
                (db - expected).abs() < 1e-6,
                "seat {seat}, {f} Hz: {db} vs {expected}"
            );
        }
    }
    let mut phase_unknown = physical.clone();
    phase_unknown.get_mut("sub").unwrap()[0].phase = None;
    assert!(replay(&result, &phase_unknown, "left", 0, false, &context,).is_err());
    let mut missing = physical;
    missing.get_mut("sub").unwrap().pop();
    assert!(replay(&result, &missing, "left", 1, false, &context,).is_err());
}
