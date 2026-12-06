
use super::apply::clamp_strict_measured_maxeval;
use super::consts::{QA_MAXEVAL, qa_seed};
use super::metric_scorecard::compare_scorecards;
use super::helpers::level_matched_rms_curve_difference_db;
use super::option::isolate_schroeder_split_from_multi_measurement;
use super::option_override::OptionOverride;
use super::parse_maxeval;
use super::parse_seed_runs;
use super::program_version_requested;
use super::run::deployed_final_curve;
use super::types::MetricScorecard;
use super::types::TestResult;
use super::validate::{TargetTiltValidationOptions, validate_option_effect, validate_target_tilt};
use roomeq_model::{Curve, MultiMeasurementConfig, RoomConfig, StageOutcome, StageStatus};
use std::collections::HashMap;

#[path = "tests/helpers.rs"]
mod helpers;
#[path = "tests/result.rs"]
mod result;

#[cfg(test)]
use helpers::channel_chain_with_slopes;
#[cfg(test)]
#[cfg(test)]
use helpers::curve_with_slope;
use helpers::empty_room_config;
#[cfg(test)]
#[cfg(test)]
#[cfg(test)]
#[cfg(test)]
#[cfg(test)]
#[cfg(test)]
#[cfg(test)]
#[cfg(test)]
use result::result_with_channel_slopes;
use result::result_with_inter_channel_slope;
#[cfg(test)]
#[cfg(test)]
#[cfg(test)]
#[test]
fn program_version_flag_does_not_consume_option_values_or_post_terminator_text() {
    let argv = |items: &[&str]| {
        items
            .iter()
            .map(|item| (*item).to_owned())
            .collect::<Vec<_>>()
    };

    assert!(program_version_requested(&argv(&[
        "roomeq-qa-quality",
        "--program-version"
    ])));
    assert!(program_version_requested(&argv(&[
        "roomeq-qa-quality",
        "-V"
    ])));
    assert!(!program_version_requested(&argv(&[
        "roomeq-qa-quality",
        "--case",
        "--program-version",
    ])));
    assert!(!program_version_requested(&argv(&[
        "roomeq-qa-quality",
        "--",
        "--program-version",
    ])));
    assert!(!program_version_requested(&argv(&[
        "roomeq-qa-quality",
        "--case=--program-version",
    ])));
}

#[test]
fn schroeder_split_option_clears_inherited_multi_measurement_mode() {
    let mut config = RoomConfig::default();
    config.optimizer.multi_measurement = Some(MultiMeasurementConfig::default());
    let options = [OptionOverride::SchroederSplit {
        schroeder_freq: 300.0,
        low_max_q: 10.0,
        high_max_q: 1.0,
    }];

    isolate_schroeder_split_from_multi_measurement(&mut config, &options);

    assert!(config.optimizer.multi_measurement.is_none());
}

#[test]
fn unrelated_option_preserves_inherited_multi_measurement_mode() {
    let mut config = RoomConfig::default();
    config.optimizer.multi_measurement = Some(MultiMeasurementConfig::default());

    isolate_schroeder_split_from_multi_measurement(&mut config, &[OptionOverride::AsymmetricLoss]);

    assert!(config.optimizer.multi_measurement.is_some());
}

#[test]
fn level_matched_cross_mode_rms_ignores_offset_but_detects_shape() {
    let freq = ndarray::arr1(&[100.0, 200.0, 400.0, 800.0]);
    let reference = Curve {
        freq: freq.clone(),
        spl: ndarray::arr1(&[0.0, 1.0, 2.0, 3.0]),
        phase: None,
        ..Default::default()
    };
    let level_shifted = Curve {
        freq: freq.clone(),
        spl: ndarray::arr1(&[6.0, 7.0, 8.0, 9.0]),
        phase: None,
        ..Default::default()
    };
    let reshaped = Curve {
        freq,
        spl: ndarray::arr1(&[0.0, 2.0, 4.0, 6.0]),
        phase: None,
        ..Default::default()
    };

    let shifted_rms =
        level_matched_rms_curve_difference_db(&reference, &level_shifted, 100.0, 800.0).unwrap();
    let shape_rms =
        level_matched_rms_curve_difference_db(&reference, &reshaped, 100.0, 800.0).unwrap();
    assert!(shifted_rms < 1.0e-12);
    assert!(shape_rms > 1.0);
}

#[test]
fn deployed_curve_uses_routed_result_curve_before_raw_channel_curve() {
    let mut result = result_with_channel_slopes(0.0, 0.0, 0.0);
    let raw_channel_curve = curve_with_slope(0.0);
    let deployed_routed_curve = curve_with_slope(12.0);
    result.channels.get_mut("L").unwrap().final_curve = Some((&raw_channel_curve).into());
    result.channel_results.get_mut("L").unwrap().final_curve = raw_channel_curve;
    result
        .deployed_source_curves
        .insert("L".to_string(), deployed_routed_curve.clone());

    let actual = deployed_final_curve(&result, "L").unwrap();

    assert_eq!(actual.spl, deployed_routed_curve.spl);
}

#[test]
fn electrical_qa_expands_canonical_global_bass_routes_once() {
    let mut result = result_with_channel_slopes(0.0, 0.0, 0.0);
    result.channels.clear();
    for (name, gain, stage) in [
        ("L", 6.0, "pre_route"),
        ("R", 6.0, "pre_route"),
        ("sub", 3.0, "post_route"),
    ] {
        let mut chain = channel_chain_with_slopes(0.0, 0.0, 0.0);
        chain.channel = name.into();
        let mut plugin = roomeq_engine::output::create_gain_plugin(gain);
        plugin.parameters["room_eq_stage"] = serde_json::json!(stage);
        chain.plugins = vec![plugin];
        result.channels.insert(name.into(), chain);
    }
    let routing = roomeq_model::BassManagementRoutingGraph {
        physical_sub_output: "sub".into(),
        physical_sub_outputs: Vec::new(),
        stereo_routing: None,
        input_channels: vec!["L".into(), "R".into()],
        output_channels: vec!["sub".into()],
        routes: ["L", "R"]
            .iter()
            .enumerate()
            .map(|(index, name)| roomeq_model::BassManagementRoute {
                group_id: None,
                source_channel: (*name).into(),
                source_index: index,
                destination: "sub".into(),
                destination_index: 0,
                pre_chain_channel: Some((*name).into()),
                post_chain_channel: Some("sub".into()),
                route_kind: "low".into(),
                crossover_type: "LR24".into(),
                high_pass_hz: None,
                low_pass_hz: None,
                gain_db: -6.0,
                gain_linear: 10.0_f64.powf(-6.0 / 20.0),
                matrix_gain: 0.5,
                delay_ms: 0.0,
                polarity_inverted: index == 1,
            })
            .collect(),
        matrix: Some(roomeq_model::BassManagementMatrix {
            input_channel_map: vec![0, 1],
            output_channel_map: vec![0],
            matrix: vec![0.5, -0.5],
            route_count: 2,
        }),
        input_trim_db: HashMap::new(),
        post_dsp_main_alignment_band_hz: None,
        advisories: Vec::new(),
    };
    result.metadata.bass_management = Some(roomeq_model::BassManagementReport {
        crossover_cancellation: Vec::new(),
        routing_title: "Home-Cinema Bass Management Routing".to_string(),
        enabled: true,
        crossover_type: "LR24".into(),
        crossover_frequency_hz: None,
        redirected_bass_enabled: true,
        lfe: Some(roomeq_model::LfeBassManagementReport {
            input_channel: "LFE".into(),
            playback_gain_db: 0.0,
            low_pass_hz: 120.0,
            gain_applied_to_chain: false,
        }),
        sub_trim_db: 0.0,
        max_sub_boost_db: 12.0,
        headroom_margin_db: 0.0,
        applied_sub_gain_db: None,
        gain_limited: false,
        physical_sub_outputs: vec!["sub".into()],
        redirected_bass_channel_count: 2,
        main_high_pass_hz: None,
        sub_low_pass_hz: None,
        lfe_headroom_required_db: 0.0,
        signal_flow: Vec::new(),
        signal_flow_advisories: Vec::new(),
        routing_graph: Some(routing),
        optimization: None,
        groups: Vec::new(),
        sub_outputs: Vec::new(),
        headroom_simulation: None,
        advisory: String::new(),
    });
    let peaks = super::electrical::assess(&result, 48000.0, std::path::Path::new(".")).unwrap();
    assert_eq!(peaks.len(), 1);
    assert_eq!(peaks[0].output, "sub");
    assert_eq!(peaks[0].inputs, vec!["L", "R"]);
    // +6 pre -6 route +3 post, plus 6.0206 dB concurrent-input sum.
    assert!((peaks[0].required_attenuation_db - 9.020599913).abs() < 1e-6);
    let mut graph = result.to_dsp_chain_output();
    assert_eq!(graph.global_plugins.len(), 1);
    graph.global_plugins[0].parameters["matrix"][0] = serde_json::json!(99.0);
    assert!(roomeq_workflow::electrical_headroom::canonical_electrical_routing(&graph).is_err());
    graph = result.to_dsp_chain_output();
    graph
        .global_plugins
        .push(roomeq_engine::output::create_gain_plugin(20.0));
    assert!(roomeq_workflow::electrical_headroom::canonical_electrical_routing(&graph).is_err());
    graph = result.to_dsp_chain_output();
    graph.global_plugins.clear();
    assert!(roomeq_workflow::electrical_headroom::canonical_electrical_routing(&graph).is_err());
}

#[test]
fn electrical_qa_keeps_same_named_driver_ports_separate() {
    let mut result = result_with_channel_slopes(0.0, 0.0, 0.0);
    result.channels.clear();
    for (name, invert) in [("L", false), ("R", true)] {
        let mut chain = channel_chain_with_slopes(0.0, 0.0, 0.0);
        chain.channel = name.into();
        chain.plugins = vec![roomeq_engine::output::create_gain_plugin(6.0)];
        chain.drivers = Some(vec![
            roomeq_model::DriverDspChain {
                measured_acoustics: None,
                name: "woofer".into(),
                index: 0,
                initial_curve: None,
                measured_band_hz: None,
                plugins: vec![roomeq_engine::output::create_gain_plugin_with_invert(
                    3.0, invert,
                )],
            },
            roomeq_model::DriverDspChain {
                measured_acoustics: None,
                name: "tweeter".into(),
                index: 1,
                initial_curve: None,
                measured_band_hz: None,
                plugins: vec![roomeq_engine::output::create_gain_plugin(-12.0)],
            },
        ]);
        result.channels.insert(name.into(), chain);
    }
    let peaks = super::electrical::assess(&result, 48000.0, std::path::Path::new(".")).unwrap();
    assert_eq!(peaks.len(), 4);
    for name in ["L", "R"] {
        let woofer = serde_json::json!(["driver", name, 0, "woofer"]).to_string();
        let tweeter = serde_json::json!(["driver", name, 1, "tweeter"]).to_string();
        let woofer = peaks.iter().find(|p| p.output == woofer).unwrap();
        let tweeter = peaks.iter().find(|p| p.output == tweeter).unwrap();
        assert_eq!(woofer.inputs, vec![name]);
        assert_eq!(tweeter.inputs, vec![name]);
        assert!((woofer.required_attenuation_db - 9.0).abs() < 1e-9);
        assert!((tweeter.peak_dbfs.unwrap() + 6.0).abs() < 1e-9);
        assert_eq!(tweeter.required_attenuation_db, 0.0);
    }
    let drivers = result
        .channels
        .get_mut("L")
        .unwrap()
        .drivers
        .as_mut()
        .unwrap();
    drivers[1].name = "woofer".into();
    assert!(super::electrical::assess(&result, 48000.0, std::path::Path::new(".")).is_err());
}

#[test]
fn target_tilt_validator_accepts_response_that_does_not_regress_from_target() {
    let baseline = result_with_channel_slopes(0.0, 0.0, 0.0);
    let option = result_with_channel_slopes(1.0, 0.8, -0.8);
    let config = empty_room_config();

    let (pass, detail) = validate_target_tilt(
        -0.8,
        &baseline,
        &config,
        &option,
        TargetTiltValidationOptions {
            num_options: 1,
            has_schroeder: false,
            has_broadband: false,
            has_excursion: false,
        },
    );

    assert!(pass, "{detail}");
}

#[test]
fn target_tilt_validator_rejects_response_that_regresses_from_target() {
    let baseline = result_with_channel_slopes(0.0, 0.0, 0.0);
    let option = result_with_channel_slopes(0.0, 1.0, -0.8);
    let config = empty_room_config();

    let (pass, _) = validate_target_tilt(
        -0.8,
        &baseline,
        &config,
        &option,
        TargetTiltValidationOptions {
            num_options: 1,
            has_schroeder: false,
            has_broadband: false,
            has_excursion: false,
        },
    );

    assert!(!pass);
}

#[test]
fn target_tilt_validator_rejects_wrong_target_curve_slope() {
    let baseline = result_with_channel_slopes(0.0, 0.0, 0.0);
    let option = result_with_channel_slopes(0.0, 0.0, 0.0);
    let config = empty_room_config();

    let (pass, _) = validate_target_tilt(
        -0.8,
        &baseline,
        &config,
        &option,
        TargetTiltValidationOptions {
            num_options: 1,
            has_schroeder: false,
            has_broadband: false,
            has_excursion: false,
        },
    );

    assert!(!pass);
}

#[test]
fn target_tilt_validator_does_not_exempt_excursion_regression() {
    let baseline = result_with_channel_slopes(0.0, 0.0, 0.0);
    let option = result_with_channel_slopes(1.6, 5.3, -0.8);
    let config = empty_room_config();

    let (without_excursion, _) = validate_target_tilt(
        -0.8,
        &baseline,
        &config,
        &option,
        TargetTiltValidationOptions {
            num_options: 3,
            has_schroeder: false,
            has_broadband: false,
            has_excursion: false,
        },
    );
    let (with_excursion, detail) = validate_target_tilt(
        -0.8,
        &baseline,
        &config,
        &option,
        TargetTiltValidationOptions {
            num_options: 3,
            has_schroeder: false,
            has_broadband: false,
            has_excursion: true,
        },
    );

    assert!(!without_excursion);
    assert!(
        !with_excursion,
        "excursion protection bypassed tilt gate: {detail}"
    );
}

#[test]
fn timbre_matching_validator_requires_reduced_normalized_spread() {
    let baseline = result_with_inter_channel_slope(3.0);
    let option = result_with_inter_channel_slope(1.0);
    let config = empty_room_config();
    let override_option = OptionOverride::InterChannelTimbreMatching {
        reference_channel: "C".to_string(),
    };

    let (pass, detail) = validate_option_effect(
        &override_option,
        &config,
        &baseline,
        &config,
        &option,
        std::slice::from_ref(&override_option),
    );

    assert!(pass, "{detail}");
}

#[test]
fn timbre_matching_validator_rejects_increased_normalized_spread() {
    let baseline = result_with_inter_channel_slope(1.0);
    let option = result_with_inter_channel_slope(3.0);
    let config = empty_room_config();
    let override_option = OptionOverride::InterChannelTimbreMatching {
        reference_channel: "C".to_string(),
    };

    let (pass, _) = validate_option_effect(
        &override_option,
        &config,
        &baseline,
        &config,
        &option,
        std::slice::from_ref(&override_option),
    );

    assert!(!pass);
}

#[test]
fn timbre_matching_validator_allows_small_parallel_drift_for_applied_stage() {
    let baseline = result_with_inter_channel_slope(1.0);
    let mut option = result_with_inter_channel_slope(1.02);
    option.metadata.stage_outcomes.push(StageOutcome {
        checks: Vec::new(),
        stage: "inter_channel_timbre_matching".to_string(),
        status: StageStatus::Applied,
        advisories: Vec::new(),
    });
    let config = empty_room_config();
    let override_option = OptionOverride::InterChannelTimbreMatching {
        reference_channel: "C".to_string(),
    };

    let (pass, detail) = validate_option_effect(
        &override_option,
        &config,
        &baseline,
        &config,
        &option,
        std::slice::from_ref(&override_option),
    );

    assert!(pass, "{detail}");
}

#[test]
fn scorecard_allows_small_roughness_regression_when_baseline_already_violates_limit() {
    let baseline = MetricScorecard {
        flat_loss: 10.0,
        peak_residual_db: 1.0,
        max_boost_db: 0.0,
        max_section_gain_db: 0.0,
        replay_bundle: None,
        electrical: None,
        correction_reverted: false,
        epa_preference: None,
        epa_sharpness: None,
        epa_roughness: Some(0.95),
        group_delay_std_ms: None,
    };
    let candidate = MetricScorecard {
        flat_loss: 9.0,
        peak_residual_db: 1.0,
        max_boost_db: 0.0,
        max_section_gain_db: 0.0,
        replay_bundle: None,
        electrical: None,
        correction_reverted: false,
        epa_preference: None,
        epa_sharpness: None,
        epa_roughness: Some(0.99),
        group_delay_std_ms: None,
    };

    let checks = compare_scorecards(&baseline, &candidate);
    let roughness = checks
        .iter()
        .find(|(name, _, _)| *name == "roughness")
        .expect("roughness check");

    assert!(roughness.1, "{}", roughness.2);
}

#[test]
fn scorecard_allows_absolute_slack_at_flat_loss_ratio_boundary() {
    let baseline = MetricScorecard {
        flat_loss: 9.0,
        peak_residual_db: 10.0,
        max_boost_db: 0.0,
        max_section_gain_db: 0.0,
        replay_bundle: None,
        electrical: None,
        correction_reverted: false,
        epa_preference: None,
        epa_sharpness: None,
        epa_roughness: None,
        group_delay_std_ms: None,
    };
    let candidate = MetricScorecard {
        flat_loss: 14.30,
        peak_residual_db: 10.0,
        max_boost_db: 0.0,
        max_section_gain_db: 0.0,
        replay_bundle: None,
        electrical: None,
        correction_reverted: false,
        epa_preference: None,
        epa_sharpness: None,
        epa_roughness: None,
        group_delay_std_ms: None,
    };

    let checks = compare_scorecards(&baseline, &candidate);
    let flat_loss = checks
        .iter()
        .find(|(name, _, _)| *name == "flat_loss")
        .expect("flat-loss check");
    assert!(flat_loss.1, "{}", flat_loss.2);
}

#[test]
fn qa_seed_is_stable_and_label_specific() {
    assert_eq!(qa_seed("case:a"), qa_seed("case:a"));
    assert_ne!(qa_seed("case:a"), qa_seed("case:b"));
}

#[test]
fn target_reshaping_options_are_only_tilt_and_broadband() {
    assert!(
        OptionOverride::TargetTilt {
            slope_db_per_octave: -0.8
        }
        .reshapes_target()
    );
    assert!(OptionOverride::BroadbandTargetMatching.reshapes_target());
    assert!(!OptionOverride::Psychoacoustic.reshapes_target());
    assert!(!OptionOverride::ExcursionProtection.reshapes_target());
    assert!(!OptionOverride::PhaseAlignment.reshapes_target());
    assert!(!OptionOverride::AsymmetricLoss.reshapes_target());
}

#[test]
fn registry_expectations_block_weak_or_overboosted_quality_results() {
    let mut results = vec![TestResult {
        label: "candidate".to_string(),
        pre_score: 10.0,
        scorecard: MetricScorecard {
            flat_loss: 9.9995,
            peak_residual_db: 1.0,
            max_boost_db: 12.5,
            max_section_gain_db: 3.0,
            replay_bundle: None,
            electrical: None,
            correction_reverted: false,
            epa_preference: None,
            epa_sharpness: None,
            epa_roughness: None,
            group_delay_std_ms: None,
        },
        pass: true,
        reason: "local checks passed".to_string(),
    }];
    super::enforce_registry_expectations(
        "quality/example",
        &["option_effect".to_string()],
        crate::roomeq_qa::registry::ScenarioExpect {
            improvement_min_pct: 0.01,
            max_post_score: 20.0,
            max_boost_db: 12.0,
            allow_safe_revert: false,
            gate_purpose: crate::roomeq_qa::registry::QaGatePurpose::Quality,
        },
        &mut results,
    );
    assert!(!results[0].pass);
    assert!(!results[0].reason.contains("improvement"));
    assert!(results[0].reason.contains("max boost"));
    assert!(results[0].reason.contains("registry=quality/example"));

    results[0].label = "candidate +50% max_db".to_string();
    results[0].pass = true;
    results[0].reason = "relationship checks passed".to_string();
    results[0].scorecard.flat_loss = 9.0;
    super::enforce_registry_expectations(
        "quality/max-db-probe",
        &["workflow".to_string()],
        crate::roomeq_qa::registry::ScenarioExpect {
            improvement_min_pct: 0.01,
            max_post_score: 20.0,
            max_boost_db: 12.0,
            allow_safe_revert: false,
            gate_purpose: crate::roomeq_qa::registry::QaGatePurpose::Quality,
        },
        &mut results,
    );
    assert!(
        !results[0].pass,
        "relaxed section bounds do not relax electrical limits"
    );

    results[0].pass = true;
    results[0].reason = "runtime safety fallback".to_string();
    results[0].pre_score = 22.0;
    results[0].scorecard.flat_loss = 22.0;
    results[0].scorecard.max_boost_db = 0.0;
    results[0].scorecard.correction_reverted = true;
    super::enforce_registry_expectations(
        "quality/allowed-revert",
        &["workflow".to_string()],
        crate::roomeq_qa::registry::ScenarioExpect {
            improvement_min_pct: 0.01,
            max_post_score: 20.0,
            max_boost_db: 12.0,
            allow_safe_revert: true,
            gate_purpose: crate::roomeq_qa::registry::QaGatePurpose::Safety,
        },
        &mut results,
    );
    assert!(results[0].pass);
    assert_eq!(results[0].outcome(), super::types::QaOutcome::Reverted);
}

#[test]
fn registry_functional_artifact_accepts_safe_revert() {
    let mut results = vec![TestResult {
        label: "measured artifact".to_string(),
        pre_score: 10.0,
        scorecard: MetricScorecard {
            flat_loss: 11.0,
            peak_residual_db: 1.0,
            max_boost_db: 3.0,
            max_section_gain_db: 3.0,
            replay_bundle: None,
            electrical: None,
            correction_reverted: true,
            epa_preference: None,
            epa_sharpness: None,
            epa_roughness: None,
            group_delay_std_ms: None,
        },
        pass: true,
        reason: "artifact and safety checks passed".to_string(),
    }];

    super::enforce_registry_expectations(
        "quality/measured-artifact",
        &["cross_mode".to_string(), "functional_artifact".to_string()],
        crate::roomeq_qa::registry::ScenarioExpect {
            improvement_min_pct: 0.01,
            max_post_score: 20.0,
            max_boost_db: 12.0,
            allow_safe_revert: false,
            gate_purpose: crate::roomeq_qa::registry::QaGatePurpose::Functional,
        },
        &mut results,
    );

    assert!(results[0].pass, "{}", results[0].reason);
    assert_eq!(results[0].outcome(), super::types::QaOutcome::Reverted);
}

#[test]
fn registry_correction_thresholds_skip_relationship_only_rows() {
    let mut results = vec![TestResult {
        label: "cross-mode relationship".to_string(),
        pre_score: 0.0,
        scorecard: MetricScorecard {
            flat_loss: 50.0,
            peak_residual_db: 0.0,
            max_boost_db: 50.0,
            max_section_gain_db: 0.0,
            replay_bundle: None,
            electrical: None,
            correction_reverted: false,
            epa_preference: None,
            epa_sharpness: None,
            epa_roughness: None,
            group_delay_std_ms: None,
        },
        pass: true,
        reason: "relationship-specific bound passed".to_string(),
    }];
    super::enforce_registry_expectations(
        "quality/cross-mode",
        &["cross_mode".to_string()],
        crate::roomeq_qa::registry::ScenarioExpect {
            improvement_min_pct: 0.01,
            max_post_score: 20.0,
            max_boost_db: 12.0,
            allow_safe_revert: false,
            gate_purpose: crate::roomeq_qa::registry::QaGatePurpose::Functional,
        },
        &mut results,
    );
    assert!(results[0].pass, "{}", results[0].reason);
}

#[test]
fn quality_maxeval_defaults_to_convergence_budget() {
    assert_eq!(
        parse_maxeval(&["roomeq-qa-quality".into()]).unwrap(),
        QA_MAXEVAL
    );
}

#[test]
fn quality_maxeval_accepts_positive_contract_budget() {
    let args = [
        "roomeq-qa-quality".into(),
        "--maxeval".into(),
        "1234".into(),
    ];
    assert_eq!(parse_maxeval(&args).unwrap(), 1234);
}

#[test]
fn strict_measured_maxeval_clamps_only_optimizer_iterations() {
    let mut config = RoomConfig::default();
    config.optimizer.algorithm = "autoeq:cmaes".to_string();
    config.optimizer.population = 20;
    config.optimizer.num_filters = 7;
    config.optimizer.max_iter = 600_000;
    config.optimizer.seed = Some(42);
    let mut expected = config.clone();
    expected.optimizer.max_iter = 15_000;

    clamp_strict_measured_maxeval(&mut config, 15_000);

    assert_eq!(
        serde_json::to_value(&config).unwrap(),
        serde_json::to_value(&expected).unwrap()
    );
}

#[test]
fn quality_maxeval_rejects_missing_zero_and_invalid_values() {
    for args in [
        vec!["roomeq-qa-quality".into(), "--maxeval".into()],
        vec!["roomeq-qa-quality".into(), "--maxeval".into(), "0".into()],
        vec![
            "roomeq-qa-quality".into(),
            "--maxeval".into(),
            "invalid".into(),
        ],
    ] {
        assert!(parse_maxeval(&args).is_err(), "accepted {args:?}");
    }
}

#[test]
fn quality_seed_runs_defaults_to_convergence_distribution() {
    assert_eq!(parse_seed_runs(&["roomeq-qa-quality".into()]).unwrap(), 5);
}

#[test]
fn quality_seed_runs_accepts_single_contract_seed() {
    let args = ["roomeq-qa-quality".into(), "--seed-runs".into(), "1".into()];
    assert_eq!(parse_seed_runs(&args).unwrap(), 1);
}

#[test]
fn quality_seed_runs_rejects_unsupported_values() {
    for args in [
        vec!["roomeq-qa-quality".into(), "--seed-runs".into()],
        vec!["roomeq-qa-quality".into(), "--seed-runs".into(), "2".into()],
        vec![
            "roomeq-qa-quality".into(),
            "--seed-runs".into(),
            "invalid".into(),
        ],
    ] {
        assert!(parse_seed_runs(&args).is_err(), "accepted {args:?}");
    }
}

#[test]
fn cross_mode_rms_aligns_distinct_supported_grids() {
    let reference = Curve {
        freq: ndarray::arr1(&[100.0, 200.0, 300.0, 400.0, 500.0]),
        spl: ndarray::arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]),
        ..Default::default()
    };
    let shifted = Curve {
        freq: ndarray::arr1(&[50.0, 150.0, 250.0, 350.0, 450.0, 550.0]),
        spl: ndarray::arr1(&[6.5, 7.5, 8.5, 9.5, 10.5, 11.5]),
        ..Default::default()
    };
    assert!(
        level_matched_rms_curve_difference_db(&reference, &shifted, 100.0, 500.0).unwrap() < 1e-12
    );
}
