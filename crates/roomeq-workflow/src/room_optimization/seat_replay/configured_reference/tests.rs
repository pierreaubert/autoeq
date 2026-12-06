
use super::super::replay::replay;
use super::super::types::ReplayContext;
use super::configured::configured_selection_metrics;
use super::configured_comparison::ConfiguredComparison;
use super::configured_comparison::attach_configured_comparison;
use super::helpers::graph_hash;
use super::restore::reference_graph;
use crate::evidence_intake::Capture;
use autoeq_core::Curve;
use roomeq_model::{MeasurementSource, RoomConfig, SpeakerConfig};
use std::collections::{BTreeMap, HashMap};

#[test]
fn configured_excursion_reference_is_frozen_and_conditions_its_target() {
    let raw = Curve {
        freq: ndarray::array![20.0, 100.0, 1000.0, 20000.0],
        spl: ndarray::Array1::from_elem(4, 80.0),
        phase: Some(ndarray::Array1::zeros(4)),
        ..Curve::default()
    };
    let mut config = RoomConfig::default();
    config.speakers.insert(
        "L".into(),
        SpeakerConfig::Single(MeasurementSource::InMemory(raw.clone())),
    );
    config.optimizer.excursion_protection = Some(roomeq_model::ExcursionProtectionConfig {
        enabled: true,
        auto_detect_f3: false,
        manual_f3_hz: Some(50.0),
        ..Default::default()
    });
    let captures = vec![Capture {
        channel: "L".into(),
        driver: None,
        curves: vec![raw],
        seat_labels: None,
    }];
    let directory = tempfile::tempdir().unwrap();
    let mut hashes = Vec::new();
    for cutoff in [100.0, 1000.0] {
        let mut candidate = crate::test_fixtures::single_channel_room_result("L");
        let mut altered = config.clone();
        altered
            .optimizer
            .excursion_protection
            .as_mut()
            .unwrap()
            .manual_f3_hz = Some(cutoff);
        let filters = roomeq_engine::channel_preprocessing::generate_excursion_filters(
            &altered,
            &captures[0].curves[0],
            48000.0,
        );
        candidate.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_labeled_eq_plugin(
                &filters,
                "excursion_protection",
            )];
        let comparison = ConfiguredComparison::new(
            &candidate,
            &captures,
            &HashMap::new(),
            &config,
            48000.0,
            directory.path(),
        );
        let baseline = comparison.prepare_baseline("training", "L", 0).unwrap();
        assert_eq!(baseline.observation.optimizer.min_freq, 20.0);
        assert_eq!(baseline.observation.optimizer.max_freq, 20000.0);
        for (measured, target) in baseline.pre.curve.spl.iter().zip(&baseline.target.spl) {
            assert!((measured - target).abs() < 1e-8);
        }
        hashes.push(comparison.digest.unwrap());
    }
    assert_eq!(hashes[0], hashes[1]);
}

#[test]
fn explicit_topology_reference_rebuilds_declared_bands_without_optimized_alignment() {
    let config: RoomConfig = serde_json::from_str(include_str!(
        "../../../../../../data_tests/roomeq/measured/2.2_sigberg3/recordings.json"
    ))
    .unwrap();
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let mut raw = result.channel_results["L"].initial_curve.clone();
    raw.phase = Some(ndarray::Array1::zeros(raw.freq.len()));
    let mut physical = BTreeMap::new();
    for input in ["L", "R"] {
        let SpeakerConfig::Topology(topology) = &config.speakers[input] else {
            panic!("measured Sigberg3 uses explicit topology");
        };
        let mut chain = roomeq_engine::output::build_multidriver_dsp_chain_with_curves(
            input,
            &[3.0, -2.0],
            &[12.0, 7.0],
            Some(&[true, false]),
            &[80.0],
            "LR24",
            &[],
            None,
            Some(&raw),
            Some(&raw),
            None,
        );
        for (driver, declared) in chain
            .drivers
            .as_mut()
            .unwrap()
            .iter_mut()
            .zip(&topology.drivers)
        {
            driver.name = declared.id.clone();
            physical.insert(driver.name.clone(), vec![raw.clone()]);
        }
        result.channels.insert(input.into(), chain);
    }
    let directory = tempfile::tempdir().unwrap();
    let context = ReplayContext {
        config: &config,
        partition: "training",
        fs: 48000.0,
        dir: directory.path(),
    };
    let first = reference_graph(&result, &config).unwrap();
    let (baseline, _) = replay(&first, &physical, "L", 0, false, &context).unwrap();
    for chain in result.channels.values_mut() {
        for driver in chain.drivers.as_mut().unwrap() {
            driver.plugins = vec![roomeq_engine::output::create_gain_plugin(-6.0)];
        }
    }
    let second = reference_graph(&result, &config).unwrap();
    assert_eq!(graph_hash(&first).unwrap(), graph_hash(&second).unwrap());
    let (repeated, _) = replay(&second, &physical, "L", 0, false, &context).unwrap();
    assert_eq!(baseline.curve.spl, repeated.curve.spl);
    for chain in first.channels.values() {
        let drivers = chain.drivers.as_ref().unwrap();
        for (index, driver) in drivers.iter().enumerate() {
            assert_eq!(driver.plugins.len(), 1);
            assert_eq!(driver.plugins[0].plugin_type, "crossover");
            let params = &driver.plugins[0].parameters;
            assert_eq!(params["output"], if index == 0 { "low" } else { "high" });
            assert!(
                (params["frequency"].as_f64().unwrap() - (40.0_f64 * 100.0).sqrt()).abs() < 1e-10
            );
        }
    }
    result
        .channels
        .get_mut("L")
        .unwrap()
        .drivers
        .as_mut()
        .unwrap()[0]
        .name = "unknown".into();
    assert!(reference_graph(&result, &config).is_err());
}

#[test]
fn configured_reference_accepts_cardioid_and_dba_topologies() {
    // Cardioid/DBA deliver ordinary per-channel driver chains like
    // MultiSub; excluding them made configured comparison (and final
    // candidate selection) unavailable for every such system.
    let raw = Curve {
        freq: ndarray::array![20.0, 100.0, 1000.0, 20000.0],
        spl: ndarray::Array1::from_elem(4, 80.0),
        phase: Some(ndarray::Array1::zeros(4)),
        ..Curve::default()
    };
    let result = crate::test_fixtures::single_channel_room_result("L");
    let mut cardioid = RoomConfig::default();
    cardioid.speakers.insert(
        "subs".into(),
        SpeakerConfig::Cardioid(Box::new(roomeq_model::CardioidConfig {
            name: "subs".into(),
            speaker_name: None,
            front: MeasurementSource::InMemory(raw.clone()),
            rear: MeasurementSource::InMemory(raw.clone()),
            separation_meters: 1.0,
        })),
    );
    assert!(reference_graph(&result, &cardioid).is_ok());
    let mut dba = RoomConfig::default();
    dba.speakers.insert(
        "subs".into(),
        SpeakerConfig::Dba(roomeq_model::DBAConfig {
            name: "subs".into(),
            speaker_name: None,
            front: vec![MeasurementSource::InMemory(raw.clone())],
            rear: vec![MeasurementSource::InMemory(raw)],
        }),
    );
    assert!(reference_graph(&result, &dba).is_ok());
}

#[test]
fn configured_routed_reference_is_independent_of_candidate_controls() {
    let mut config: RoomConfig = serde_json::from_str(include_str!(
        "../../../../../../data_tests/roomeq/measured/2.2_genelec/recordings.json"
    ))
    .unwrap();
    let crossovers = config.crossovers.as_mut().unwrap();
    crossovers.get_mut("bass_xover1").unwrap().frequency = Some(80.0);
    crossovers.get_mut("bass_xover2").unwrap().frequency = Some(120.0);
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    for name in ["R", "Sub1", "Sub2"] {
        let extra = crate::test_fixtures::single_channel_room_result(name);
        result.channels.extend(extra.channels);
        result.channel_results.extend(extra.channel_results);
    }
    result.metadata.bass_management =
        roomeq_engine::home_cinema::bass_management_report(&config, None, false);
    let mut physical = BTreeMap::new();
    for name in ["L", "R", "Sub1", "Sub2"] {
        let mut raw = result.channel_results[name].initial_curve.clone();
        raw.phase = Some(ndarray::Array1::zeros(raw.freq.len()));
        physical.insert(name.into(), vec![raw]);
    }
    let directory = tempfile::tempdir().unwrap();
    let context = ReplayContext {
        config: &config,
        partition: "training",
        fs: 48000.0,
        dir: directory.path(),
    };
    let mut references = Vec::new();
    for variation in [1.0, 2.0] {
        let graph = result
            .metadata
            .bass_management
            .as_mut()
            .unwrap()
            .routing_graph
            .as_mut()
            .unwrap();
        for route in &mut graph.routes {
            route.low_pass_hz = Some(70.0 * variation);
            route.high_pass_hz = Some(70.0 * variation);
            route.gain_db = -variation;
            route.gain_linear = 10.0_f64.powf(-variation / 20.0);
            route.matrix_gain = route.gain_linear;
            route.delay_ms = variation;
            route.polarity_inverted = variation == 2.0;
        }
        graph.input_trim_db.insert("L".into(), -variation);
        result.channels.get_mut("Sub1").unwrap().plugins =
            vec![roomeq_engine::output::create_gain_plugin(-variation)];
        let reference = reference_graph(&result, &config).unwrap();
        let graph = reference
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .as_ref()
            .unwrap();
        for (output, frequency) in [("Sub1", 80.0), ("Sub2", 120.0)] {
            assert!(graph.routes.iter().any(|route| {
                route.destination == output
                    && route.route_kind == "redirected_bass_lowpass_to_sub"
                    && route.low_pass_hz.is_none()
            }));
            let physical = &reference.channels[output].plugins;
            assert!(
                physical
                    .iter()
                    .any(|plugin| plugin.plugin_type == "crossover"
                        && plugin.parameters["room_eq_stage"] == "post_route"
                        && plugin.parameters["frequency"].as_f64() == Some(frequency))
            );
        }
        let (baseline, _) = replay(&reference, &physical, "L", 0, false, &context).unwrap();
        references.push((graph_hash(&reference).unwrap(), baseline.curve.spl));
    }
    assert_eq!(references[0], references[1]);
    // Stereo has no LFE input. On the same physical topology in home
    // cinema, LFE must traverse both its program low-pass and the physical
    // output's configured low-pass.
    let mut cinema = config.clone();
    cinema.system.as_mut().unwrap().model = roomeq_model::SystemModel::HomeCinema;
    let reference = reference_graph(&result, &cinema).unwrap();
    let graph = reference
        .metadata
        .bass_management
        .as_ref()
        .unwrap()
        .routing_graph
        .as_ref()
        .unwrap();
    for (output, frequency) in [("Sub1", 80.0), ("Sub2", 120.0)] {
        assert!(
            reference.channels[output]
                .plugins
                .iter()
                .any(|plugin| plugin.plugin_type == "crossover"
                    && plugin.parameters["frequency"].as_f64() == Some(frequency))
        );
        assert!(graph.routes.iter().any(|route| route.destination == output
            && route.route_kind == "lfe_lowpass_to_sub"
            && route.low_pass_hz == Some(120.0)));
    }
    // Genelec's optimized FIR routing drives both declared subs from each
    // main, while the configured reference uses stereo branch membership.
    for (key, output) in [
        ("L", "L"),
        ("R", "R"),
        ("subs_1", "Sub1"),
        ("subs_2", "Sub2"),
    ] {
        config.speakers.insert(
            key.into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(physical[output][0].clone())),
        );
    }
    result = reference_graph(&result, &config).unwrap();
    let graph = result
        .metadata
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap();
    let mut additional = graph
        .routes
        .iter()
        .find(|route| route.source_channel == "L" && route.destination == "Sub1")
        .unwrap()
        .clone();
    additional.destination = "Sub2".into();
    additional.destination_index = graph
        .output_channels
        .iter()
        .position(|name| name == "Sub2")
        .unwrap();
    additional.post_chain_channel = Some("Sub2".into());
    graph.routes.push(additional);
    let captures = super::super::capture_training(&config).unwrap();
    let raw = &physical["L"][0];
    result.metadata.correction_acceptance = Some(
        roomeq_engine::quality::evaluate_correction_acceptance(
            raw,
            raw,
            raw,
            None,
            roomeq_model::CorrectionAcceptancePolicy::RuntimeSafety,
        )
        .unwrap(),
    );
    result
        .metadata
        .correction_acceptance
        .as_mut()
        .unwrap()
        .runtime_policy = Some(roomeq_model::RuntimeAcceptancePolicy::for_output_class(
        roomeq_model::RuntimeOutputClass::LowLatencyIir,
    ));
    let baseline = result.clone();
    super::super::validate_candidate_final_seats(
        &mut result,
        &baseline,
        &captures,
        &HashMap::new(),
        &config,
        48000.0,
        directory.path(),
    )
    .unwrap();
    attach_configured_comparison(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48000.0,
        directory.path(),
    );
    let comparison = result
        .metadata
        .correction_acceptance
        .as_ref()
        .unwrap()
        .acoustic_quality
        .as_ref()
        .unwrap()
        .training
        .configured_baseline
        .as_ref()
        .unwrap();
    assert!(
        comparison.unavailable.is_empty(),
        "{:?}",
        comparison.unavailable
    );
    let left = comparison
        .residuals
        .iter()
        .find(|residual| residual.score.logical_input.as_deref() == Some("L"))
        .unwrap();
    assert_eq!(left.physical_outputs, ["L", "Sub1"]);
    assert_eq!(left.delivered_physical_outputs, ["L", "Sub1", "Sub2"]);
    assert!(left.score.post_covers_baseline_grid);

    // Gain ownership metadata cannot change the measured transfer used by
    // a frozen routed comparison. Both graphs deliver the same -1 dB trim.
    let frozen = ConfiguredComparison::new(
        &result,
        &captures,
        &HashMap::new(),
        &config,
        48000.0,
        directory.path(),
    );
    let mut scores = Vec::new();
    for label in [
        "probe_gain",
        "automatic_input_level_alignment",
        "post_dsp_input_level_alignment",
        "final_channel_level_alignment",
    ] {
        let mut candidate = result.clone();
        let mut gain = roomeq_engine::output::create_gain_plugin(-1.0);
        gain.parameters["label"] = serde_json::json!(label);
        gain.parameters["room_eq_stage"] = serde_json::json!("pre_route");
        candidate
            .channels
            .get_mut("L")
            .unwrap()
            .plugins
            .insert(0, gain);
        frozen.attach(&mut candidate);
        let comparison = candidate
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .acoustic_quality
            .as_ref()
            .unwrap()
            .training
            .configured_baseline
            .as_ref()
            .unwrap();
        assert!(
            comparison.unavailable.is_empty(),
            "{:?}",
            comparison.unavailable
        );
        scores.push(
            comparison
                .residuals
                .iter()
                .find(|row| row.score.logical_input.as_deref() == Some("L"))
                .unwrap()
                .score
                .post_weighted_rms_db
                .unwrap(),
        );
    }
    assert!(
        scores.iter().all(|score| (score - scores[0]).abs() < 1e-10),
        "{scores:?}"
    );

    // A relative-level target must not change its shape score at the
    // independent final-alignment trim limit. Pure gain still records a
    // playback change and cannot supply primary acoustic improvement.
    assert!(
        frozen
            .prepare_baseline("training", "L", 0)
            .unwrap()
            .normalize_level
    );
    for attenuation in [1.999, 2.001] {
        let mut candidate = frozen.reference.as_ref().unwrap().clone();
        candidate.metadata.correction_acceptance = result.metadata.correction_acceptance.clone();
        let mut gain = roomeq_engine::output::create_gain_plugin(-attenuation);
        gain.parameters["room_eq_stage"] = serde_json::json!("pre_route");
        candidate
            .channels
            .get_mut("L")
            .unwrap()
            .plugins
            .insert(0, gain);
        frozen.attach(&mut candidate);
        let report = candidate.metadata.correction_acceptance.as_ref().unwrap();
        let comparison = report
            .acoustic_quality
            .as_ref()
            .unwrap()
            .training
            .configured_baseline
            .as_ref()
            .unwrap();
        assert!(
            comparison.unavailable.is_empty(),
            "{:?}",
            comparison.unavailable
        );
        let left = comparison
            .residuals
            .iter()
            .find(|row| row.score.logical_input.as_deref() == Some("L"))
            .unwrap();
        assert!(left.score.improvement_db.unwrap().abs() < 1e-8, "{left:?}");
        assert!((left.score.post_reference_gain_db - attenuation).abs() < 1e-8);
        assert!(
            configured_selection_metrics(report)
                .unwrap()
                .training_improvement_db
                .abs()
                < 1e-8
        );
    }
}

#[test]
fn configured_reference_does_not_inherit_candidate_output_safety() {
    let mut reference_hashes = Vec::new();
    let mut native_hashes = Vec::new();
    for attenuation in [0.1, 0.2] {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let mut curve = result.channel_results["L"].initial_curve.clone();
        curve.phase = Some(ndarray::Array1::zeros(curve.freq.len()));
        let channel = result.channel_results.get_mut("L").unwrap();
        channel.initial_curve = curve.clone();
        channel.final_curve = curve.clone();
        let chain = result.channels.get_mut("L").unwrap();
        chain.initial_curve = Some((&curve).into());
        chain.target_curve = Some((&curve).into());
        let mut safety = roomeq_engine::output::create_gain_plugin(-attenuation);
        safety.parameters["room_eq_safety_gain"] = serde_json::json!(true);
        safety.parameters["room_eq_stage"] = serde_json::json!("post_route");
        chain.plugins.push(safety);
        let mut config = RoomConfig::default();
        config.optimizer.min_freq = 20.0;
        config.optimizer.max_freq = 20000.0;
        config.speakers.insert(
            "L".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(curve)),
        );
        let captures = super::super::capture_training(&config).unwrap();
        let directory = tempfile::tempdir().unwrap();
        super::super::super::finalization::rebuild(
            &mut result,
            &config,
            &HashMap::new(),
            48000.0,
            directory.path(),
        )
        .unwrap();
        let baseline = result.clone();
        super::super::validate_candidate_final_seats(
            &mut result,
            &baseline,
            &captures,
            &HashMap::new(),
            &config,
            48000.0,
            directory.path(),
        )
        .unwrap();
        let before = result.metadata.correction_acceptance.clone().unwrap();
        native_hashes.push(
            before
                .acoustic_quality
                .as_ref()
                .unwrap()
                .training
                .frozen_grid_residual[0]
                .baseline_samples_sha256
                .clone(),
        );
        let shared = ConfiguredComparison::new(
            &result,
            &captures,
            &HashMap::new(),
            &config,
            48000.0,
            directory.path(),
        );
        shared.attach(&mut result);
        let first_receipt = result.metadata.correction_acceptance.clone();
        shared.attach(&mut result);
        assert_eq!(first_receipt, result.metadata.correction_acceptance);
        assert_eq!(shared.baselines.lock().unwrap().len(), 1);
        let after = result.metadata.correction_acceptance.as_ref().unwrap();
        assert_eq!(before.accepted, after.accepted);
        assert_eq!(before.metrics, after.metrics);
        assert_eq!(before.violations, after.violations);
        let comparison = after
            .acoustic_quality
            .as_ref()
            .unwrap()
            .training
            .configured_baseline
            .as_ref()
            .unwrap();
        assert!(
            comparison.unavailable.is_empty(),
            "{:?}",
            comparison.unavailable
        );
        assert_eq!(comparison.residuals.len(), 1);
        let residual = &comparison.residuals[0].score;
        assert!(residual.pre_weighted_rms_db.abs() < 1e-9);
        assert!((residual.post_weighted_rms_db.unwrap() - attenuation).abs() < 1e-8);
        let metrics = configured_selection_metrics(after).unwrap();
        assert!((metrics.training_improvement_db + attenuation).abs() < 1e-8);
        assert!((metrics.mean_post_db - attenuation).abs() < 1e-8);
        let mut misleading_native = after.clone();
        misleading_native.metrics.improvement_db = 100.0;
        misleading_native.metrics.post_target_weighted_rms_db = 0.0;
        let unchanged = configured_selection_metrics(&misleading_native).unwrap();
        assert_eq!(
            metrics.training_improvement_db,
            unchanged.training_improvement_db
        );
        assert_eq!(metrics.mean_post_db, unchanged.mean_post_db);
        let mut incomplete = after.clone();
        incomplete
            .acoustic_quality
            .as_mut()
            .unwrap()
            .training
            .configured_baseline
            .as_mut()
            .unwrap()
            .unavailable
            .push("missing branch".into());
        assert!(configured_selection_metrics(&incomplete).is_err());
        let mut incomplete = after.clone();
        incomplete
            .acoustic_quality
            .as_mut()
            .unwrap()
            .training
            .configured_baseline
            .as_mut()
            .unwrap()
            .residuals[0]
            .score
            .post_covers_baseline_grid = false;
        assert!(configured_selection_metrics(&incomplete).is_err());
        reference_hashes.push((
            comparison.playback_graph_sha256.clone(),
            residual.baseline_samples_sha256.clone(),
        ));
    }
    assert_eq!(reference_hashes[0], reference_hashes[1]);
    assert_ne!(native_hashes[0], native_hashes[1]);
}
