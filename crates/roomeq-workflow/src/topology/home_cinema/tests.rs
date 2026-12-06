
#[cfg(test)]
pub(super) mod post_dsp_level_tests {

    use super::super::{
        apply::apply_gain_to_main_chain, apply::apply_output_safety_gain,
        apply::calibrate_post_dsp_input_levels, helpers::average_spl,
        physical::physical_sub_tonal_objective_curve, realize::realize_routed_main_training_branch,
        realize::realize_routed_sub_training_branch, realize::realize_source_pre_route_transfer,
        reconstruct::reconstruct_deployed_source_curves, stage::stage_main_correction_plugins,
        stage::stage_sub_correction_plugins,
    };
    use roomeq_engine::Curve;
    use roomeq_engine::topology::{mark_plugin_stage, mark_route_owned_plugin};
    use roomeq_engine::{bass_management as engine_bass_management, output, response};
    use roomeq_model::{
        BassManagementMatrix, BassManagementRoute, BassManagementRoutingGraph, ChannelDspChain,
        CurveData,
    };
    use std::collections::HashMap;

    fn curve(level: f64) -> Curve {
        let frequencies = ndarray::array![20.0, 40.0, 80.0, 100.0, 200.0, 400.0];
        Curve {
            spl: ndarray::Array1::from_elem(frequencies.len(), level),
            phase: Some(ndarray::Array1::zeros(frequencies.len())),
            freq: frequencies,
            ..Curve::default()
        }
    }

    #[test]
    fn common_post_eq_preserves_inherited_crossover_cancellation() {
        let config = roomeq_model::RoomConfig::default();
        let main = curve(0.0);
        let mut bass = main.clone();
        bass.phase.as_mut().unwrap().fill(160.0);
        let before =
            super::super::post::post_eq_crossover_cancellation(&config, "L", &main, &bass, 80.0)
                .unwrap();
        let filters = [math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            80.0,
            48_000.0,
            1.0,
            6.0,
        )];
        let transfer =
            roomeq_engine::response::compute_peq_complex_response(&filters, &main.freq, 48_000.0);
        let main_after = roomeq_engine::response::apply_complex_response(&main, &transfer);
        let bass_after = roomeq_engine::response::apply_complex_response(&bass, &transfer);
        let after = super::super::post::post_eq_crossover_cancellation(
            &config,
            "L",
            &main_after,
            &bass_after,
            80.0,
        )
        .unwrap();
        let sum_before = roomeq_engine::topology::complex_sum_mains(&[&main, &bass]);
        let sum_after = roomeq_engine::topology::complex_sum_mains(&[&main_after, &bass_after]);
        assert!((after.final_db - before.final_db).abs() < 1e-9);
        assert!((sum_after.spl[2] - sum_before.spl[2] - 6.0).abs() < 1e-9);
        assert!(!before.accepted && !after.accepted);
    }

    #[test]
    fn post_eq_cancellation_checks_mismatched_grids_and_missing_phase() {
        let config = roomeq_model::RoomConfig::default();
        let main = curve(0.0);
        let mut bass = Curve {
            freq: ndarray::array![20.0, 80.0, 200.0, 400.0],
            spl: ndarray::Array1::from_elem(4, -12.0),
            phase: Some(ndarray::Array1::from_elem(4, 180.0)),
            ..Curve::default()
        };
        let before =
            super::super::post::post_eq_crossover_cancellation(&config, "L", &main, &bass, 80.0)
                .expect("different grids still provide cancellation evidence");
        assert!(before.accepted);
        // A sub boost brings the opposite-phase branches closer in level.
        // The old Post-EQ screening silently lost this evidence on unequal grids.
        bass.spl.fill(-6.0);
        let after =
            super::super::post::post_eq_crossover_cancellation(&config, "L", &main, &bass, 80.0)
                .expect("boosted sub must also be assessed");
        assert!(!after.accepted);
        assert!(after.final_db > 6.0);
        bass.phase = None;
        assert!(
            super::super::post::post_eq_crossover_cancellation(&config, "L", &main, &bass, 80.0)
                .is_none()
        );
    }

    #[test]
    fn calibration_uses_shared_passband_not_bass_correction_bounds() {
        let mut left = Curve {
            freq: ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 192),
            spl: ndarray::Array1::from_elem(192, 80.0),
            ..Curve::default()
        };
        let mut right = left.clone();
        for ((frequency, left_level), right_level) in left
            .freq
            .iter()
            .zip(left.spl.iter_mut())
            .zip(right.spl.iter_mut())
        {
            // Different room bass must not turn into broadband level trims.
            if *frequency < 200.0 {
                *left_level += 10.0;
                *right_level -= 10.0;
            }
            // A limited-band surround need not extend to 16 or 20 kHz.
            if *frequency > 4_000.0 {
                *right_level -= 50.0;
            }
        }
        let roles = vec!["L".to_string(), "R".to_string()];
        let curves = HashMap::from([("L".into(), left), ("R".into(), right)]);
        let band = super::super::main::main_level_alignment_band(&curves, &roles, 120.0).unwrap();
        assert!(band.0 >= 240.0 && band.1 <= 2_000.0);
        assert!(band.1 >= 2.0 * band.0);
        assert!((average_spl(&curves["L"], band) - average_spl(&curves["R"], band)).abs() < 0.01);
    }

    #[test]
    fn calibration_refuses_disjoint_passbands_instead_of_using_eq_bounds() {
        let mut low = curve(80.0);
        low.freq = ndarray::array![20.0, 40.0, 60.0, 80.0, 100.0, 120.0];
        let mut high = curve(80.0);
        high.freq = ndarray::array![500.0, 800.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0];
        let curves = HashMap::from([("L".into(), low), ("R".into(), high)]);
        assert!(
            super::super::main::main_level_alignment_band(&curves, &["L".into(), "R".into()], 80.0)
                .is_err()
        );
    }

    #[test]
    fn calibration_ignores_bass_mode_below_search_range() {
        // Measured 2.2_genelec mains carry a +20 dB room mode near 41 Hz.
        // The mode sits below twice the crossover, so it must not set the
        // passband reference and veto the shared midrange octave.
        let mut left = Curve {
            freq: ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 192),
            spl: ndarray::Array1::from_elem(192, 80.0),
            ..Curve::default()
        };
        for (frequency, level) in left.freq.iter().zip(left.spl.iter_mut()) {
            if *frequency < 60.0 {
                *level += 20.0;
            }
        }
        let right = left.clone();
        let curves = HashMap::from([("L".into(), left), ("R".into(), right)]);
        let band =
            super::super::main::main_level_alignment_band(&curves, &["L".into(), "R".into()], 72.0)
                .unwrap();
        assert!(band.0 >= 144.0 && band.1 <= 2_000.0);
        assert!(band.1 >= 2.0 * band.0);
    }

    #[test]
    fn post_eq_output_guard_retains_bass_below_main_scoring_band() {
        use super::super::post::post_eq_useful_output_loss;
        let before = curve(80.0);
        let mut after = before.clone();
        for (frequency, level) in after.freq.iter().zip(after.spl.iter_mut()) {
            if *frequency <= 80.0 {
                *level -= 20.0;
            }
        }
        assert!(
            post_eq_useful_output_loss(&before, &after, Some(&before), 20.0, 400.0).unwrap() > 10.0
        );
        assert_eq!(
            post_eq_useful_output_loss(&before, &after, Some(&before), 100.0, 400.0).unwrap(),
            0.0
        );
        assert_eq!(
            post_eq_useful_output_loss(&before, &before, Some(&before), 20.0, 400.0).unwrap(),
            0.0
        );
        let peak = curve(95.0);
        assert_eq!(
            post_eq_useful_output_loss(&peak, &before, Some(&before), 20.0, 400.0).unwrap(),
            0.0
        );
    }

    fn chain(name: &str, initial: Curve, final_curve: Option<Curve>) -> ChannelDspChain {
        ChannelDspChain {
            physical_correction_target: None,
            channel: name.to_string(),
            plugins: Vec::new(),
            drivers: None,
            initial_curve: Some(CurveData::from(&initial)),
            final_curve: final_curve.as_ref().map(CurveData::from),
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
            early_late_curves: None,
            target_curve: None,
        }
    }

    #[test]
    fn frozen_ir_provider_resolves_multiple_exact_resources_without_path_fallback() {
        use roomeq_engine::dsp_realization::ConvolutionIrProvider;

        struct FrozenIrs {
            requests: Vec<(String, u32)>,
        }

        impl ConvolutionIrProvider for FrozenIrs {
            fn taps(
                &mut self,
                ir_file: &str,
                sample_rate: u32,
            ) -> roomeq_engine::error::Result<&[f64]> {
                self.requests.push((ir_file.to_string(), sample_rate));
                match ir_file {
                    "frozen/main.wav" => Ok(&[1.0, 0.25]),
                    "frozen/sub.wav" => Ok(&[1.0, -0.125]),
                    other => Err(roomeq_engine::error::AutoeqError::InvalidConfiguration {
                        message: format!("unexpected frozen IR key {other}"),
                    }),
                }
            }
        }

        let mut dsp_chain = chain("L", curve(60.0), None);
        dsp_chain.plugins = ["frozen/main.wav", "frozen/sub.wav"]
            .into_iter()
            .map(roomeq_engine::output::create_convolution_plugin)
            .collect();
        let mut frozen = FrozenIrs {
            requests: Vec::new(),
        };
        let input = curve(0.0);
        let output = {
            let mut provider = Some(&mut frozen);
            super::super::apply::apply_reconstruction_chain(
                &dsp_chain,
                &input,
                48_000.0,
                std::path::Path::new("/must/not/be/read"),
                Some(&[9.0]),
                &mut provider,
            )
            .expect("both exact frozen IR keys are resolved by the provider")
        };

        assert!(frozen.requests.len() >= 2);
        assert_eq!(frozen.requests.len() % 2, 0);
        let (pairs, remainder) = frozen.requests.as_chunks::<2>();
        assert!(remainder.is_empty());
        for pair in pairs {
            assert_eq!(pair[0], ("frozen/main.wav".into(), 48_000));
            assert_eq!(pair[1], ("frozen/sub.wav".into(), 48_000));
        }
        assert_ne!(output.spl, input.spl);
    }

    fn low_route(source: &str, source_index: usize) -> BassManagementRoute {
        BassManagementRoute {
            group_id: None,
            source_channel: source.to_string(),
            source_index,
            destination: "LFE".to_string(),
            destination_index: 2,
            pre_chain_channel: Some("LFE".to_string()),
            post_chain_channel: Some("LFE".to_string()),
            route_kind: if source == "LFE" {
                "lfe_lowpass_to_sub".to_string()
            } else {
                "redirected_bass_lowpass_to_sub".to_string()
            },
            crossover_type: "LR24".to_string(),
            high_pass_hz: None,
            low_pass_hz: Some(80.0),
            gain_db: 0.0,
            gain_linear: 1.0,
            matrix_gain: 1.0,
            delay_ms: 0.0,
            polarity_inverted: false,
        }
    }

    fn recalibration_fixture(
        route_gain_db: f64,
    ) -> (
        roomeq_engine::room_result::RoomOptimizationResult,
        roomeq_model::RoomConfig,
    ) {
        use roomeq_model::{
            BassManagementConfig, CrossoverConfig, MeasurementSource, RoomConfig, SpeakerConfig,
            SubwooferCrossoverRef, SubwooferOutput, SubwooferStrategy, SubwooferSystemConfig,
            SystemConfig, SystemModel,
        };

        let left = curve(80.0);
        let right = curve(80.0);
        let sub = curve(70.0);
        let mut config = RoomConfig::default();
        config.system = Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: HashMap::from([
                ("L".to_string(), "left".to_string()),
                ("R".to_string(), "right".to_string()),
            ]),
            subwoofers: Some(SubwooferSystemConfig {
                config: SubwooferStrategy::Single,
                routing: Default::default(),
                outputs: vec![SubwooferOutput {
                    id: "Sub1".to_string(),
                    speaker: "sub".to_string(),
                }],
                crossover: Some(SubwooferCrossoverRef::Shared("bass".to_string())),
            }),
            bass_management: Some(BassManagementConfig {
                headroom_margin_db: 10.0,
                ..Default::default()
            }),
            ..Default::default()
        });
        config.crossovers = Some(HashMap::from([(
            "bass".to_string(),
            CrossoverConfig {
                crossover_type: "LR24".to_string(),
                frequency: Some(80.0),
                frequencies: None,
                frequency_range: None,
            },
        )]));
        for (name, measured) in [("left", &left), ("right", &right), ("sub", &sub)] {
            config.speakers.insert(
                name.to_string(),
                SpeakerConfig::Single(MeasurementSource::InMemory(measured.clone())),
            );
        }

        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let channel_template = result.channel_results["L"].clone();
        for (role, measured) in [("L", &left), ("R", &right), ("Sub1", &sub)] {
            if !result.channels.contains_key(role) {
                result.channels.insert(
                    role.to_string(),
                    chain(role, measured.clone(), Some(measured.clone())),
                );
            }
            let channel = result
                .channel_results
                .entry(role.to_string())
                .or_insert_with(|| channel_template.clone());
            channel.name = role.to_string();
            channel.initial_curve = measured.clone();
            channel.final_curve = measured.clone();
            channel.biquads.clear();
            channel.fir_coeffs = None;
            let dsp_chain = result.channels.get_mut(role).unwrap();
            dsp_chain.initial_curve = Some(CurveData::from(measured));
            dsp_chain.final_curve = Some(CurveData::from(measured));
            dsp_chain.target_curve = Some(CurveData::from(measured));
        }
        let mut speaker_calibration =
            mark_plugin_stage(roomeq_engine::output::create_gain_plugin(2.0), "pre_route");
        speaker_calibration.parameters["label"] = serde_json::json!("speaker_calibration");
        result
            .channels
            .get_mut("L")
            .unwrap()
            .plugins
            .push(speaker_calibration);
        let mut configured_sub_gain =
            mark_plugin_stage(roomeq_engine::output::create_gain_plugin(3.0), "post_route");
        configured_sub_gain.parameters["label"] = serde_json::json!("configured_sub_gain");
        result
            .channels
            .get_mut("Sub1")
            .unwrap()
            .plugins
            .push(configured_sub_gain);

        let mut report = roomeq_engine::home_cinema::bass_management_report(&config, None, false)
            .expect("fixture config should produce a Home Cinema report");
        let graph = report
            .routing_graph
            .as_mut()
            .expect("fixture report should include its routing graph");
        for route in graph
            .routes
            .iter_mut()
            .filter(|route| route.route_kind == "redirected_bass_lowpass_to_sub")
        {
            route.gain_db = route_gain_db;
            route.gain_linear = 10.0_f64.powf(route_gain_db / 20.0);
            route.matrix_gain = route.gain_linear;
        }
        result.metadata.bass_management = Some(report);
        (result, config)
    }

    fn seed_post_dsp_calibration(
        result: &mut roomeq_engine::room_result::RoomOptimizationResult,
        config: &roomeq_model::RoomConfig,
    ) {
        let mut graph = result
            .metadata
            .bass_management
            .as_ref()
            .and_then(|report| report.routing_graph.clone())
            .expect("fixture has a routing graph");
        let roles = ["L".to_string(), "R".to_string()];
        let (_, deployed) = calibrate_post_dsp_input_levels(
            config,
            &roles,
            "Sub1",
            (100.0, 400.0),
            48_000.0,
            std::path::Path::new("."),
            &HashMap::new(),
            &mut result.channels,
            &mut graph,
            None,
        )
        .expect("fixture calibration should complete");
        result.deployed_source_curves = deployed;
        let report = result.metadata.bass_management.as_mut().unwrap();
        report.routing_graph = Some(graph.clone());
        let effective = roomeq_engine::home_cinema::effective_bass_management(config).unwrap();
        report.headroom_simulation = roomeq_engine::home_cinema::simulate_bass_bus_headroom(
            Some(&graph),
            &effective.config.headroom_model,
            effective.config.headroom_margin_db,
            48_000.0,
        );
    }

    fn set_redirected_route_gain(graph: &mut BassManagementRoutingGraph, gain_db: f64) {
        for route in graph
            .routes
            .iter_mut()
            .filter(|route| route.route_kind == "redirected_bass_lowpass_to_sub")
        {
            route.gain_db = gain_db;
            route.gain_linear = 10.0_f64.powf(gain_db / 20.0);
            route.matrix_gain = route.gain_linear;
        }
    }

    fn final_electrical_headroom_cuts(
        result: &roomeq_engine::room_result::RoomOptimizationResult,
    ) -> HashMap<String, f64> {
        result
            .channels
            .iter()
            .filter_map(|(output, chain)| {
                let cut_db = chain
                    .plugins
                    .iter()
                    .filter(|plugin| {
                        plugin
                            .parameters
                            .get("label")
                            .and_then(serde_json::Value::as_str)
                            == Some("final_electrical_headroom")
                    })
                    .map(|plugin| -plugin.parameters["gain_db"].as_f64().unwrap())
                    .sum::<f64>();
                (cut_db > 0.0).then(|| (output.clone(), cut_db))
            })
            .collect()
    }

    #[test]
    fn duplicate_main_routes_survive_serialization_and_realization() {
        use num_complex::Complex64;
        let mut direct = low_route("L", 0);
        direct.destination = "L".into();
        direct.destination_index = 0;
        direct.pre_chain_channel = Some("L".into());
        direct.post_chain_channel = Some("L".into());
        direct.route_kind = "main_highpass_to_self".into();
        direct.high_pass_hz = None;
        direct.low_pass_hz = None;
        direct.delay_ms = 0.0005;
        let mut bass = low_route("L", 0);
        bass.destination_index = 1;
        bass.low_pass_hz = None;
        bass.gain_db = -300.0;
        bass.gain_linear = 1e-15;
        bass.matrix_gain = 1e-15;
        let graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".into(),
            physical_sub_outputs: vec!["LFE".into()],
            stereo_routing: None,
            input_channels: vec!["L".into()],
            output_channels: vec!["L".into(), "LFE".into()],
            routes: vec![direct.clone(), bass, direct],
            matrix: None,
            input_trim_db: HashMap::new(),
            post_dsp_main_alignment_band_hz: None,
            advisories: Vec::new(),
        };
        let channels = HashMap::from([
            ("L".into(), chain("L", curve(60.0), None)),
            ("LFE".into(), chain("LFE", curve(40.0), None)),
        ]);
        let mut legacy = serde_json::to_value(&graph).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("physical_sub_outputs");
        legacy["physical_sub_output"] = serde_json::json!("LFE");
        for route in legacy["routes"].as_array_mut().unwrap() {
            route.as_object_mut().unwrap().remove("matrix_gain");
        }
        let legacy: BassManagementRoutingGraph = serde_json::from_value(legacy).unwrap();
        assert_eq!(legacy.physical_sub_output, "LFE");
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            for (reversed, old_wire) in [(false, false), (true, false), (false, true), (true, true)]
            {
                let source = if old_wire { &legacy } else { &graph };
                let mut graph: BassManagementRoutingGraph =
                    serde_json::from_slice(&serde_json::to_vec(source).unwrap()).unwrap();
                if reversed {
                    graph.routes.reverse();
                }
                let physical =
                    roomeq_engine::physical_routing::resolve_physical_routing(&channels, &graph)
                        .unwrap();
                let physical: roomeq_model::PhysicalRoutingGraph =
                    serde_json::from_slice(&serde_json::to_vec(&physical).unwrap()).unwrap();
                assert_eq!(
                    physical
                        .routes
                        .iter()
                        .filter(|route| route.output_index == 0)
                        .count(),
                    2
                );
                let actual =
                    super::super::reconstruct::reconstruct_deployed_source_curves_unenforced(
                        &channels,
                        &HashMap::new(),
                        &graph,
                        None,
                        rate,
                        std::path::Path::new("."),
                    )
                    .unwrap();
                let result = &actual["L"];
                for (i, frequency) in result.freq.iter().copied().enumerate() {
                    let expected = Complex64::from_polar(
                        2000.0,
                        -std::f64::consts::TAU * frequency * 0.0005 / 1000.0,
                    ) + Complex64::new(100.0e-15, 0.0);
                    assert!(
                        (result.spl[i] - 20.0 * expected.norm().log10()).abs() < 1e-7,
                        "rate={rate} frequency={frequency} level={}",
                        result.spl[i]
                    );
                    let phase = result.phase.as_ref().unwrap()[i];
                    let difference =
                        (phase - expected.arg().to_degrees() + 180.0).rem_euclid(360.0) - 180.0;
                    assert!(
                        difference.abs() < 1e-7,
                        "rate={rate} frequency={frequency} phase={phase} expected={}",
                        expected.arg().to_degrees()
                    );
                }
            }
            for (frequency, should_pass) in [
                (rate * 0.49, true),
                (rate * 0.5, false),
                (rate * 0.51, false),
            ] {
                let mut changed = graph.clone();
                changed
                    .routes
                    .iter_mut()
                    .find(|route| route.destination == "L")
                    .unwrap()
                    .high_pass_hz = Some(frequency);
                let changed: BassManagementRoutingGraph =
                    serde_json::from_slice(&serde_json::to_vec(&changed).unwrap()).unwrap();
                let result =
                    super::super::reconstruct::reconstruct_deployed_source_curves_unenforced(
                        &channels,
                        &HashMap::new(),
                        &changed,
                        None,
                        rate,
                        std::path::Path::new("."),
                    );
                assert_eq!(
                    result.is_ok(),
                    should_pass,
                    "rate={rate} frequency={frequency}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn deployed_main_uses_canonical_route_without_compatibility_plugins() {
        let initial = curve(60.0);
        let mut direct = low_route("L", 0);
        direct.destination = "L".into();
        direct.destination_index = 0;
        direct.pre_chain_channel = Some("L".into());
        direct.post_chain_channel = Some("L".into());
        direct.route_kind = "main_highpass_to_self".into();
        direct.high_pass_hz = Some(80.0);
        direct.low_pass_hz = None;
        direct.gain_db = -3.0;
        direct.gain_linear = 10.0_f64.powf(-3.0 / 20.0);
        direct.matrix_gain = direct.gain_linear;
        direct.delay_ms = 0.65;
        direct.polarity_inverted = true;
        let graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".into(),
            physical_sub_outputs: vec!["LFE".into()],
            stereo_routing: None,
            input_channels: vec!["L".into()],
            output_channels: vec!["L".into(), "LFE".into()],
            routes: vec![direct, low_route("L", 0)],
            matrix: None,
            input_trim_db: HashMap::new(),
            post_dsp_main_alignment_band_hz: None,
            advisories: Vec::new(),
        };
        let mut main = chain("L", initial.clone(), None);
        main.plugins = vec![
            mark_plugin_stage(output::create_gain_plugin(1.0), "pre_route"),
            mark_plugin_stage(output::create_gain_plugin(2.0), "post_route"),
        ];
        let sub = curve(40.0);
        let mut expected_main = super::super::apply_crossover_response_to_curve(
            &initial, "LR24", 80.0, 48_000.0, false,
        );
        // Input + output gain cancels the main route's -3 dB gain.
        expected_main = super::super::apply_delay_and_polarity_to_curve(&expected_main, 0.65, true);
        let mut expected_sub =
            super::super::apply_crossover_response_to_curve(&sub, "LR24", 80.0, 48_000.0, true);
        expected_sub.spl += 1.0;
        let expected = super::super::complex_sum_mains(&[&expected_main, &expected_sub]);
        for compatibility_plugins in [false, true] {
            let mut main = main.clone();
            if compatibility_plugins {
                // Stale mirrors must not override or duplicate canonical controls.
                main.plugins.extend([
                    mark_route_owned_plugin(output::create_gain_plugin(12.0)),
                    mark_route_owned_plugin(output::create_delay_plugin(4.0)),
                    mark_route_owned_plugin(output::create_crossover_plugin("LR24", 120.0, "high")),
                ]);
            }
            let channels = HashMap::from([
                ("L".into(), main),
                ("LFE".into(), chain("LFE", sub.clone(), None)),
            ]);
            let actual = super::super::reconstruct::reconstruct_deployed_source_curves_unenforced(
                &channels,
                &HashMap::new(),
                &graph,
                None,
                48_000.0,
                std::path::Path::new("."),
            )
            .unwrap();
            for index in 0..initial.freq.len() {
                assert!((actual["L"].spl[index] - expected.spl[index]).abs() < 1e-8);
                let phase_error = (actual["L"].phase.as_ref().unwrap()[index]
                    - expected.phase.as_ref().unwrap()[index]
                    + 180.0)
                    .rem_euclid(360.0)
                    - 180.0;
                assert!(phase_error.abs() < 1e-8);
            }
        }
    }

    #[test]
    fn deployed_array_applies_driver_controls_exactly_once() {
        use roomeq_model::{
            BassManagementSourceReport, BassManagementSubOutputReport, DriverDspChain,
        };
        let bass_measurement = Curve {
            freq: ndarray::array![20.0, 40.0, 80.0, 100.0, 200.0],
            spl: ndarray::array![80.0, 80.0, 80.0, 70.0, 20.0],
            phase: Some(ndarray::Array1::zeros(5)),
            ..Default::default()
        };
        let mut initial_sum = bass_measurement.clone();
        initial_sum.spl.mapv_inplace(|level| level + 6.020599913);
        let mut sub_chain = chain("LFE", initial_sum, None);
        sub_chain.plugins = vec![mark_plugin_stage(
            roomeq_engine::output::create_gain_plugin(-12.020599913),
            "post_route",
        )];
        let mut drivers = Vec::new();
        let mut outputs = Vec::new();
        let mut routes = Vec::new();
        for (index, delay) in [4.0, 10.0].into_iter().enumerate() {
            let name = format!("sub{index}");
            let mut raw = bass_measurement.clone();
            raw.phase = Some(
                raw.freq
                    .mapv(|frequency| 360.0 * frequency * delay / 1000.0),
            );
            drivers.push(DriverDspChain {
                measured_acoustics: None,
                name: name.clone(),
                index,
                // The serialized driver gain and output report describe the
                // same physical control, not two cascaded gains.
                plugins: vec![
                    roomeq_engine::output::create_gain_plugin(6.0),
                    roomeq_engine::output::create_delay_plugin(delay),
                ],
                initial_curve: Some((&raw).into()),
                measured_band_hz: match (raw.freq.first(), raw.freq.last()) {
                    (Some(&low), Some(&high)) => Some([low, high]),
                    _ => None,
                },
            });
            outputs.push(BassManagementSubOutputReport {
                output_role: name.clone(),
                gain_db: 6.0,
                delay_ms: delay,
                polarity_inverted: false,
                strategy_source: "mso".into(),
                headroom_contribution_db: 0.0,
                selected_low_pass_hz: None,
            });
            let mut route = low_route("L", 0);
            route.destination = name;
            route.destination_index = index + 2;
            route.gain_db = 6.0;
            route.gain_linear = 10.0_f64.powf(6.0 / 20.0);
            route.matrix_gain = route.gain_linear;
            route.delay_ms = delay;
            routes.push(route);
        }
        sub_chain.drivers = Some(drivers);
        let source = BassManagementSourceReport {
            source_channel: "L".into(),
            group_id: "lcr".into(),
            main_delay_ms: 0.0,
            bass_route_delay_ms: 0.0,
            polarity_inverted: false,
            trim_db: 0.0,
            objective_before: None,
            objective_after: None,
            accepted: false,
            safety_restored: false,
            advisories: Vec::new(),
        };
        let optimization =
            super::super::joint_bass_management_report_from_parts(&[], &[source], &outputs);
        let graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".into(),
            physical_sub_outputs: vec!["sub0".into(), "sub1".into()],
            stereo_routing: None,
            input_channels: vec!["L".into()],
            output_channels: vec!["L".into(), "LFE".into(), "sub0".into(), "sub1".into()],
            routes,
            matrix: None,
            input_trim_db: HashMap::new(),
            post_dsp_main_alignment_band_hz: None,
            advisories: Vec::new(),
        };
        let main = Curve {
            freq: ndarray::array![20.0, 40.0, 80.0, 100.0, 200.0, 400.0, 16000.0],
            spl: ndarray::Array1::from_elem(7, 20.0),
            phase: Some(ndarray::Array1::zeros(7)),
            ..Default::default()
        };
        let channels = HashMap::from([
            ("L".into(), chain("L", main.clone(), None)),
            ("LFE".into(), sub_chain),
        ]);
        let actual = reconstruct_deployed_source_curves(
            &channels,
            &HashMap::new(),
            &graph,
            Some(&optimization),
            48000.0,
            std::path::Path::new("."),
        )
        .unwrap();
        let bass = roomeq_engine::topology::apply_crossover_response_to_curve(
            &roomeq_engine::topology::interpolate_bass_response(&main.freq, &bass_measurement),
            "LR24",
            80.0,
            48000.0,
            true,
        );
        let expected = roomeq_engine::topology::complex_sum_mains(&[&main, &bass]);
        for (index, &frequency) in main.freq.iter().enumerate() {
            if frequency <= 200.0 {
                assert!(
                    (actual["L"].spl[index] - expected.spl[index]).abs() < 1e-6,
                    "driver controls mismatch at {frequency}: {} vs {}",
                    actual["L"].spl[index],
                    expected.spl[index]
                );
            } else {
                assert!(
                    (actual["L"].spl[index] - main.spl[index]).abs() < 0.01,
                    "unmeasured rolled-off bass affected full-range main at {frequency}: {}",
                    actual["L"].spl[index]
                );
            }
        }
    }

    #[test]
    fn collect_splice_outcomes_isolates_sibling_assessment_failure() {
        use roomeq_model::{
            BassManagementSourceReport, BassManagementSubOutputReport, DriverDspChain,
        };
        // L carries a crossover; R routes omit every crossover frequency so
        // only R is unassessable. Strict keeps first-failure behavior while
        // Collect reports both roles.
        let bass_measurement = Curve {
            freq: ndarray::array![20.0, 40.0, 80.0, 100.0, 200.0],
            spl: ndarray::array![80.0, 80.0, 80.0, 70.0, 20.0],
            phase: Some(ndarray::Array1::zeros(5)),
            ..Default::default()
        };
        let mut initial_sum = bass_measurement.clone();
        initial_sum.spl.mapv_inplace(|level| level + 6.020599913);
        let mut sub_chain = chain("LFE", initial_sum, None);
        let mut drivers = Vec::new();
        let mut outputs = Vec::new();
        let mut routes = Vec::new();
        for (index, delay) in [4.0, 10.0].into_iter().enumerate() {
            let name = format!("sub{index}");
            let mut raw = bass_measurement.clone();
            raw.phase = Some(
                raw.freq
                    .mapv(|frequency| 360.0 * frequency * delay / 1000.0),
            );
            drivers.push(DriverDspChain {
                measured_acoustics: None,
                name: name.clone(),
                index,
                plugins: vec![
                    roomeq_engine::output::create_gain_plugin(6.0),
                    roomeq_engine::output::create_delay_plugin(delay),
                ],
                initial_curve: Some((&raw).into()),
                measured_band_hz: match (raw.freq.first(), raw.freq.last()) {
                    (Some(&low), Some(&high)) => Some([low, high]),
                    _ => None,
                },
            });
            outputs.push(BassManagementSubOutputReport {
                output_role: name.clone(),
                gain_db: 6.0,
                delay_ms: delay,
                polarity_inverted: false,
                strategy_source: "mso".into(),
                headroom_contribution_db: 0.0,
                selected_low_pass_hz: None,
            });
            for (source, source_index, low_pass_hz) in [("L", 0, Some(80.0)), ("R", 1, None)] {
                let mut route = low_route(source, source_index);
                route.destination = name.clone();
                route.destination_index = index + 2;
                route.gain_db = 6.0;
                route.gain_linear = 10.0_f64.powf(6.0 / 20.0);
                route.matrix_gain = route.gain_linear;
                route.delay_ms = delay;
                route.low_pass_hz = low_pass_hz;
                routes.push(route);
            }
        }
        sub_chain.drivers = Some(drivers);
        let source = |role: &str| BassManagementSourceReport {
            source_channel: role.into(),
            group_id: "lcr".into(),
            main_delay_ms: 0.0,
            bass_route_delay_ms: 0.0,
            polarity_inverted: false,
            trim_db: 0.0,
            objective_before: None,
            objective_after: None,
            accepted: false,
            safety_restored: false,
            advisories: Vec::new(),
        };
        let optimization = super::super::joint_bass_management_report_from_parts(
            &[],
            &[source("L"), source("R")],
            &outputs,
        );
        let graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".into(),
            physical_sub_outputs: vec!["sub0".into(), "sub1".into()],
            stereo_routing: None,
            input_channels: vec!["L".into(), "R".into()],
            output_channels: vec!["L".into(), "R".into(), "LFE".into()],
            routes,
            matrix: None,
            input_trim_db: HashMap::new(),
            post_dsp_main_alignment_band_hz: None,
            advisories: Vec::new(),
        };
        let main = Curve {
            freq: ndarray::array![20.0, 40.0, 80.0, 100.0, 200.0, 400.0, 16000.0],
            spl: ndarray::Array1::from_elem(7, 20.0),
            phase: Some(ndarray::Array1::zeros(7)),
            ..Default::default()
        };
        let channels = HashMap::from([
            ("L".into(), chain("L", main.clone(), None)),
            ("R".into(), chain("R", main.clone(), None)),
            ("LFE".into(), sub_chain),
        ]);
        let strict = reconstruct_deployed_source_curves(
            &channels,
            &HashMap::new(),
            &graph,
            Some(&optimization),
            48000.0,
            std::path::Path::new("."),
        )
        .expect_err("strict reconstruction keeps first-failure behavior");
        assert!(
            strict
                .to_string()
                .contains("missing routed crossover frequency for 'R'"),
            "unexpected strict failure: {strict}"
        );
        let (curves, outcomes) = super::super::role_splice_outcome::collect_routed_splice_outcomes(
            &channels,
            &HashMap::new(),
            &graph,
            Some(&optimization),
            48000.0,
            std::path::Path::new("."),
        )
        .expect("collect must isolate the R failure");
        assert!(curves.contains_key("L") && curves.contains_key("R"));
        assert_eq!(outcomes.len(), 2);
        assert_eq!(outcomes[0].role, "L");
        assert!(
            outcomes[0].assessed.is_ok(),
            "L must stay assessed: {:?}",
            outcomes[0].assessed
        );
        assert_eq!(outcomes[1].role, "R");
        assert!(
            outcomes[1]
                .assessed
                .as_ref()
                .is_err_and(|error| error.contains("missing routed crossover frequency")),
            "R must record its hard failure: {:?}",
            outcomes[1].assessed
        );
    }

    #[test]
    fn stereo_candidate_serialized_replay_rejects_acoustic_splice_cancellation() {
        let main_roles = vec!["L".to_string(), "R".to_string()];
        let measured = Curve {
            freq: ndarray::array![20.0, 40.0, 80.0, 160.0, 320.0],
            spl: ndarray::Array1::from_elem(5, 80.0),
            phase: Some(ndarray::Array1::zeros(5)),
            ..Default::default()
        };
        let transfer = Curve {
            freq: measured.freq.clone(),
            spl: ndarray::Array1::zeros(5),
            phase: Some(ndarray::Array1::zeros(5)),
            ..Default::default()
        };
        let mains = HashMap::from([
            ("L".to_string(), measured.clone()),
            ("R".to_string(), measured.clone()),
        ]);
        let transfers = HashMap::from([
            ("L".to_string(), transfer.clone()),
            ("R".to_string(), transfer),
        ]);
        let groups = std::collections::BTreeMap::from([(
            "lcr".to_string(),
            roomeq_model::BassManagementGroupReport {
                group_id: "lcr".to_string(),
                roles: main_roles.clone(),
                crossover_type: "LR24".to_string(),
                selected_crossover_hz: Some(80.0),
                configured_crossover_hz: Some(80.0),
                main_delay_ms: 0.0,
                bass_route_delay_ms: 0.0,
                polarity_inverted: false,
                trim_db: 0.0,
                objective_before: None,
                objective_after: None,
                selected_sub_low_pass_hz: Vec::new(),
                advisories: Vec::new(),
            },
        )]);
        let source = |role: &str| roomeq_model::BassManagementSourceReport {
            source_channel: role.to_string(),
            group_id: "lcr".to_string(),
            main_delay_ms: 0.0,
            bass_route_delay_ms: 0.0,
            polarity_inverted: false,
            trim_db: 0.0,
            objective_before: Some(1.0),
            objective_after: Some(0.5),
            accepted: true,
            safety_restored: false,
            advisories: Vec::new(),
        };
        let mut sources = vec![source("L"), source("R")];
        let outputs = ["Sub1", "Sub2"]
            .into_iter()
            .map(|role| roomeq_model::BassManagementSubOutputReport {
                output_role: role.to_string(),
                gain_db: 0.0,
                delay_ms: 0.0,
                polarity_inverted: false,
                strategy_source: "mso".to_string(),
                headroom_contribution_db: 0.0,
                selected_low_pass_hz: None,
            })
            .collect::<Vec<_>>();
        let drivers = ["Sub1", "Sub2"]
            .into_iter()
            .map(|name| roomeq_engine::bass_management::SubDriverInfo {
                name: name.to_string(),
                gain: 0.0,
                delay: 0.0,
                inverted: false,
                processing: None,
                initial_curve: Some(measured.clone()),
            })
            .collect::<Vec<_>>();
        let direct = vec![vec![1.0, 0.0], vec![0.0, 1.0]];

        assert!(
            super::super::stereo::stereo_candidate_serialized_replay_rejection(
                &roomeq_model::RoomConfig::default(),
                &main_roles,
                &mains,
                &transfers,
                &groups,
                &sources,
                &outputs,
                &drivers,
                None,
                &direct,
                48_000.0,
            )
            .is_ok()
        );

        sources[0].polarity_inverted = true;
        let rejection = super::super::stereo::stereo_candidate_serialized_replay_rejection(
            &roomeq_model::RoomConfig::default(),
            &main_roles,
            &mains,
            &transfers,
            &groups,
            &sources,
            &outputs,
            &drivers,
            None,
            &direct,
            48_000.0,
        )
        .expect_err("inverting one LR24 bass branch must fail serialized splice replay");
        assert!(rejection.contains("serialized_graph_acoustic_splice_underfill:L"));
        sources[1].polarity_inverted = true;
        let mut corrected_sub = measured.clone();
        corrected_sub
            .phase
            .as_mut()
            .unwrap()
            .mapv_inplace(|phase| phase + 180.0);
        super::super::stereo::stereo_candidate_serialized_replay_rejection(
            &roomeq_model::RoomConfig::default(),
            &main_roles,
            &mains,
            &transfers,
            &groups,
            &sources,
            &outputs,
            &drivers,
            Some((&measured, &corrected_sub)),
            &direct,
            48_000.0,
        )
        .expect("shared sub correction must participate in serialized phase replay");
    }

    #[test]
    fn main_correction_is_staged_after_route_matrix() {
        let plugins =
            stage_main_correction_plugins(vec![roomeq_engine::output::create_gain_plugin(1.0)]);
        assert_eq!(plugins.len(), 1);
        assert_eq!(plugins[0].parameters["room_eq_stage"], "post_route");
    }

    #[test]
    fn sub_correction_is_staged_after_route_sum() {
        let plugins =
            stage_sub_correction_plugins(vec![roomeq_engine::output::create_gain_plugin(1.0)]);
        assert_eq!(plugins.len(), 1);
        assert_eq!(plugins[0].parameters["room_eq_stage"], "post_route");
    }

    #[test]
    fn logical_input_calibration_precedes_route_split() {
        let initial = curve(70.0);
        let mut channel = chain("L", initial.clone(), Some(initial));

        apply_gain_to_main_chain(&mut channel, -6.0);

        let calibration = channel.plugins.last().unwrap();
        assert_eq!(calibration.parameters["room_eq_stage"], "pre_route");
        assert_eq!(
            calibration.parameters["label"],
            "post_dsp_input_level_alignment"
        );
        assert!(
            channel
                .final_curve
                .as_ref()
                .unwrap()
                .spl
                .iter()
                .all(|level| (*level - 64.0).abs() < 1.0e-12)
        );
    }

    #[test]
    fn source_pre_route_realization_includes_calibration_and_excludes_post_route_dsp() {
        let reference = curve(0.0);
        let delay_ms = 2.5;
        let mut calibration =
            mark_plugin_stage(roomeq_engine::output::create_gain_plugin(-7.0), "pre_route");
        calibration.parameters["label"] = serde_json::json!("post_dsp_input_level_alignment");
        let plugins = vec![
            mark_plugin_stage(
                roomeq_engine::output::create_delay_plugin(delay_ms),
                "pre_route",
            ),
            mark_plugin_stage(roomeq_engine::output::create_gain_plugin(-2.0), "pre_route"),
            calibration,
            mark_plugin_stage(roomeq_engine::output::create_gain_plugin(9.0), "post_route"),
        ];
        let transfer = realize_source_pre_route_transfer(
            "L",
            plugins,
            &reference,
            48_000.0,
            std::path::Path::new("."),
            &HashMap::new(),
        )
        .expect("pre-route transfer");

        assert!(
            transfer
                .spl
                .iter()
                .all(|level| (*level + 9.0).abs() < 1.0e-12)
        );
        let phase = transfer.phase.as_ref().expect("delay phase");
        for (frequency, phase) in transfer.freq.iter().zip(phase.iter()) {
            let expected = -360.0 * frequency * delay_ms / 1_000.0;
            let wrapped_error = (phase - expected + 180.0).rem_euclid(360.0) - 180.0;
            assert!(wrapped_error.abs() < 1.0e-10);
        }
    }

    #[test]
    fn deployed_main_post_route_processing_only_changes_direct_branch() {
        let main_input = curve(80.0);
        let sub_input = curve(80.0);
        let mut main = chain("L", main_input.clone(), Some(main_input));
        main.plugins.push(mark_plugin_stage(
            roomeq_engine::output::create_gain_plugin(2.0),
            "pre_route",
        ));
        main.plugins.push(mark_plugin_stage(
            roomeq_engine::output::create_gain_plugin(3.0),
            "post_route",
        ));
        let mut sub = chain("LFE", sub_input.clone(), Some(sub_input));
        sub.plugins.push(mark_plugin_stage(
            roomeq_engine::output::create_gain_plugin(4.0),
            "post_route",
        ));

        let mut direct = low_route("L", 0);
        direct.destination = "L".to_string();
        direct.destination_index = 0;
        direct.pre_chain_channel = Some("L".to_string());
        direct.post_chain_channel = Some("L".to_string());
        direct.route_kind = "main_highpass_to_self".to_string();
        direct.low_pass_hz = None;
        let mut redirected = low_route("L", 0);
        redirected.destination_index = 1;
        redirected.gain_db = -6.0;
        redirected.gain_linear = 10.0_f64.powf(-6.0 / 20.0);
        redirected.matrix_gain = redirected.gain_linear;
        redirected.low_pass_hz = None;
        let mut lfe = low_route("LFE", 1);
        lfe.low_pass_hz = None;
        let graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".to_string(),
            physical_sub_outputs: Vec::new(),
            stereo_routing: None,
            input_channels: vec!["L".to_string(), "LFE".to_string()],
            output_channels: vec!["L".to_string(), "LFE".to_string()],
            routes: vec![direct, redirected, lfe],
            matrix: None,
            input_trim_db: HashMap::new(),
            post_dsp_main_alignment_band_hz: None,
            advisories: Vec::new(),
        };

        let deployed = super::super::reconstruct::reconstruct_deployed_source_curves_unenforced(
            &HashMap::from([("L".to_string(), main), ("LFE".to_string(), sub)]),
            &HashMap::new(),
            &graph,
            None,
            48_000.0,
            std::path::Path::new("."),
        )
        .expect("resolve input, direct output, and physical-sub stages");

        let direct_amplitude = 10.0_f64.powf(85.0 / 20.0);
        let redirected_amplitude = 10.0_f64.powf(80.0 / 20.0);
        let expected_level = 20.0 * (direct_amplitude + redirected_amplitude).log10();
        let actual = &deployed["L"].spl;
        assert!(
            actual
                .iter()
                .all(|level| (level - expected_level).abs() < 1.0e-9),
            "expected direct branch +2 dB input +3 dB output and redirected branch +2 dB input -6 dB route +4 dB sub output (no main output EQ leak): {actual:?}"
        );
    }

    #[test]
    fn routed_training_with_sub_post_eq_and_trim_matches_emitted_graph() {
        let frequencies = ndarray::array![
            20.0, 31.0, 40.0, 60.0, 80.0, 100.0, 160.0, 250.0, 400.0, 800.0, 2_000.0
        ];
        let main_input = Curve {
            freq: frequencies.clone(),
            spl: ndarray::array![
                61.0, 63.0, 66.0, 69.0, 72.0, 74.0, 76.0, 77.0, 78.0, 79.0, 80.0
            ],
            phase: Some(ndarray::Array1::zeros(frequencies.len())),
            ..Curve::default()
        };
        let sub_input = Curve {
            freq: frequencies.clone(),
            spl: ndarray::array![
                78.0, 80.0, 82.0, 84.0, 82.0, 78.0, 70.0, 55.0, 30.0, 10.0, 0.0
            ],
            phase: Some(ndarray::Array1::zeros(frequencies.len())),
            ..Curve::default()
        };
        let sample_rate = 48_000.0;
        let main_output_eq = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            110.0,
            sample_rate,
            1.1,
            2.5,
        );
        let sub_output_eq = [
            math_audio_iir_fir::Biquad::new(
                math_audio_iir_fir::BiquadFilterType::Peak,
                40.0,
                sample_rate,
                1.4,
                -4.0,
            ),
            math_audio_iir_fir::Biquad::new(
                math_audio_iir_fir::BiquadFilterType::Peak,
                63.0,
                sample_rate,
                1.0,
                2.0,
            ),
        ];
        let source_post_eq = [math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            48.0,
            sample_rate,
            0.9,
            1.25,
        )];
        let mut main_plugins = vec![mark_plugin_stage(
            roomeq_engine::output::create_gain_plugin(-0.3),
            "pre_route",
        )];
        main_plugins.push(mark_plugin_stage(
            roomeq_engine::output::create_eq_plugin(std::slice::from_ref(&main_output_eq)),
            "post_route",
        ));
        let mut emitted_main_plugins = main_plugins.clone();
        emitted_main_plugins.push(mark_plugin_stage(
            roomeq_engine::output::create_eq_plugin(&source_post_eq),
            "pre_route",
        ));
        emitted_main_plugins.push(mark_route_owned_plugin(output::create_crossover_plugin(
            "LR24", 80.0, "high",
        )));
        let mut emitted_sub_plugins = vec![mark_plugin_stage(
            roomeq_engine::output::create_eq_plugin(&sub_output_eq),
            "post_route",
        )];
        emitted_sub_plugins.push(mark_route_owned_plugin(output::create_crossover_plugin(
            "LR24", 80.0, "low",
        )));

        let mut direct = low_route("L", 0);
        direct.destination = "L".to_string();
        direct.destination_index = 0;
        direct.pre_chain_channel = Some("L".to_string());
        direct.post_chain_channel = Some("L".to_string());
        direct.route_kind = "main_highpass_to_self".to_string();
        direct.high_pass_hz = Some(80.0);
        direct.low_pass_hz = None;
        let mut redirected = low_route("L", 0);
        redirected.destination_index = 1;
        redirected.gain_db = -6.020599913279624;
        redirected.gain_linear = 0.5;
        redirected.matrix_gain = 0.5;
        let lfe = low_route("LFE", 1);
        let graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".to_string(),
            physical_sub_outputs: vec!["LFE".to_string()],
            stereo_routing: None,
            input_channels: vec!["L".to_string(), "LFE".to_string()],
            output_channels: vec!["L".to_string(), "LFE".to_string()],
            routes: vec![direct, redirected, lfe],
            matrix: None,
            input_trim_db: HashMap::from([("L".to_string(), -0.3)]),
            post_dsp_main_alignment_band_hz: Some([100.0, 400.0]),
            advisories: Vec::new(),
        };

        let sidecar_dir = std::path::Path::new(".");
        let main_base = realize_routed_main_training_branch(
            "L",
            &main_plugins,
            &main_input,
            0.0,
            "LR24",
            80.0,
            0.0,
            0.0,
            sample_rate,
            sidecar_dir,
            None,
        )
        .expect("main pre-route and direct output stages");
        let sub_base = realize_routed_sub_training_branch(
            "LFE",
            &[],
            &sub_input,
            0.0,
            &sub_output_eq,
            sample_rate,
            sidecar_dir,
            None,
        )
        .expect("common physical-sub output EQ");
        let source_pre_route_transfer = realize_source_pre_route_transfer(
            "L",
            main_plugins.clone(),
            &main_input,
            sample_rate,
            sidecar_dir,
            &HashMap::new(),
        )
        .expect("source transfer through finalizer trim");
        let training_before_source_post_eq =
            engine_bass_management::predict_deployed_source_curve_from_routes(
                Some(&main_base),
                &sub_base,
                Some(&source_pre_route_transfer),
                &graph,
                "L",
                sample_rate,
            )
            .expect("training curve through main and redirected output routes");
        let source_post_eq_response = response::compute_peq_complex_response(
            &source_post_eq,
            &training_before_source_post_eq.freq,
            sample_rate,
        );
        let training_curve = response::apply_complex_response(
            &training_before_source_post_eq,
            &source_post_eq_response,
        );

        let main_chain = chain("L", main_input.clone(), None);
        let mut main_chain = main_chain;
        main_chain.plugins = emitted_main_plugins;
        let sub_chain = chain("LFE", sub_input.clone(), None);
        let mut sub_chain = sub_chain;
        sub_chain.plugins = emitted_sub_plugins;
        let emitted_curve =
            super::super::reconstruct::reconstruct_deployed_source_curves_unenforced(
                &HashMap::from([
                    ("L".to_string(), main_chain),
                    ("LFE".to_string(), sub_chain),
                ]),
                &HashMap::new(),
                &graph,
                None,
                sample_rate,
                sidecar_dir,
            )
            .expect("reconstruct the emitted staged graph")["L"]
                .clone();

        assert!(
            training_curve
                .spl
                .iter()
                .zip(emitted_curve.spl.iter())
                .all(|(training, emitted)| (training - emitted).abs() < 1.0e-8),
            "training-vs-emitted SPL mismatch: training={:?}, emitted={:?}",
            training_curve.spl,
            emitted_curve.spl
        );
        let training_phase = training_curve.phase.as_ref().unwrap();
        let emitted_phase = emitted_curve.phase.as_ref().unwrap();
        assert!(training_phase.iter().zip(emitted_phase).all(|(a, b)| {
            let wrapped = (a - b + 180.0).rem_euclid(360.0) - 180.0;
            wrapped.abs() < 1.0e-8
        }));
    }

    #[test]
    fn routed_training_nonzero_phase_matches_independent_emitted_graph() {
        for common_gain in [0.0, 1.25] {
            let frequencies = ndarray::array![
                20.0, 31.0, 40.0, 60.0, 80.0, 100.0, 160.0, 250.0, 400.0, 800.0, 2_000.0
            ];
            let main_input = Curve {
                freq: frequencies.clone(),
                spl: ndarray::array![
                    61.0, 63.0, 66.0, 69.0, 72.0, 74.0, 76.0, 77.0, 78.0, 79.0, 80.0
                ],
                phase: Some(frequencies.mapv(|f| 17.0 - 360.0 * f * 0.0007)),
                ..Curve::default()
            };
            let sub_input = Curve {
                freq: frequencies.clone(),
                spl: ndarray::array![
                    78.0, 80.0, 82.0, 84.0, 82.0, 78.0, 70.0, 55.0, 30.0, 10.0, 0.0
                ],
                phase: Some(frequencies.mapv(|f| -31.0 - 360.0 * f * 0.0011)),
                ..Curve::default()
            };
            let sample_rate = 48_000.0;
            let main_output_eq = math_audio_iir_fir::Biquad::new(
                math_audio_iir_fir::BiquadFilterType::Peak,
                110.0,
                sample_rate,
                1.1,
                2.5,
            );
            let sub_output_eq = [
                math_audio_iir_fir::Biquad::new(
                    math_audio_iir_fir::BiquadFilterType::Peak,
                    40.0,
                    sample_rate,
                    1.4,
                    -4.0,
                ),
                math_audio_iir_fir::Biquad::new(
                    math_audio_iir_fir::BiquadFilterType::Peak,
                    63.0,
                    sample_rate,
                    1.0,
                    2.0,
                ),
            ];
            let source_post_eq = [math_audio_iir_fir::Biquad::new(
                math_audio_iir_fir::BiquadFilterType::Peak,
                48.0,
                sample_rate,
                0.9,
                common_gain,
            )];
            let mut main_plugins = vec![mark_plugin_stage(
                roomeq_engine::output::create_gain_plugin(-0.3),
                "pre_route",
            )];
            main_plugins.push(mark_plugin_stage(
                roomeq_engine::output::create_delay_plugin(0.9),
                "pre_route",
            ));
            main_plugins.push(mark_plugin_stage(
                roomeq_engine::output::create_eq_plugin(std::slice::from_ref(&main_output_eq)),
                "post_route",
            ));
            let mut emitted_main_plugins = main_plugins.clone();
            emitted_main_plugins.push(mark_plugin_stage(
                roomeq_engine::output::create_eq_plugin(&source_post_eq),
                "pre_route",
            ));
            emitted_main_plugins.push(mark_route_owned_plugin(output::create_delay_plugin(0.65)));
            emitted_main_plugins.push(mark_route_owned_plugin(output::create_crossover_plugin(
                "LR24", 80.0, "high",
            )));
            let mut emitted_sub_plugins = vec![mark_plugin_stage(
                roomeq_engine::output::create_eq_plugin(&sub_output_eq),
                "post_route",
            )];
            emitted_sub_plugins.push(mark_plugin_stage(
                output::create_delay_plugin(0.4),
                "post_route",
            ));
            emitted_sub_plugins.push(mark_route_owned_plugin(output::create_crossover_plugin(
                "LR24", 80.0, "low",
            )));

            let mut direct = low_route("L", 0);
            direct.destination = "L".to_string();
            direct.destination_index = 0;
            direct.pre_chain_channel = Some("L".to_string());
            direct.post_chain_channel = Some("L".to_string());
            direct.route_kind = "main_highpass_to_self".to_string();
            direct.high_pass_hz = Some(80.0);
            direct.low_pass_hz = None;
            direct.delay_ms = 0.65;
            let mut redirected = low_route("L", 0);
            redirected.destination_index = 1;
            redirected.gain_db = -6.020599913279624;
            redirected.gain_linear = 0.5;
            redirected.matrix_gain = 0.5;
            redirected.delay_ms = 1.7;
            redirected.polarity_inverted = true;
            let lfe = low_route("LFE", 1);
            let graph = BassManagementRoutingGraph {
                physical_sub_output: "LFE".to_string(),
                physical_sub_outputs: vec!["LFE".to_string()],
                stereo_routing: None,
                input_channels: vec!["L".to_string(), "LFE".to_string()],
                output_channels: vec!["L".to_string(), "LFE".to_string()],
                routes: vec![direct, redirected, lfe],
                matrix: None,
                input_trim_db: HashMap::from([("L".to_string(), -0.3)]),
                post_dsp_main_alignment_band_hz: Some([100.0, 400.0]),
                advisories: Vec::new(),
            };

            let sidecar_dir = std::path::Path::new(".");
            let main_base = realize_routed_main_training_branch(
                "L",
                &main_plugins,
                &main_input,
                0.0,
                "LR24",
                80.0,
                0.0,
                0.65,
                sample_rate,
                sidecar_dir,
                None,
            )
            .expect("main pre-route and direct output stages");
            let sub_base = realize_routed_sub_training_branch(
                "LFE",
                &[mark_plugin_stage(
                    output::create_delay_plugin(0.4),
                    "post_route",
                )],
                &sub_input,
                0.0,
                &sub_output_eq,
                sample_rate,
                sidecar_dir,
                None,
            )
            .expect("common physical-sub output EQ");
            let source_pre_route_transfer = realize_source_pre_route_transfer(
                "L",
                main_plugins.clone(),
                &main_input,
                sample_rate,
                sidecar_dir,
                &HashMap::new(),
            )
            .expect("source transfer through finalizer trim");
            let training_before_source_post_eq =
                engine_bass_management::predict_deployed_source_curve_from_routes(
                    Some(&main_base),
                    &sub_base,
                    Some(&source_pre_route_transfer),
                    &graph,
                    "L",
                    sample_rate,
                )
                .expect("training curve through main and redirected output routes");
            let source_post_eq_response = response::compute_peq_complex_response(
                &source_post_eq,
                &training_before_source_post_eq.freq,
                sample_rate,
            );
            let training_curve = response::apply_complex_response(
                &training_before_source_post_eq,
                &source_post_eq_response,
            );

            let main_chain = chain("L", main_input.clone(), None);
            let mut main_chain = main_chain;
            main_chain.plugins = emitted_main_plugins;
            let sub_chain = chain("LFE", sub_input.clone(), None);
            let mut sub_chain = sub_chain;
            sub_chain.plugins = emitted_sub_plugins;
            let emitted_curve =
                super::super::reconstruct::reconstruct_deployed_source_curves_unenforced(
                    &HashMap::from([
                        ("L".to_string(), main_chain),
                        ("LFE".to_string(), sub_chain),
                    ]),
                    &HashMap::new(),
                    &graph,
                    None,
                    sample_rate,
                    sidecar_dir,
                )
                .expect("reconstruct the emitted staged graph")["L"]
                    .clone();

            assert!(
                training_curve
                    .spl
                    .iter()
                    .zip(emitted_curve.spl.iter())
                    .all(|(training, emitted)| (training - emitted).abs() < 1.0e-8),
                "training-vs-emitted SPL mismatch: training={:?}, emitted={:?}",
                training_curve.spl,
                emitted_curve.spl
            );
            let training_phase = training_curve.phase.as_ref().unwrap();
            let emitted_phase = emitted_curve.phase.as_ref().unwrap();
            assert!(training_phase.iter().zip(emitted_phase).all(|(a, b)| {
                let wrapped = (a - b + 180.0).rem_euclid(360.0) - 180.0;
                wrapped.abs() < 1.0e-8
            }));
            // Independent cookbook coefficients and complex pressure sum. No
            // production crossover, PEQ, route, or curve replay helper is used.
            use num_complex::Complex64;
            let delay = |f: f64, milliseconds: f64| {
                Complex64::from_polar(
                    1.0,
                    -2.0 * std::f64::consts::PI * f * milliseconds / 1_000.0,
                )
            };
            let response = |f: f64, center: f64, q: f64, gain: Option<f64>, high: bool| {
                let omega = 2.0 * std::f64::consts::PI * center / sample_rate;
                let cosine = omega.cos();
                let alpha = omega.sin() / (2.0 * q);
                let (b, a) = if let Some(gain) = gain {
                    let amplitude = 10.0_f64.powf(gain / 40.0);
                    (
                        [
                            1.0 + alpha * amplitude,
                            -2.0 * cosine,
                            1.0 - alpha * amplitude,
                        ],
                        [
                            1.0 + alpha / amplitude,
                            -2.0 * cosine,
                            1.0 - alpha / amplitude,
                        ],
                    )
                } else if high {
                    (
                        [(1.0 + cosine) / 2.0, -(1.0 + cosine), (1.0 + cosine) / 2.0],
                        [1.0 + alpha, -2.0 * cosine, 1.0 - alpha],
                    )
                } else {
                    (
                        [(1.0 - cosine) / 2.0, 1.0 - cosine, (1.0 - cosine) / 2.0],
                        [1.0 + alpha, -2.0 * cosine, 1.0 - alpha],
                    )
                };
                let z = Complex64::from_polar(1.0, -2.0 * std::f64::consts::PI * f / sample_rate);
                (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)
            };
            let pressure = |curve: &Curve, index: usize| {
                Complex64::from_polar(
                    10.0_f64.powf(curve.spl[index] / 20.0),
                    curve.phase.as_ref().unwrap()[index].to_radians(),
                )
            };
            for (index, &frequency) in frequencies.iter().enumerate() {
                let high =
                    response(frequency, 80.0, std::f64::consts::FRAC_1_SQRT_2, None, true).powu(2);
                let low = response(
                    frequency,
                    80.0,
                    std::f64::consts::FRAC_1_SQRT_2,
                    None,
                    false,
                )
                .powu(2);
                let fixed_source = 10.0_f64.powf(-0.3 / 20.0) * delay(frequency, 0.9);
                let main = pressure(&main_input, index)
                    * high
                    * delay(frequency, 0.65)
                    * response(frequency, 110.0, 1.1, Some(2.5), false);
                let sub = pressure(&sub_input, index)
                    * low
                    * -0.5
                    * delay(frequency, 1.7 + 0.4)
                    * response(frequency, 40.0, 1.4, Some(-4.0), false)
                    * response(frequency, 63.0, 1.0, Some(2.0), false);
                let fixed_baseline = fixed_source * (main + sub);
                assert!(
                    fixed_baseline.norm() > 1.0e-6,
                    "fixture must not divide by near cancellation"
                );
                let common = response(frequency, 48.0, 0.9, Some(common_gain), false);
                let expected = fixed_baseline * common;
                let emitted = pressure(&emitted_curve, index);
                let trained = pressure(&training_curve, index);
                assert!(
                    (emitted - expected).norm() / expected.norm() < 1.0e-8,
                    "emitted graph differs from independent sum at {frequency} Hz"
                );
                assert!(
                    (trained - expected).norm() / expected.norm() < 1.0e-8,
                    "training graph differs from independent sum at {frequency} Hz"
                );
                let correction = emitted / fixed_baseline;
                assert!((correction - common).norm() < 1.0e-8);
                if common_gain == 0.0 {
                    assert!(
                        (correction - Complex64::new(1.0, 0.0)).norm() < 1.0e-8,
                        "identity correction must preserve the same fixed routed graph"
                    );
                }
            }
        }
    }

    #[test]
    fn deployed_source_refresh_uses_final_exported_chain_after_post_eq_reversion() {
        let initial = curve(60.0);
        let mut lfe = chain("LFE", initial.clone(), Some(initial.clone()));
        lfe.plugins = vec![
            mark_plugin_stage(roomeq_engine::output::create_delay_plugin(2.5), "pre_route"),
            mark_plugin_stage(roomeq_engine::output::create_gain_plugin(-6.0), "pre_route"),
            mark_plugin_stage(roomeq_engine::output::create_gain_plugin(3.0), "post_route"),
        ];
        let graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".to_string(),
            physical_sub_outputs: Vec::new(),
            stereo_routing: None,
            input_channels: vec!["LFE".to_string()],
            output_channels: vec!["LFE".to_string()],
            routes: vec![low_route("LFE", 0)],
            matrix: None,
            input_trim_db: HashMap::new(),
            post_dsp_main_alignment_band_hz: None,
            advisories: Vec::new(),
        };
        let mut channels = HashMap::from([("LFE".to_string(), lfe)]);
        let before = reconstruct_deployed_source_curves(
            &channels,
            &HashMap::new(),
            &graph,
            None,
            48_000.0,
            std::path::Path::new("."),
        )
        .expect("deployed curve with post-EQ");

        channels.get_mut("LFE").unwrap().plugins.retain(|plugin| {
            plugin
                .parameters
                .get("room_eq_stage")
                .and_then(serde_json::Value::as_str)
                != Some("post_route")
        });
        let after = reconstruct_deployed_source_curves(
            &channels,
            &HashMap::new(),
            &graph,
            None,
            48_000.0,
            std::path::Path::new("."),
        )
        .expect("deployed curve after post-EQ reversion");

        for (with_post_eq, reverted) in before["LFE"].spl.iter().zip(after["LFE"].spl.iter()) {
            assert!((with_post_eq - reverted - 3.0).abs() < 1.0e-9);
        }
        for (with_post_eq, reverted) in before["LFE"]
            .phase
            .as_ref()
            .unwrap()
            .iter()
            .zip(after["LFE"].phase.as_ref().unwrap().iter())
        {
            let error = (with_post_eq - reverted + 180.0).rem_euclid(360.0) - 180.0;
            assert!(error.abs() < 1.0e-9);
        }
    }

    #[test]
    fn deployed_source_refresh_replays_main_chain_instead_of_stale_final_curve() {
        let initial = curve(60.0);
        let mut main = chain("L", initial.clone(), Some(curve(90.0)));
        main.plugins.push(mark_plugin_stage(
            roomeq_engine::output::create_gain_plugin(-3.0),
            "pre_route",
        ));
        let graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".to_string(),
            physical_sub_outputs: Vec::new(),
            stereo_routing: None,
            input_channels: vec!["L".to_string(), "LFE".to_string()],
            output_channels: vec!["L".to_string(), "LFE".to_string()],
            routes: vec![low_route("L", 0)],
            matrix: None,
            input_trim_db: HashMap::new(),
            post_dsp_main_alignment_band_hz: None,
            advisories: Vec::new(),
        };
        let mut channels = HashMap::from([
            ("L".to_string(), main),
            (
                "LFE".to_string(),
                chain("LFE", curve(20.0), Some(curve(20.0))),
            ),
        ]);

        let before = reconstruct_deployed_source_curves(
            &channels,
            &HashMap::new(),
            &graph,
            None,
            48_000.0,
            std::path::Path::new("."),
        )
        .unwrap();
        channels.get_mut("L").unwrap().final_curve = Some(CurveData::from(&curve(20.0)));
        let after = reconstruct_deployed_source_curves(
            &channels,
            &HashMap::new(),
            &graph,
            None,
            48_000.0,
            std::path::Path::new("."),
        )
        .unwrap();

        assert_eq!(before["L"].spl, after["L"].spl);
        assert_eq!(before["L"].phase, after["L"].phase);
    }

    #[test]
    fn deployed_source_refresh_rejects_more_than_three_db_of_cancellation() {
        let initial = curve(60.0);
        let graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".to_string(),
            physical_sub_outputs: Vec::new(),
            stereo_routing: None,
            input_channels: vec!["L".to_string(), "LFE".to_string()],
            output_channels: vec!["L".to_string(), "LFE".to_string()],
            routes: vec![low_route("L", 0)],
            matrix: None,
            input_trim_db: HashMap::new(),
            post_dsp_main_alignment_band_hz: None,
            advisories: Vec::new(),
        };
        let bass = super::super::engine_bass_management::predict_bass_source_curve_from_routes(
            &initial, None, &graph, "L", 48_000.0,
        )
        .expect("routed bass branch");
        let mut cancelling_main = bass.clone();
        cancelling_main
            .phase
            .as_mut()
            .unwrap()
            .mapv_inplace(|phase| phase + 180.0);
        let channels = HashMap::from([
            (
                "L".to_string(),
                chain("L", initial.clone(), Some(cancelling_main)),
            ),
            (
                "LFE".to_string(),
                chain("LFE", initial.clone(), Some(initial)),
            ),
        ]);

        let error = reconstruct_deployed_source_curves(
            &channels,
            &HashMap::new(),
            &graph,
            None,
            48_000.0,
            std::path::Path::new("."),
        )
        .expect_err("anti-phase crossover must be rejected");
        assert!(
            error
                .to_string()
                .contains("final routed crossover underfill")
        );
    }

    fn cancelling_setup() -> (HashMap<String, ChannelDspChain>, BassManagementRoutingGraph) {
        let initial = curve(60.0);
        let graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".to_string(),
            physical_sub_outputs: Vec::new(),
            stereo_routing: None,
            input_channels: vec!["L".to_string(), "LFE".to_string()],
            output_channels: vec!["L".to_string(), "LFE".to_string()],
            routes: vec![low_route("L", 0)],
            matrix: None,
            input_trim_db: HashMap::new(),
            post_dsp_main_alignment_band_hz: None,
            advisories: Vec::new(),
        };
        let bass = super::super::engine_bass_management::predict_bass_source_curve_from_routes(
            &initial, None, &graph, "L", 48_000.0,
        )
        .expect("routed bass branch");
        let mut cancelling_main = bass.clone();
        cancelling_main
            .phase
            .as_mut()
            .unwrap()
            .mapv_inplace(|phase| phase + 180.0);
        let channels = HashMap::from([
            (
                "L".to_string(),
                chain("L", initial.clone(), Some(cancelling_main)),
            ),
            (
                "LFE".to_string(),
                chain("LFE", initial.clone(), Some(initial)),
            ),
        ]);
        (channels, graph)
    }

    fn accepted_source(accepted: bool) -> roomeq_model::BassManagementSourceReport {
        accepted_source_with_advisory(accepted, "source_route_de_optimized")
    }

    #[test]
    fn post_eq_screening_matches_serialized_graph_with_different_sub_grid() {
        let config = roomeq_model::RoomConfig::default();
        let (_, mut graph) = cancelling_setup();
        graph.physical_sub_outputs = vec!["LFE".to_string()];
        let full_sub = curve(60.0);
        let mut main = super::super::engine_bass_management::predict_bass_source_curve_from_routes(
            &full_sub, None, &graph, "L", 48_000.0,
        )
        .unwrap();
        main.spl.mapv_inplace(|level| level + 12.0);
        main.phase
            .as_mut()
            .unwrap()
            .mapv_inplace(|phase| phase + 180.0);
        let sub = Curve {
            freq: ndarray::array![20.0, 80.0, 400.0],
            spl: ndarray::Array1::from_elem(3, 60.0),
            phase: Some(ndarray::Array1::zeros(3)),
            ..Curve::default()
        };
        for (boost, accepted) in [(0.0, true), (6.0, false)] {
            let mut corrected_sub = sub.clone();
            corrected_sub.spl.mapv_inplace(|level| level + boost);
            let bass = super::super::engine_bass_management::predict_bass_source_curve_from_routes(
                &corrected_sub,
                None,
                &graph,
                "L",
                48_000.0,
            )
            .unwrap();
            let screening = super::super::post::post_eq_crossover_cancellation(
                &config, "L", &main, &bass, 80.0,
            )
            .expect("mismatched grids must not erase screening evidence");
            assert_eq!(screening.accepted, accepted);
            let mut sub_chain = chain("LFE", sub.clone(), None);
            sub_chain.plugins.push(mark_plugin_stage(
                roomeq_engine::output::create_gain_plugin(boost),
                "post_route",
            ));
            let channels = HashMap::from([
                ("L".to_string(), chain("L", main.clone(), None)),
                ("LFE".to_string(), sub_chain),
            ]);
            let serialized = serde_json::to_string(&(channels, &graph)).unwrap();
            let (channels, graph): (HashMap<String, ChannelDspChain>, BassManagementRoutingGraph) =
                serde_json::from_str(&serialized).unwrap();
            let replay = reconstruct_deployed_source_curves(
                &channels,
                &HashMap::new(),
                &graph,
                None,
                48_000.0,
                std::path::Path::new("."),
            );
            assert_eq!(replay.is_ok(), accepted, "serialized playback: {replay:?}");
        }
    }

    #[test]
    fn final_cancellation_replay_accepts_ten_to_four_and_keeps_original_baseline() {
        let (_, graph) = cancelling_setup();
        let raw_sub = curve(80.0);
        let bass = super::super::engine_bass_management::predict_bass_source_curve_from_routes(
            &raw_sub, None, &graph, "L", 48000.0,
        )
        .unwrap();
        let main_with_deficit = |deficit: f64| {
            let mut main = bass.clone();
            let delta = (10_f64.powf(-deficit / 20.0) / 2.0).acos().to_degrees() * 2.0;
            main.phase.as_mut().unwrap().mapv_inplace(|p| p + delta);
            main
        };
        let baseline =
            roomeq_engine::topology::cancellation_baseline(&main_with_deficit(10.0), &bass, 80.0)
                .unwrap();
        let mut optimization = super::super::joint_bass_management_report_from_parts(&[], &[], &[]);
        optimization.crossover_cancellation = Some(roomeq_model::CrossoverCancellationContext {
            limit_db: 3.0,
            sources: [("L".into(), baseline)].into(),
        });
        for deficit in [4.0, 4.0, 10.0, 11.0] {
            let channels = HashMap::from([
                ("L".into(), chain("L", main_with_deficit(deficit), None)),
                ("LFE".into(), chain("LFE", raw_sub.clone(), None)),
            ]);
            let (curves, evidence) =
                super::super::reconstruct::reconstruct_deployed_source_curves_with_evidence(
                    &channels,
                    &HashMap::new(),
                    &graph,
                    Some(&optimization),
                    48000.0,
                    std::path::Path::new("."),
                );
            assert_eq!(evidence.len(), 1);
            let assessed = &evidence[0];
            assert_eq!(assessed.source_channel, "L");
            assert!((assessed.baseline_db.unwrap() - 10.0).abs() < 1e-6);
            assert!((assessed.final_db - deficit).abs() < 1e-6);
            assert_eq!(assessed.limit_db, 3.0);
            assert!(
                (assessed.comparison_band_hz[0]..=assessed.comparison_band_hz[1])
                    .contains(&assessed.final_worst_frequency_hz)
            );
            assert_eq!(curves.is_ok(), deficit == 4.0);
            assert_eq!(assessed.accepted, curves.is_ok());
            if assessed.accepted {
                assert_eq!(assessed.reason, "improved_residual_cancellation");
            }
        }
    }

    #[test]
    fn configured_cancellation_baseline_is_captured_before_eq_and_array_optimization() {
        use roomeq_model::*;
        let mut config = RoomConfig::default();
        config.optimizer.max_crossover_cancellation_db = 5.0;
        config.speakers.insert(
            "sub".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(curve(80.0))),
        );
        config.system = Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: HashMap::from([("L".into(), "left".into())]),
            subwoofers: Some(SubwooferSystemConfig {
                config: SubwooferStrategy::Single,
                routing: Default::default(),
                outputs: vec![SubwooferOutput {
                    id: "Sub1".into(),
                    speaker: "sub".into(),
                }],
                crossover: Some("bass".into()),
            }),
            ..Default::default()
        });
        config.crossovers = Some(HashMap::from([(
            "bass".into(),
            CrossoverConfig {
                crossover_type: "LR24".into(),
                frequency: Some(80.0),
                frequencies: None,
                frequency_range: None,
            },
        )]));
        let mut main = curve(80.0);
        main.phase.as_mut().unwrap().fill(180.0);
        config.speakers.insert(
            "left".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(main.clone())),
        );
        let mains = HashMap::from([("L".into(), main)]);
        let baseline = super::super::helpers::capture_crossover_cancellation_baseline(
            &config, &mains, 48000.0, 256,
        )
        .unwrap();
        assert_eq!(baseline.limit_db, 5.0);
        assert!(baseline.sources.contains_key("L"));
        let frozen = baseline.sources["L"].cancellation_db.clone();
        // A spatial power average has no phase. The baseline must instead
        // select the same primary seat for every physical source.
        let mut multiseat = config.clone();
        multiseat.optimizer.multi_seat = Some(MultiSeatConfig {
            primary_seat: 1,
            ..Default::default()
        });
        multiseat.speakers.insert(
            "left".into(),
            SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(vec![
                curve(40.0),
                mains["L"].clone(),
            ])),
        );
        multiseat.speakers.insert(
            "sub".into(),
            SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(vec![
                curve(60.0),
                curve(80.0),
            ])),
        );
        let mut averaged_main = curve(70.0);
        averaged_main.phase = None;
        let averaged = HashMap::from([("L".into(), averaged_main)]);
        let selected = super::super::helpers::capture_crossover_cancellation_baseline(
            &multiseat, &averaged, 48000.0, 256,
        )
        .unwrap();
        assert_eq!(
            selected
                .sources
                .get("L")
                .map(|source| &source.cancellation_db),
            Some(&frozen),
            "primary-seat baseline must equal the same-seat single-capture reference"
        );
        multiseat.speakers.insert(
            "sub".into(),
            SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(vec![
                curve(110.0),
                curve(80.0),
            ])),
        );
        multiseat.speakers.insert(
            "left".into(),
            SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(vec![
                curve(120.0),
                mains["L"].clone(),
            ])),
        );
        let changed_other_seat = super::super::helpers::capture_crossover_cancellation_baseline(
            &multiseat, &averaged, 48000.0, 256,
        )
        .unwrap();
        assert_eq!(changed_other_seat.sources["L"].cancellation_db, frozen);
        multiseat
            .optimizer
            .multi_seat
            .as_mut()
            .unwrap()
            .primary_seat = 2;
        assert!(
            super::super::helpers::capture_crossover_cancellation_baseline(
                &multiseat, &averaged, 48000.0, 256,
            )
            .is_err(),
            "an unavailable primary seat must not fall back to another seat"
        );
        multiseat
            .optimizer
            .multi_seat
            .as_mut()
            .unwrap()
            .primary_seat = 1;
        let mut magnitude_only = curve(80.0);
        magnitude_only.phase = None;
        multiseat.speakers.insert(
            "sub".into(),
            SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(vec![
                curve(80.0),
                magnitude_only,
            ])),
        );
        assert!(
            super::super::helpers::capture_crossover_cancellation_baseline(
                &multiseat, &averaged, 48000.0, 256,
            )
            .unwrap()
            .sources
            .is_empty(),
            "phase at an unselected seat cannot justify a coherent baseline"
        );
        config.system.as_mut().unwrap().bass_management = Some(BassManagementConfig {
            sub_trim_db: -6.0,
            ..Default::default()
        });
        let trimmed = super::super::helpers::capture_crossover_cancellation_baseline(
            &config, &mains, 48000.0, 256,
        )
        .unwrap();
        assert_ne!(
            trimmed.sources["L"].cancellation_db, frozen,
            "configured trim must be preserved in the baseline"
        );
        config.optimizer.crossover_cancellation_baseline = Some(baseline);
        config.speakers.insert(
            "sub".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(curve(20.0))),
        );
        assert_eq!(
            config
                .optimizer
                .crossover_cancellation_baseline
                .as_ref()
                .unwrap()
                .sources["L"]
                .cancellation_db,
            frozen
        );
    }

    fn accepted_source_with_advisory(
        accepted: bool,
        advisory: &str,
    ) -> roomeq_model::BassManagementSourceReport {
        roomeq_model::BassManagementSourceReport {
            source_channel: "L".to_string(),
            group_id: "lcr".to_string(),
            main_delay_ms: 0.0,
            bass_route_delay_ms: 0.0,
            polarity_inverted: false,
            trim_db: 0.0,
            objective_before: None,
            objective_after: None,
            accepted,
            safety_restored: false,
            advisories: if accepted {
                vec![advisory.to_string()]
            } else {
                Vec::new()
            },
        }
    }

    fn baseline_report(
        sources: &[roomeq_model::BassManagementSourceReport],
    ) -> roomeq_model::BassManagementOptimizationReport {
        let mut report = super::super::joint_bass_management_report_from_parts(&[], sources, &[]);
        report.crossover_cancellation = Some(roomeq_model::CrossoverCancellationContext {
            limit_db: 3.0,
            sources: sources
                .iter()
                .filter(|s| s.accepted)
                .map(|s| {
                    (
                        s.source_channel.clone(),
                        roomeq_model::CrossoverCancellationBaseline {
                            crossover_hz: 80.0,
                            frequencies_hz: vec![20.0, 20000.0],
                            cancellation_db: vec![30.0, 30.0],
                        },
                    )
                })
                .collect(),
        });
        report
    }

    #[test]
    fn splice_replay_ships_best_effort_for_accepted_residual_after_stages_exhausted() {
        // Both the clean acceptance and the still-excessive improvement record
        // a reviewed tradeoff; either must ship best-effort, not fail the run.
        for advisory in [
            "source_route_de_optimized",
            "source_route_de_optimized_pending_underfill_correction:4.791db",
        ] {
            let (mut channels, graph) = cancelling_setup();
            // No FIR and no post-route correction EQ: nothing revertible remains.
            let optimization = baseline_report(&[accepted_source_with_advisory(true, advisory)]);
            let mut reverted = Vec::new();
            let deployed = super::super::reconstruct::replay_until_splice_safe(
                &mut channels,
                &mut HashMap::new(),
                &mut reverted,
                &HashMap::new(),
                &graph,
                Some(&optimization),
                48_000.0,
                std::path::Path::new("."),
                &|_| 80.0,
                "LFE",
                20.0,
                130.0,
                16_000.0,
            )
            .expect("accepted residual must ship best-effort, not fail the run");
            assert!(deployed.contains_key("L"));
            assert_eq!(
                reverted,
                vec!["L:improved_residual_cancellation".to_string()]
            );
        }
    }

    #[test]
    fn crossover_timing_refused_detects_explicit_refusal_only() {
        assert!(!super::super::consts::crossover_timing_refused(None));
        let mut report = baseline_report(&[accepted_source(true)]);
        assert!(!super::super::consts::crossover_timing_refused(Some(
            &report
        )));
        report.advisories.push(format!(
            "{}source 'L' lacks stationary timing evidence",
            super::super::consts::CROSSOVER_TIMING_REFUSED_ADVISORY_PREFIX
        ));
        assert!(super::super::consts::crossover_timing_refused(Some(
            &report
        )));
    }

    #[test]
    fn splice_replay_skips_stripping_when_timing_refused() {
        // A refused timing reference leaves main/sub phase uncalibrated, so a
        // coherent splice verdict is arbitrary: ship the curves instead of
        // stripping correction stages on luck.
        let (mut channels, graph) = cancelling_setup();
        let mut optimization = baseline_report(&[accepted_source(true)]);
        optimization.advisories.push(format!(
            "{}source 'L' lacks stationary timing evidence",
            super::super::consts::CROSSOVER_TIMING_REFUSED_ADVISORY_PREFIX
        ));
        let mut reverted = Vec::new();
        let deployed = super::super::reconstruct::replay_until_splice_safe(
            &mut channels,
            &mut HashMap::new(),
            &mut reverted,
            &HashMap::new(),
            &graph,
            Some(&optimization),
            48_000.0,
            std::path::Path::new("."),
            &|_| 80.0,
            "LFE",
            20.0,
            130.0,
            16_000.0,
        )
        .expect("refused timing must not strip corrections");
        assert!(deployed.contains_key("L"));
        assert!(reverted.is_empty());
    }

    #[test]
    fn splice_replay_keeps_hard_error_without_accepted_route_evidence() {
        let (channels, graph) = cancelling_setup();
        for optimization in [
            None,
            Some(baseline_report(&[accepted_source(false)])),
            Some(super::super::joint_bass_management_report_from_parts(
                &[],
                &[accepted_source(true)],
                &[],
            )),
        ] {
            let mut reverted = Vec::new();
            let error = super::super::reconstruct::replay_until_splice_safe(
                &mut channels.clone(),
                &mut HashMap::new(),
                &mut reverted,
                &HashMap::new(),
                &graph,
                optimization.as_ref(),
                48_000.0,
                std::path::Path::new("."),
                &|_| 80.0,
                "LFE",
                20.0,
                130.0,
                16_000.0,
            )
            .expect_err("unaccepted splice must stay a hard error");
            assert!(
                error
                    .to_string()
                    .contains("final routed crossover underfill")
            );
            assert!(reverted.is_empty());
        }
    }

    fn two_cancelling_sources() -> (HashMap<String, ChannelDspChain>, BassManagementRoutingGraph) {
        let (mut channels, mut graph) = cancelling_setup();
        let mut right = channels["L"].clone();
        right.channel = "R".into();
        channels.insert("R".into(), right);
        graph.input_channels.insert(1, "R".into());
        graph.output_channels.insert(1, "R".into());
        graph.routes.push(low_route("R", 1));
        (channels, graph)
    }

    #[test]
    fn best_effort_snapshot_checks_every_unaccepted_source() {
        let (channels, graph) = two_cancelling_sources();
        let optimization = baseline_report(&[accepted_source(true)]);
        let mut degraded = Vec::new();
        let error = super::super::reconstruct::reconstruct_deployed_snapshot_best_effort(
            &channels,
            &HashMap::new(),
            &graph,
            Some(&optimization),
            48_000.0,
            std::path::Path::new("."),
            &mut degraded,
        )
        .expect_err("the accepted L residual must not exempt unaccepted R");
        assert!(
            error
                .to_string()
                .contains("final routed crossover underfill for 'R'")
        );
        assert!(
            degraded.is_empty(),
            "failed snapshot must not publish partial acceptance"
        );
    }

    #[test]
    fn splice_replay_checks_every_unaccepted_source() {
        let (mut channels, graph) = two_cancelling_sources();
        let optimization = baseline_report(&[accepted_source(true)]);
        let mut reverted = Vec::new();
        let error = super::super::reconstruct::replay_until_splice_safe(
            &mut channels,
            &mut HashMap::new(),
            &mut reverted,
            &HashMap::new(),
            &graph,
            Some(&optimization),
            48_000.0,
            std::path::Path::new("."),
            &|_| 80.0,
            "LFE",
            20.0,
            130.0,
            16_000.0,
        )
        .expect_err("the accepted L residual must not skip R's replay");
        assert!(
            error
                .to_string()
                .contains("final routed crossover underfill for 'R'")
        );
        assert!(
            reverted.is_empty(),
            "no correction was reverted and replay failed"
        );
    }

    #[test]
    fn best_effort_records_each_accepted_residual_source() {
        let (mut channels, graph) = two_cancelling_sources();
        let left = accepted_source(true);
        let mut right = left.clone();
        right.source_channel = "R".into();
        let optimization = baseline_report(&[left, right]);
        let expected = vec![
            "L:improved_residual_cancellation".to_string(),
            "R:improved_residual_cancellation".to_string(),
        ];
        let mut degraded = Vec::new();
        let snapshot = super::super::reconstruct::reconstruct_deployed_snapshot_best_effort(
            &channels,
            &HashMap::new(),
            &graph,
            Some(&optimization),
            48_000.0,
            std::path::Path::new("."),
            &mut degraded,
        )
        .unwrap();
        assert_eq!(degraded, expected);
        let mut reverted = Vec::new();
        let deployed = super::super::reconstruct::replay_until_splice_safe(
            &mut channels,
            &mut HashMap::new(),
            &mut reverted,
            &HashMap::new(),
            &graph,
            Some(&optimization),
            48_000.0,
            std::path::Path::new("."),
            &|_| 80.0,
            "LFE",
            20.0,
            130.0,
            16_000.0,
        )
        .unwrap();
        assert_eq!(reverted, expected);
        assert_eq!(deployed["R"].spl, snapshot["R"].spl);
        assert!(
            reconstruct_deployed_source_curves(
                &channels,
                &HashMap::new(),
                &graph,
                Some(&optimization),
                48_000.0,
                std::path::Path::new("."),
            )
            .is_ok(),
            "strict replay must use the same numeric baseline policy"
        );
    }

    #[test]
    fn splice_replay_reverts_later_source_after_accepted_residual() {
        let (mut channels, graph) = two_cancelling_sources();
        let bass = super::super::engine_bass_management::predict_bass_source_curve_from_routes(
            &curve(60.0),
            None,
            &graph,
            "R",
            48_000.0,
        )
        .unwrap();
        let mut right = chain("R", bass, None);
        right.plugins.push(mark_plugin_stage(
            roomeq_engine::output::create_labeled_eq_plugin(
                &[super::super::Biquad::new(
                    super::super::BiquadFilterType::AllPass,
                    80.0,
                    48_000.0,
                    1.0,
                    0.0,
                )],
                "post_eq",
            ),
            "post_route",
        ));
        channels.insert("R".into(), right);
        let optimization = baseline_report(&[accepted_source(true)]);
        let mut reverted = Vec::new();
        let deployed = super::super::reconstruct::replay_until_splice_safe(
            &mut channels,
            &mut HashMap::new(),
            &mut reverted,
            &HashMap::new(),
            &graph,
            Some(&optimization),
            48_000.0,
            std::path::Path::new("."),
            &|_| 80.0,
            "LFE",
            20.0,
            130.0,
            16_000.0,
        )
        .unwrap();
        assert!(
            channels["R"].plugins.is_empty(),
            "R's phase-breaking EQ was not examined"
        );
        assert!(reverted.contains(&"R:peq".to_string()));
        assert!(reverted.contains(&"L:improved_residual_cancellation".to_string()));
        assert!(!reverted.contains(&"R:improved_residual_cancellation".to_string()));
        assert!(deployed["R"].spl.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn deployed_source_refresh_keeps_safe_route_with_large_target_residual() {
        let initial = curve(60.0);
        let mut main = chain("L", initial.clone(), Some(initial.clone()));
        main.target_curve = Some(CurveData::from(&curve(90.0)));
        let graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".to_string(),
            physical_sub_outputs: Vec::new(),
            stereo_routing: None,
            input_channels: vec!["L".to_string(), "LFE".to_string()],
            output_channels: vec!["L".to_string(), "LFE".to_string()],
            routes: vec![low_route("L", 0)],
            matrix: None,
            input_trim_db: HashMap::new(),
            post_dsp_main_alignment_band_hz: None,
            advisories: Vec::new(),
        };
        let channels = HashMap::from([
            ("L".to_string(), main),
            (
                "LFE".to_string(),
                chain("LFE", curve(20.0), Some(curve(20.0))),
            ),
        ]);

        let deployed = reconstruct_deployed_source_curves(
            &channels,
            &HashMap::new(),
            &graph,
            None,
            48_000.0,
            std::path::Path::new("."),
        )
        .expect("target residual must not suppress a cancellation-safe routed artifact");
        assert!(deployed.contains_key("L"));
    }

    #[test]
    fn common_headroom_safety_is_applied_after_route_sum() {
        let initial = curve(70.0);
        let mut channel = chain("L", initial.clone(), Some(initial));

        apply_output_safety_gain(&mut channel, -6.0);

        let safety = channel.plugins.last().unwrap();
        assert_eq!(safety.parameters["room_eq_stage"], "post_route");
        assert_eq!(
            safety.parameters["label"],
            "post_dsp_output_headroom_safety"
        );
        assert!(
            channel
                .final_curve
                .as_ref()
                .unwrap()
                .spl
                .iter()
                .all(|level| (*level - 64.0).abs() < 1.0e-12)
        );
    }

    #[test]
    fn physical_sub_tonal_objective_uses_only_common_transfer_and_gain() {
        let physical_sub = curve(60.0);
        let objective = physical_sub_tonal_objective_curve(&physical_sub, 3.0);

        assert!(
            objective
                .spl
                .iter()
                .all(|level| (*level - 63.0).abs() < 1.0e-12)
        );
        assert_eq!(objective.freq, physical_sub.freq);
        assert_eq!(objective.phase, physical_sub.phase);
    }

    #[test]
    fn programme_headroom_uses_the_largest_declared_logical_input_peak() {
        let (original, config) = recalibration_fixture(10.0);
        let safety_cut = |result: &roomeq_engine::room_result::RoomOptimizationResult| {
            result.channels["L"]
                .plugins
                .iter()
                .filter(|plugin| plugin.parameters["label"] == "post_dsp_output_headroom_safety")
                .map(|plugin| -plugin.parameters["gain_db"].as_f64().unwrap())
                .sum::<f64>()
        };
        let mut full = original.clone();
        seed_post_dsp_calibration(&mut full, &config);
        let full_cut = safety_cut(&full);
        assert!(full_cut > 0.0);

        let mut reserved_config = config.clone();
        reserved_config.optimizer.finalization.default_input_peak = 0.1;
        let mut reserved = original.clone();
        seed_post_dsp_calibration(&mut reserved, &reserved_config);
        assert!((safety_cut(&reserved) - (full_cut - 20.0).max(0.0)).abs() < 1e-9);
        let outputs = crate::electrical_headroom::assess_final_graph(
            &reserved.to_dsp_chain_output(),
            48_000.0,
            std::path::Path::new("."),
            &reserved_config.optimizer.finalization,
        )
        .unwrap();
        let full_outputs = crate::electrical_headroom::assess_final_graph(
            &full.to_dsp_chain_output(),
            48_000.0,
            std::path::Path::new("."),
            &config.optimizer.finalization,
        )
        .unwrap();
        // This calibration model permits its configured downstream headroom.
        // Finalization separately enforces the digital ceiling. Crediting the
        // smaller input bound must never increase a physical output's peak.
        for output in &outputs {
            let previous = full_outputs
                .iter()
                .find(|value| value.output == output.output)
                .unwrap();
            assert!(output.peak_dbfs.unwrap() <= previous.peak_dbfs.unwrap() + 1e-6);
        }

        // One full-scale input prevents a uniform 20 dB reserve claim.
        reserved_config
            .optimizer
            .finalization
            .input_peak_limits
            .insert("LFE".into(), 1.0);
        let mut mixed = original;
        seed_post_dsp_calibration(&mut mixed, &reserved_config);
        assert!((safety_cut(&mixed) - full_cut).abs() < 1e-9);
    }

    #[test]
    fn final_input_calibration_aligns_mains_without_cancelling_lfe_gain() {
        let sub = curve(60.0);
        let mut channels = HashMap::from([
            ("L".to_string(), chain("L", curve(70.0), Some(curve(70.0)))),
            ("R".to_string(), chain("R", curve(66.0), Some(curve(66.0)))),
            ("LFE".to_string(), chain("LFE", sub.clone(), None)),
        ]);
        let mut graph = BassManagementRoutingGraph {
            physical_sub_output: "LFE".to_string(),
            physical_sub_outputs: Vec::new(),
            stereo_routing: None,
            input_channels: vec!["L".to_string(), "R".to_string(), "LFE".to_string()],
            output_channels: vec!["L".to_string(), "R".to_string(), "LFE".to_string()],
            routes: vec![low_route("L", 0), low_route("R", 1), low_route("LFE", 2)],
            matrix: Some(BassManagementMatrix {
                input_channel_map: vec![0, 1, 2],
                output_channel_map: vec![2, 2, 2],
                matrix: vec![1.0, 1.0, 1.0],
                route_count: 3,
            }),
            input_trim_db: HashMap::new(),
            post_dsp_main_alignment_band_hz: None,
            advisories: Vec::new(),
        };

        let (trims, deployed_source_curves) = calibrate_post_dsp_input_levels(
            &roomeq_model::RoomConfig::default(),
            &["L".to_string(), "R".to_string()],
            "LFE",
            (100.0, 400.0),
            48_000.0,
            std::path::Path::new("."),
            &HashMap::new(),
            &mut channels,
            &mut graph,
            None,
        )
        .unwrap();

        assert!(trims.values().all(|trim| *trim <= 1.0e-12));
        let mut observed_means = Vec::new();
        for role in ["L", "R"] {
            observed_means.push(average_spl(&deployed_source_curves[role], (100.0, 400.0)));
        }
        let spread = observed_means
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            - observed_means.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            spread < 1.0e-5,
            "post-DSP main level spread was {spread} dB"
        );
        assert!((trims["LFE"] - trims["R"]).abs() < 1.0e-12);
        assert_eq!(graph.input_trim_db, trims);
        assert_eq!(graph.matrix.as_ref().unwrap().route_count, 3);
        assert!(
            graph
                .advisories
                .contains(&"post_dsp_input_levels_aligned_down".to_string())
        );
    }

    #[test]
    fn untagged_legacy_eq_stage_is_refused_by_deployed_reconstruction() {
        use math_audio_iir_fir::{Biquad, BiquadFilterType};

        let (mut result, _config) = recalibration_fixture(10.0);
        let peak = Biquad::new(BiquadFilterType::Peak, 200.0, 48_000.0, 0.8, 6.0);
        result.channels.get_mut("L").unwrap().plugins.push(
            roomeq_engine::output::create_eq_plugin(std::slice::from_ref(&peak)),
        );
        let graph = result
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .as_ref()
            .unwrap();
        let error = super::super::reconstruct::reconstruct_deployed_source_curves_unenforced(
            &result.channels,
            &HashMap::new(),
            graph,
            None,
            48_000.0,
            std::path::Path::new("."),
        )
        .expect_err("the serialized physical routing contract requires EQ ownership");
        assert!(
            error.to_string().contains("unresolved plugin ownership"),
            "untagged EQ must fail closed instead of being silently assigned to a stage: {error}"
        );
    }

    #[test]
    fn zero_strength_recalibration_removes_obsolete_gains_and_preserves_configuration() {
        use math_audio_iir_fir::{Biquad, BiquadFilterType};

        let (mut result, config) = recalibration_fixture(10.0);
        let peak = Biquad::new(BiquadFilterType::Peak, 200.0, 48_000.0, 0.8, 6.0);
        result
            .channels
            .get_mut("L")
            .unwrap()
            .plugins
            .push(mark_plugin_stage(
                roomeq_engine::output::create_eq_plugin(std::slice::from_ref(&peak)),
                "post_route",
            ));
        result.channel_results.get_mut("L").unwrap().biquads = vec![peak];
        seed_post_dsp_calibration(&mut result, &config);
        let seeded_graph = result
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .as_ref()
            .unwrap();
        assert!(
            seeded_graph
                .advisories
                .iter()
                .any(|advisory| { advisory.starts_with("common_input_headroom_safety_trim_db:") })
        );
        assert!(result.channels["L"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("post_dsp_output_headroom_safety")
        }));

        let graph = result
            .metadata
            .bass_management
            .as_mut()
            .unwrap()
            .routing_graph
            .as_mut()
            .unwrap();
        set_redirected_route_gain(graph, 0.0);
        let routes_after_trial_rollback = graph.routes.clone();
        result
            .channels
            .get_mut("L")
            .unwrap()
            .plugins
            .retain(|plugin| plugin.plugin_type != "eq");
        result.channel_results.get_mut("L").unwrap().biquads.clear();
        let untouched_original = result.clone();

        assert!(
            super::super::apply::recalibrate_post_dsp_levels(
                &mut result,
                &config,
                48_000.0,
                std::path::Path::new(".")
            )
            .unwrap()
        );

        let original_l_trim = untouched_original
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .as_ref()
            .unwrap()
            .input_trim_db["L"];
        let fresh_graph = result
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .as_ref()
            .unwrap();
        assert!(
            original_l_trim < -5.0,
            "expected the boosted trial to retain its old trim, got {original_l_trim}"
        );
        assert!((fresh_graph.input_trim_db["L"] + 2.0).abs() < 1.0e-5);
        assert!(fresh_graph.input_trim_db["R"].abs() < 1.0e-12);
        assert!(fresh_graph.input_trim_db["Sub1"].abs() < 1.0e-12);
        assert_eq!(
            serde_json::to_value(&fresh_graph.routes).unwrap(),
            serde_json::to_value(&routes_after_trial_rollback).unwrap()
        );
        assert_eq!(
            fresh_graph.post_dsp_main_alignment_band_hz,
            Some([100.0, 400.0])
        );
        assert!(
            fresh_graph
                .advisories
                .contains(&"post_dsp_input_levels_aligned_down".to_string())
        );
        assert!(
            !fresh_graph
                .advisories
                .iter()
                .any(|advisory| { advisory.starts_with("common_input_headroom_safety_trim_db:") })
        );
        assert!(result.channels["L"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("speaker_calibration")
        }));
        assert!(result.channels["Sub1"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("configured_sub_gain")
        }));
        assert!(!result.channels["Sub1"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("post_dsp_input_level_alignment")
        }));
        assert!(result.channels["L"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("post_dsp_input_level_alignment")
        }));
        assert!(
            untouched_original.channels["L"]
                .plugins
                .iter()
                .any(|plugin| {
                    plugin
                        .parameters
                        .get("label")
                        .and_then(serde_json::Value::as_str)
                        == Some("post_dsp_output_headroom_safety")
                }),
            "the independent original candidate must remain unchanged"
        );
    }

    #[test]
    fn recalibration_strips_stale_final_channel_alignment() {
        let (mut result, config) = recalibration_fixture(0.0);
        seed_post_dsp_calibration(&mut result, &config);
        // Mimic a trial cloned from a correction-era candidate: stale final
        // alignment gains plus their folded input-trim contribution.
        for (role, gain_db) in [("L", -2.0), ("R", -5.0)] {
            let mut stale = mark_plugin_stage(
                roomeq_engine::output::create_gain_plugin(gain_db),
                "pre_route",
            );
            stale.parameters["label"] = serde_json::json!("final_channel_level_alignment");
            result.channels.get_mut(role).unwrap().plugins.push(stale);
            let graph = result
                .metadata
                .bass_management
                .as_mut()
                .unwrap()
                .routing_graph
                .as_mut()
                .unwrap();
            *graph.input_trim_db.entry(role.to_string()).or_insert(0.0) += gain_db;
        }

        assert!(
            super::super::apply::recalibrate_post_dsp_levels(
                &mut result,
                &config,
                48_000.0,
                std::path::Path::new(".")
            )
            .unwrap()
        );

        // Recomputing the input alignment on curves that still carry the
        // stale final gains folds them into a uniform cut; both stages
        // must restart from stage-free chains and trims.
        for chain in result.channels.values() {
            assert!(!chain.plugins.iter().any(|plugin| {
                plugin
                    .parameters
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    == Some("final_channel_level_alignment")
            }));
        }
        let graph = result
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .as_ref()
            .unwrap();
        assert!(
            (graph.input_trim_db["L"] + 2.0).abs() < 1.0e-9,
            "input alignment must restart from stage-free curves, got {:?}",
            graph.input_trim_db
        );
        assert!(result.channels["L"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("speaker_calibration")
        }));
    }

    #[test]
    fn recalibration_recomputes_required_output_safety_and_is_idempotent() {
        let (mut result, config) = recalibration_fixture(0.0);
        seed_post_dsp_calibration(&mut result, &config);
        let graph = result
            .metadata
            .bass_management
            .as_mut()
            .unwrap()
            .routing_graph
            .as_mut()
            .unwrap();
        set_redirected_route_gain(graph, 10.0);

        assert!(
            super::super::apply::recalibrate_post_dsp_levels(
                &mut result,
                &config,
                48_000.0,
                std::path::Path::new(".")
            )
            .unwrap()
        );
        let first_safety: HashMap<_, _> = result
            .channels
            .iter()
            .filter_map(|(role, chain)| {
                chain.plugins.iter().find_map(|plugin| {
                    (plugin
                        .parameters
                        .get("label")
                        .and_then(serde_json::Value::as_str)
                        == Some("post_dsp_output_headroom_safety"))
                    .then(|| (role.clone(), plugin.parameters["gain_db"].as_f64().unwrap()))
                })
            })
            .collect();
        assert!(first_safety.contains_key("L"));
        assert!(first_safety.contains_key("R"));
        assert!(first_safety.contains_key("Sub1"));
        assert!(first_safety.values().all(|gain_db| *gain_db < 0.0));
        let first_graph = result
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .as_ref()
            .unwrap();
        assert!(first_graph.input_trim_db["Sub1"].abs() < 1.0e-12);
        let pre_protection_simulation = result
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .headroom_simulation
            .as_ref()
            .unwrap();
        assert!(
            pre_protection_simulation.margin_db < 0.0,
            "this report is the correlated-bus margin before the separate post-route safety gains"
        );

        assert!(
            super::super::apply::recalibrate_post_dsp_levels(
                &mut result,
                &config,
                48_000.0,
                std::path::Path::new(".")
            )
            .unwrap()
        );
        let second_safety: HashMap<_, _> = result
            .channels
            .iter()
            .filter_map(|(role, chain)| {
                chain.plugins.iter().find_map(|plugin| {
                    (plugin
                        .parameters
                        .get("label")
                        .and_then(serde_json::Value::as_str)
                        == Some("post_dsp_output_headroom_safety"))
                    .then(|| (role.clone(), plugin.parameters["gain_db"].as_f64().unwrap()))
                })
            })
            .collect();
        assert_eq!(
            first_safety, second_safety,
            "recalibration must not stack gains"
        );
        assert!(result.channels["L"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("speaker_calibration")
        }));
        assert!(result.channels["Sub1"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("configured_sub_gain")
        }));
    }

    #[test]
    fn structural_gain_fallback_retains_native_refusal_without_acceptance() {
        let (mut result, config) = recalibration_fixture(10.0);
        let directory = tempfile::tempdir().unwrap();
        crate::room_optimization::rebuild_routed_pruning_test_candidate(
            &mut result,
            &config,
            &HashMap::new(),
            48_000.0,
            directory.path(),
        )
        .expect("structural fallback must follow the production publication policy");
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        assert!(!report.accepted);
        assert!(
            matches!(
                report.decision,
                roomeq_model::CorrectionDecision::IdentityFallback
                    | roomeq_model::CorrectionDecision::SafeFallback
                    | roomeq_model::CorrectionDecision::Rejected
            ),
            "decision={:?}; violations={:?}",
            report.decision,
            report.violations
        );
        assert!(
            report
                .violations
                .iter()
                .any(|reason| { reason.contains("max_boost_limit_exceeded") })
        );
        assert!(result.metadata.stage_outcomes.iter().any(|stage| {
            stage.stage == "final_correction_selection"
                && stage.advisories.iter().any(|reason| {
                    reason.contains("baseline_quality_limit")
                        && reason.contains("15.000")
                        && reason.contains("12.500")
                })
        }));
    }

    #[test]
    fn finalization_gate_rollback_recomputes_derived_levels_without_stacking() {
        use math_audio_iir_fir::{Biquad, BiquadFilterType};

        let (mut result, config) = recalibration_fixture(10.0);
        let peak = Biquad::new(BiquadFilterType::Peak, 200.0, 48_000.0, 0.8, 6.0);
        let plugin = roomeq_engine::topology::mark_plugin_stage(
            roomeq_engine::output::create_eq_plugin(std::slice::from_ref(&peak)),
            "post_route",
        );
        result.channels.get_mut("L").unwrap().plugins.push(plugin);
        result.channel_results.get_mut("L").unwrap().biquads = vec![peak];
        seed_post_dsp_calibration(&mut result, &config);

        let stale_left_trim = result
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .as_ref()
            .unwrap()
            .input_trim_db["L"];
        assert!(
            stale_left_trim < -5.0,
            "fixture must carry the boosted-trial trim"
        );
        assert!(result.channels["L"].plugins.iter().any(|plugin| {
            plugin.plugin_type == "eq"
                && plugin
                    .parameters
                    .get("room_eq_stage")
                    .and_then(serde_json::Value::as_str)
                    == Some("post_route")
        }));

        let mut published_fallback = result.clone();
        let fallback_dir = tempfile::tempdir().unwrap();
        crate::room_optimization::rebuild_routed_pruning_test_candidate(
            &mut published_fallback,
            &config,
            &HashMap::new(),
            48_000.0,
            fallback_dir.path(),
        )
        .expect("test candidate needs a refreshed acceptance report before fallback publishing");
        crate::room_optimization::publish_structural_baseline_for_test(
            &mut published_fallback,
            &config,
            48_000.0,
            fallback_dir.path(),
        )
        .expect("structural fallback should rebuild Home Cinema-derived level state");
        assert!(
            !published_fallback.channels["L"]
                .plugins
                .iter()
                .any(|plugin| plugin.plugin_type == "eq"),
            "the published structural fallback must not retain the candidate PEQ"
        );
        let fallback_report = published_fallback
            .metadata
            .bass_management
            .as_ref()
            .unwrap();
        let fallback_graph = fallback_report.routing_graph.as_ref().unwrap();
        assert!(
            fallback_graph
                .input_trim_db
                .get("L")
                .is_some_and(|gain| (gain + 2.0).abs() < 1.0e-5),
            "fallback routing graph lost recalculated L trim: trims={:?}; plugins={:?}",
            fallback_graph.input_trim_db,
            published_fallback.channels["L"].plugins
        );
        assert_eq!(
            fallback_graph.post_dsp_main_alignment_band_hz,
            Some([100.0, 400.0])
        );
        assert!(
            fallback_graph
                .advisories
                .contains(&"post_dsp_input_levels_aligned_down".to_string())
        );
        let effective = roomeq_engine::home_cinema::effective_bass_management(&config).unwrap();
        let expected_pre_protection_margin =
            roomeq_engine::home_cinema::simulate_bass_bus_headroom(
                Some(fallback_graph),
                &effective.config.headroom_model,
                effective.config.headroom_margin_db,
                48_000.0,
            )
            .unwrap();
        let recorded_pre_protection_margin = fallback_report.headroom_simulation.as_ref().unwrap();
        assert!(
            (recorded_pre_protection_margin.margin_db - expected_pre_protection_margin.margin_db)
                .abs()
                < 1.0e-9,
            "fallback headroom report must match recalculated routing trims before output safety gains"
        );

        let directory = tempfile::tempdir().unwrap();
        crate::room_optimization::rebuild_routed_pruning_test_candidate(
            &mut result,
            &config,
            &HashMap::new(),
            48_000.0,
            directory.path(),
        )
        .expect("the safety gate should roll back the regressing PEQ and rebuild its gains");

        assert!(
            !result.channels["L"]
                .plugins
                .iter()
                .any(|plugin| plugin.plugin_type == "eq"),
            "the real correction safety gate should remove the regressing PEQ"
        );
        assert!(result.channel_results["L"].biquads.is_empty());
        let graph = result
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .as_ref()
            .unwrap();
        let recalculated_left_trim = graph.input_trim_db["L"];
        assert!(
            (recalculated_left_trim + 2.0).abs() < 1.0e-5,
            "rollback must replace the boosted trial's {stale_left_trim} dB trim with the current graph's {recalculated_left_trim} dB trim"
        );
        assert!(graph.input_trim_db["R"].abs() < 1.0e-12);
        assert!(graph.input_trim_db["Sub1"].abs() < 1.0e-12);
        assert!(result.channels["L"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("speaker_calibration")
        }));
        assert!(result.channels["Sub1"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("configured_sub_gain")
        }));
        assert!(
            result.metadata.stage_outcomes.iter().any(|stage| {
                stage.stage == "final_correction_safety_L"
                    && stage
                        .advisories
                        .iter()
                        .any(|advisory| advisory == "audibility_regression_reverted_L:peq")
            }),
            "expected the safety gate to record PEQ rollback; outcomes: {:#?}",
            result.metadata.stage_outcomes
        );

        type GeneratedGainSignature = (Vec<(String, String, f64)>, HashMap<String, f64>);
        fn generated_gain_signature(
            result: &roomeq_engine::room_result::RoomOptimizationResult,
        ) -> GeneratedGainSignature {
            let mut gains: Vec<_> = result
                .channels
                .iter()
                .flat_map(|(role, chain)| {
                    chain.plugins.iter().filter_map(move |plugin| {
                        let label = plugin.parameters.get("label")?.as_str()?;
                        matches!(
                            label,
                            "post_dsp_input_level_alignment" | "post_dsp_output_headroom_safety"
                        )
                        .then(|| {
                            (
                                role.clone(),
                                label.to_string(),
                                plugin.parameters["gain_db"].as_f64().unwrap(),
                            )
                        })
                    })
                })
                .collect();
            gains.sort_by(|left, right| left.0.cmp(&right.0).then(left.1.cmp(&right.1)));
            let input_trims = result
                .metadata
                .bass_management
                .as_ref()
                .and_then(|report| report.routing_graph.as_ref())
                .unwrap()
                .input_trim_db
                .clone();
            (gains, input_trims)
        }
        let first_rebuilt_gains = generated_gain_signature(&result);
        assert!(
            super::super::apply::recalibrate_post_dsp_levels(
                &mut result,
                &config,
                48_000.0,
                directory.path()
            )
            .unwrap()
        );
        assert_eq!(
            first_rebuilt_gains,
            generated_gain_signature(&result),
            "recalibration after rollback must replace, not stack, generated gains"
        );
    }

    #[test]
    fn later_output_attenuation_keeps_per_output_cuts_current() {
        use math_audio_iir_fir::{Biquad, BiquadFilterType};

        let (mut original, mut config) = recalibration_fixture(0.0);
        let frequencies =
            ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 256);
        // Put the planted main defect above the crossover: this fixture checks
        // output attenuation, independently of joint crossover correction.
        let peak = Biquad::new(BiquadFilterType::Peak, 1_000.0, 48_000.0, 0.8, 9.0);
        let filters = [peak];
        let transfer =
            roomeq_engine::response::compute_peq_complex_response(&filters, &frequencies, 48_000.0);
        let correction_db =
            ndarray::Array1::from_iter(transfer.iter().map(|value| 20.0 * value.norm().log10()));
        for (role, measurement_name, level) in [
            ("L", "left", 80.0),
            ("R", "right", 80.0),
            ("Sub1", "sub", 70.0),
        ] {
            let spl = if role == "Sub1" {
                ndarray::Array1::from_elem(frequencies.len(), level)
            } else {
                correction_db.mapv(|response| level - response)
            };
            let curve = Curve {
                freq: frequencies.clone(),
                spl,
                phase: Some(ndarray::Array1::zeros(frequencies.len())),
                ..Curve::default()
            };
            let channel = original.channel_results.get_mut(role).unwrap();
            channel.initial_curve = curve.clone();
            channel.final_curve = curve.clone();
            let chain = original.channels.get_mut(role).unwrap();
            chain.initial_curve = Some((&curve).into());
            chain.final_curve = Some((&curve).into());
            chain.target_curve = Some((&curve).into());
            config.speakers.insert(
                measurement_name.to_string(),
                roomeq_model::SpeakerConfig::Single(roomeq_model::MeasurementSource::InMemory(
                    curve,
                )),
            );
        }

        // A matched +9 dB PEQ fills the synthetic measured notch, so the
        // first audibility gate accepts the correction against the flat
        // measured-level target. Electrically, however, the PEQ still
        // requires a substantial output cut; the later gate rechecks the
        // correction after per-output attenuation is installed.
        for role in ["L", "R"] {
            let mut target = original.channel_results[role].initial_curve.clone();
            target.spl.fill(80.0);
            original.channels.get_mut(role).unwrap().target_curve = Some((&target).into());
            let mut plugin = mark_plugin_stage(
                roomeq_engine::output::create_eq_plugin(&filters),
                "post_route",
            );
            plugin.parameters["label"] = serde_json::json!("fixture_room_eq_gain");
            original
                .channels
                .get_mut(role)
                .unwrap()
                .plugins
                .push(plugin);
            original.channel_results.get_mut(role).unwrap().biquads = filters.to_vec();
        }
        seed_post_dsp_calibration(&mut original, &config);

        let speaker_calibration_parameters = original.channels["L"]
            .plugins
            .iter()
            .find(|plugin| {
                plugin
                    .parameters
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    == Some("speaker_calibration")
            })
            .unwrap()
            .parameters
            .clone();
        let configured_sub_gain_parameters = original.channels["Sub1"]
            .plugins
            .iter()
            .find(|plugin| {
                plugin
                    .parameters
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    == Some("configured_sub_gain")
            })
            .unwrap()
            .parameters
            .clone();

        let directory = tempfile::tempdir().unwrap();
        let mut before_attenuation = original.clone();
        crate::room_optimization::rebuild_routed_pruning_test_candidate(
            &mut before_attenuation,
            &config,
            &HashMap::new(),
            48_000.0,
            directory.path(),
        )
        .expect("the unattenuated target-matching correction should pass the first gate");
        assert!(
            before_attenuation.channels["L"]
                .plugins
                .iter()
                .any(|plugin| {
                    plugin
                        .parameters
                        .get("label")
                        .and_then(serde_json::Value::as_str)
                        == Some("fixture_room_eq_gain")
                }),
            "the first correction safety pass unexpectedly changed the candidate: {:#?}",
            before_attenuation.metadata.stage_outcomes
        );
        let pre_attenuation_peaks = crate::electrical_headroom::assess_final_graph(
            &before_attenuation.to_dsp_chain_output(),
            48_000.0,
            directory.path(),
            &config.optimizer.finalization,
        )
        .unwrap();
        assert!(
            pre_attenuation_peaks
                .iter()
                .any(|output| { output.output == "Sub1" && output.inputs.len() >= 2 }),
            "fixture must retain a correlated multi-input sub output: {pre_attenuation_peaks:?}"
        );
        assert!(
            pre_attenuation_peaks.iter().any(|output| {
                output.output == "L"
                    && output.peak_dbfs.is_some_and(|peak| {
                        peak > config.optimizer.finalization.output_ceiling_dbfs + 5.0
                    })
            }),
            "the unattenuated correction must exceed the configured L output ceiling: {pre_attenuation_peaks:?}"
        );
        let (candidate, initial_required) =
            crate::room_optimization::run_full_strength_output_attenuation_trial_for_test(
                &original,
                &config,
                48_000.0,
                directory.path(),
            )
            .expect("the production output-attenuation trial path should complete");

        assert!(
            initial_required.get("L").is_some_and(|cut| *cut > 5.0),
            "fixture must enter the later output-attenuation route with a substantial L cut: {initial_required:?}"
        );
        assert!(
            initial_required
                .get("Sub1")
                .zip(initial_required.get("L"))
                .is_some_and(|(sub, main)| *sub > *main + 1.0),
            "the routed sub output must exercise a distinct per-output cut: {initial_required:?}"
        );
        assert!(
            candidate.channels["L"].plugins.iter().any(|plugin| {
                plugin
                    .parameters
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    == Some("fixture_room_eq_gain")
            }),
            "the post-attenuation safety gate must preserve this accepted correction; cuts={initial_required:?}, outcomes={:#?}",
            candidate.metadata.stage_outcomes
        );
        assert!(!candidate.metadata.stage_outcomes.iter().any(|stage| {
            stage
                .advisories
                .iter()
                .any(|advisory| advisory == "audibility_regression_reverted_L:peq")
        }));

        let graph = candidate
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .as_ref()
            .unwrap();
        assert_eq!(graph.post_dsp_main_alignment_band_hz, Some([100.0, 400.0]));
        assert!(graph.input_trim_db.values().all(|trim| trim.is_finite()));
        assert!(candidate.channels["L"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("speaker_calibration")
        }));
        assert!(candidate.channels["Sub1"].plugins.iter().any(|plugin| {
            plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("configured_sub_gain")
        }));

        assert_eq!(
            candidate.channels["L"]
                .plugins
                .iter()
                .find(|plugin| {
                    plugin
                        .parameters
                        .get("label")
                        .and_then(serde_json::Value::as_str)
                        == Some("speaker_calibration")
                })
                .unwrap()
                .parameters,
            speaker_calibration_parameters,
            "the output trial must preserve the user's speaker calibration gain"
        );
        assert_eq!(
            candidate.channels["Sub1"]
                .plugins
                .iter()
                .find(|plugin| {
                    plugin
                        .parameters
                        .get("label")
                        .and_then(serde_json::Value::as_str)
                        == Some("configured_sub_gain")
                })
                .unwrap()
                .parameters,
            configured_sub_gain_parameters,
            "the output trial must preserve the user's configured sub gain"
        );

        let delivered_peaks = crate::electrical_headroom::assess_final_graph(
            &candidate.to_dsp_chain_output(),
            48_000.0,
            directory.path(),
            &config.optimizer.finalization,
        )
        .unwrap();
        let output_ceiling = config.optimizer.finalization.output_ceiling_dbfs;
        for output_name in ["L", "R", "Sub1"] {
            let output = delivered_peaks
                .iter()
                .find(|output| output.output == output_name)
                .unwrap_or_else(|| panic!("missing electrical assessment for {output_name}"));
            let peak = output
                .peak_dbfs
                .unwrap_or_else(|| panic!("missing delivered peak for {output_name}: {output:?}"));
            assert!(
                peak.is_finite() && peak <= output_ceiling + 1e-5,
                "delivered output {output_name} exceeds the configured electrical ceiling: peak={peak:.9} dBFS, ceiling={output_ceiling:.9} dBFS"
            );
            assert!(
                output.required_attenuation_db <= 1e-5,
                "delivered output {output_name} still requires attenuation: {output:?}"
            );
        }

        let final_cuts = final_electrical_headroom_cuts(&candidate);
        assert!(
            final_cuts.get("L").is_some_and(|cut| *cut > 5.0),
            "the test must observe the full-strength cut after the later gate: {final_cuts:?}"
        );
        let mut without_trial_cuts = candidate.clone();
        for chain in without_trial_cuts.channels.values_mut() {
            chain.plugins.retain(|plugin| {
                plugin
                    .parameters
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    != Some("final_electrical_headroom")
            });
        }
        let required_without_trial_cuts = crate::electrical_headroom::assess_final_graph(
            &without_trial_cuts.to_dsp_chain_output(),
            48_000.0,
            directory.path(),
            &config.optimizer.finalization,
        )
        .unwrap()
        .into_iter()
        .map(|output| (output.output, output.required_attenuation_db))
        .collect::<HashMap<_, _>>();
        for output in final_cuts.keys().chain(required_without_trial_cuts.keys()) {
            let retained = final_cuts.get(output).copied().unwrap_or(0.0);
            let required = required_without_trial_cuts
                .get(output)
                .copied()
                .unwrap_or(0.0);
            assert!(
                (retained - required).abs() <= 2e-5,
                "final output cut for {output} differs from independently recomputed current-chain requirement: retained={retained:.6} dB, required={required:.6} dB; all cuts={final_cuts:?}, recalculated={required_without_trial_cuts:?}"
            );
        }
    }
}

#[test]
fn main_preeq_lower_bound_uses_crossover_estimate() {
    // Fixed crossover: the estimate equals the configured frequency.
    assert_eq!(
        super::main_preeq_lower_bound(20.0, 80.0, 16000.0),
        (80.0, true)
    );
    // Search range: clamp to the geometric-mean estimate, not the range
    // minimum, so mains never chase response the high-pass removes.
    let est = (40.0f64 * 130.0).sqrt();
    assert_eq!(
        super::main_preeq_lower_bound(20.0, est, 16000.0),
        (est, true)
    );
    // A stricter configured band always wins.
    assert_eq!(
        super::main_preeq_lower_bound(100.0, est, 16000.0),
        (100.0, true)
    );
    // No overlap: retain the configured band and report it.
    assert_eq!(
        super::main_preeq_lower_bound(20.0, est, 60.0),
        (20.0, false)
    );
}

#[test]
fn protected_main_target_preserves_alignment_route_gains_and_slope() {
    use ndarray::Array1;
    let frequencies =
        Array1::from_iter((0..301).map(|i| 80.0 * (1000.0_f64 / 80.0).powf(i as f64 / 300.0)));
    let shape = frequencies.mapv(|frequency| -1.5 * (frequency / 220.0).log2());
    let peak =
        frequencies.mapv(|frequency| 6.0 * (-((frequency / 220.0).log2() / 0.4).powi(2)).exp());
    let curve = |spl| roomeq_model::Curve {
        freq: frequencies.clone(),
        spl,
        phase: Some(frequencies.mapv(|frequency| 23.0 - 360.0 * frequency * 0.002)),
        ..roomeq_model::Curve::default()
    };
    let raw_initial = curve(&shape + &peak);
    let raw_good = curve(&shape + &peak * 0.5);
    let raw_bad = curve(&raw_initial.spl - 8.0);
    let raw_target = curve(shape.clone());
    let band = (160.0, 500.0);
    let reference = crate::chain_realization::evaluate_preserved_target_passband(
        &raw_initial,
        &raw_good,
        &raw_target,
        2,
        band,
    )
    .unwrap();
    for alignment_gain in [-4.0, 0.0, 5.0] {
        for route_gain in [-3.0, 2.0] {
            // Independent fixed route transfer: acoustic phase, delay,
            // polarity, crossover rolloff, and two distinct level planes.
            let route_db = frequencies.mapv(|frequency| {
                let ratio = (frequency / 80.0).powi(4);
                20.0 * (ratio / (1.0 + ratio)).log10() + route_gain + alignment_gain
            });
            let phase_shift = frequencies.mapv(|frequency| 180.0 - 360.0 * frequency * 0.0013);
            let routed = |input: &roomeq_model::Curve| {
                let mut output = input.clone();
                output.spl += &route_db;
                *output.phase.as_mut().unwrap() += &phase_shift;
                output
            };
            let baseline = routed(&raw_initial);
            let before = routed(&raw_initial);
            let mut target = raw_target.clone();
            target.spl += alignment_gain;
            let evaluate = |after: &roomeq_model::Curve| {
                super::protected_main_target_preservation(
                    &raw_initial,
                    &baseline,
                    &before,
                    after,
                    &target,
                    alignment_gain,
                    2,
                    band,
                )
                .unwrap()
            };
            let identity = evaluate(&before);
            assert!(
                (identity.metrics.pre_target_weighted_rms_db
                    - identity.metrics.post_target_weighted_rms_db)
                    .abs()
                    < 1e-12
            );
            let routed_good = routed(&raw_good);
            let good = evaluate(&routed_good);
            assert!(
                good.metrics.post_target_weighted_rms_db < good.metrics.pre_target_weighted_rms_db
            );
            assert!(
                (good.metrics.pre_target_weighted_rms_db
                    - reference.metrics.pre_target_weighted_rms_db)
                    .abs()
                    < 1e-10
            );
            assert!(
                (good.metrics.post_target_weighted_rms_db
                    - reference.metrics.post_target_weighted_rms_db)
                    .abs()
                    < 1e-10
            );
            let routed_bad = routed(&raw_bad);
            let bad = evaluate(&routed_bad);
            assert!(
                bad.metrics.post_target_weighted_rms_db > bad.metrics.pre_target_weighted_rms_db
            );
        }
    }
    let mut unsupported = raw_target.clone();
    unsupported.freq = ndarray::array![200.0, 400.0];
    unsupported.spl = ndarray::array![0.0, 0.0];
    unsupported.phase = None;
    assert!(
        crate::chain_realization::evaluate_preserved_target_passband(
            &raw_initial,
            &raw_good,
            &unsupported,
            2,
            band
        )
        .is_none()
    );
}

#[test]
fn supporting_only_result_carries_declared_t60_tolerance() {
    // The operator-declared report tolerance reaches output metadata so
    // the viewer flatness cell can light up; absent stays pending and
    // changes no acceptance math.
    let mut config = roomeq_model::RoomConfig::default();
    assert_eq!(config.report_t60_tolerance_s(), None);
    assert!(
        super::supporting_only_home_cinema_result(&config)
            .metadata
            .t60_flatness_tolerance_s
            .is_none()
    );
    config.reporting = Some(roomeq_model::ReportingConfig {
        t60_flatness_tolerance_s: Some(0.05),
    });
    // Structural validation of the knob itself lives in the model suite;
    // here only the config-to-metadata plumbing is under test.
    let result = super::supporting_only_home_cinema_result(&config);
    assert_eq!(result.metadata.t60_flatness_tolerance_s, Some(0.05));
}

#[test]
fn physical_sub_group_preserves_topology_and_requires_complete_outputs() {
    let mut config = roomeq_model::RoomConfig::default();
    config.speakers.insert(
        String::from("subs"),
        roomeq_model::SpeakerConfig::MultiSub(roomeq_model::MultiSubGroup {
            name: String::from("subs"),
            speaker_name: None,
            subwoofers: vec![
                roomeq_model::MeasurementSource::InMemory(
                    crate::test_fixtures::flat_curve()
                );
                2
            ],
            allpass_optimization: true,
            joint_optimization: false,
        }),
    );
    let mut system = roomeq_model::SystemConfig {
        subwoofers: Some(roomeq_model::SubwooferSystemConfig {
            config: roomeq_model::SubwooferStrategy::Mso,
            crossover: None,
            routing: Default::default(),
            outputs: (0..2)
                .map(|index| roomeq_model::SubwooferOutput {
                    id: format!("Sub{index}"),
                    speaker: String::from("subs"),
                })
                .collect(),
        }),
        ..Default::default()
    };
    let Some(roomeq_model::SpeakerConfig::MultiSub(group)) =
        super::physical_sub_speaker_config(&config, &system).unwrap()
    else {
        panic!("physical group must retain MSO topology");
    };
    assert!(group.allpass_optimization);
    assert_eq!(group.subwoofers.len(), 2);
    system
        .subwoofers
        .as_mut()
        .unwrap()
        .outputs
        .push(roomeq_model::SubwooferOutput {
            id: String::from("Sub2"),
            speaker: String::from("subs"),
        });
    assert!(super::physical_sub_speaker_config(&config, &system).is_err());
}

use super::super::executor_tests::{flat_curve, flat_curve_with_phase, make_assembly};
use super::super::types::WorkflowExecutor;
use super::{
    home_cinema_executor::HomeCinemaExecutor, helpers::canonical_main_roles,
    helpers::per_driver_low_pass_plan,
};
use roomeq_model::{
    BassManagementConfig, BassManagementSubOutputReport, CrossoverConfig, MeasurementSource,
    MultiMeasurementStrategy, MultiSeatConfig, OptimizerConfig, ProcessingMode, RoomConfig,
    SpeakerConfig, SubwooferCrossoverRef, SubwooferStrategy, SubwooferSystemConfig,
    SupportingSourceConfig, SupportingSourceDecorrelation, SupportingSourceGroup, SystemConfig,
    SystemModel, TargetCurveConfig, default_config_version,
};
use std::collections::HashMap;

#[test]
fn canonical_main_roles_is_independent_of_map_insertion_order() {
    let mut first = SystemConfig::default();
    first.speakers.insert("Right".into(), "right".into());
    first.speakers.insert("LFE".into(), "sub".into());
    first.speakers.insert("Left".into(), "left".into());
    let mut second = SystemConfig::default();
    second.speakers.insert("Left".into(), "left".into());
    second.speakers.insert("Right".into(), "right".into());
    second.speakers.insert("LFE".into(), "sub".into());

    assert_eq!(
        canonical_main_roles(&first, "LFE"),
        canonical_main_roles(&second, "LFE")
    );
    assert_eq!(canonical_main_roles(&first, "LFE"), vec!["Left", "Right"]);
}

fn per_sub_test_config() -> RoomConfig {
    let mut sys = home_cinema_sys_with_sub();
    sys.subwoofers.as_mut().unwrap().crossover = Some(SubwooferCrossoverRef::PerSub(vec![
        "bass_xover1".to_string(),
        "bass_xover2".to_string(),
    ]));
    room_config(
        stereo_speakers(),
        &sys,
        tiny_optimizer(),
        Some(HashMap::from([
            (
                "bass_xover1".to_string(),
                CrossoverConfig {
                    crossover_type: "LR24".to_string(),
                    frequency: Some(80.0),
                    frequencies: None,
                    frequency_range: None,
                },
            ),
            (
                "bass_xover2".to_string(),
                CrossoverConfig {
                    crossover_type: "LR48".to_string(),
                    frequency: Some(95.0),
                    frequencies: None,
                    frequency_range: None,
                },
            ),
        ])),
        None,
    )
}

fn sub_output(name: &str, low_pass_hz: Option<f64>) -> BassManagementSubOutputReport {
    BassManagementSubOutputReport {
        output_role: name.to_string(),
        gain_db: 0.0,
        delay_ms: 0.0,
        polarity_inverted: false,
        strategy_source: "mso".to_string(),
        headroom_contribution_db: 0.0,
        selected_low_pass_hz: low_pass_hz,
    }
}

#[test]
fn shared_sub_alignment_reaches_routes_with_existing_driver_controls() {
    let config = per_sub_test_config();
    let mut front = sub_output("subs_1", Some(80.0));
    front.gain_db = -6.0;
    front.delay_ms = 1.0;
    let mut rear = sub_output("subs_2", Some(95.0));
    rear.gain_db = -9.0;
    rear.delay_ms = 3.0;
    rear.polarity_inverted = true;
    let outputs = super::with_sub_crossover_alignment(vec![front, rear], 8.5, true);
    let report =
        roomeq_engine::bass_management::joint_bass_management_report_from_parts(&[], &[], &outputs);
    let graph =
        roomeq_engine::home_cinema::bass_management_routing_graph(&config, Some(&report)).unwrap();
    for (name, delay, inverted, gain) in
        [("subs_1", 9.5, true, -6.0), ("subs_2", 11.5, false, -9.0)]
    {
        let routes: Vec<_> = graph
            .routes
            .iter()
            .filter(|route| {
                route.destination == name && route.route_kind == "redirected_bass_lowpass_to_sub"
            })
            .collect();
        assert!(!routes.is_empty());
        for route in routes {
            assert_eq!(route.delay_ms, delay);
            assert_eq!(route.polarity_inverted, inverted);
            assert_eq!(route.gain_db, gain);
        }
    }
}

#[test]
fn per_driver_low_pass_plan_pairs_positionally_with_own_family() {
    let config = per_sub_test_config();
    let outputs = HashMap::from([
        ("subs_1".to_string(), sub_output("subs_1", Some(80.0))),
        ("subs_2".to_string(), sub_output("subs_2", Some(95.0))),
    ]);
    let first = per_driver_low_pass_plan(&config, 0, "subs_1", &outputs, "LR24").unwrap();
    assert_eq!(first.frequency_hz, 80.0);
    assert_eq!(first.crossover_type, "LR24");
    let second = per_driver_low_pass_plan(&config, 1, "subs_2", &outputs, "LR24").unwrap();
    assert_eq!(second.frequency_hz, 95.0);
    assert_eq!(second.crossover_type, "LR48");
}

#[test]
fn per_driver_low_pass_plan_deploys_nothing_without_selection() {
    let config = per_sub_test_config();
    // Skipped pair: no low-pass recorded, no plugin deployed.
    let outputs = HashMap::from([("subs_1".to_string(), sub_output("subs_1", None))]);
    assert!(per_driver_low_pass_plan(&config, 0, "subs_1", &outputs, "LR24").is_none());
    // Legacy single-crossover config: deploys nothing by construction,
    // even if a value were ever recorded.
    let mut legacy = home_cinema_sys_with_sub();
    legacy.subwoofers.as_mut().unwrap().crossover =
        Some(SubwooferCrossoverRef::Shared("bass_xo".to_string()));
    let legacy_config = room_config(
        stereo_speakers(),
        &legacy,
        tiny_optimizer(),
        Some(crossovers_fixed()),
        None,
    );
    let outputs = HashMap::from([("sub".to_string(), sub_output("sub", Some(80.0)))]);
    assert!(per_driver_low_pass_plan(&legacy_config, 0, "sub", &outputs, "LR24").is_none());
}

fn tiny_optimizer() -> OptimizerConfig {
    OptimizerConfig {
        processing_mode: ProcessingMode::LowLatency,
        num_filters: 1,
        max_iter: 20,
        population: 6,
        seed: Some(1),
        ..Default::default()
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

fn stereo_speakers_with_phase() -> HashMap<String, SpeakerConfig> {
    HashMap::from([
        (
            "left".to_string(),
            SpeakerConfig::Single(stationary_fixture_source(&[flat_curve_with_phase()])),
        ),
        (
            "right".to_string(),
            SpeakerConfig::Single(stationary_fixture_source(&[flat_curve_with_phase()])),
        ),
    ])
}

fn stationary_fixture_source(curves: &[roomeq_model::Curve]) -> MeasurementSource {
    let measurements: Vec<_> = curves
        .iter()
        .enumerate()
        .map(|(seat, curve)| {
            serde_json::json!({"inline": {
                "name": format!("seat-{seat}"),
                "frequencies": curve.freq.to_vec(),
                "magnitude_db": curve.spl.to_vec(),
                "phase_deg": curve.phase.as_ref().map(|phase| phase.to_vec())
            }})
        })
        .collect();
    let mut source = if measurements.len() == 1 {
        measurements[0].clone()
    } else {
        serde_json::json!({"measurements": measurements.iter().map(|entry| entry["inline"].clone()).collect::<Vec<_>>()})
    };
    source["provenance"] = serde_json::json!({
        "capture_kind": "stationary_ir", "timing_reference_id": "fixture-common-clock"
    });
    serde_json::from_value(source).expect("declared stationary fixture")
}

fn home_cinema_sys_with_sub() -> SystemConfig {
    SystemConfig {
        model: SystemModel::HomeCinema,
        speakers: HashMap::from([
            ("Left".to_string(), "left".to_string()),
            ("Right".to_string(), "right".to_string()),
        ]),
        subwoofers: Some(SubwooferSystemConfig {
            config: SubwooferStrategy::Single,
            crossover: Some(roomeq_model::SubwooferCrossoverRef::PerSub(vec![
                "bass_xo".to_string(),
            ])),
            routing: Default::default(),
            outputs: vec![roomeq_model::SubwooferOutput {
                id: "sub".to_string(),
                speaker: "sub".to_string(),
            }],
        }),
        bass_management: None,
        ..Default::default()
    }
}

fn home_cinema_no_sub_sys() -> SystemConfig {
    SystemConfig {
        model: SystemModel::HomeCinema,
        speakers: HashMap::from([
            ("Left".to_string(), "left".to_string()),
            ("Right".to_string(), "right".to_string()),
        ]),
        subwoofers: None,
        bass_management: None,
        ..Default::default()
    }
}

fn crossovers_fixed() -> HashMap<String, CrossoverConfig> {
    HashMap::from([(
        "bass_xo".to_string(),
        CrossoverConfig {
            crossover_type: "LR24".to_string(),
            frequency: Some(80.0),
            frequencies: None,
            frequency_range: None,
        },
    )])
}

fn room_config(
    speakers: HashMap<String, SpeakerConfig>,
    sys: &SystemConfig,
    optimizer: OptimizerConfig,
    crossovers: Option<HashMap<String, CrossoverConfig>>,
    target_curve: Option<TargetCurveConfig>,
) -> RoomConfig {
    RoomConfig {
        version: default_config_version(),
        system: Some(sys.clone()),
        speakers,
        crossovers,
        target_curve,
        optimizer,
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    }
}

#[test]
fn home_cinema_no_sub_with_target_curve_runs() {
    let sys = home_cinema_no_sub_sys();
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    let config = room_config(
        stereo_speakers(),
        &sys,
        optimizer,
        None,
        Some(TargetCurveConfig::Predefined("flat".to_string())),
    );
    let mut assembly = make_assembly(&config, &sys);
    let result = HomeCinemaExecutor.execute(&mut assembly);
    assert!(
        result.is_ok(),
        "home-cinema no-sub with target curve should run: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert_eq!(result.channels.len(), 2);
}

#[test]
fn home_cinema_no_sub_multiseat_rejection_reports() {
    let sys = home_cinema_no_sub_sys();
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    optimizer.multi_seat = Some(MultiSeatConfig {
        all_channel_enabled: true,
        all_channel_strategy: MultiMeasurementStrategy::SpatialRobustness,
        max_deviation_db: 0.001,
        ..Default::default()
    });

    let mut speakers = HashMap::new();
    let seat0 = flat_curve();
    let mut seat1 = flat_curve();
    for (index, spl) in seat1.spl.iter_mut().enumerate() {
        *spl += if index % 2 == 0 { 5.0 } else { -5.0 };
    }
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(vec![seat0, seat1])),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );

    let config = room_config(speakers, &sys, optimizer, None, None);
    let mut assembly = make_assembly(&config, &sys);
    let result = HomeCinemaExecutor.execute(&mut assembly);
    assert!(
        result.is_ok(),
        "home-cinema no-sub multiseat rejection should recover: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert_eq!(result.channels.len(), 2);
    let correction = result
        .metadata
        .multi_seat_correction
        .expect("correction report");
    assert!(
        correction
            .advisories
            .iter()
            .any(|a| a.contains("rejected") || a.contains("Left")),
        "rejection advisory should mention rejected channel: {:?}",
        correction.advisories
    );
}

#[test]
fn home_cinema_with_sub_optimize_groups_disabled_runs() {
    let sys = home_cinema_sys_with_sub();
    let mut speakers = stereo_speakers_with_phase();
    speakers.insert(
        "sub".to_string(),
        SpeakerConfig::Single(stationary_fixture_source(&[flat_curve_with_phase()])),
    );
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    let config = RoomConfig {
        version: default_config_version(),
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: sys.speakers.clone(),
            subwoofers: sys.subwoofers.clone(),
            bass_management: Some(BassManagementConfig {
                enabled: true,
                optimize_groups: false,
                ..Default::default()
            }),
            ..Default::default()
        }),
        speakers,
        crossovers: Some(crossovers_fixed()),
        target_curve: None,
        optimizer,
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };
    let mut assembly = make_assembly(&config, config.system.as_ref().unwrap());
    let result = HomeCinemaExecutor.execute(&mut assembly);
    assert!(
        result.is_ok(),
        "optimize_groups=false should run: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert_eq!(result.channels.len(), 3);
    let optimization = result
        .metadata
        .bass_management
        .expect("bass-management report")
        .optimization
        .expect("bass-management optimization report");
    assert_eq!(optimization.source_results.len(), 2);
    for source in optimization.source_results {
        assert!(!source.accepted);
        assert_eq!(source.objective_before, source.objective_after);
        assert!(source.objective_before.is_some_and(f64::is_finite));
        assert!(
            source
                .advisories
                .contains(&"source_route_optimization_disabled".to_string())
        );
    }
}

#[test]
fn home_cinema_no_sub_with_supporting_source_runs() {
    let temp_dir = tempfile::tempdir().unwrap();
    let mut speakers = stereo_speakers();
    speakers.insert(
        "left_ss".to_string(),
        SpeakerConfig::SupportingSource(SupportingSourceGroup {
            name: "Left wide".to_string(),
            speaker_name: None,
            primary: MeasurementSource::InMemory(flat_curve()),
            support: MeasurementSource::InMemory(flat_curve()),
            supporting_source: SupportingSourceConfig {
                // Synthetic fixture has no shared-time acoustic evidence.
                allow_unverified_acoustics: true,
                delay_ms: 2.0,
                fir_taps: 128,
                decorrelation: SupportingSourceDecorrelation::None,
                ..Default::default()
            },
        }),
    );
    let sys = SystemConfig {
        model: SystemModel::HomeCinema,
        speakers: HashMap::from([
            ("Left".to_string(), "left".to_string()),
            ("Right".to_string(), "right".to_string()),
            ("WideLeft".to_string(), "left_ss".to_string()),
        ]),
        subwoofers: None,
        bass_management: None,
        ..Default::default()
    };
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    optimizer.allow_delay = Some(true);
    let config = room_config(speakers, &sys, optimizer, None, None);
    let mut assembly = super::super::types::WorkflowAssembly {
        config: &config,
        sys: &sys,
        sample_rate: 48000.0,
        frequency_samples: crate::DEFAULT_FREQUENCY_SAMPLES,
        output_dir: temp_dir.path(),
        probe_arrival_overrides: None,
        progress_factory: None,
        stage_callback: None,
    };
    let result = HomeCinemaExecutor.execute(&mut assembly);
    assert!(
        result.is_ok(),
        "home-cinema no-sub with supporting source should run: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert!(result.channels.contains_key("Left"));
    assert!(result.channels.contains_key("Right"));
    assert!(result.channels.contains_key("WideLeft"));
    assert!(result.channels.contains_key("WideLeft_support"));
    assert!(
        result
            .metadata
            .supporting_source
            .as_ref()
            .unwrap()
            .contains_key("WideLeft")
    );
}

#[test]
fn home_cinema_supporting_only_no_sub_emits_primary_and_support() {
    let temp_dir = tempfile::tempdir().unwrap();
    let mut speakers = HashMap::new();
    speakers.insert(
        "wide".to_string(),
        SpeakerConfig::SupportingSource(SupportingSourceGroup {
            name: "Wide".to_string(),
            speaker_name: None,
            primary: MeasurementSource::InMemory(flat_curve()),
            support: MeasurementSource::InMemory(flat_curve()),
            supporting_source: SupportingSourceConfig {
                // Synthetic fixture has no shared-time acoustic evidence.
                allow_unverified_acoustics: true,
                delay_ms: 2.0,
                fir_taps: 128,
                decorrelation: SupportingSourceDecorrelation::None,
                ..Default::default()
            },
        }),
    );
    let sys = SystemConfig {
        model: SystemModel::HomeCinema,
        speakers: HashMap::from([("WideLeft".to_string(), "wide".to_string())]),
        subwoofers: None,
        bass_management: None,
        ..Default::default()
    };
    let mut optimizer = tiny_optimizer();
    optimizer.allow_delay = Some(true);
    let config = room_config(speakers, &sys, optimizer, None, None);
    let mut assembly = super::super::types::WorkflowAssembly {
        config: &config,
        sys: &sys,
        sample_rate: 48_000.0,
        frequency_samples: crate::DEFAULT_FREQUENCY_SAMPLES,
        output_dir: temp_dir.path(),
        probe_arrival_overrides: None,
        progress_factory: None,
        stage_callback: None,
    };
    let result = HomeCinemaExecutor
        .execute(&mut assembly)
        .expect("supporting-only layout");
    assert!(result.channels.contains_key("WideLeft"));
    assert!(result.channels.contains_key("WideLeft_support"));
}

#[test]
fn home_cinema_supporting_only_with_sub_returns_configuration_error() {
    let temp_dir = tempfile::tempdir().unwrap();
    let mut speakers = HashMap::from([(
        "wide".to_string(),
        SpeakerConfig::SupportingSource(SupportingSourceGroup {
            name: "Wide".to_string(),
            speaker_name: None,
            primary: MeasurementSource::InMemory(flat_curve()),
            support: MeasurementSource::InMemory(flat_curve()),
            supporting_source: SupportingSourceConfig {
                // Synthetic fixture has no shared-time acoustic evidence.
                allow_unverified_acoustics: true,
                fir_taps: 128,
                decorrelation: SupportingSourceDecorrelation::None,
                ..Default::default()
            },
        }),
    )]);
    speakers.insert(
        "sub".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    let sys = SystemConfig {
        model: SystemModel::HomeCinema,
        speakers: HashMap::from([("WideLeft".to_string(), "wide".to_string())]),
        subwoofers: Some(SubwooferSystemConfig {
            config: SubwooferStrategy::Single,
            crossover: None,
            routing: Default::default(),
            outputs: vec![roomeq_model::SubwooferOutput {
                id: "Sub1".to_string(),
                speaker: "sub".to_string(),
            }],
        }),
        bass_management: None,
        ..Default::default()
    };
    let config = room_config(speakers, &sys, tiny_optimizer(), None, None);
    let mut assembly = super::super::types::WorkflowAssembly {
        config: &config,
        sys: &sys,
        sample_rate: 48_000.0,
        frequency_samples: crate::DEFAULT_FREQUENCY_SAMPLES,
        output_dir: temp_dir.path(),
        probe_arrival_overrides: None,
        progress_factory: None,
        stage_callback: None,
    };
    let error = HomeCinemaExecutor.execute(&mut assembly).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("require at least one Single main")
    );
}

#[test]
fn home_cinema_with_sub_lfe_gain_applied_runs() {
    let sys = home_cinema_sys_with_sub();
    let mut speakers = stereo_speakers_with_phase();
    speakers.insert(
        "sub".to_string(),
        SpeakerConfig::Single(stationary_fixture_source(&[flat_curve_with_phase()])),
    );
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    let config = RoomConfig {
        version: default_config_version(),
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: sys.speakers.clone(),
            subwoofers: sys.subwoofers.clone(),
            bass_management: Some(BassManagementConfig {
                enabled: true,
                apply_lfe_gain_to_chain: true,
                lfe_playback_gain_db: 10.0,
                ..Default::default()
            }),
            ..Default::default()
        }),
        speakers,
        crossovers: Some(crossovers_fixed()),
        target_curve: None,
        optimizer,
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };
    let mut assembly = make_assembly(&config, config.system.as_ref().unwrap());
    let result = HomeCinemaExecutor.execute(&mut assembly);
    assert!(
        result.is_ok(),
        "apply_lfe_gain_to_chain should run: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert_eq!(result.channels.len(), 3);
    let bass_report = result
        .metadata
        .bass_management
        .expect("bass management report");
    assert!(bass_report.lfe.unwrap().gain_applied_to_chain);
}

#[test]
fn home_cinema_with_sub_gain_limit_advisory_runs() {
    let sys = home_cinema_sys_with_sub();
    let mut speakers = stereo_speakers_with_phase();
    speakers.insert(
        "sub".to_string(),
        SpeakerConfig::Single(stationary_fixture_source(&[flat_curve_with_phase()])),
    );
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    let config = RoomConfig {
        version: default_config_version(),
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: sys.speakers.clone(),
            subwoofers: sys.subwoofers.clone(),
            bass_management: Some(BassManagementConfig {
                enabled: true,
                apply_lfe_gain_to_chain: true,
                lfe_playback_gain_db: 10.0,
                max_sub_boost_db: -3.0,
                ..Default::default()
            }),
            ..Default::default()
        }),
        speakers,
        crossovers: Some(crossovers_fixed()),
        target_curve: None,
        optimizer,
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };
    let mut assembly = make_assembly(&config, config.system.as_ref().unwrap());
    let result = HomeCinemaExecutor.execute(&mut assembly);
    assert!(
        result.is_ok(),
        "sub gain limit should run: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert_eq!(result.channels.len(), 3);
    let bass_report = result
        .metadata
        .bass_management
        .expect("bass management report");
    assert!(bass_report.gain_limited);
}

#[test]
fn home_cinema_with_sub_optimize_groups_and_phase_runs() {
    let sys = home_cinema_sys_with_sub();
    let mut speakers = stereo_speakers_with_phase();
    speakers.insert(
        "sub".to_string(),
        SpeakerConfig::Single(stationary_fixture_source(&[flat_curve_with_phase()])),
    );
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    let config = RoomConfig {
        version: default_config_version(),
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: sys.speakers.clone(),
            subwoofers: sys.subwoofers.clone(),
            bass_management: Some(BassManagementConfig {
                enabled: true,
                optimize_groups: true,
                ..Default::default()
            }),
            ..Default::default()
        }),
        speakers,
        crossovers: Some(crossovers_fixed()),
        target_curve: None,
        optimizer,
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };
    let mut assembly = make_assembly(&config, config.system.as_ref().unwrap());
    let result = HomeCinemaExecutor.execute(&mut assembly);
    assert!(
        result.is_ok(),
        "optimize_groups=true with phase should run: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert_eq!(result.channels.len(), 3);
}

#[test]
fn home_cinema_with_sub_frequency_range_crossover_runs() {
    let sys = home_cinema_sys_with_sub();
    let mut speakers = stereo_speakers_with_phase();
    speakers.insert(
        "sub".to_string(),
        SpeakerConfig::Single(stationary_fixture_source(&[flat_curve_with_phase()])),
    );
    let mut crossovers = HashMap::new();
    crossovers.insert(
        "bass_xo".to_string(),
        CrossoverConfig {
            crossover_type: "LR24".to_string(),
            frequency: None,
            frequencies: None,
            frequency_range: Some((60.0, 100.0)),
        },
    );
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    let config = RoomConfig {
        version: default_config_version(),
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: sys.speakers.clone(),
            subwoofers: sys.subwoofers.clone(),
            bass_management: Some(BassManagementConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        }),
        speakers,
        crossovers: Some(crossovers),
        target_curve: None,
        optimizer,
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };
    let mut assembly = make_assembly(&config, config.system.as_ref().unwrap());
    let result = HomeCinemaExecutor.execute(&mut assembly);
    assert!(
        result.is_ok(),
        "frequency_range crossover should run: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert_eq!(result.channels.len(), 3);
}

#[test]
fn home_cinema_with_sub_no_phase_runs() {
    let sys = home_cinema_sys_with_sub();
    let mut speakers = stereo_speakers();
    speakers.insert(
        "sub".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    let config = RoomConfig {
        version: default_config_version(),
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: sys.speakers.clone(),
            subwoofers: sys.subwoofers.clone(),
            bass_management: Some(BassManagementConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        }),
        speakers,
        crossovers: Some(crossovers_fixed()),
        target_curve: None,
        optimizer,
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };
    let mut assembly = make_assembly(&config, config.system.as_ref().unwrap());
    let result = HomeCinemaExecutor.execute(&mut assembly);
    assert!(
        result.is_ok(),
        "no-phase home cinema should run: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert_eq!(result.channels.len(), 3);
    let bass_report = result
        .metadata
        .bass_management
        .expect("bass management report");
    let optimization = bass_report
        .optimization
        .expect("bass management optimization report");
    assert!(!optimization.phase_available);
}

#[test]
fn home_cinema_with_target_curve_runs() {
    let sys = home_cinema_no_sub_sys();
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    let config = room_config(
        stereo_speakers(),
        &sys,
        optimizer,
        None,
        Some(TargetCurveConfig::Predefined("flat".to_string())),
    );
    let mut assembly = make_assembly(&config, &sys);
    let result = HomeCinemaExecutor.execute(&mut assembly);
    assert!(
        result.is_ok(),
        "home-cinema with target curve should run: {:?}",
        result.err()
    );
}

#[test]
fn home_cinema_with_sub_keeps_prepared_target_on_output_chains() {
    let sys = home_cinema_sys_with_sub();
    let mut speakers = stereo_speakers_with_phase();
    let mut peaked_main = flat_curve_with_phase();
    for (frequency, level) in peaked_main.freq.iter().zip(peaked_main.spl.iter_mut()) {
        *level += 6.0 * (-((frequency / 300.0).log2() / 0.4).powi(2)).exp();
    }
    speakers.insert(
        "left".into(),
        SpeakerConfig::Single(stationary_fixture_source(&[peaked_main])),
    );
    speakers.insert(
        "sub".to_string(),
        SpeakerConfig::Single(stationary_fixture_source(&[flat_curve_with_phase()])),
    );
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    let mut config = RoomConfig {
        version: default_config_version(),
        system: Some(sys.clone()),
        speakers,
        crossovers: Some(crossovers_fixed()),
        target_curve: Some(TargetCurveConfig::Predefined("harman".to_string())),
        optimizer,
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };
    config.optimizer.fir = Some(roomeq_model::FirConfig {
        taps: 1024,
        ..Default::default()
    });
    let directory = tempfile::tempdir().unwrap();
    let mut main_targets = None;
    for mode in [
        ProcessingMode::LowLatency,
        ProcessingMode::PhaseLinear,
        ProcessingMode::Hybrid,
        ProcessingMode::MixedPhase,
    ] {
        config.optimizer.processing_mode = mode;
        let mut assembly = make_assembly(&config, &sys);
        assembly.output_dir = directory.path();
        let result = HomeCinemaExecutor
            .execute(&mut assembly)
            .expect("home cinema with a sub and prepared target should run");
        for channel_name in ["Left", "Right", "sub"] {
            assert!(
                result.channels[channel_name].target_curve.is_some(),
                "{channel_name} output chain must retain its prepared target"
            );
        }
        let targets: Vec<_> = ["Left", "Right"]
            .iter()
            .map(|name| {
                let chain = &result.channels[*name];
                let target = chain.target_curve.as_ref().unwrap();
                assert_eq!(
                    serde_json::to_value(target).unwrap(),
                    serde_json::to_value(&chain.physical_correction_target.as_ref().unwrap().curve)
                        .unwrap()
                );
                serde_json::to_value(target).unwrap()
            })
            .collect();
        if let Some(reference) = &main_targets {
            assert_eq!(
                &targets, reference,
                "main target depends on processing mode"
            );
        } else {
            main_targets = Some(targets);
        }
    }
}

#[test]
fn home_cinema_routing_retains_same_primary_main_and_sub_capture() {
    let sys = home_cinema_sys_with_sub();
    let mut speakers = stereo_speakers_with_phase();
    let mut first = flat_curve_with_phase();
    first.spl.fill(80.0);
    first.phase.as_mut().unwrap().fill(37.0);
    let mut second = first.clone();
    second.spl.fill(90.0);
    second.phase.as_mut().unwrap().fill(-89.0);
    for name in ["left", "right", "sub"] {
        speakers.insert(
            name.into(),
            SpeakerConfig::Single(stationary_fixture_source(&[first.clone(), second.clone()])),
        );
    }
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2000.0;
    optimizer.multi_seat = Some(MultiSeatConfig {
        primary_seat: 1,
        ..Default::default()
    });
    let config = room_config(speakers, &sys, optimizer, Some(crossovers_fixed()), None);
    let mut assembly = make_assembly(&config, &sys);
    let result = HomeCinemaExecutor.execute(&mut assembly).unwrap();
    for name in ["Left", "Right", "sub"] {
        let initial: roomeq_engine::Curve =
            result.channels[name].initial_curve.clone().unwrap().into();
        assert!(initial.spl.iter().all(|spl| (*spl - 90.0).abs() < 1e-8));
        assert!(
            initial
                .phase
                .as_ref()
                .expect("routing lost measured primary phase")
                .iter()
                .all(|phase| (*phase + 89.0).abs() < 1e-8)
        );
    }
    let optimization = result
        .metadata
        .bass_management
        .unwrap()
        .optimization
        .unwrap();
    assert!(optimization.phase_available);
    assert!(
        optimization
            .advisories
            .iter()
            .any(|value| value == "crossover_phase_coherence_unverified")
    );
    assert!(
        !optimization
            .advisories
            .iter()
            .any(|value| value.contains("missing_phase"))
    );
}

#[test]
fn home_cinema_rejects_bad_phase_quality_even_on_nonprimary_seat() {
    let sys = home_cinema_sys_with_sub();
    let mut speakers = stereo_speakers_with_phase();
    let mut good = flat_curve_with_phase();
    good.coherence = Some(ndarray::Array1::ones(good.freq.len()));
    let mut bad = good.clone();
    bad.coherence.as_mut().unwrap().fill(0.1);
    speakers.insert(
        "sub".into(),
        SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(vec![good, bad])),
    );
    let config = room_config(
        speakers,
        &sys,
        tiny_optimizer(),
        Some(crossovers_fixed()),
        None,
    );
    let mut assembly = make_assembly(&config, &sys);
    let error = HomeCinemaExecutor
        .execute(&mut assembly)
        .unwrap_err()
        .to_string();
    assert!(error.contains("channel 'sub' seat 1"), "{error}");
    assert!(error.contains("unreliable coherence"), "{error}");
}

#[test]
fn crossover_quality_gate_includes_group_frequency_overrides() {
    let mut sys = home_cinema_sys_with_sub();
    let mut speakers = stereo_speakers_with_phase();
    let mut sub = flat_curve_with_phase();
    sub.coherence = Some(sub.freq.mapv(|hz| {
        if (200.0..600.0).contains(&hz) {
            0.1
        } else {
            1.0
        }
    }));
    speakers.insert(
        "sub".into(),
        SpeakerConfig::Single(MeasurementSource::InMemory(sub)),
    );
    let mut config = room_config(
        speakers,
        &sys,
        tiny_optimizer(),
        Some(crossovers_fixed()),
        None,
    );
    assert!(super::configured_crossover_phase_advisories(&config, &sys).is_ok());
    let mut higher = config.crossovers.as_ref().unwrap()["bass_xo"].clone();
    higher.frequency = Some(300.0);
    config
        .crossovers
        .as_mut()
        .unwrap()
        .insert("higher".into(), higher);
    sys.bass_management
        .get_or_insert_with(Default::default)
        .group_crossovers
        .insert("lcr".into(), "higher".into());
    let error = super::configured_crossover_phase_advisories(&config, &sys).unwrap_err();
    assert!(
        error.to_string().contains("unreliable coherence"),
        "{error}"
    );
}

#[test]
fn explicit_seats_do_not_authorize_mismatched_coherent_post_eq_clocks() {
    use autoeq_core::{
        InlineMeasurement, MeasurementMultiple, MeasurementProvenance, MeasurementRef,
        ProvenanceCaptureKind,
    };
    let source = |clock: &str, declared: &str, phase_deg: f64, moving: bool| {
        let curve = flat_curve_with_phase();
        let takes = ["seat-a", "seat-b"].iter().enumerate().map(|(index, seat)| serde_json::json!({
                "microphone_id": if moving { "moving-mic".into() } else { format!("mic-{index}") }, "seat_id": seat,
                "device_id": "fixture-device", "offset_samples": 0.0,
                "skew_ppm": 0.0, "residual_uncertainty_us": 1.0,
                "correction_applied": "resampled", "timing_reference_id": clock,
                "calibration_id": "fixture-calibration", "gain_db": 0.0,
                "calibration_orientation": "on_axis", "position_m": [index as f64, 0.0, 0.0],
                "position_uncertainty_mm": 1.0, "preserves_acoustic_delay": true,
                "quality_passed": true,
            })).collect::<Vec<_>>();
        let capture: autoeq_core::capture_provenance::CaptureProvenance =
            serde_json::from_value(serde_json::json!({
                "geometry": "spread", "takes": takes,
            }))
            .unwrap();
        if moving {
            assert!(capture.coherent_reference_at_frequency(2, 160.0).is_err());
        } else {
            assert_eq!(
                capture.coherent_reference_at_frequency(2, 160.0).unwrap(),
                clock
            );
        }
        MeasurementSource::Multiple(MeasurementMultiple {
            measurements: ["seat-a", "seat-b"]
                .iter()
                .map(|seat| {
                    MeasurementRef::Inline(InlineMeasurement {
                        frequencies: curve.freq.to_vec(),
                        magnitude_db: curve.spl.to_vec(),
                        phase_deg: Some(vec![phase_deg; curve.freq.len()]),
                        name: Some((*seat).into()),
                        wav_path: None,
                        csv_path: None,
                    })
                })
                .collect(),
            speaker_name: None,
            provenance: MeasurementProvenance {
                capture_kind: ProvenanceCaptureKind::StationaryIr,
                timing_reference_id: Some(declared.into()),
                capture: Some(capture),
                ..Default::default()
            },
            estimated_position: None,
        })
    };
    let sys = home_cinema_sys_with_sub();
    for (sub_clock, sub_declared, moving, eligible) in [
        ("main-clock", "main-clock", false, true),
        ("sub-clock", "sub-clock", false, false),
        ("sub-clock", "main-clock", false, false),
        ("main-clock", "main-clock", true, false),
    ] {
        let mut optimizer = tiny_optimizer();
        optimizer.max_freq = 2_000.0;
        optimizer.multi_seat = Some(MultiSeatConfig {
            all_channel_enabled: true,
            seat_identity: Some(roomeq_model::SeatIdentityMap {
                ids: vec!["seat-a".into(), "seat-b".into()],
            }),
            ..Default::default()
        });
        let config = RoomConfig {
            system: Some(SystemConfig {
                model: SystemModel::HomeCinema,
                speakers: sys.speakers.clone(),
                subwoofers: sys.subwoofers.clone(),
                bass_management: Some(BassManagementConfig {
                    enabled: true,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            speakers: HashMap::from([
                (
                    "left".into(),
                    SpeakerConfig::Single(source("main-clock", "main-clock", 17.0, moving)),
                ),
                (
                    "right".into(),
                    SpeakerConfig::Single(source("main-clock", "main-clock", 17.0, moving)),
                ),
                (
                    "sub".into(),
                    SpeakerConfig::Single(source(sub_clock, sub_declared, -31.0, moving)),
                ),
            ]),
            crossovers: Some(crossovers_fixed()),
            optimizer,
            ..Default::default()
        };
        let inventory = serde_json::to_value(&config.speakers).unwrap();
        let mut assembly = make_assembly(&config, config.system.as_ref().unwrap());
        let result = HomeCinemaExecutor.execute(&mut assembly).unwrap();
        assert_eq!(serde_json::to_value(&config.speakers).unwrap(), inventory);
        let main = match &config.speakers["left"] {
            SpeakerConfig::Single(source) => source,
            _ => unreachable!(),
        };
        assert_eq!(
            crate::group_measurements::routed_seat_identity_order(
                &config,
                main,
                &config.speakers["sub"],
                2,
                2,
            )
            .unwrap(),
            vec!["seat-a", "seat-b"]
        );
        for role in ["Left", "Right"] {
            let refused = result.metadata.stage_outcomes.iter().any(|stage| {
                stage.stage == format!("routed_common_eq_timing_{role}")
                    && stage.checks.iter().any(|check| {
                        !check.passed
                            && check.diagnostic.as_ref().is_some_and(|diagnostic| {
                                diagnostic.contains("InsufficientEvidence")
                                    && diagnostic.contains("timing")
                            })
                    })
            });
            assert_eq!(
                refused, !eligible,
                "clock={sub_clock}; declared={sub_declared}; moving={moving}; {:#?}",
                result.metadata.stage_outcomes
            );
            if eligible {
                assert!(
                    result.metadata.stage_outcomes.iter().any(|stage| {
                        stage.stage == format!("post_eq_main_target_preservation_{role}")
                    }),
                    "valid physical-output-only mapping never reached the actual common optimizer"
                );
            }
        }
    }
}

#[test]
fn home_cinema_with_sub_multiseat_rejection_reports() {
    let sys = home_cinema_sys_with_sub();
    let mut optimizer = tiny_optimizer();
    optimizer.max_freq = 2_000.0;
    optimizer.multi_seat = Some(MultiSeatConfig {
        all_channel_enabled: true,
        all_channel_strategy: MultiMeasurementStrategy::SpatialRobustness,
        max_deviation_db: 0.001,
        ..Default::default()
    });

    let mut speakers = HashMap::new();
    let seat0 = flat_curve();
    let mut seat1 = flat_curve();
    for (index, spl) in seat1.spl.iter_mut().enumerate() {
        *spl += if index % 2 == 0 { 5.0 } else { -5.0 };
    }
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemoryMultiple(vec![seat0, seat1])),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    speakers.insert(
        "sub".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );

    let config = RoomConfig {
        version: default_config_version(),
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: sys.speakers.clone(),
            subwoofers: sys.subwoofers.clone(),
            bass_management: Some(BassManagementConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        }),
        speakers,
        crossovers: Some(crossovers_fixed()),
        target_curve: None,
        optimizer,
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };
    let mut assembly = make_assembly(&config, config.system.as_ref().unwrap());
    let result = HomeCinemaExecutor.execute(&mut assembly);
    assert!(
        result.is_ok(),
        "home-cinema sub multiseat rejection should recover: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert_eq!(result.channels.len(), 3);
}
