#[test]
fn test_export_equalizer_apo() {
    let output = make_test_output();
    let result = export_equalizer_apo(&output, 48_000.0).unwrap();

    assert!(result.contains("Channel: L"));
    assert!(result.contains("Channel: R"));
    assert!(result.lines().any(|line| line == "Preamp: -2.5 dB"));
    assert!(result.contains("Delay: 1.500000000 ms"));
    assert!(
        result.contains("Filter  1: ON PK Fc 100.000000000 Hz Gain -5.000000000 dB Q 2.000000000")
    );
    assert!(
        result
            .contains("Filter  3: ON HSC 12 dB Fc 8000.000000000 Hz Gain -2.000000000 dB")
    );
    assert!(
        result.contains("Filter  1: ON PK Fc 200.000000000 Hz Gain -3.000000000 dB Q 1.000000000")
    );
    assert!(
        result.contains("Filter  2: ON LSC 12 dB Fc 80.000000000 Hz Gain +4.000000000 dB")
    );
}

#[test]
fn rew_export_is_single_channel_generic_eq_text_and_fails_closed() {
    let mut output = make_test_output();
    output.channels.remove("right");
    output.channels.get_mut("left").unwrap().plugins.retain(|plugin| {
        plugin.plugin_type != "delay"
    });

    let text = export_rew(&output, 48_000.0).expect("serial PEQ chain should export to REW");
    assert!(text.starts_with("Filter Settings file\n\nEqualiser: Generic\n"));
    assert!(text.contains("Channel: L"));
    assert!(text.contains("Preamp: -2.500000000 dB"));
    assert!(
        text.contains("Filter  1: ON PK Fc 100.000000000 Hz Gain -5.000000000 dB Q 2.000000000")
    );
    assert!(
        text.lines().any(|row| row == "Filter  3: ON HS Fc 8000.000000000 Hz Gain -2.000000000 dB")
    );

    let mut multichannel = output.clone();
    let mut right = multichannel.channels["left"].clone();
    right.channel = "right".to_string();
    multichannel.channels.insert("right".to_string(), right);
    let error = export_rew(&multichannel, 48_000.0).unwrap_err().to_string();
    assert!(error.contains("exactly one channel"), "unexpected error: {error}");

    let mut convolution = output;
    convolution.channels.get_mut("left").unwrap().plugins.push(PluginConfigWrapper {
        plugin_type: "convolution".to_string(),
        parameters: json!({"ir_file": "left.wav"}),
    });
    let error = export_rew(&convolution, 48_000.0).unwrap_err().to_string();
    assert!(error.contains("does not support"), "unexpected error: {error}");
}

#[test]
fn normalized_biquad_export_round_trips_canonical_transfer_functions() {
    let output = make_test_output();
    let rendered = export_normalized_biquad_coefficients(&output, 48_000.0)
        .expect("serial channel chains should export normalized coefficients");
    let document: serde_json::Value = serde_json::from_str(&rendered).unwrap();

    assert_eq!(document["format"], "roomeq_normalized_biquad_coefficients");
    assert_eq!(document["version"], 1);
    assert_eq!(document["sample_rate_hz"], 48_000.0);
    let channels = document["channels"].as_array().unwrap();
    assert_eq!(channels.len(), 2);
    assert_eq!(channels[0]["channel"], "L");
    assert_eq!(channels[0]["preamp_gain_db"], -2.5);
    assert_eq!(channels[0]["delay_ms"], 1.5);

    let source_filters = extract_eq_filters(&output.channels["left"].plugins).unwrap();
    let sections = channels[0]["sections"].as_array().unwrap();
    assert_eq!(sections.len(), source_filters.len());
    for (index, (source, section)) in source_filters.iter().zip(sections).enumerate() {
        assert_eq!(section["section_index"], index);
        assert_eq!(section["order"], 2);
        assert_eq!(section["filter_type"], source.filter_type);
        assert_eq!(section["a0"], 1.0);

        let coefficients = ["b0", "b1", "b2", "a1", "a2"]
            .map(|name| section[name].as_f64().unwrap());
        let canonical = math_audio_iir_fir::Biquad::new(
            parse_biquad_filter_type(&source.filter_type).unwrap(),
            source.freq,
            48_000.0,
            source.q,
            source.gain_db,
        );
        for frequency in [20.0, 80.0, 1_000.0, 10_000.0, 20_000.0] {
            let omega = 2.0 * std::f64::consts::PI * frequency / 48_000.0;
            let z1 = num_complex::Complex64::from_polar(1.0, -omega);
            let z2 = z1 * z1;
            let numerator = coefficients[0] + coefficients[1] * z1 + coefficients[2] * z2;
            let denominator = 1.0 + coefficients[3] * z1 + coefficients[4] * z2;
            let exported_db = 20.0 * (numerator / denominator).norm().log10();
            assert!(
                (exported_db - canonical.log_result(frequency)).abs() < 1e-10,
                "section {index} mismatch at {frequency} Hz"
            );
        }
    }
}

#[test]
fn normalized_biquad_export_supports_every_canonical_filter_type() {
    for filter_type in [
        "lowpass",
        "highpass",
        "highpassvariableq",
        "bandpass",
        "peak",
        "notch",
        "lowshelf",
        "highshelf",
        "allpass",
        "lowshelforf",
        "highshelforf",
        "peakmatched",
    ] {
        let output = make_single_filter_output(filter_type, -3.0);
        let rendered = export_normalized_biquad_coefficients(&output, 48_000.0)
            .unwrap_or_else(|error| panic!("{filter_type} coefficient export failed: {error}"));
        let document: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(document["channels"][0]["sections"][0]["filter_type"], filter_type);
    }

    for coefficient_only_type in ["lowshelforf", "highshelforf", "peakmatched"] {
        let output = make_single_filter_output(coefficient_only_type, -3.0);
        let error = export_rew(&output, 48_000.0).unwrap_err().to_string();
        assert!(
            error.contains("does not support filter type"),
            "REW unexpectedly accepted {coefficient_only_type}: {error}"
        );
    }
}

#[test]
fn tool_contract_equalizer_apo_text_has_channel_scoped_filters() {
    let output = make_test_output();
    let result = export_equalizer_apo(&output, 48_000.0).unwrap();

    let mut current_channel = None;
    let mut left_filters = 0;
    let mut right_filters = 0;
    for line in result.lines() {
        if line == "Channel: L" {
            current_channel = Some("L");
        } else if line == "Channel: R" {
            current_channel = Some("R");
        } else if line.starts_with("Filter") {
            assert!(line.contains(" ON "));
            assert!(line.contains(" Fc "));
            match current_channel {
                Some("L") => left_filters += 1,
                Some("R") => right_filters += 1,
                _ => panic!("filter emitted before channel header: {line}"),
            }
        }
    }
    assert_eq!(left_filters, 3);
    assert_eq!(right_filters, 2);

    run_optional_export_validator("ROOMEQ_EQUALIZER_APO_VALIDATE_CMD", "txt", &result);
}

#[test]
fn equalizer_apo_routed_export_uses_channel_and_copy_for_supported_static_mix() {
    let mut output = make_routed_bass_output();
    let graph = output
        .metadata
        .as_mut()
        .unwrap()
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap();
    // A low-pass mix with one route per source has no fan-out and can be
    // represented by APO's in-place Channel/Copy model.
    graph.routes.retain(|route| {
        route.destination == "LFE" && matches!(route.source_channel.as_str(), "L" | "R")
    });
    graph.input_channels = vec!["L".to_string(), "R".to_string()];
    graph.output_channels = vec!["LFE".to_string()];
    graph.matrix = None;
    for route in &mut graph.routes {
        route.destination_index = 0;
        route.pre_chain_channel = Some(route.source_channel.clone());
        route.delay_ms = if route.source_channel == "L" { 0.0005 } else { 1000.0 / 48_000.0 };
    }

    let result = crate::export_formats::render_dsp_graph(&output, ExportFormat::EqualizerApo, 48_000.0).unwrap();
    assert!(result.contains("# Static RoomEQ routing graph (Channel/Copy)"));
    assert!(result.contains("Channel: L"));
    assert!(result.contains("Channel: R"));
    assert!(result.contains("Filter  1: ON LPQ Fc 80 Hz Q 0.7071"));
    assert_eq!(
        result.lines().find(|line| line.starts_with("Copy: ")),
        Some("Copy: LFE=0.501187234*L+-0.501187234*R L=0.0 R=0.0")
    );
    assert!(!result.contains("Copy:\n"));
    assert!(!result.contains(" + -"));
    assert!(result.contains("Channel: LFE"));
    let delays: Vec<_> = result.lines().filter(|line| line.starts_with("Delay:")).collect();
    assert_eq!(delays, ["Delay: 0.000500000 ms", "Delay: 0.020833333 ms"], "APO routed delay settings");
    assert_eq!(result.matches("plays whole samples").count(), 1);
    run_optional_export_validator("ROOMEQ_EQUALIZER_APO_VALIDATE_CMD", "txt", &result);
    for (channel, stage) in [("L", "pre_route"), ("LFE", "post_route")] {
        let mut routed = output.clone();
        let chain = routed.channels.get_mut(channel).unwrap();
        chain.plugins.push(PluginConfigWrapper {
            plugin_type: "eq".into(),
            parameters: json!({
                "room_eq_stage": stage, "filters": [{
                    "topology": "warped_biquad", "lambda": 0.5,
                    "filter_type": "peak", "freq": 80, "q": 2, "db_gain": 4
                }]
            }),
        });
        let error = render_dsp_graph(&routed, ExportFormat::EqualizerApo, 48_000.0).unwrap_err();
        assert!(error.to_string().contains("warped_biquad"), "{stage}: {error}");
    }
}

#[test]
fn equalizer_apo_routed_export_explains_unsupported_fan_out() {
    let output = make_routed_bass_output();
    let err = export_equalizer_apo(&output, 48_000.0).unwrap_err();
    assert!(err.to_string().contains("cannot preserve fan-out"));
    assert!(err.to_string().contains("Use CamillaDSP or Apply as Graph"));
}

#[test]
fn equalizer_apo_routed_export_rejects_gain_plugin_inversion() {
    let mut output = make_routed_bass_output();
    let graph = output
        .metadata
        .as_mut()
        .unwrap()
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap();
    graph.routes.retain(|route| {
        route.destination == "LFE" && matches!(route.source_channel.as_str(), "L" | "R")
    });
    graph.input_channels = vec!["L".to_string(), "R".to_string()];
    graph.output_channels = vec!["LFE".to_string()];
    output.channels.get_mut("L").unwrap().plugins.push(PluginConfigWrapper {
        plugin_type: "gain".to_string(),
        parameters: serde_json::json!({
            "gain_db": 0.0,
            "invert": true,
            "room_eq_stage": "pre_route",
        }),
    });

    let error = export_equalizer_apo(&output, 48_000.0).unwrap_err();
    assert!(error.to_string().contains("cannot represent gain-plugin inversion"));
}

#[test]
fn apo_and_rew_preserve_variable_q_crossovers() {
    let output = make_single_filter_output("highpassvariableq", 0.0);
    assert!(export_equalizer_apo(&output, 48_000.0).unwrap().contains(" ON HPQ "));
    assert!(export_rew(&output, 48_000.0).unwrap().contains(" ON HP Q "));
}

#[test]
fn equalizer_apo_routed_export_rejects_intermediate_destination_bus() {
    let mut output = make_routed_bass_output();
    let graph = output
        .metadata
        .as_mut()
        .unwrap()
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap();
    graph.routes.retain(|route| {
        route.destination == "LFE" && matches!(route.source_channel.as_str(), "L" | "R" | "LFE")
    });
    graph.input_channels = vec!["L".to_string(), "R".to_string(), "LFE".to_string()];
    graph.output_channels = vec!["LFE".to_string()];

    let error = export_equalizer_apo(&output, 48_000.0).unwrap_err();

    assert!(error.to_string().contains("routed destination 'LFE'"));
    assert!(error.to_string().contains("intermediate bus"));
}

#[test]
fn test_export_easyeffects() {
    let output = make_systemwide_test_output();
    let result = render_dsp_graph(&output, ExportFormat::EasyEffects, 48_000.0).unwrap();

    let parsed: serde_json::Value = serde_json::from_str(&result).unwrap();
    let eq = &parsed["output"]["equalizer#0"];
    assert_eq!(eq["num-bands"].as_u64().unwrap(), 3);
    assert!(eq["left"]["band0"]["frequency"].as_f64().unwrap() > 0.0);

    // Check filter types
    let band0_type = eq["left"]["band0"]["type"].as_str().unwrap();
    assert_eq!(band0_type, "Bell");
}

#[test]
fn easyeffects_preserves_the_last_available_band_and_refuses_overflow() {
    let mut output = make_systemwide_test_output();
    let filters: Vec<_> = (0..33)
        .map(|i| {
            serde_json::json!({
                "filter_type": "peak",
                "freq": 100.0 + f64::from(i) * 100.0,
                "q": 1.0,
                "db_gain": 0.0,
            })
        })
        .collect();
    for count in [32, 33] {
        for chain in output.channels.values_mut() {
            chain.plugins = vec![PluginConfigWrapper {
                plugin_type: "eq".to_string(),
                parameters: json!({"filters": filters[..count]}),
            }];
        }
        let result = render_dsp_graph(&output, ExportFormat::EasyEffects, 48_000.0);
        if count == 32 {
            let preset: serde_json::Value = serde_json::from_str(&result.unwrap()).unwrap();
            let eq = &preset["output"]["equalizer#0"];
            assert_eq!(eq["num-bands"], 32);
            assert_eq!(eq["left"]["band31"]["frequency"], 3200.0);
        } else {
            assert!(result.unwrap_err().to_string().contains("32 EQ bands"));
        }
    }
}

#[test]
fn tool_contract_easyeffects_json_has_mirrored_stereo_preset() {
    let output = make_systemwide_test_output();
    let result = render_dsp_graph(&output, ExportFormat::EasyEffects, 48_000.0).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&result).unwrap();
    let eq = &parsed["output"]["equalizer#0"];

    assert_eq!(
        parsed["output"]["plugins_order"],
        json!(["equalizer#0"]),
        "EasyEffects must activate the exported equalizer"
    );
    assert_eq!(parsed["output"]["blocklist"], json!([]));
    assert_eq!(eq["left"]["band2"]["type"], "Hi-shelf");
    let shelf_q = eq["left"]["band2"]["q"].as_f64().unwrap();
    assert!((shelf_q - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
    assert_eq!(eq["bypass"], false);
    assert_eq!(eq["split-channels"], serde_json::json!(false));
    assert_eq!(eq["num-bands"].as_u64().unwrap(), 3);
    assert_eq!(eq["left"], eq["right"]);
    for band_idx in 0..eq["num-bands"].as_u64().unwrap() {
        let band = &eq["left"][format!("band{band_idx}")];
        assert!(band["frequency"].as_f64().unwrap().is_finite());
        assert!(band["q"].as_f64().unwrap().is_finite());
        assert!(band["gain"].as_f64().unwrap().is_finite());
        assert_eq!(band["solo"], serde_json::json!(false));
        assert_eq!(band["mute"], serde_json::json!(false));
        assert_eq!(band["mode"], serde_json::json!("APO (DR)"));
    }

    run_optional_export_validator("ROOMEQ_EASYEFFECTS_VALIDATE_CMD", "json", &result);
}

#[test]
fn easyeffects_keeps_named_filters_and_clears_unused_slots_in_either_map_order() {
    let filters = roomeq_model::Plugin {
        kind: "eq".into(),
        parameters: json!({"filters": [
            {"filter_type":"peak", "freq":120.0, "q":1.0, "db_gain":5.0},
            {"filter_type":"peak", "freq":900.0, "q":1.2, "db_gain":-3.0}
        ]}),
    };
    let [first, reversed] = [["right", "L"], ["L", "right"]].map(|order| {
        let mut graph = DspGraph::new("1.3.0");
        for name in order {
            graph.add_channel(
                name,
                if name == "L" {
                    vec![filters.clone()]
                } else {
                    vec![]
                },
            );
        }
        render_dsp_graph(&graph, ExportFormat::EasyEffects, 48_000.0).unwrap()
    });
    assert_eq!(first, reversed);
    let preset: serde_json::Value = serde_json::from_str(&first).unwrap();
    let eq = &preset["output"]["equalizer#0"];
    assert_eq!(eq["num-bands"], 2);
    assert_eq!(eq["split-channels"], true);
    for (key, hz) in [("band0", 120.0), ("band1", 900.0)] {
        assert_eq!(eq["left"][key]["frequency"], hz);
        assert_eq!(eq["right"][key]["type"], "Off");
    }
    let mut common = DspGraph::new("1.3.0");
    for name in ["rear", "desk", "center"] {
        common.add_channel(name, vec![filters.clone()]);
    }
    let text = render_dsp_graph(&common, ExportFormat::EasyEffects, 48_000.0).unwrap();
    let preset: serde_json::Value = serde_json::from_str(&text).unwrap();
    let eq = &preset["output"]["equalizer#0"];
    assert_eq!(eq["split-channels"], false);
    assert_eq!(eq["left"], eq["right"]);
}

#[test]
fn easyeffects_gain_only_uses_one_disabled_band() {
    let mut graph = make_systemwide_test_output();
    for chain in graph.channels.values_mut() {
        chain.plugins.retain(|p| p.plugin_type == "gain");
    }
    let preset: serde_json::Value = serde_json::from_str(
        &render_dsp_graph(&graph, ExportFormat::EasyEffects, 48_000.0).unwrap(),
    )
    .unwrap();
    let eq = &preset["output"]["equalizer#0"];
    assert_eq!(eq["input-gain"], -2.5);
    assert_eq!(eq["num-bands"], 1);
    assert_eq!(eq["left"]["band0"]["type"], "Off");
    assert_eq!(eq["left"], eq["right"]);
}

#[test]
fn easyeffects_refuses_graphs_the_receiver_would_change() {
    for (field, value, reason) in [
        ("freq", json!(9.0), "frequency"),
        ("freq", json!(23_900.0), "frequency"),
        ("q", json!(0.05), "Q"),
        ("q", json!(101.0), "Q"),
        ("db_gain", json!(37.0), "gain"),
        ("topology", json!("warped_biquad"), "topology"),
    ] {
        let mut graph = make_systemwide_test_output();
        for chain in graph.channels.values_mut() {
            let mut filter = json!({"filter_type":"peak", "freq":180.0, "q":0.7, "db_gain":4.0});
            filter[field] = value.clone();
            chain.plugins = vec![PluginConfigWrapper {
                plugin_type: "eq".into(),
                parameters: json!({"filters":[filter]}),
            }];
        }
        let error = render_dsp_graph(&graph, ExportFormat::EasyEffects, 48_000.0).unwrap_err();
        assert!(error.to_string().contains(reason), "{field}: {error}");
    }
    let mut graph = make_systemwide_test_output();
    for chain in graph.channels.values_mut() {
        chain.plugins = vec![PluginConfigWrapper {
            plugin_type: "gain".into(),
            parameters: json!({"gain_db":-38.0}),
        }];
    }
    assert!(
        render_dsp_graph(&graph, ExportFormat::EasyEffects, 48_000.0)
            .unwrap_err()
            .to_string()
            .contains("input gain")
    );
}

#[test]
fn easyeffects_preserves_positive_input_gain() {
    let mut output = make_systemwide_test_output();
    for chain in output.channels.values_mut() {
        let gain = chain
            .plugins
            .iter_mut()
            .find(|plugin| plugin.plugin_type == "gain")
            .unwrap();
        gain.parameters["gain_db"] = serde_json::json!(3.0);
    }

    let preset: serde_json::Value = serde_json::from_str(
        &render_dsp_graph(&output, ExportFormat::EasyEffects, 48_000.0).unwrap(),
    )
    .unwrap();
    assert_eq!(preset["output"]["equalizer#0"]["input-gain"], 3.0);
}

#[test]
fn wavelet_uses_published_grid_and_precomputed_peak_gains() {
    let graph: DspGraph = serde_json::from_str(include_str!(
        "../../../../tests/export_harness_fixtures/wavelet_reference_graph.json"
    ))
    .unwrap();
    let reference = include_str!("../../../../tests/export_harness_fixtures/wavelet_reference.csv")
        .lines()
        .filter(|line| line.starts_with(|c: char| c.is_ascii_digit()))
        .collect::<Vec<_>>();
    assert_eq!(reference.len(), 127);
    for (index, rate) in [44_100.0, 48_000.0, 96_000.0].into_iter().enumerate() {
        let text = render_dsp_graph(&graph, ExportFormat::Wavelet, rate).unwrap();
        let row = text
            .trim_end()
            .strip_prefix("GraphicEQ: ")
            .expect("the Wavelet importer expects a single GraphicEQ row");
        let pairs: Vec<_> = row.split("; ").collect();
        assert_eq!(
            pairs.len(),
            reference.len(),
            "Wavelet requires the complete published grid"
        );
        for (pair, expected) in pairs.iter().zip(&reference) {
            let (hz, db) = pair.split_once(' ').unwrap();
            let columns: Vec<_> = expected.split(',').collect();
            assert_eq!(
                hz, columns[0],
                "Wavelet requires the published frequency at each position"
            );
            let observed: f64 = db.parse().unwrap();
            let oracle: f64 = columns[index + 1].parse().unwrap();
            assert!(
                (observed - oracle).abs() <= 0.050_001,
                "{hz} Hz at {rate} Hz: serialized {observed} dB, reference {oracle} dB"
            );
        }
    }
}

#[test]
fn wavelet_refuses_unrepresentable_stages_and_invalid_playback_rates() {
    let mut graph = make_single_filter_output("peak", 3.0);
    let check = |graph: &DspGraph, rate, reason: &str| {
        let error = render_dsp_graph(graph, ExportFormat::Wavelet, rate)
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{error}");
        let capability =
            crate::export_formats::query_export_capability_at_sample_rate(graph, ExportFormat::Wavelet, rate);
        assert!(
            !capability.supported && !capability.ready_to_export,
            "{capability:?}"
        );
    };
    for rate in [32_000.0, 39_742.0, f64::INFINITY, f64::NAN] {
        check(&graph, rate, "sample rate");
    }
    let parameters = &mut graph.channels.get_mut("left").unwrap().plugins[0].parameters;
    parameters["filters"][0]["freq"] = json!(24000);
    check(&graph, 48_000.0, "Nyquist");
    let phase = make_single_filter_output("allpass", 0.0);
    check(&phase, 48_000.0, "all-pass");
    let mut warped = make_single_filter_output("peak", 3.0);
    let parameters = &mut warped.channels.get_mut("left").unwrap().plugins[0].parameters;
    parameters["filters"][0]["topology"] = json!("kautz_filter");
    check(&warped, 48_000.0, "topology");
    let mut gain_only = make_single_filter_output("peak", 0.0);
    gain_only.channels.get_mut("left").unwrap().plugins = vec![PluginConfigWrapper {
        plugin_type: "gain".into(),
        parameters: json!({"gain_db": -6}),
    }];
    check(&gain_only, 48_000.0, "gain-only");
    gain_only.channels.get_mut("left").unwrap().plugins.clear();
    let flat = render_dsp_graph(&gain_only, ExportFormat::Wavelet, 48_000.0).unwrap();
    for pair in flat.trim().strip_prefix("GraphicEQ: ").unwrap().split("; ") {
        let (_, db) = pair.split_once(' ').unwrap();
        assert_eq!(db.parse::<f64>().unwrap(), 0.0);
    }
}

#[test]
fn external_exports_refuse_unrepresented_filter_topologies() {
    let mut graph = make_single_filter_output("peak", 0.0);
    for encoded in [
        json!({"topology": "warped_biquad", "lambda": 0.5,
               "filter_type": "peak", "freq": 80, "q": 2, "db_gain": 4}),
        json!({"topology": "kautz_filter", "kautz_sections": [{"pole_freq": 80, "q": 2, "gain": 0.3}],
               "filter_type": "peak", "freq": 80, "q": 2, "db_gain": 0}),
    ] {
        let parameters = &mut graph.channels.get_mut("left").unwrap().plugins[0].parameters;
        parameters["filters"][0] = encoded;
        for capability in crate::export_formats::query_export_capabilities_at_sample_rate(&graph, 48_000.0) {
            assert!(
                !capability.supported,
                "export must refuse a filter topology it cannot realize: {:?}",
                capability.format,
            );
            let error = render_dsp_graph(&graph, capability.format, 48_000.0).unwrap_err();
            assert!(error.to_string().contains("topology"), "{error}");
        }
    }
}

#[test]
fn tool_contract_wavelet_graphiceq_has_numeric_band_pairs() {
    let output = make_systemwide_test_output();
    let result = export_wavelet(&output, 48000.0).unwrap();
    let line = result
        .lines()
        .find(|line| line.starts_with("GraphicEQ:"))
        .unwrap();
    let mut previous_freq = 0.0;
    for pair in line.trim_start_matches("GraphicEQ:").split(';') {
        let fields: Vec<_> = pair.split_whitespace().collect();
        assert_eq!(fields.len(), 2, "unexpected Wavelet band pair: {pair}");
        let freq: f64 = fields[0].parse().unwrap();
        let gain: f64 = fields[1].parse().unwrap();
        assert!(freq > previous_freq);
        assert!(gain.is_finite());
        previous_freq = freq;
    }

    run_optional_export_validator("ROOMEQ_WAVELET_VALIDATE_CMD", "txt", &result);
}

#[test]
fn test_export_pipewire() {
    let output = make_test_output();
    let result = export_pipewire(&output, 48000.0).unwrap();

    assert!(result.contains("libpipewire-module-filter-chain"));
    assert!(result.contains("bq_peaking"));
    assert!(result.contains("bq_highshelf"));
    assert!(result.contains("filter.graph"));
    assert!(result.contains("nodes ="));
    assert!(result.contains("links ="));
    assert!(result.contains("audio.channels = 2"));
    assert!(result.contains("\"FL\""));
    assert!(result.contains("\"FR\""));
}

#[test]
fn pipewire_uses_copy_nodes_for_pluginless_channels() {
    let mut output = make_test_output();
    output.channels.get_mut("right").unwrap().plugins.clear();

    let result = export_pipewire(&output, 48_000.0).unwrap();
    assert!(result.contains("name = \"ch1_right_passthrough\"  label = copy"));
    assert!(!result.lines().any(|line| line.trim() == "null"));
    assert!(result.contains("\"ch1_right_passthrough:In\""));
    assert!(result.contains("\"ch1_right_passthrough:Out\""));
}

#[test]
fn tool_contract_pipewire_filter_chain_has_nodes_links_and_positions() {
    let output = make_test_output();
    let result = export_pipewire(&output, 48000.0).unwrap();

    assert!(result.contains("filter.graph = {"));
    assert!(result.contains("nodes = ["));
    assert!(result.contains("links = ["));
    assert!(result.contains("inputs  = ["));
    assert!(result.contains("outputs = ["));
    assert!(result.contains("audio.position = [ \"FL\", \"FR\" ]"));
    assert!(result.contains("label = delay"));
    assert!(result.contains("config = { \"max-delay\" = 0.001500000 }"));
    assert!(result.contains("control = { \"Delay (s)\" = 0.001500000 }"));
    assert!(result.contains("label = bq_peaking"));
    assert!(result.contains("label = mixer"));
    assert!(result.contains("\"ch0_left_plugin_0_gain:In 1\""));
    assert!(result.contains("\"ch0_left_plugin_2_eq_2:Out\""));

    run_optional_export_validator("ROOMEQ_PIPEWIRE_VALIDATE_CMD", "conf", &result);
}

#[test]
fn test_export_roon() {
    let output = make_test_output();
    let result = export_roon(&output).unwrap();

    let parsed: serde_json::Value = serde_json::from_str(&result).unwrap();
    let channels = &parsed["channels"];
    assert_eq!(parsed["manifest_version"], serde_json::json!(1));
    assert_eq!(parsed["artifact_type"], "roon_manual_iir_setup");
    assert_eq!(parsed["importable_preset"], false);

    // Left channel
    let left = &channels["left"];
    assert!(left["headroom_gain_db"].as_f64().unwrap() < 0.0);
    assert!((left["delay_ms"].as_f64().unwrap() - 1.5).abs() < 0.01);

    let left_bands = left["parametric_eq"]["bands"].as_array().unwrap();
    assert_eq!(left_bands.len(), 3);
    assert_eq!(left_bands[0]["type"].as_str().unwrap(), "Peak/Dip");
    assert_eq!(left_bands[0]["frequency"].as_f64().unwrap(), 100.0);
    assert_eq!(left_bands[2]["type"].as_str().unwrap(), "High Shelf");
    let operations = left["procedural_eq"]["operations"].as_array().unwrap();
    assert_eq!(operations[0]["type"], "Volume");
    assert_eq!(operations[1]["type"], "Delay");
    assert_eq!(operations[2]["type"], "Parametric EQ");

    // Right channel
    let right = &channels["right"];
    assert!(right["headroom_gain_db"].as_f64().unwrap() < 0.0);
    assert!(right.get("delay_ms").is_none()); // no delay on right

    let right_bands = right["parametric_eq"]["bands"].as_array().unwrap();
    assert_eq!(right_bands.len(), 2);
    assert_eq!(right_bands[1]["type"].as_str().unwrap(), "Low Shelf");
    assert!(right_bands[0]["enabled"].as_bool().unwrap());
}

#[test]
fn tool_contract_roon_json_keeps_per_channel_manual_setup_data() {
    let output = make_test_output();
    let result = export_roon(&output).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&result).unwrap();
    let channels = parsed["channels"].as_object().unwrap();

    assert_eq!(channels.len(), 2);
    for (name, channel) in channels {
        assert!(channel["headroom_gain_db"].as_f64().unwrap().is_finite());
        if name == "left" {
            assert!(channel["delay_ms"].as_f64().unwrap().is_finite());
        }
        let bands = channel["parametric_eq"]["bands"].as_array().unwrap();
        assert!(!bands.is_empty());
        assert!(bands.len() <= 20);
        for band in bands {
            assert_eq!(band["enabled"], serde_json::json!(true));
            assert!(band["frequency"].as_f64().unwrap().is_finite());
            assert!(band["q"].as_f64().unwrap().is_finite());
        }
    }

    run_optional_export_validator("ROOMEQ_ROON_VALIDATE_CMD", "json", &result);
}

#[test]
fn roon_manifest_schema_and_json_round_trip_are_versioned() {
    let schema: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../docs/roon_manual_iir_manifest.schema.json"
    ))
    .unwrap();
    assert_eq!(schema["properties"]["manifest_version"]["const"], json!(1));
    assert_eq!(
        schema["properties"]["artifact_type"]["const"],
        json!("roon_manual_iir_setup")
    );

    let original: serde_json::Value =
        serde_json::from_str(&export_roon(&make_test_output()).unwrap()).unwrap();
    let round_tripped: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&original).unwrap()).unwrap();
    assert_eq!(round_tripped, original);
}

#[test]
fn test_wavelet_rejects_unknown_filter_type() {
    let output = make_single_filter_output("lowsehlf", 3.0);

    let err = export_wavelet(&output, 48_000.0).unwrap_err();

    assert!(
        err.to_string().contains("does not support filter type"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_pipewire_rejects_unknown_filter_type() {
    let output = make_single_filter_output("lowsehlf", 3.0);

    let err = export_pipewire(&output, 48_000.0).unwrap_err();

    assert!(
        err.to_string()
            .contains("Unsupported PipeWire biquad filter type"),
        "unexpected error: {err}"
    );
}

#[test]
fn pipewire_pass_filters_preserve_q_at_the_declared_rate() {
    for (kind, q) in [
        ("lowpass", 0.42),
        ("highpass", 1.4),
        ("highpassvariableq", 1.2),
    ] {
        let mut graph = make_single_filter_output(kind, 0.0);
        let chain = graph.channels.values_mut().next().unwrap();
        chain.plugins[0].parameters["filters"][0]["q"] = json!(q);
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            let conf = export_pipewire(&graph, rate).unwrap();
            let pass = conf
                .lines()
                .find(|line| {
                    line.contains("label = bq_lowpass") || line.contains("label = bq_highpass")
                })
                .unwrap();
            let shape = conf
                .lines()
                .find(|line| line.contains("label = bq_peaking"))
                .unwrap();
            assert!(conf.contains("output = \"ch0_left_plugin_0_eq_0:Out\"  input = \"ch0_left_plugin_0_eq_0_shape:In\""));
            let control = control_value(pass, "\"Q\"");
            let legacy_q = (2.0 * (1.0 - (1.0 - 10.0_f64.powf(-control / 10.0)).sqrt()))
                .sqrt()
                .recip();
            let filter_type = parse_biquad_filter_type(kind).unwrap();
            let canonical = math_audio_iir_fir::Biquad::new(filter_type, 80.0, rate, q, 0.0);
            let peak = math_audio_iir_fir::Biquad::new(
                math_audio_iir_fir::BiquadFilterType::Peak,
                control_value(shape, "\"Freq\""),
                rate,
                control_value(shape, "\"Q\""),
                control_value(shape, "\"Gain\""),
            );
            for effective_q in [legacy_q, control] {
                let section = math_audio_iir_fir::Biquad::new(
                    filter_type,
                    control_value(pass, "\"Freq\""),
                    rate,
                    effective_q,
                    0.0,
                );
                for hz in [40.0, 80.0, 160.0] {
                    let actual_db = section.log_result(hz) + peak.log_result(hz);
                    assert!(
                        (actual_db - canonical.log_result(hz)).abs() < 1e-7,
                        "PipeWire pass response differs from native at {hz} Hz for {kind} Q {q}"
                    );
                }
            }
        }
    }
}

#[test]
fn pipewire_shelves_preserve_the_fixed_slope_at_both_gain_signs() {
    let fixed_q = std::f64::consts::FRAC_1_SQRT_2;
    for kind in ["lowshelf", "highshelf"] {
        for (gain, stored_q) in [(8.0, 0.35), (-9.0, 1.7)] {
            let mut graph = make_single_filter_output(kind, gain);
            graph.channels.values_mut().next().unwrap().plugins[0].parameters["filters"][0]["q"] =
                json!(stored_q);
            let conf = export_pipewire(&graph, 48_000.0).unwrap();
            let shelf = conf
                .lines()
                .find(|line| line.contains(&format!("label = bq_{kind}")))
                .unwrap();
            assert!(
                (control_value(shelf, "\"Q\"") - fixed_q).abs() < 5e-10,
                "PipeWire fixed shelf slope differs from native"
            );
            assert_eq!(control_value(shelf, "\"Gain\""), gain);
        }
    }
}

#[test]
fn pipewire_preserves_plugin_order_and_emits_convolution() {
    let mut output = make_test_output();
    let left = output.channels.get_mut("left").unwrap();
    left.plugins.insert(
        1,
        PluginConfigWrapper {
            plugin_type: "convolution".to_string(),
            parameters: json!({"ir_file": "/tmp/room eq.wav"}),
        },
    );

    let conf = export_pipewire(&output, 48_000.0).unwrap();
    let gain = conf.find("ch0_left_plugin_0_gain").unwrap();
    let convolver = conf.find("ch0_left_plugin_1_convolver").unwrap();
    let delay = conf.find("ch0_left_plugin_2_delay").unwrap();
    let eq = conf.find("ch0_left_plugin_3_eq_0").unwrap();
    assert!(gain < convolver && convolver < delay && delay < eq);
    assert!(conf.contains("label = convolver"));
    assert!(conf.contains("filename = \"/tmp/room eq.wav\""));
}

#[test]
fn pipewire_never_silently_omits_unsupported_processing() {
    let mut output = make_test_output();
    output
        .channels
        .get_mut("left")
        .unwrap()
        .plugins
        .push(PluginConfigWrapper {
            plugin_type: "band_split".to_string(),
            parameters: json!({"type": "LR24", "frequency": 80.0}),
        });
    let error = export_pipewire(&output, 48_000.0).unwrap_err().to_string();
    assert!(error.contains("does not support channel 'left' plugin #3 ('band_split')"));

    let mut output = make_test_output();
    output.global_plugins.push(PluginConfigWrapper {
        plugin_type: "matrix".to_string(),
        parameters: json!({"label": "home_cinema_bass_management"}),
    });
    let error = export_pipewire(&output, 48_000.0).unwrap_err().to_string();
    // A matrix global plugin without a decodable routing graph is
    // still unrepresentable; with one, the routed renderer handles it.
    assert!(error.contains("does not support global plugin #0 ('matrix')"), "{error}");
}

#[test]
fn pipewire_renders_lr24_and_lr48_crossovers_as_complete_cascades() {
    for (kind, sections) in [("LR24", 2), ("LR48", 4)] {
        let mut output = make_test_output();
        output.channels.get_mut("left").unwrap().plugins = vec![PluginConfigWrapper {
            plugin_type: "crossover".to_string(),
            parameters: json!({"type": kind, "output": "low", "frequency": 80.0}),
        }];
        let conf = export_pipewire(&output, 48_000.0).unwrap();
        assert_eq!(conf.matches("label = bq_lowpass").count(), sections);
        for section in 0..sections {
            assert!(conf.contains(&format!("plugin_0_crossover_{section}")));
        }
    }
}

#[test]
fn pipewire_and_camilladsp_exports_preserve_the_same_serial_semantics() {
    let output = make_test_output();
    let pipewire = export_pipewire(&output, 48_000.0).unwrap();
    let camilla = export_camilladsp(&output, 48_000.0).unwrap();

    // The two backends use different gain units, so compare PipeWire's linear
    // multiplier with CamillaDSP's dB value through the defining conversion.
    let expected_linear = 10.0_f64.powf(-2.5 / 20.0);
    assert!(pipewire.contains(&format!("\"Gain 1\" = {expected_linear:.12}")));
    assert_eq!(
        super::camilladsp_section_gains(&camilla, "  left_gain:"),
        [-2.5]
    );

    assert!(pipewire.contains("\"Delay (s)\" = 0.001500000"));
    assert!(camilla.contains("delay: 72\n      unit: samples"));
    assert_eq!(
        pipewire.matches("label = bq_").count(),
        camilla.matches("type: Biquad").count()
    );

    let pipewire_gain = pipewire.find("ch0_left_plugin_0_gain").unwrap();
    let pipewire_delay = pipewire.find("ch0_left_plugin_1_delay").unwrap();
    let pipewire_eq = pipewire.find("ch0_left_plugin_2_eq_0").unwrap();
    assert!(pipewire_gain < pipewire_delay && pipewire_delay < pipewire_eq);
    // Execution order is defined by pipeline references, not the order of
    // named filter definitions in the YAML mapping.
    let pipeline = camilla.split_once("pipeline:").unwrap().1;
    let camilla_gain = pipeline.find("- left_gain").unwrap();
    let camilla_delay = pipeline.find("- left_delay").unwrap();
    let camilla_eq = pipeline.find("- left_peq_0").unwrap();
    assert!(camilla_gain < camilla_delay && camilla_delay < camilla_eq);
}

#[test]
fn pipewire_rendered_controls_match_the_canonical_magnitude_response() {
    let output = make_test_output();
    let conf = export_pipewire(&output, 48_000.0).unwrap();
    let chain = &output.channels["left"];
    let canonical_filters = extract_eq_filters(&chain.plugins).unwrap();
    let canonical_biquads: Vec<_> = canonical_filters
        .iter()
        .map(|filter| {
            math_audio_iir_fir::Biquad::new(
                parse_biquad_filter_type(&filter.filter_type).unwrap(),
                filter.freq,
                48_000.0,
                filter.q,
                filter.gain_db,
            )
        })
        .collect();

    let left_node_lines: Vec<_> = conf
        .lines()
        .filter(|line| line.contains("ch0_left_plugin_"))
        .filter(|line| line.contains("type = builtin"))
        .collect();
    for frequency in [20.0, 80.0, 100.0, 500.0, 1000.0, 8000.0, 20_000.0] {
        let canonical_db = -2.5
            + canonical_biquads
                .iter()
                .map(|biquad| biquad.log_result(frequency))
                .sum::<f64>();
        let mut rendered_db = 0.0;
        for line in &left_node_lines {
            if line.contains("label = mixer") {
                rendered_db += 20.0 * control_value(line, "\"Gain 1\"").abs().log10();
            } else if let Some(filter_type) = pipewire_line_filter_type(line) {
                let gain = if line.contains("\"Gain\"") {
                    control_value(line, "\"Gain\"")
                } else {
                    0.0
                };
                let biquad = math_audio_iir_fir::Biquad::new(
                    filter_type,
                    control_value(line, "\"Freq\""),
                    48_000.0,
                    control_value(line, "\"Q\""),
                    gain,
                );
                rendered_db += biquad.log_result(frequency);
            }
        }
        assert!(
            (rendered_db - canonical_db).abs() < 1e-8,
            "{frequency} Hz: canonical {canonical_db} dB, PipeWire controls {rendered_db} dB"
        );
    }
}

fn control_value(line: &str, name: &str) -> f64 {
    line.split_once(&format!("{name} = "))
        .unwrap()
        .1
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

fn pipewire_line_filter_type(line: &str) -> Option<math_audio_iir_fir::BiquadFilterType> {
    let name = if line.contains("label = bq_peaking") {
        "peak"
    } else if line.contains("label = bq_lowshelf") {
        "lowshelf"
    } else if line.contains("label = bq_highshelf") {
        "highshelf"
    } else if line.contains("label = bq_lowpass") {
        "lowpass"
    } else if line.contains("label = bq_highpass") {
        "highpass"
    } else if line.contains("label = bq_notch") {
        "notch"
    } else if line.contains("label = bq_bandpass") {
        "bandpass"
    } else if line.contains("label = bq_allpass") {
        "allpass"
    } else {
        return None;
    };
    Some(parse_biquad_filter_type(name).unwrap())
}

#[test]
fn pipewire_represents_polarity_inversion_as_negative_linear_gain() {
    let mut output = make_test_output();
    output.channels.get_mut("left").unwrap().plugins[0].parameters["invert"] = json!(true);
    let conf = export_pipewire(&output, 48_000.0).unwrap();
    assert!(conf.contains("label = mixer"));
    assert!(conf.contains("\"Gain 1\" = -0.749894209332"));
}

#[test]
fn tool_contract_pipewire_accepts_every_native_biquad_and_convolver() {
    let temp = tempfile::tempdir().unwrap();
    let ir_path = temp.path().join("identity.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(&ir_path, spec).unwrap();
    writer.write_sample(1.0_f32).unwrap();
    writer.finalize().unwrap();

    let mut output = make_test_output();
    let left = output.channels.get_mut("left").unwrap();
    left.plugins = vec![
        PluginConfigWrapper {
            plugin_type: "gain".to_string(),
            parameters: json!({"gain_db": -3.0, "invert": true}),
        },
        PluginConfigWrapper {
            plugin_type: "eq".to_string(),
            parameters: json!({"filters": [
                {"filter_type": "peak", "freq": 100.0, "q": 0.7, "db_gain": 1.0},
                {"filter_type": "lowshelf", "freq": 120.0, "q": 0.7, "db_gain": 1.0},
                {"filter_type": "highshelf", "freq": 8000.0, "q": 0.7, "db_gain": -1.0},
                {"filter_type": "lowpass", "freq": 18000.0, "q": 0.7, "db_gain": 0.0},
                {"filter_type": "highpass", "freq": 20.0, "q": 0.7, "db_gain": 0.0},
                {"filter_type": "notch", "freq": 500.0, "q": 2.0, "db_gain": 0.0},
                {"filter_type": "bandpass", "freq": 1000.0, "q": 1.0, "db_gain": 0.0},
                {"filter_type": "allpass", "freq": 2000.0, "q": 0.7, "db_gain": 0.0}
            ]}),
        },
        PluginConfigWrapper {
            plugin_type: "delay".to_string(),
            parameters: json!({"delay_ms": 0.5}),
        },
        PluginConfigWrapper {
            plugin_type: "crossover".to_string(),
            parameters: json!({"type": "LR24", "output": "high", "frequency": 20.0}),
        },
        PluginConfigWrapper {
            plugin_type: "convolution".to_string(),
            parameters: json!({"ir_file": ir_path}),
        },
    ];

    let conf = export_pipewire(&output, 48_000.0).unwrap();
    for label in [
        "mixer",
        "bq_peaking",
        "bq_lowshelf",
        "bq_highshelf",
        "bq_lowpass",
        "bq_highpass",
        "bq_notch",
        "bq_bandpass",
        "bq_allpass",
        "delay",
        "convolver",
    ] {
        assert!(
            conf.contains(&format!("label = {label}")),
            "missing {label}"
        );
    }
    run_optional_export_validator("ROOMEQ_PIPEWIRE_VALIDATE_CMD", "conf", &conf);
}

fn canonical_serial_db(chain: &ChannelDspChain, frequency: f64, sample_rate: f64) -> f64 {
    extract_gain_db(&chain.plugins).unwrap()
        + extract_eq_filters(&chain.plugins)
            .unwrap()
            .iter()
            .map(|filter| {
                math_audio_iir_fir::Biquad::new(
                    parse_biquad_filter_type(&filter.filter_type).unwrap(),
                    filter.freq,
                    sample_rate,
                    filter.q,
                    filter.gain_db,
                )
                .log_result(frequency)
            })
            .sum::<f64>()
}

#[test]
fn easyeffects_export_reconstructs_the_canonical_response() {
    let output = make_systemwide_test_output();
    let preset: serde_json::Value = serde_json::from_str(
        &render_dsp_graph(&output, ExportFormat::EasyEffects, 48_000.0).unwrap(),
    )
    .unwrap();
    let eq = &preset["output"]["equalizer#0"];
    let gain = eq["input-gain"].as_f64().unwrap();
    let bands = eq["left"].as_object().unwrap();

    for frequency in [32.0, 100.0, 1000.0, 8000.0, 20_000.0] {
        let mut exported_db = gain;
        for band in bands.values() {
            let filter_type = match band["type"].as_str().unwrap() {
                "Bell" => "peak",
                "Lo-shelf" => "lowshelf",
                "Hi-shelf" => "highshelf",
                "Lo-pass" => "lowpass",
                "Hi-pass" => "highpass",
                "Notch" => "notch",
                "Bandpass" => "bandpass",
                "Allpass" => "allpass",
                other => panic!("unexpected EasyEffects filter type {other}"),
            };
            exported_db += math_audio_iir_fir::Biquad::new(
                parse_biquad_filter_type(filter_type).unwrap(),
                band["frequency"].as_f64().unwrap(),
                48_000.0,
                band["q"].as_f64().unwrap(),
                band["gain"].as_f64().unwrap(),
            )
            .log_result(frequency);
        }
        let canonical = canonical_serial_db(&output.channels["left"], frequency, 48_000.0);
        assert!((exported_db - canonical).abs() < 1e-10);
    }
}

#[test]
fn roon_export_reconstructs_the_canonical_response() {
    let output = make_test_output();
    let preset: serde_json::Value = serde_json::from_str(&export_roon(&output).unwrap()).unwrap();
    let left = &preset["channels"]["left"];
    for frequency in [32.0, 100.0, 1000.0, 8000.0, 20_000.0] {
        let mut exported_db = left["headroom_gain_db"].as_f64().unwrap();
        for band in left["parametric_eq"]["bands"].as_array().unwrap() {
            let filter_type = match band["type"].as_str().unwrap() {
                "Peak/Dip" => "peak",
                "Low Shelf" => "lowshelf",
                "High Shelf" => "highshelf",
                "Low Pass" => "lowpass",
                "High Pass" => "highpass",
                "Band Pass" => "bandpass",
                "Band Stop" => "notch",
                other => panic!("unexpected Roon filter type {other}"),
            };
            exported_db += math_audio_iir_fir::Biquad::new(
                parse_biquad_filter_type(filter_type).unwrap(),
                band["frequency"].as_f64().unwrap(),
                48_000.0,
                band["q"].as_f64().unwrap(),
                band["gain"].as_f64().unwrap(),
            )
            .log_result(frequency);
        }
        let canonical = canonical_serial_db(&output.channels["left"], frequency, 48_000.0);
        assert!((exported_db - canonical).abs() < 1e-10);
    }
    assert_eq!(left["delay_ms"], json!(1.5));
}

#[test]
fn wavelet_export_matches_canonical_values_at_its_band_centres() {
    let output = make_systemwide_test_output();
    let text = export_wavelet(&output, 48_000.0).unwrap();
    let line = text
        .lines()
        .find(|line| line.starts_with("GraphicEQ:"))
        .unwrap();
    for pair in line.trim_start_matches("GraphicEQ:").split(';') {
        let fields: Vec<_> = pair.split_whitespace().collect();
        let frequency: f64 = fields[0].parse().unwrap();
        let exported_db: f64 = fields[1].parse().unwrap();
        let canonical = canonical_serial_db(&output.channels["left"], frequency, 48_000.0);
        assert!(
            (exported_db - canonical).abs() <= 0.051,
            "{frequency} Hz: Wavelet {exported_db} dB, canonical {canonical} dB"
        );
    }
}

#[test]
fn equalizer_apo_export_reconstructs_the_canonical_response() {
    let output = make_test_output();
    let text = export_equalizer_apo(&output, 48_000.0).unwrap();
    let mut in_left = false;
    let mut gain = 0.0;
    let mut filters = Vec::new();
    for line in text.lines() {
        if line == "Channel: L" {
            in_left = true;
            continue;
        }
        if line.starts_with("Channel:") && in_left {
            break;
        }
        if !in_left {
            continue;
        }
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.first() == Some(&"Preamp:") {
            gain = fields[1].parse().unwrap();
        } else if fields.first() == Some(&"Filter") {
            let filter_type = match fields[3] {
                "PK" => "peak",
                "LSC" => "lowshelf",
                "HSC" => "highshelf",
                "LPQ" => "lowpass",
                "HPQ" => "highpass",
                "NO" => "notch",
                "BP" => "bandpass",
                "AP" => "allpass",
                other => panic!("unexpected APO filter type {other}"),
            };
            let fc = fields.iter().position(|field| *field == "Fc").unwrap();
            let frequency: f64 = fields[fc + 1].parse().unwrap();
            let q = if matches!(fields[3], "LSC" | "HSC") {
                assert_eq!(&fields[4..fc], &["12", "dB"]);
                assert!(!fields.contains(&"Q"));
                std::f64::consts::FRAC_1_SQRT_2
            } else {
                let index = fields.iter().position(|field| *field == "Q").unwrap();
                fields[index + 1].parse().unwrap()
            };
            let filter_gain = fields
                .iter()
                .position(|field| *field == "Gain")
                .map(|index| fields[index + 1].parse().unwrap())
                .unwrap_or(0.0);
            filters.push(math_audio_iir_fir::Biquad::new(
                parse_biquad_filter_type(filter_type).unwrap(),
                frequency,
                48_000.0,
                q,
                filter_gain,
            ));
        }
    }
    for frequency in [32.0, 100.0, 1000.0, 8000.0, 20_000.0] {
        let exported = gain
            + filters
                .iter()
                .map(|filter| filter.log_result(frequency))
                .sum::<f64>();
        let canonical = canonical_serial_db(&output.channels["left"], frequency, 48_000.0);
        assert!((exported - canonical).abs() < 1e-8);
    }
}

#[test]
fn pipewire_renders_routed_bass_management_graph() {
    let output = make_routed_bass_output();
    let capability = crate::export_formats::query_export_capability(&output, ExportFormat::PipeWire);
    assert!(
        capability.supported,
        "routed graph must be PipeWire-capable: {:?}",
        capability.reasons
    );

    let conf = export_pipewire(&output, 48_000.0).unwrap();
    assert!(conf.contains("# Routed bass-management graph export"));
    // Pre-route gain, route crossovers and delay are rendered nodes.
    assert!(conf.contains("pre_L_plugin_0_gain"), "{conf}");
    assert!(conf.contains("route_0_L_to_L_xo_0"), "{conf}");
    assert!(conf.contains("name = \"route_0_L_to_L_xo_0\"  label = bq_highpass"), "{conf}");
    assert!(conf.contains("route_1_L_to_LFE_xo_0"), "{conf}");
    assert!(conf.contains("name = \"route_1_L_to_LFE_xo_0\"  label = bq_lowpass"), "{conf}");
    assert!(conf.contains("route_1_L_to_LFE_delay"), "{conf}");
    // LFE sums both redirected routes through one mixer, with the
    // route gain (-6 dB) applied per input.
    assert!(conf.contains("name = \"sum_LFE\""), "{conf}");
    assert!(conf.contains("label = mixer"), "{conf}");
    assert!(conf.contains("\"Gain 1\" = 0.501187233627"), "{conf}");
    assert!(conf.contains("input = \"sum_LFE:In 1\""), "{conf}");
    assert!(conf.contains("input = \"sum_LFE:In 2\""), "{conf}");
    // Mains keep their own post chains and are not mixed.
    assert!(conf.contains("post_LFE_plugin_0_eq_0"), "{conf}");
    assert!(conf.contains("audio.channels = 3"), "{conf}");
    assert!(conf.contains("audio.position = [ \"FL\", \"FR\", \"LFE\" ]"), "{conf}");
    // Fan-out: the L pre chain feeds both the L high-pass route and
    // the LFE low-pass route.
    assert!(conf.contains("input = \"route_0_L_to_L_xo_0:In\""), "{conf}");
    assert!(conf.contains("input = \"route_1_L_to_LFE_xo_0:In\""), "{conf}");
}

#[test]
#[ignore = "manual: writes the routed PipeWire config to SOTF_PW_CONF_OUT for live validation"]
fn dump_routed_pipewire_conf() {
    let output = make_routed_bass_output();
    let conf = export_pipewire(&output, 48_000.0).unwrap();
    let path = std::env::var("SOTF_PW_CONF_OUT").expect("SOTF_PW_CONF_OUT");
    std::fs::write(&path, conf).unwrap();
}
