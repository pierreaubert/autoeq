//! Export separate channels so the receiver can recover each filter's signed impulse.

// Rust guideline compliant 2026-10-09
use roomeq_workflow::export_formats::{ExportFormat, render_dsp_graph};
use roomeq_model::DspGraph;
use serde_json::{Map, Value, json};
use std::path::Path;

fn emit_routed(directory: &Path, crossover: &str, frequency: f64, q_values: &[f64]) {
    let rate = 48_000.0;
    let mut graph = super::routed_graph();
    let shelf = |kind, freq, db_gain, q| {
        json!({
            "filter_type": kind, "freq": freq, "db_gain": db_gain, "q": q
        })
    };
    let pre = shelf("lowshelf", 240.0, 8.0, 0.35);
    let post = shelf("highshelf", 157.534, -7.368, 1.7);
    for (channel, stage, filters) in [
        ("L", "pre_route", vec![pre.clone()]),
        ("R", "", vec![]),
        ("LFE", "post_route", vec![post.clone()]),
    ] {
        let plugins = &mut graph.channels.get_mut(channel).unwrap().plugins;
        plugins.clear();
        if !filters.is_empty() {
            plugins.push(
                serde_json::from_value(json!({"plugin_type": "eq",
                "parameters": {"room_eq_stage": stage, "filters": filters}}))
                .unwrap(),
            );
        }
    }
    let bass = graph
        .metadata
        .as_mut()
        .unwrap()
        .bass_management
        .as_mut()
        .unwrap();
    bass.crossover_type = crossover.into();
    let routes = bass.routing_graph.as_mut().unwrap();
    routes.input_channels = vec!["L".into(), "R".into()];
    for route in &mut routes.routes {
        route.crossover_type = crossover.into();
        route.delay_ms = 0.0;
        route.high_pass_hz = (route.destination == "L").then_some(frequency);
        route.low_pass_hz = (route.destination == "LFE").then_some(frequency);
        let gain: f64 = match (route.source_channel.as_str(), route.destination.as_str()) {
            ("L", "LFE") => 0.5,
            ("R", "LFE") => 0.25,
            _ => 1.0,
        };
        route.gain_db = 20.0 * gain.log10();
        route.gain_linear = gain;
        route.matrix_gain = gain;
    }
    let preset = render_dsp_graph(&graph, ExportFormat::PipeWire, rate).unwrap();
    std::fs::write(directory.join(format!("routed-{crossover}.conf")), preset).unwrap();

    // Independent serial references for the three filtered logical-input/output paths.
    let mut channels = Map::new();
    for (name, highpass, left) in [
        ("left_main", true, true),
        ("left_sub", false, true),
        ("right_sub", false, false),
    ] {
        let mut filters = Vec::new();
        if left {
            filters.push(pre.clone());
        }
        for &q in q_values {
            filters.push(shelf(
                if highpass { "highpass" } else { "lowpass" },
                frequency,
                0.0,
                q,
            ));
        }
        if !highpass {
            filters.push(post.clone());
        }
        channels.insert(
            name.into(),
            json!({"channel": name, "plugins": [
            {"plugin_type": "eq", "parameters": {"filters": filters}}]}),
        );
    }
    let reference = serde_json::from_value(json!({"channels": channels})).unwrap();
    let native = render_dsp_graph(&reference, ExportFormat::BiquadCoefficients, rate).unwrap();
    std::fs::write(directory.join(format!("routed-{crossover}.json")), native).unwrap();
}

#[test]
fn emit_pipewire_filter_playback() {
    let (directory, _temp) = super::fixture_dir();
    let shelves = [
        ("lowshelf", 240.0, 8.0, 0.35),
        ("lowshelf", 240.0, -8.0, 1.7),
        ("highshelf", 4500.0, 9.0, 0.35),
        ("highshelf", 4500.0, -9.0, 1.7),
        ("lowshelf", 149.274912, -7.36714, 0.71),
        ("highshelf", 5104.52318, 7.1459, 0.71),
        ("peak", 1302.61237, -4.93815, 1.6972),
    ];
    let passes = [
        ("lowpass", 1840.523, 0.0, 0.42),
        ("lowpass", 1840.523, 0.0, 1.4),
        ("highpass", 160.0, 0.0, std::f64::consts::FRAC_1_SQRT_2),
        ("highpassvariableq", 325.43, 0.0, 1.2),
        ("bandpass", 1000.0, 0.0, 1.6),
        ("notch", 1000.0, 0.0, 1.6),
        ("allpass", 320.0, 0.0, 0.8),
    ];
    for (name, filters) in [("shelves", shelves), ("passes", passes)] {
        let mut channels = Map::new();
        channels.insert("AUX0".into(), json!({"channel": "AUX0", "plugins": []}));
        for (index, (kind, hz, gain, q)) in filters.into_iter().enumerate() {
            let position = format!("AUX{}", index + 1);
            channels.insert(
                position.clone(),
                json!({
                    "channel": position, "plugins": [{"plugin_type": "eq", "parameters": {
                        "filters": [{"filter_type": kind, "freq": hz, "db_gain": gain, "q": q}]
                    }}]
                }),
            );
        }
        let graph: DspGraph = serde_json::from_value(json!({"channels": channels})).unwrap();
        for rate in [44_100, 48_000, 96_000] {
            let preset = render_dsp_graph(&graph, ExportFormat::PipeWire, f64::from(rate)).unwrap();
            let native =
                render_dsp_graph(&graph, ExportFormat::BiquadCoefficients, f64::from(rate))
                    .unwrap();
            let check: Value = serde_json::from_str(&native).unwrap();
            assert_eq!(check["channels"].as_array().unwrap().len(), 8);
            assert!(
                check["channels"][0]["sections"]
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
            std::fs::write(directory.join(format!("{name}-{rate}.conf")), preset).unwrap();
            std::fs::write(directory.join(format!("{name}-{rate}.json")), native).unwrap();
        }
    }
    emit_routed(
        &directory,
        "LR24",
        80.375,
        &[std::f64::consts::FRAC_1_SQRT_2; 2],
    );
    emit_routed(
        &directory,
        "LR48",
        120.875,
        &[
            0.541196100146,
            1.306562964876,
            0.541196100146,
            1.306562964876,
        ],
    );
}
