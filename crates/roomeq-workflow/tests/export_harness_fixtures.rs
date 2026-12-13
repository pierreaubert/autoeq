#![recursion_limit = "256"]
//! Backend-harness fixture supplier for root/QA (plan task X2 handoff).
//!
//! Builds a deterministic matrix of export packages (serial IIR, hybrid
//! IIR+FIR, routed shared-bass) and writes them plus a `manifest.json`
//! integrity index to the directory in `ROOMEQ_EXPORT_FIXTURE_DIR` (or a
//! temporary directory when unset; the in-memory assertions always run).
//! The required CamillaDSP contract replays the hybrid package alongside the
//! matching serial reference and compares both channels sample by sample.

use roomeq_model::DspGraph;
use roomeq_workflow::export_formats::{
    ConvolutionResource, ExportFormat, build_export_package, canonical_dsp_identity,
    package_fingerprint, render_dsp_graph,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

#[path = "export_harness_fixtures/pipewire.rs"]
mod pipewire;
#[path = "export_harness_fixtures/rew.rs"]
mod rew;

fn fixture_dir() -> (PathBuf, Option<tempfile::TempDir>) {
    if let Ok(dir) = std::env::var("ROOMEQ_EXPORT_FIXTURE_DIR") {
        let path = PathBuf::from(dir);
        std::fs::create_dir_all(&path).unwrap();
        (path, None)
    } else {
        let temp = tempfile::tempdir().unwrap();
        (temp.path().to_path_buf(), Some(temp))
    }
}

fn serial_filter_graph(filters: &[Value], gain: f64) -> DspGraph {
    serde_json::from_value(json!({
        "version": "1.3.0",
        "channels": {"left": {"channel": "left", "plugins": [
            {"plugin_type": "gain", "parameters": {"gain_db": gain}},
            {"plugin_type": "eq", "parameters": {"filters": filters}}
        ]}}
    }))
    .unwrap()
}

fn stereo_filter_graph(left: (&str, &[Value], f64), right: (&str, &[Value], f64)) -> DspGraph {
    let mut graph = serial_filter_graph(&[], 0.0);
    graph.channels.clear();
    for (name, filters, gain) in [right, left] {
        let mut channel = serial_filter_graph(filters, gain)
            .channels
            .remove("left")
            .unwrap();
        channel.channel = name.into();
        graph.channels.insert(name.into(), channel);
    }
    graph
}

fn serial_filter_cases() -> Vec<(&'static str, DspGraph)> {
    let mut cases = Vec::new();
    let mut combined = Vec::new();
    for (id, kind, freq, gain, q) in [
        ("peak", "peak", 1000.0, 6.0, 2.0),
        ("low-shelf", "lowshelf", 240.0, 8.0, 0.35),
        ("high-shelf", "highshelf", 4500.0, -9.0, 1.7),
        ("low-shelf-other-q", "lowshelf", 240.0, 8.0, 1.7),
        ("high-shelf-other-q", "highshelf", 4500.0, -9.0, 0.35),
        ("low-shelf-cut", "lowshelf", 240.0, -8.0, 0.35),
        ("high-shelf-boost", "highshelf", 4500.0, 9.0, 1.7),
        ("low-pass", "lowpass", 1800.0, 0.0, 1.4),
        ("high-pass", "highpass", 160.0, 0.0, 0.9),
        ("variable-high-pass", "highpassvariableq", 160.0, 0.0, 1.2),
        ("notch", "notch", 830.0, 0.0, 1.2),
        ("all-pass", "allpass", 320.0, 0.0, 0.8),
    ] {
        let filter = json!({"filter_type": kind, "freq": freq, "db_gain": gain, "q": q});
        if matches!(id, "peak" | "low-shelf" | "high-shelf") {
            combined.push(filter.clone());
        }
        cases.push((id, serial_filter_graph(&[filter], 0.0)));
    }
    cases.push((
        "three-filters-and-preamp",
        serial_filter_graph(&combined, -3.5),
    ));
    cases
}

fn two_tap_wav(frames: usize) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
        for frame in 0..frames {
            writer
                .write_sample(match frame {
                    3 => 0.5_f32,
                    11 => -0.25,
                    _ => 0.0,
                })
                .unwrap();
        }
        writer.finalize().unwrap();
    }
    cursor.into_inner()
}

#[test]
fn emit_easyeffects_playback_presets() {
    let (dir, _temp) = fixture_dir();
    let rate = 48_000.0;
    let mut cases = serial_filter_cases();
    let bandpass = json!({"filter_type":"bandpass", "freq":750.0, "db_gain":8.0, "q":1.6});
    let neutral = json!({"filter_type":"peak", "freq":1000.0, "db_gain":0.0, "q":1.0});
    let mut full = vec![neutral; 31];
    full.push(json!({"filter_type":"peak", "freq":1000.0, "db_gain":-9.0, "q":1.4}));
    cases.extend([
        ("band-pass", serial_filter_graph(&[bandpass], 0.0)),
        ("identity", serial_filter_graph(&[], 0.0)),
        ("gain-only", serial_filter_graph(&[], -6.0)),
        ("last-slot", serial_filter_graph(&full, 2.0)),
    ]);
    for (_, graph) in &mut cases {
        let mut right = graph.channels["left"].clone();
        right.channel = "right".into();
        graph.channels.insert("right".into(), right);
    }
    let low = json!({"filter_type":"lowshelf", "freq":240.0, "db_gain":8.0, "q":1.0});
    let peak = json!({"filter_type":"peak", "freq":1000.0, "db_gain":-9.0, "q":1.4});
    let high = json!({"filter_type":"highshelf", "freq":4500.0, "db_gain":-6.0, "q":1.0});
    cases.extend([
        (
            "split-banks",
            stereo_filter_graph(("left", &[low, high], 0.0), ("right", &[peak], 0.0)),
        ),
        (
            "split-left-empty",
            stereo_filter_graph(("L", &[], -6.0), ("right", &full, 3.0)),
        ),
        (
            "split-right-empty",
            stereo_filter_graph(("left", &full, 3.0), ("R", &[], -6.0)),
        ),
        (
            "split-trims",
            stereo_filter_graph(("left", &[], 3.0), ("right", &[], -6.0)),
        ),
        (
            "split-small-trim",
            stereo_filter_graph(("L", &[], -0.005), ("R", &[], 0.005)),
        ),
        // Processing fields from a public CLI solve of tests/data/roomeq/test_config_stereo.json.
        (
            "dense-stereo-solve",
            serde_json::from_str(include_str!(
                "export_harness_fixtures/easyeffects_dense_stereo.json"
            ))
            .unwrap(),
        ),
        // Both frozen fem_medium_multiseat_20 runs delivered this gain-only fallback.
        (
            "fem-multiseat-fallback",
            serde_json::from_str(include_str!(
                "export_harness_fixtures/easyeffects_fem_fallback.json"
            ))
            .unwrap(),
        ),
    ]);
    let mut presets = Vec::new();
    for (id, graph) in cases {
        let preset = render_dsp_graph(&graph, ExportFormat::EasyEffects, rate).unwrap();
        let reference = render_dsp_graph(&graph, ExportFormat::BiquadCoefficients, rate).unwrap();
        presets.push(json!({
            "id": id, "preset": preset,
            "reference": serde_json::from_str::<Value>(&reference).unwrap(),
        }));
    }
    let mut limiter = serial_filter_graph(&[], 0.0);
    limiter
        .global_plugins
        .push(autoeq_core::runtime_limiter::plugin(0.0));
    let mut refusals = BTreeMap::new();
    for (id, graph, reason) in [
        ("routed", routed_graph(), "routed"),
        ("limiter", limiter, "mandatory runtime"),
        (
            "delay",
            serial_graph(),
            "For fractional timing, check CamillaDSP",
        ),
        (
            "ambiguous",
            stereo_filter_graph(("left", &[], 0.0), ("L", &[], 4.0)),
            "exactly one left",
        ),
        (
            "multichannel",
            {
                let mut graph = stereo_filter_graph(("left", &[], -3.0), ("right", &[], -2.0));
                let mut center = graph.channels["left"].clone();
                center.channel = "center".into();
                graph.channels.insert("center".into(), center);
                graph
            },
            "exactly one left",
        ),
        (
            "trim-out-of-range",
            stereo_filter_graph(("left", &[], 0.0), ("right", &[], 60.0)),
            "input gain",
        ),
    ] {
        assert!(
            roomeq_workflow::export_formats::external_export_supported(
                &graph,
                ExportFormat::EasyEffects
            )
            .unwrap_err()
            .to_string()
            .contains(reason)
        );
        let refusal = render_dsp_graph(&graph, ExportFormat::EasyEffects, rate)
            .unwrap_err()
            .to_string();
        assert!(refusal.contains(reason), "{id}: {refusal}");
        refusals.insert(id, refusal);
    }
    let fixture = json!({"presets":presets, "refusals":refusals});
    std::fs::write(
        dir.join("easyeffects.json"),
        serde_json::to_vec_pretty(&fixture).unwrap(),
    )
    .unwrap();
}

fn serial_graph() -> roomeq_model::DspGraph {
    serde_json::from_value(json!({
        "version": "1.3.0",
        "channels": {
            "left": {"channel": "left", "plugins": [
                {"plugin_type": "gain", "parameters": {"gain_db": -2.5}},
                {"plugin_type": "delay", "parameters": {"delay_ms": 1.5}},
                {"plugin_type": "eq", "parameters": {"filters": [
                    {"filter_type": "peak", "freq": 100.0, "q": 2.0, "db_gain": -5.0},
                    {"filter_type": "peak", "freq": 1000.0, "q": 1.5, "db_gain": 3.0},
                ]}},
            ]},
            "right": {"channel": "right", "plugins": [
                {"plugin_type": "gain", "parameters": {"gain_db": -1.0}},
                {"plugin_type": "eq", "parameters": {"filters": [
                    {"filter_type": "peak", "freq": 200.0, "q": 1.0, "db_gain": -3.0},
                ]}},
            ]},
        },
    }))
    .unwrap()
}

fn hybrid_graph() -> (roomeq_model::DspGraph, Vec<ConvolutionResource>) {
    let mut graph = serial_graph();
    graph.channels.get_mut("left").unwrap().plugins.push(
        serde_json::from_value(json!({
            "plugin_type": "convolution", "parameters": {"ir_file": "left.wav"}
        }))
        .unwrap(),
    );
    let resource = ConvolutionResource {
        reference: "left.wav".into(),
        bytes: two_tap_wav(256).into(),
    };
    let sha = resource.sha256();
    graph.metadata = Some(
        serde_json::from_value(json!({
            "pre_score": 5.0, "post_score": 2.0, "algorithm": "fixture",
            "iterations": 1, "timestamp": "2026-09-21T00:00:00Z",
            "final_convolution_sha256": {"left.wav": sha},
        }))
        .unwrap(),
    );
    (graph, vec![resource])
}

fn routed_graph() -> roomeq_model::DspGraph {
    let route = |source: &str,
                 source_index: usize,
                 destination: &str,
                 destination_index: usize,
                 kind: &str,
                 high: Option<f64>,
                 low: Option<f64>| {
        json!({
            "group_id": "lcr", "source_channel": source, "source_index": source_index,
            "destination": destination, "destination_index": destination_index,
            "pre_chain_channel": source, "post_chain_channel": destination,
            "route_kind": kind, "crossover_type": "LR24",
            "high_pass_hz": high, "low_pass_hz": low,
            "gain_db": -6.020_599_913, "gain_linear": 0.5, "matrix_gain": 0.5,
            "delay_ms": 2.5, "polarity_inverted": false,
        })
    };
    serde_json::from_value(json!({
        "version": "1.3.0",
        "channels": {
            "L": {"channel": "L", "plugins": [
                {"plugin_type": "gain", "parameters": {"gain_db": -0.5, "room_eq_stage": "pre_route"}},
                {"plugin_type": "eq", "parameters": {
                    "room_eq_stage": "post_route",
                    "filters": [{"filter_type": "peak", "freq": 1000.0, "q": 1.0, "db_gain": -1.0}]}},
            ]},
            "R": {"channel": "R", "plugins": [
                {"plugin_type": "gain", "parameters": {"gain_db": -0.5, "room_eq_stage": "pre_route"}},
                {"plugin_type": "eq", "parameters": {
                    "room_eq_stage": "post_route",
                    "filters": [{"filter_type": "peak", "freq": 1000.0, "q": 1.0, "db_gain": -1.0}]}},
            ]},
            "LFE": {"channel": "LFE", "plugins": [
                {"plugin_type": "eq", "parameters": {
                    "room_eq_stage": "post_route",
                    "filters": [{"filter_type": "peak", "freq": 50.0, "q": 1.0, "db_gain": -2.0}]}},
            ]},
        },
        "metadata": {
            "pre_score": 5.0, "post_score": 2.0, "algorithm": "fixture",
            "iterations": 1, "timestamp": "2026-09-21T00:00:00Z",
            "bass_management": {
                "routing_title": "Home-Cinema Bass Management Routing",
                "enabled": true, "crossover_type": "LR24",
                "redirected_bass_enabled": true, "sub_trim_db": 0.0,
                "max_sub_boost_db": 6.0, "headroom_margin_db": 6.0,
                "gain_limited": false, "physical_sub_outputs": ["LFE"],
                "redirected_bass_channel_count": 2,
                "lfe_headroom_required_db": 16.0,
                "signal_flow": [], "signal_flow_advisories": [],
                "advisory": "fixture",
                "routing_graph": {
                    "physical_sub_outputs": ["LFE"],
                    "input_channels": ["L", "R", "LFE"],
                    "output_channels": ["L", "R", "LFE"],
                    "routes": [
                        {"group_id": "lcr", "source_channel": "L", "source_index": 0,
                         "destination": "L", "destination_index": 0,
                         "pre_chain_channel": "L", "post_chain_channel": "L",
                         "route_kind": "main_highpass_to_self", "crossover_type": "LR24",
                         "high_pass_hz": 80.0, "low_pass_hz": None::<f64>,
                         "gain_db": 0.0, "gain_linear": 1.0, "matrix_gain": 1.0,
                         "delay_ms": 1.25, "polarity_inverted": false},
                        route("L", 0, "LFE", 2, "redirected_bass_lowpass_to_sub", None, Some(80.0)),
                        {"group_id": "lcr", "source_channel": "R", "source_index": 1,
                         "destination": "R", "destination_index": 1,
                         "pre_chain_channel": "R", "post_chain_channel": "R",
                         "route_kind": "main_highpass_to_self", "crossover_type": "LR24",
                         "high_pass_hz": 80.0, "low_pass_hz": None::<f64>,
                         "gain_db": 0.0, "gain_linear": 1.0, "matrix_gain": 1.0,
                         "delay_ms": 1.25, "polarity_inverted": false},
                        route("R", 1, "LFE", 2, "redirected_bass_lowpass_to_sub", None, Some(80.0)),
                    ],
                    "advisories": ["fixture"],
                },
            },
        },
    })).unwrap()
}

#[test]
fn emit_backend_harness_fixtures() {
    let (dir, _temp) = fixture_dir();
    emit_fixtures(&dir);
}

fn emit_fixtures(dir: &Path) {
    let mut manifest: BTreeMap<String, serde_json::Value> = BTreeMap::new();

    // Serial IIR: coefficient artifact plus CamillaDSP at all three rates.
    let serial = serial_graph();
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        let name = format!("serial_iir_{}.json", rate as u32);
        let artifact = render_dsp_graph(&serial, ExportFormat::BiquadCoefficients, rate).unwrap();
        let identity = canonical_dsp_identity(&serial, rate, &[]).unwrap();
        std::fs::write(dir.join(&name), &artifact).unwrap();
        manifest.insert(
            name,
            json!({
                "kind": "serial_iir", "sample_rate_hz": rate,
                "dsp_identity_version": identity.version,
                "dsp_identity": identity.dsp_identity,
            }),
        );
        let name = format!("serial_iir_{}.yaml", rate as u32);
        let artifact = render_dsp_graph(&serial, ExportFormat::CamillaDsp, rate).unwrap();
        std::fs::write(dir.join(&name), &artifact).unwrap();
        manifest.insert(
            name,
            json!({
                "kind": "serial_iir_camilladsp", "sample_rate_hz": rate,
                "dsp_identity_version": identity.version,
                "dsp_identity": identity.dsp_identity,
            }),
        );
    }

    // Hybrid IIR+FIR evidence-bound package at 48 kHz.
    let (hybrid, resources) = hybrid_graph();
    let package = build_export_package(
        &hybrid,
        ExportFormat::CamillaDsp,
        Path::new("hybrid.yaml"),
        48_000.0,
        &resources,
        &BTreeSet::new(),
        &HashMap::new(),
    )
    .unwrap();
    package.validate_integrity().unwrap();
    let identity = canonical_dsp_identity(&hybrid, 48_000.0, &resources).unwrap();
    let fingerprint = package_fingerprint(&package);
    assert_ne!(identity.dsp_identity, fingerprint);
    for member in &package.members {
        let name = format!("hybrid/{}", member.relative_path.display());
        std::fs::create_dir_all(dir.join(&name).parent().unwrap()).unwrap();
        std::fs::write(dir.join(&name), member.bytes.as_ref()).unwrap();
        manifest.insert(
            name,
            json!({
                "kind": "hybrid_package_member",
                "sha256": member.sha256,
                "dsp_identity_version": identity.version,
                "dsp_identity": identity.dsp_identity,
                "package_fingerprint": fingerprint,
            }),
        );
    }

    // Routed shared-bass CamillaDSP at 48 kHz.
    let routed = routed_graph();
    let yaml = render_dsp_graph(&routed, ExportFormat::CamillaDsp, 48_000.0).unwrap();
    let identity = canonical_dsp_identity(&routed, 48_000.0, &[]).unwrap();
    std::fs::write(dir.join("routed_shared_bass_48000.yaml"), &yaml).unwrap();
    manifest.insert(
        "routed_shared_bass_48000.yaml".to_string(),
        json!({
            "kind": "routed_shared_bass", "sample_rate_hz": 48_000.0,
            "dsp_identity_version": identity.version,
            "dsp_identity": identity.dsp_identity,
        }),
    );

    let manifest_path = dir.join("manifest.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    let back: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    assert_eq!(back.len(), 9, "fixture count changed: {back:?}");
    for (name, entry) in &back {
        assert!(dir.join(name).exists(), "missing fixture file {name}");
        assert!(
            entry.get("dsp_identity").is_some()
                && entry["dsp_identity_version"]
                    == u32::from(roomeq_model::DspIdentityVersion::CURRENT),
            "missing DSP identity for {name}"
        );
    }
}

#[test]
#[ignore = "requires ROOMEQ_CAMILLADSP_BIN"]
fn tool_contract_camilladsp_hybrid_package() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    emit_fixtures(root);
    let mut input = vec![0_i32; 8192 * 2];
    input[256] = 1 << 27;
    input[257] = 1 << 26;
    let pcm = root.join("input.pcm");
    std::fs::write(
        &pcm,
        input
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let replay = |config: &str| {
        let config = root.join(config);
        let result = std::process::Command::new(std::env::var("ROOMEQ_CAMILLADSP_BIN").unwrap())
            .current_dir(config.parent().unwrap())
            .arg(config.file_name().unwrap())
            .stdin(std::fs::File::open(&pcm).unwrap())
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(result.stdout.len(), input.len() * 4);
        result
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f64::from(i32::from_le_bytes(*bytes)))
            .collect::<Vec<_>>()
    };
    let serial = replay("serial_iir_48000.yaml");
    for channel in 0..2 {
        assert!(
            serial[channel..].iter().step_by(2).any(|s| s.abs() > 1e6),
            "silent serial reference on channel {channel}"
        );
    }
    let hybrid = replay("hybrid/hybrid.yaml");
    for frame in 0..8192_usize {
        let left = |lag| frame.checked_sub(lag).map_or(0.0, |i| serial[2 * i]);
        let expected = 0.5 * left(3) - 0.25 * left(11);
        assert!(
            (hybrid[2 * frame] - expected).abs() <= 8.0,
            "left frame {frame}"
        );
        assert!(
            (hybrid[2 * frame + 1] - serial[2 * frame + 1]).abs() <= 2.0,
            "right frame {frame}"
        );
    }
}
