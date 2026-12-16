use super::consts::ARTIFACT_BUNDLE_MANIFEST_FILENAME;
use super::helpers::assets_dir_for;
use super::load::{load_output_bundle, load_output_bundle_frozen};
use super::publish::publish_output_bundle_from;
use super::save::{save_output_bundle, save_output_bundle_with_resources};
use crate::export_formats::roundtrip::encode_mono_f32_wav;
use roomeq_model::{CurveData, DspGraph, IrWaveform, Plugin};
use serde_json::json;

fn sample_graph_with_curves() -> DspGraph {
    let mut graph = DspGraph::new("1.0");
    graph.add_channel(
        "left",
        vec![Plugin {
            kind: "eq".to_string(),
            parameters: json!({
                "filters": [{ "filter_type": "peak", "freq": 100.0, "q": 2.0, "db_gain": -3.0 }]
            }),
        }],
    );
    let chain = graph.channels.get_mut("left").unwrap();
    chain.initial_curve = Some(CurveData {
        freq: vec![50.0, 100.0, 200.0],
        spl: vec![75.0, 78.0, 74.0],
        phase: None,
        norm_range: None,
        noise_floor_db: None,
        coherence: None,
    });
    chain.final_curve = Some(CurveData {
        freq: vec![50.0, 100.0, 200.0],
        spl: vec![75.0, 75.0, 74.0],
        phase: None,
        norm_range: None,
        noise_floor_db: None,
        coherence: None,
    });
    chain.pre_ir = Some(IrWaveform {
        time_ms: vec![0.0, 0.5, 1.0],
        amplitude: vec![1.0, 0.2, 0.0],
    });
    graph
}

#[test]
fn save_and_load_output_bundle_roundtrips_curves_and_ir() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dsp.json");
    let mut graph = sample_graph_with_curves();

    save_output_bundle(&mut graph, &path).unwrap();
    assert!(path.is_file());
    assert!(assets_dir_for(&path).join(ARTIFACT_BUNDLE_MANIFEST_FILENAME).is_file());

    let loaded = load_output_bundle(&path).unwrap();
    let chain = loaded.channels.get("left").unwrap();
    assert_eq!(chain.initial_curve.as_ref().unwrap().spl, vec![75.0, 78.0, 74.0]);
    assert_eq!(chain.final_curve.as_ref().unwrap().spl, vec![75.0, 75.0, 74.0]);
    assert_eq!(chain.pre_ir.as_ref().unwrap().amplitude, vec![1.0, 0.2, 0.0]);
}

#[test]
fn load_output_bundle_frozen_rejects_tampered_manifest_member() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dsp.json");
    let mut graph = sample_graph_with_curves();
    save_output_bundle(&mut graph, &path).unwrap();

    let frozen = load_output_bundle_frozen(&path).unwrap();
    assert!(frozen.dsp_sha256(48_000.0).is_ok());

    let assets = assets_dir_for(&path);
    let mut tampered = false;
    for entry in std::fs::read_dir(&assets).unwrap().flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("csv") {
            std::fs::write(&p, b"freq,spl\n100,999\n").unwrap();
            tampered = true;
            break;
        }
    }
    assert!(tampered, "expected at least one CSV sidecar in assets");
    assert!(load_output_bundle_frozen(&path).is_err());
}

#[test]
fn publish_output_bundle_from_copies_bundle_and_convolution_resources() {
    let src = tempfile::tempdir().unwrap();
    let stage = tempfile::tempdir().unwrap();
    let dest = tempfile::tempdir().unwrap();
    let staged_path = stage.path().join("dsp.json");
    let published_path = dest.path().join("dsp.json");

    let wav = encode_mono_f32_wav(&[1.0, 0.0, 0.0, 0.0], 48_000);
    std::fs::write(src.path().join("left_fir.wav"), &wav).unwrap();

    let mut graph = DspGraph::new("1.0");
    graph.add_channel(
        "left",
        vec![Plugin {
            kind: "convolution".to_string(),
            parameters: json!({ "ir_file": "left_fir.wav" }),
        }],
    );
    let mut meta = roomeq_model::OptimizationMetadata::default();
    let mut conv_hashes = std::collections::BTreeMap::new();
    conv_hashes.insert(
        "left_fir.wav".to_string(),
        Some(crate::artifacts::sha256_hex(&wav)),
    );
    meta.final_convolution_sha256 = Some(conv_hashes);
    graph.metadata = Some(meta);
    save_output_bundle_with_resources(&mut graph, &staged_path, src.path()).unwrap();

    publish_output_bundle_from(&staged_path, &published_path).unwrap();
    let frozen = load_output_bundle_frozen(&published_path).unwrap();
    assert!(frozen.dsp_sha256(48_000.0).is_ok());
}
