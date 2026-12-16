use super::*;
use crate::export_formats::roundtrip::encode_mono_f32_wav;
use roomeq_model::{DspGraph, Plugin};
use serde_json::json;

fn simple_peq_graph() -> DspGraph {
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
    graph
}

#[test]
fn export_dsp_chain_writes_camilladsp_and_apo_files() {
    let dir = tempfile::tempdir().unwrap();
    let graph = simple_peq_graph();

    let camilla = dir.path().join("camilla.yml");
    export_dsp_chain(&graph, ExportFormat::CamillaDsp, &camilla, 48_000.0).unwrap();
    let yaml = std::fs::read_to_string(&camilla).unwrap();
    assert!(yaml.contains("pipeline:"));

    let apo = dir.path().join("apo.txt");
    export_dsp_chain(&graph, ExportFormat::EqualizerApo, &apo, 48_000.0).unwrap();
    let txt = std::fs::read_to_string(&apo).unwrap();
    assert!(txt.contains("Filter  1:"));
}

#[test]
fn export_dsp_chain_with_resources_stages_and_publishes_convolution_sidecars() {
    let dir = tempfile::tempdir().unwrap();
    let wav = encode_mono_f32_wav(&[1.0, 0.0, 0.0, 0.0], 48_000);
    let mut graph = DspGraph::new("1.0");
    graph.add_channel(
        "left",
        vec![Plugin {
            kind: "convolution".to_string(),
            parameters: json!({ "ir_file": "left_fir.wav" }),
        }],
    );
    let resources = vec![ConvolutionResource {
        reference: "left_fir.wav".to_string(),
        bytes: wav.clone().into(),
    }];

    let out = dir.path().join("room.yml");
    export_dsp_chain_with_resources(&graph, ExportFormat::CamillaDsp, &out, 48_000.0, &resources)
        .unwrap();
    assert!(out.is_file());
    let sidecar = dir.path().join("left_fir.wav");
    assert_eq!(std::fs::read(&sidecar).unwrap(), wav);
}

#[test]
fn export_dsp_chain_with_convolution_sidecars_to_staging_and_publish() {
    let src = tempfile::tempdir().unwrap();
    let stage = tempfile::tempdir().unwrap();
    let dest = tempfile::tempdir().unwrap();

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

    let staged_out = stage.path().join("room.yml");
    let final_out = dest.path().join("room.yml");
    export_dsp_chain_with_convolution_sidecars_to_staging(
        &graph,
        ExportFormat::CamillaDsp,
        &staged_out,
        48_000.0,
        src.path(),
        &final_out,
    )
    .unwrap();
    assert!(!final_out.exists(), "staging must not touch destination");

    publish_staged_export_package_with(&staged_out, &final_out, || Ok(())).unwrap();
    assert!(final_out.is_file());
    assert_eq!(std::fs::read(dest.path().join("left_fir.wav")).unwrap(), wav);
}
