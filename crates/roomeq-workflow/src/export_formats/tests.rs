use super::roundtrip::{encode_mono_f32_wav, verify_biquad_json_roundtrip};
use super::{
    ConvolutionResource, ExportConfigAdviceCode, ExportFormat, build_export_package,
    canonical_dsp_identity, package_fingerprint, query_config_export_advice,
    query_export_capability_at_sample_rate, render_dsp_graph,
};
use roomeq_model::*;
use serde_json::json;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

fn sample_stereo_graph(include_delay: bool) -> DspGraph {
    let mut graph = DspGraph::new("1.0");
    for name in ["left", "right"] {
        let mut plugins = vec![
            Plugin {
                kind: "gain".to_string(),
                parameters: json!({ "gain_db": -2.5 }),
            },
            Plugin {
                kind: "eq".to_string(),
                parameters: json!({
                    "filters": [
                        { "filter_type": "peak", "freq": 80.0, "q": 2.4, "db_gain": -4.0 },
                        { "filter_type": "lowshelf", "freq": 120.0, "q": 0.707, "db_gain": 2.0 },
                        { "filter_type": "highshelf", "freq": 6000.0, "q": 0.707, "db_gain": -1.5 }
                    ]
                }),
            },
        ];
        if include_delay {
            plugins.push(Plugin {
                kind: "delay".to_string(),
                parameters: json!({ "delay_ms": 1.25 }),
            });
        }
        graph.add_channel(name, plugins);
    }
    graph
}

fn sample_convolution_graph() -> (DspGraph, Vec<ConvolutionResource>) {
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
        bytes: wav.into(),
    }];
    (graph, resources)
}

#[test]
fn all_eight_export_formats_render_valid_peq_output() {
    let stereo = sample_stereo_graph(false);
    let mut mono = DspGraph::new("1.0");
    mono.add_channel(
        "left",
        vec![Plugin {
            kind: "eq".to_string(),
            parameters: json!({
                "filters": [{ "filter_type": "peak", "freq": 80.0, "q": 2.4, "db_gain": -4.0 }]
            }),
        }],
    );
    let formats = [
        (ExportFormat::CamillaDsp, &stereo, "pipeline:"),
        (ExportFormat::EqualizerApo, &stereo, "Filter  1:"),
        (ExportFormat::EasyEffects, &stereo, "\"output\""),
        (ExportFormat::Wavelet, &stereo, "GraphicEQ:"),
        (ExportFormat::PipeWire, &stereo, "context.modules"),
        (ExportFormat::RoonDsp, &stereo, "\"parametric_eq\""),
        (ExportFormat::Rew, &mono, "Filter  1:"),
        (ExportFormat::BiquadCoefficients, &stereo, "\"channels\""),
    ];
    for (format, graph, needle) in formats {
        let rendered = render_dsp_graph(graph, format, 48_000.0)
            .unwrap_or_else(|e| panic!("format {format:?} failed: {e}"));
        assert!(
            rendered.contains(needle),
            "format {format:?} missing expected marker `{needle}`:\n{rendered}"
        );
    }
}

#[test]
fn delay_rendering_supported_for_camilla_apo_and_pipewire() {
    let graph = sample_stereo_graph(true);
    for format in [
        ExportFormat::CamillaDsp,
        ExportFormat::EqualizerApo,
        ExportFormat::PipeWire,
    ] {
        assert!(
            query_export_capability_at_sample_rate(&graph, format, 48_000.0).supported,
            "{format:?} should support delay"
        );
        let rendered = render_dsp_graph(&graph, format, 48_000.0).unwrap();
        assert!(!rendered.is_empty());
    }
    assert!(
        !query_export_capability_at_sample_rate(&graph, ExportFormat::Rew, 48_000.0).supported,
        "REW should not silently drop delay"
    );
}

#[test]
fn build_export_package_bundles_convolution_sidecars_and_roon_archive() {
    let (graph, resources) = sample_convolution_graph();
    let empty_occupied = BTreeSet::new();
    let empty_reusable = HashMap::new();

    for (format, main_name, expected_members) in [
        (ExportFormat::CamillaDsp, "camilla.yml", 2usize),
        (ExportFormat::EqualizerApo, "apo.txt", 2),
        (ExportFormat::PipeWire, "pipewire.conf", 2),
        (ExportFormat::RoonDsp, "roon.json", 2),
    ] {
        let pkg = build_export_package(
            &graph,
            format,
            Path::new(main_name),
            48_000.0,
            &resources,
            &empty_occupied,
            &empty_reusable,
        )
        .unwrap_or_else(|e| panic!("package {format:?} failed: {e}"));
        assert_eq!(pkg.members.len(), expected_members);
        assert!(!package_fingerprint(&pkg).is_empty());
    }

    // Missing convolution resource must fail instead of emitting broken paths.
    assert!(
        build_export_package(
            &graph,
            ExportFormat::CamillaDsp,
            Path::new("camilla.yml"),
            48_000.0,
            &[],
            &empty_occupied,
            &empty_reusable,
        )
        .is_err()
    );
}

#[test]
fn canonical_dsp_identity_is_deterministic_and_sensitive_to_parameters() {
    let graph = sample_stereo_graph(true);
    let a = canonical_dsp_identity(&graph, 48_000.0, &[]).unwrap();
    let b = canonical_dsp_identity(&graph, 48_000.0, &[]).unwrap();
    assert_eq!(a.dsp_identity, b.dsp_identity);

    let at_96k = canonical_dsp_identity(&graph, 96_000.0, &[]).unwrap();
    assert_ne!(a.dsp_identity, at_96k.dsp_identity);
}

#[test]
fn biquad_json_roundtrip_verifies_peq_graph() {
    let graph = sample_stereo_graph(false);
    let report = verify_biquad_json_roundtrip(&graph, 48_000.0, 1e-6).unwrap();
    assert!(report.max_abs_coefficient_error <= 1e-6);
}

#[test]
fn config_advice_reports_final_graph_and_limiter_constraints() {
    let mut config = RoomConfig::default();
    let codes = |c: &RoomConfig, fmt| {
        query_config_export_advice(c, fmt)
            .into_iter()
            .map(|a| a.code)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        codes(&config, ExportFormat::CamillaDsp),
        vec![ExportConfigAdviceCode::FinalGraphRequired]
    );
    config.optimizer.finalization.subwoofer_limiter = true;
    assert!(
        codes(&config, ExportFormat::CamillaDsp)
            .contains(&ExportConfigAdviceCode::MandatoryRuntimeLimiter)
    );
}
