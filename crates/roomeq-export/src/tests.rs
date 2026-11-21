use super::channel::{equalizer_apo_channel_name, sorted_channels};
use super::export_camilladsp;
use super::export_easyeffects;
use super::export_equalizer_apo;
use super::export_format::ExportFormat;
use super::extract::extract_delay_ms;
use super::extract::extract_eq_filters;
use super::extract::extract_gain_db;
use super::misc::apo_filter_type;
use super::misc::camilladsp_filter_type;
use super::misc::easyeffects_filter_type;
use super::misc::parse_biquad_filter_type;
use super::misc::roon_filter_type;
use super::pipewire::pipewire_filter_label;
use math_audio_iir_fir::BiquadFilterType;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use roomeq_model::*;
use serde_json::json;

mod conformance;
mod evidence;
mod identity;
mod make;
mod roundtrip;

#[test]
fn test_extract_eq_filters() {
    let plugins = vec![PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: json!({
            "filters": [
                {"filter_type": "peak", "freq": 100.0, "q": 2.0, "db_gain": -5.0},
                {"filter_type": "highshelf", "freq": 8000.0, "q": 0.7, "db_gain": -2.0},
            ]
        }),
    }];
    let filters = extract_eq_filters(&plugins).unwrap();
    assert_eq!(filters.len(), 2);
    assert_eq!(filters[0].filter_type, "peak");
    assert_eq!(filters[0].freq, 100.0);
    assert_eq!(filters[1].filter_type, "highshelf");
}

#[test]
fn malformed_eq_filters_are_rejected_instead_of_fabricated() {
    let plugins = vec![PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: json!({"filters": [{"filter_type": "peak"}]}),
    }];

    let error = extract_eq_filters(&plugins).unwrap_err();
    assert!(error.to_string().contains("requires finite numeric 'freq'"));
}

#[test]
fn test_extract_gain_db() {
    let plugins = vec![
        PluginConfigWrapper {
            plugin_type: "gain".to_string(),
            parameters: json!({"gain_db": -2.5}),
        },
        PluginConfigWrapper {
            plugin_type: "gain".to_string(),
            parameters: json!({"gain_db": 1.0}),
        },
    ];
    let gain = extract_gain_db(&plugins);
    assert!((gain - (-1.5)).abs() < 0.01);
}

#[test]
fn test_extract_delay_ms() {
    let plugins = vec![PluginConfigWrapper {
        plugin_type: "delay".to_string(),
        parameters: json!({"delay_ms": 3.5}),
    }];
    assert_eq!(extract_delay_ms(&plugins).unwrap(), Some(3.5));

    let empty: Vec<PluginConfigWrapper> = vec![];
    assert_eq!(extract_delay_ms(&empty).unwrap(), None);

    // Representable sub-microsecond delays are preserved, not dropped
    // by the historical 0.001 ms cutoff.
    let tiny = vec![PluginConfigWrapper {
        plugin_type: "delay".to_string(),
        parameters: json!({"delay_ms": 0.0005}),
    }];
    assert_eq!(extract_delay_ms(&tiny).unwrap(), Some(0.0005));

    // Missing or malformed delay data refuses instead of silently
    // exporting a wrong chain delay.
    for parameters in [
        json!({}),
        json!({"delay_ms": "3.5"}),
        json!({"delay_ms": true}),
    ] {
        let malformed = vec![PluginConfigWrapper {
            plugin_type: "delay".to_string(),
            parameters,
        }];
        let error = extract_delay_ms(&malformed).expect_err("malformed delay must refuse");
        assert!(error.to_string().contains("delay_ms"), "{error}");
    }
}

#[test]
fn test_export_format_extensions() {
    assert_eq!(ExportFormat::CamillaDsp.default_extension(), "yaml");
    assert_eq!(ExportFormat::EqualizerApo.default_extension(), "txt");
    assert_eq!(ExportFormat::EasyEffects.default_extension(), "json");
    assert_eq!(ExportFormat::Wavelet.default_extension(), "txt");
    assert_eq!(ExportFormat::PipeWire.default_extension(), "conf");
    assert_eq!(ExportFormat::RoonDsp.default_extension(), "json");
    assert_eq!(ExportFormat::Rew.default_extension(), "txt");
    assert_eq!(ExportFormat::BiquadCoefficients.default_extension(), "json");
    assert_eq!(ExportFormat::Rew.default_file_name(), "room_eq_rew.txt");
    assert_eq!(
        ExportFormat::BiquadCoefficients.default_file_name(),
        "room_eq_biquads.json"
    );
    assert_eq!(
        ExportFormat::CamillaDsp.default_file_name(),
        "room_eq_cdsp.yaml"
    );
    assert_eq!(
        ExportFormat::CamillaDsp.default_export_path(Path::new("out/room_eq.json")),
        PathBuf::from("out/room_eq_cdsp.yaml")
    );
    assert_eq!(
        ExportFormat::EqualizerApo.default_export_path(Path::new("out/room_eq.json")),
        PathBuf::from("out/room_eq.txt")
    );
}

#[test]
fn test_camilladsp_uses_second_order_filters() {
    // Bug: lowpass/highpass were mapped to LowpassFO/HighpassFO (first-order)
    // but roomeq biquads are second-order
    let mut channels = HashMap::new();
    channels.insert(
        "left".to_string(),
        ChannelDspChain {
            physical_correction_target: None,
            channel: "left".to_string(),
            plugins: vec![PluginConfigWrapper {
                plugin_type: "eq".to_string(),
                parameters: json!({
                    "filters": [
                        {"filter_type": "highpass", "freq": 80.0, "q": 0.71, "db_gain": 0.0},
                        {"filter_type": "lowpass", "freq": 16000.0, "q": 0.71, "db_gain": 0.0},
                    ]
                }),
            }],
            drivers: None,
            initial_curve: None,
            final_curve: None,
            eq_response: None,
            target_curve: None,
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
        },
    );
    let output = DspGraph {
        deployed_source_curves: Default::default(),
        version: "1.3.0".to_string(),
        artifact_bundle_schema_version: None,
        global_plugins: Vec::new(),
        channels,
        metadata: None,
        correction_decisions: None,
    };
    let result = export_camilladsp(&output, 48000.0).unwrap();
    // Must be second-order Highpass/Lowpass, NOT HighpassFO/LowpassFO
    assert!(
        result.contains("type: Highpass"),
        "Expected second-order Highpass, got:\n{result}"
    );
    assert!(
        result.contains("type: Lowpass"),
        "Expected second-order Lowpass, got:\n{result}"
    );
    assert!(
        !result.contains("FO"),
        "Should not contain first-order filter types"
    );
}

#[test]
fn test_camilladsp_no_duplicate_yaml_keys() {
    // Bug: multiple gain plugins in same list both named {prefix}_gain
    let mut channels = HashMap::new();
    channels.insert(
        "left".to_string(),
        ChannelDspChain {
            physical_correction_target: None,
            channel: "left".to_string(),
            plugins: vec![
                PluginConfigWrapper {
                    plugin_type: "gain".to_string(),
                    parameters: json!({"gain_db": -3.0}),
                },
                PluginConfigWrapper {
                    plugin_type: "gain".to_string(),
                    parameters: json!({"gain_db": -1.0, "invert": true}),
                },
            ],
            drivers: None,
            initial_curve: None,
            final_curve: None,
            eq_response: None,
            target_curve: None,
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
        },
    );
    let output = DspGraph {
        deployed_source_curves: Default::default(),
        version: "1.3.0".to_string(),
        artifact_bundle_schema_version: None,
        global_plugins: Vec::new(),
        channels,
        metadata: None,
        correction_decisions: None,
    };
    let result = export_camilladsp(&output, 48000.0).unwrap();
    // First gain: "left_gain:", second: "left_gain_1:"
    assert!(result.contains("left_gain:"));
    assert!(result.contains("left_gain_1:"));
}

#[test]
fn test_easyeffects_rejects_different_channel_gains() {
    // Bug: was using largest absolute gain which could pick positive gain
    let mut channels = HashMap::new();
    channels.insert(
        "left".to_string(),
        ChannelDspChain {
            physical_correction_target: None,
            channel: "left".to_string(),
            plugins: vec![PluginConfigWrapper {
                plugin_type: "gain".to_string(),
                parameters: json!({"gain_db": -5.0}),
            }],
            drivers: None,
            initial_curve: None,
            final_curve: None,
            eq_response: None,
            target_curve: None,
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
        },
    );
    channels.insert(
        "right".to_string(),
        ChannelDspChain {
            physical_correction_target: None,
            channel: "right".to_string(),
            plugins: vec![PluginConfigWrapper {
                plugin_type: "gain".to_string(),
                parameters: json!({"gain_db": 3.0}),
            }],
            drivers: None,
            initial_curve: None,
            final_curve: None,
            eq_response: None,
            target_curve: None,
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
        },
    );
    let output = DspGraph {
        deployed_source_curves: Default::default(),
        version: "1.3.0".to_string(),
        artifact_bundle_schema_version: None,
        global_plugins: Vec::new(),
        channels,
        metadata: None,
        correction_decisions: None,
    };
    let error = export_easyeffects(&output).unwrap_err().to_string();
    assert!(error.contains("cannot preserve different per-channel DSP chains"));
}

#[test]
fn test_unknown_channels_sort_alphabetically() {
    // Bug: unknown channels all mapped to index 0, non-deterministic ordering
    let mut channels = HashMap::new();
    for name in &["sub2", "sub0", "sub1"] {
        channels.insert(
            name.to_string(),
            ChannelDspChain {
                physical_correction_target: None,
                channel: name.to_string(),
                plugins: vec![],
                drivers: None,
                initial_curve: None,
                final_curve: None,
                eq_response: None,
                target_curve: None,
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
            },
        );
    }
    let output = DspGraph {
        deployed_source_curves: Default::default(),
        version: "1.3.0".to_string(),
        artifact_bundle_schema_version: None,
        global_plugins: Vec::new(),
        channels,
        metadata: None,
        correction_decisions: None,
    };
    let sorted = sorted_channels(&output);
    let names: Vec<&str> = sorted.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, vec!["sub0", "sub1", "sub2"]);
}

#[test]
fn standard_channel_order_places_rears_before_surrounds() {
    let mut channels = HashMap::new();
    for name in ["surround_right", "back_left", "surround_left", "back_right"] {
        channels.insert(
            name.to_string(),
            ChannelDspChain {
                physical_correction_target: None,
                channel: name.to_string(),
                plugins: Vec::new(),
                drivers: None,
                initial_curve: None,
                final_curve: None,
                eq_response: None,
                target_curve: None,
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
            },
        );
    }
    let output = DspGraph {
        deployed_source_curves: Default::default(),
        version: "1.3.0".to_string(),
        artifact_bundle_schema_version: None,
        global_plugins: Vec::new(),
        channels,
        metadata: None,
        correction_decisions: None,
    };

    let names: Vec<_> = sorted_channels(&output)
        .into_iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(
        names,
        ["back_left", "back_right", "surround_left", "surround_right"]
    );
}

#[test]
fn test_highpassvariableq_mapped_correctly() {
    // Bug: highpassvariableq fell through to Peak
    assert_eq!(
        parse_biquad_filter_type("highpassvariableq").unwrap(),
        BiquadFilterType::HighpassVariableQ
    );
    assert_eq!(camilladsp_filter_type("highpassvariableq"), "Highpass");
    assert_eq!(apo_filter_type("highpassvariableq"), "HPQ");
    assert_eq!(easyeffects_filter_type("highpassvariableq"), "Hi-pass");
    assert_eq!(
        pipewire_filter_label("highpassvariableq").unwrap(),
        "bq_highpass"
    );
    assert_eq!(roon_filter_type("highpassvariableq").unwrap(), "High Pass");
    assert!(roon_filter_type("allpass").is_err());
}

#[test]
fn equalizer_apo_uses_physical_rear_channel_names() {
    assert_eq!(equalizer_apo_channel_name("back_left"), "RL");
    assert_eq!(equalizer_apo_channel_name("back_right"), "RR");
}

#[test]
fn test_unknown_biquad_filter_type_is_rejected() {
    let err = parse_biquad_filter_type("lowsehlf").unwrap_err();

    assert!(
        err.to_string().contains("Unsupported biquad filter type"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_export_with_drivers() {
    let mut channels = HashMap::new();
    channels.insert(
        "left".to_string(),
        ChannelDspChain {
            physical_correction_target: None,
            channel: "left".to_string(),
            plugins: vec![PluginConfigWrapper {
                plugin_type: "eq".to_string(),
                parameters: json!({
                    "filters": [
                        {"filter_type": "peak", "freq": 500.0, "q": 1.0, "db_gain": -2.0},
                    ]
                }),
            }],
            drivers: Some(vec![
                DriverDspChain {
                    measured_acoustics: None,
                    name: "woofer".to_string(),
                    index: 0,
                    plugins: vec![
                        PluginConfigWrapper {
                            plugin_type: "gain".to_string(),
                            parameters: json!({"gain_db": -3.0}),
                        },
                        PluginConfigWrapper {
                            plugin_type: "delay".to_string(),
                            parameters: json!({"delay_ms": 2.0}),
                        },
                    ],
                    initial_curve: None,
                    measured_band_hz: None,
                },
                DriverDspChain {
                    measured_acoustics: None,
                    name: "tweeter".to_string(),
                    index: 1,
                    plugins: vec![PluginConfigWrapper {
                        plugin_type: "gain".to_string(),
                        parameters: json!({"gain_db": 0.0, "invert": true}),
                    }],
                    initial_curve: None,
                    measured_band_hz: None,
                },
            ]),
            initial_curve: None,
            final_curve: None,
            eq_response: None,
            target_curve: None,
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
        },
    );

    let output = DspGraph {
        deployed_source_curves: Default::default(),
        version: "1.3.0".to_string(),
        artifact_bundle_schema_version: None,
        global_plugins: Vec::new(),
        channels,
        metadata: None,
        correction_decisions: None,
    };

    // CamillaDSP cannot represent these parallel branches yet. It must fail
    // instead of serializing the driver filters onto the same channel.
    let error = export_camilladsp(&output, 48000.0).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("cannot represent active-crossover driver branches")
    );

    // APO must reject the same parallel topology instead of serializing it.
    let error = export_equalizer_apo(&output).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("cannot represent active-crossover driver branches")
    );
}

fn per_sub_driver(name: &str, index: usize, low_pass_hz: f64) -> DriverDspChain {
    DriverDspChain {
        measured_acoustics: None,
        name: name.to_string(),
        index,
        plugins: vec![
            PluginConfigWrapper {
                plugin_type: "gain".to_string(),
                parameters: json!({"gain_db": 0.0, "room_eq_stage": "post_route"}),
            },
            PluginConfigWrapper {
                plugin_type: "crossover".to_string(),
                parameters: json!({
                    "type": "LR24",
                    "frequency": low_pass_hz,
                    "output": "low",
                    "room_eq_stage": "post_route",
                }),
            },
        ],
        initial_curve: None,
        measured_band_hz: None,
    }
}

#[test]
fn per_driver_low_pass_survives_canonical_graph_paths() {
    // Per-sub splice deployment: one low-pass per sub driver, staged
    // post-route exactly as the home-cinema executor stamps it.
    let mut channels = HashMap::new();
    channels.insert(
        "LFE".to_string(),
        ChannelDspChain {
            physical_correction_target: None,
            channel: "LFE".to_string(),
            plugins: vec![PluginConfigWrapper {
                plugin_type: "crossover".to_string(),
                parameters: json!({
                    "type": "LR24",
                    "frequency": 80.0,
                    "output": "low",
                    "room_eq_stage": "route_owned",
                }),
            }],
            drivers: Some(vec![
                per_sub_driver("subs_1", 0, 80.0),
                per_sub_driver("subs_2", 1, 95.5),
            ]),
            initial_curve: None,
            final_curve: None,
            eq_response: None,
            target_curve: None,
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
        },
    );
    let output = DspGraph {
        deployed_source_curves: Default::default(),
        version: "1.3.0".to_string(),
        artifact_bundle_schema_version: None,
        global_plugins: Vec::new(),
        channels,
        metadata: None,
        correction_decisions: None,
    };

    // The canonical graph accepts driver low-passes.
    output.validate().expect("driver low-pass graph validates");

    // Collection (the path analysis and serial exporters read) surfaces
    // both per-driver low-passes with their selected frequencies.
    let chain = output.channels.get("LFE").unwrap();
    let low_passes: Vec<f64> = super::collect::collect_all_plugins(chain)
        .into_iter()
        .filter(|plugin| plugin.plugin_type == "crossover")
        .filter_map(|plugin| plugin.parameters.get("frequency")?.as_f64())
        .collect();
    assert_eq!(low_passes.len(), 3);
    assert!(low_passes.contains(&80.0));
    assert!(low_passes.contains(&95.5));

    // JSON round trip preserves them: this is where per-driver LP lives in
    // the output (`channels.<SUB>.drivers[].plugins`).
    let round_tripped: DspGraph =
        serde_json::from_value(serde_json::to_value(&output).unwrap()).unwrap();
    let drivers = round_tripped
        .channels
        .get("LFE")
        .unwrap()
        .drivers
        .as_ref()
        .unwrap();
    assert_eq!(drivers.len(), 2);
    for (driver, expected) in drivers.iter().zip([80.0, 95.5]) {
        let low_pass = driver
            .plugins
            .iter()
            .find(|plugin| plugin.plugin_type == "crossover")
            .unwrap();
        assert_eq!(
            low_pass
                .parameters
                .get("frequency")
                .and_then(|v| v.as_f64()),
            Some(expected)
        );
        assert_eq!(
            low_pass.parameters.get("output").and_then(|v| v.as_str()),
            Some("low")
        );
    }
}
