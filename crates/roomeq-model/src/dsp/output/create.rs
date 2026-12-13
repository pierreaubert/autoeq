use super::biquad::biquad_to_json;
use super::biquad::biquad_to_warped_json;
use crate::{ChannelDspChain, DspChainOutput, OptimizationMetadata, PluginConfigWrapper};
use math_audio_iir_fir::Biquad;
use serde_json::json;
use std::collections::HashMap;

/// Create a gain plugin configuration
pub fn create_gain_plugin(gain_db: f64) -> PluginConfigWrapper {
    PluginConfigWrapper {
        plugin_type: "gain".to_string(),
        parameters: json!({
            "gain_db": gain_db
        }),
    }
}

/// Create a gain plugin configuration with polarity inversion
pub fn create_gain_plugin_with_invert(gain_db: f64, invert: bool) -> PluginConfigWrapper {
    PluginConfigWrapper {
        plugin_type: "gain".to_string(),
        parameters: json!({
            "gain_db": gain_db,
            "invert": invert
        }),
    }
}

/// Create an EQ plugin configuration from Biquad filters
pub fn create_eq_plugin(filters: &[Biquad]) -> PluginConfigWrapper {
    let filter_configs: Vec<serde_json::Value> = filters.iter().map(biquad_to_json).collect();

    create_eq_plugin_from_filter_configs(filter_configs)
}

/// Create an EQ plugin configuration from already-serialized filter configs.
pub fn create_eq_plugin_from_filter_configs(
    filter_configs: Vec<serde_json::Value>,
) -> PluginConfigWrapper {
    PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: json!({
            "filters": filter_configs
        }),
    }
}

/// Create a labeled EQ plugin configuration from already-serialized filter configs.
pub fn create_labeled_eq_plugin_from_filter_configs(
    filter_configs: Vec<serde_json::Value>,
    label: &str,
) -> PluginConfigWrapper {
    PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: json!({
            "label": label,
            "filters": filter_configs
        }),
    }
}

/// Create an EQ plugin configuration that emits standard biquads followed by
/// warped-biquad room-EQ filters.
///
/// Tagged with the `"room_eq_correction"` label so the UI's per-channel
/// EQ filters card can distinguish the main DE-optimized Pre-EQ pass
/// from later cleanup passes (Post-EQ) or feature passes (CEA2034,
/// broadband, user preference).
pub fn create_warped_eq_plugin(
    standard_filters: &[Biquad],
    warped_filters: &[Biquad],
    lambda: Option<f64>,
) -> PluginConfigWrapper {
    let mut filter_configs: Vec<serde_json::Value> =
        standard_filters.iter().map(biquad_to_json).collect();
    filter_configs.extend(
        warped_filters
            .iter()
            .map(|filter| biquad_to_warped_json(filter, lambda)),
    );

    create_labeled_eq_plugin_from_filter_configs(filter_configs, "room_eq_correction")
}

/// Create a labeled EQ plugin configuration from Biquad filters.
///
/// Adds a `label` field to the parameters JSON to identify which pass
/// of the 3-pass pipeline this EQ belongs to. The audio engine ignores
/// unknown keys, so this is backward-compatible.
pub fn create_labeled_eq_plugin(filters: &[Biquad], label: &str) -> PluginConfigWrapper {
    let filter_configs: Vec<serde_json::Value> = filters.iter().map(biquad_to_json).collect();

    PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: json!({
            "label": label,
            "filters": filter_configs
        }),
    }
}

/// Create a crossover plugin configuration
pub fn create_crossover_plugin(
    crossover_type: &str,
    frequency: f64,
    output: &str, // "low" or "high"
) -> PluginConfigWrapper {
    let mut parameters = json!({
        "type": crossover_type,
        "frequency": frequency,
        "output": output
    });
    if matches!(
        crossover_type.to_ascii_lowercase().as_str(),
        "linearphase" | "linear_phase" | "linear-phase" | "linearphasefir" | "fir" | "lpfir"
    ) && let Some(obj) = parameters.as_object_mut()
    {
        obj.insert(
            "fir_taps".to_string(),
            json!(math_audio_iir_fir::DEFAULT_FIR_CROSSOVER_TAPS),
        );
    }
    PluginConfigWrapper {
        plugin_type: "crossover".to_string(),
        parameters,
    }
}

/// Create a delay plugin configuration.
///
/// RoomEQ delays are alignment delays, so the effect parameters are pinned
/// to pure-delay values. Emitting only `delay_ms` would let the delay
/// plugin apply its effect-style defaults (mix 0.5, feedback 0.3).
pub fn create_delay_plugin(delay_ms: f64) -> PluginConfigWrapper {
    PluginConfigWrapper {
        plugin_type: "delay".to_string(),
        parameters: json!({
            "delay_ms": delay_ms,
            "mix": 1.0,
            "feedback": 0.0,
            "lfo_rate_hz": 0.0,
            "lfo_depth_ms": 0.0,
            "pitch_preserving": false,
            "allpass_feedback": false,
        }),
    }
}

/// Create a sparse matrix plugin configuration for channel routing/mixing.
///
/// The matrix is row-major with shape
/// `output_channel_map.len() x input_channel_map.len()`. For bass management
/// we usually emit a single-output sparse matrix whose input map lists the
/// redirected main/LFE programme channels and whose output map points at the
/// physical subwoofer bus.
pub fn create_sparse_matrix_plugin(
    input_channel_map: Vec<usize>,
    output_channel_map: Vec<usize>,
    matrix: Vec<f32>,
    label: &str,
    metadata: serde_json::Value,
) -> PluginConfigWrapper {
    PluginConfigWrapper {
        plugin_type: "matrix".to_string(),
        parameters: json!({
            "label": label,
            "input_channel_map": input_channel_map,
            "output_channel_map": output_channel_map,
            "matrix": matrix,
            "metadata": metadata,
        }),
    }
}

/// Create a convolution plugin configuration
pub fn create_convolution_plugin(wav_path: &str) -> PluginConfigWrapper {
    PluginConfigWrapper {
        plugin_type: "convolution".to_string(),
        // Convolutions generated by RoomEQ are channel/output correction
        // stages. Carry ownership in the node itself so physical-routing
        // replay cannot confuse a valid post-route FIR with an unowned node.
        parameters: json!({
            "ir_file": wav_path,
            "room_eq_stage": "post_route"
        }),
    }
}

/// Create complete DSP chain output
pub fn create_dsp_chain_output(
    mut channels: HashMap<String, ChannelDspChain>,
    metadata: Option<OptimizationMetadata>,
) -> DspChainOutput {
    for chain in channels.values_mut() {
        crate::joint_sub_report::refresh_joint_sub_binding(chain);
    }
    let mut global_plugins: Vec<PluginConfigWrapper> = metadata
        .as_ref()
        .and_then(|metadata| metadata.bass_management.as_ref())
        .and_then(|report| report.routing_graph.as_ref())
        .and_then(|graph| {
            graph.matrix.as_ref().map(|matrix| {
                create_sparse_matrix_plugin(
                    matrix.input_channel_map.clone(),
                    matrix.output_channel_map.clone(),
                    matrix.matrix.clone(),
                    "home_cinema_bass_management",
                    bass_management_matrix_metadata(graph),
                )
            })
        })
        .into_iter()
        .collect();
    if let Some(mimo) = metadata
        .as_ref()
        .and_then(|metadata| metadata.mimo_active_damping.as_ref())
        .filter(|mimo| mimo.enabled && !mimo.routes.is_empty())
    {
        let mut sorted_names: Vec<String> = channels.keys().cloned().collect();
        sorted_names.sort();
        let n_ch = sorted_names.len();
        let channel_map: Vec<usize> = (0..n_ch).collect();
        let mut matrix = vec![0.0_f32; n_ch * n_ch];
        for route in &mimo.routes {
            if let (Some(in_idx), Some(out_idx)) = (
                sorted_names.iter().position(|c| c == &route.input_channel),
                sorted_names.iter().position(|c| c == &route.output_channel),
            ) {
                matrix[out_idx * n_ch + in_idx] = 10.0_f32.powf(route.rms_level_db as f32 / 20.0);
            }
        }
        global_plugins.push(create_sparse_matrix_plugin(
            channel_map.clone(),
            channel_map,
            matrix,
            "mimo_active_damping",
            json!({
                "purpose": "mimo_active_damping",
                "max_freq_hz": mimo.max_freq_hz,
                "max_support_level_db": mimo.max_support_level_db,
                "tap_length": mimo.tap_length,
                "route_count": mimo.routes.len(),
            }),
        ));
    }
    if let Some(ctc) = metadata.as_ref().and_then(|metadata| metadata.ctc.as_ref()) {
        global_plugins.push(PluginConfigWrapper {
            plugin_type: "xtc".to_string(),
            parameters: json!({
                "source_mode": "roomeq_recommended",
                "recommended_matrix_file": ctc.artifact,
                "auto_gain_enabled": false,
                "metadata": {
                    "source": ctc.source,
                    "speakers": ctc.speakers,
                    "ears": ctc.ears,
                    "head_positions": ctc.head_positions,
                    "latency_samples": ctc.latency_samples,
                    "latency_ms": ctc.latency_ms,
                    "max_filter_gain_db": ctc.max_filter_gain_db,
                    "max_condition_number": ctc.max_condition_number,
                    "mean_reconstruction_error": ctc.mean_reconstruction_error,
                    "worst_position_error": ctc.worst_position_error,
                    "mean_crosstalk_residual_db": ctc.mean_crosstalk_residual_db,
                    "max_electrical_sum_gain_db": ctc.max_electrical_sum_gain_db,
                    "driver_headroom_limited": ctc.driver_headroom_limited,
                    "room_eq_correction_applied": ctc.room_eq_correction_applied,
                    "room_eq_correction_channels": ctc.room_eq_correction_channels,
                    "delivered_response": ctc.delivered_response,
                }
            }),
        });
    }

    DspChainOutput {
        version: crate::default_config_version(),
        artifact_bundle_schema_version: None,
        global_plugins,
        channels,
        deployed_source_curves: HashMap::new(),
        metadata,
        // Added by the model lane as an optional K4 ledger (serde-defaulted);
        // engine construction leaves it absent — only workflow reconciliation
        // binds final records to the delivered graph.
        correction_decisions: None,
    }
}

/// Serialize the stable metadata attached to a bass-management routing matrix.
pub fn bass_management_matrix_metadata(
    graph: &crate::BassManagementRoutingGraph,
) -> serde_json::Value {
    json!({
        "purpose": if graph.stereo_routing.is_some() {
            "stereo_bass_routing"
        } else {
            "home_cinema_bass_management"
        },
        "physical_sub_outputs": graph.physical_sub_outputs,
        "routes": graph.routes,
        "stereo_routing": graph.stereo_routing,
        "advisories": graph.advisories,
    })
}

/// Add a delay plugin to an existing chain
pub fn add_delay_plugin(chain: &mut ChannelDspChain, delay_ms: f64) {
    let plugin = create_delay_plugin(delay_ms);
    // Insert at the beginning to ensure it applies before other processing (though usually commutative with linear filters)
    chain.plugins.insert(0, plugin);
}

/// Create a band split plugin configuration
pub fn create_band_split_plugin(frequency: f64, crossover_type: &str) -> PluginConfigWrapper {
    PluginConfigWrapper {
        plugin_type: "band_split".to_string(),
        parameters: json!({
            "frequency": frequency,
            "type": crossover_type
        }),
    }
}

/// Create a band merge plugin configuration
pub fn create_band_merge_plugin(bands: usize) -> PluginConfigWrapper {
    PluginConfigWrapper {
        plugin_type: "band_merge".to_string(),
        parameters: json!({
            "bands": bands
        }),
    }
}
