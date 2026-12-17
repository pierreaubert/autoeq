//! RME ADI-2 DAC SysEx (`.syx`) exporter for RoomEQ [`DspGraph`] outputs.

use super::channel::sorted_channels;
use super::conformance::validate_serial_external_input;
use super::extract::{extract_eq_filters, extract_gain_db};
use super::helpers::parse_biquad_filter_type;
use super::types::ExportFormat;
use math_audio_iir_fir::Biquad;
use roomeq_engine::rme_adi2::{
    adi2_max_positive_gain_db, adi2_state_from_mono_biquads, adi2_state_from_stereo_biquads,
};
use roomeq_model::{DspGraph, PluginConfigWrapper};
use sotf_audio_player_midi::profiles::rme_adi2::{
    Adi2DeviceId, Adi2EqState, Adi2OutputChannel, Adi2WriteTarget, concat_syx, encode_write_eq,
};

fn all_gains_are_safety_headroom(plugins: &[PluginConfigWrapper]) -> bool {
    plugins.iter().all(|p| {
        if p.plugin_type != "gain" {
            return true;
        }
        let gain_db = p
            .parameters
            .get("gain_db")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        if gain_db.abs() <= 1e-6 {
            return true;
        }
        gain_db <= 0.0
            && p.parameters
                .get("room_eq_safety_gain")
                .and_then(|v| v.as_bool())
                == Some(true)
    })
}

fn channel_biquads(
    plugins: &[PluginConfigWrapper],
    sample_rate: f64,
) -> anyhow::Result<Vec<Biquad>> {
    let filters = extract_eq_filters(plugins)?;
    let mut biquads = Vec::with_capacity(filters.len());
    for f in filters {
        let kind = parse_biquad_filter_type(&f.filter_type)?;
        biquads.push(Biquad::new(kind, f.freq, sample_rate, f.q, f.gain_db));
    }
    Ok(biquads)
}

/// Convert a validated RoomEQ [`DspGraph`] into a wire-exact RME ADI-2 DAC [`Adi2EqState`]
/// along with the recommended maximum DAC volume ceiling (dB) to avoid digital clipping.
pub fn dsp_graph_to_rme_adi2_state(
    output: &DspGraph,
    sample_rate: f64,
) -> anyhow::Result<(Adi2EqState, f64)> {
    validate_serial_external_input(output, ExportFormat::RmeAdi2)?;
    anyhow::ensure!(
        sample_rate.is_finite() && sample_rate > 0.0,
        "RmeAdi2 export requires a finite positive sample rate"
    );

    let channels = sorted_channels(output);
    anyhow::ensure!(
        (1..=2).contains(&channels.len()),
        "RmeAdi2 export supports 1 (mono) or 2 (stereo) channels, got {}",
        channels.len()
    );

    // Check gain plugins: RME ADI-2 DAC has no per-channel gain trim register.
    // Allow identity (0 dB), uniform negative stereo preamp, or RoomEQ safety headroom gains.
    let mut channel_gains = Vec::with_capacity(channels.len());
    let mut all_safety = true;
    for (name, chain) in &channels {
        let g = extract_gain_db(&chain.plugins)?;
        anyhow::ensure!(
            g <= 1e-6,
            "RmeAdi2 export cannot represent positive broadband gain ({:+.2} dB on channel '{name}')",
            g
        );
        if !all_gains_are_safety_headroom(&chain.plugins) {
            all_safety = false;
        }
        channel_gains.push((name.as_str(), g));
    }
    if channel_gains.len() == 2 && !all_safety {
        let diff = (channel_gains[0].1 - channel_gains[1].1).abs();
        anyhow::ensure!(
            diff <= 1e-3,
            "RmeAdi2 export cannot represent per-channel gain trim ('{}'={:+.2} dB vs '{}'={:+.2} dB); use uniform gain or hardware_target = rme_adi2_dac",
            channel_gains[0].0,
            channel_gains[0].1,
            channel_gains[1].0,
            channel_gains[1].1,
        );
    }

    let state = if channels.len() == 1 {
        let biquads = channel_biquads(&channels[0].1.plugins, sample_rate)?;
        adi2_state_from_mono_biquads(&biquads, true)
            .map_err(|e| anyhow::anyhow!("RmeAdi2 mono channel mapping failed: {e}"))?
    } else {
        // Assign Left/Right deterministically: prefer explicit L/Left first, R/Right second.
        let (left_idx, right_idx) = if is_right_channel_name(channels[0].0)
            && !is_right_channel_name(channels[1].0)
        {
            (1, 0)
        } else {
            (0, 1)
        };
        let left_biquads = channel_biquads(&channels[left_idx].1.plugins, sample_rate)?;
        let right_biquads = channel_biquads(&channels[right_idx].1.plugins, sample_rate)?;
        adi2_state_from_stereo_biquads(&left_biquads, &right_biquads)
            .map_err(|e| anyhow::anyhow!("RmeAdi2 stereo channel mapping failed: {e}"))?
    };

    let peak_boost_db = adi2_max_positive_gain_db(&state, sample_rate);
    let max_safety_cut = channel_gains
        .iter()
        .map(|(_, g)| (-*g).max(0.0))
        .fold(0.0_f64, f64::max);
    let recommended_headroom_db = peak_boost_db.max(max_safety_cut);

    Ok((state, recommended_headroom_db))
}

fn is_right_channel_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    matches!(lower.as_str(), "r" | "fr" | "right" | "front_right" | "front right")
}

/// Encode a RoomEQ [`DspGraph`] into raw RME ADI-2 SysEx (`.syx`) bytes
/// for the specified [`Adi2DeviceId`] and [`Adi2WriteTarget`].
pub fn export_rme_adi2_syx_for_device(
    output: &DspGraph,
    sample_rate: f64,
    device_id: Adi2DeviceId,
    target: &Adi2WriteTarget,
) -> anyhow::Result<Vec<u8>> {
    let (state, _) = dsp_graph_to_rme_adi2_state(output, sample_rate)?;
    let frames = encode_write_eq(device_id, target, &state)
        .map_err(|e| anyhow::anyhow!("RmeAdi2 SysEx encoding failed: {e}"))?;
    Ok(concat_syx(&frames))
}

/// Encode a RoomEQ [`DspGraph`] into raw RME ADI-2 DAC SysEx (`.syx`) bytes
/// for the specified [`Adi2WriteTarget`].
pub fn export_rme_adi2_syx(
    output: &DspGraph,
    sample_rate: f64,
    target: &Adi2WriteTarget,
) -> anyhow::Result<Vec<u8>> {
    export_rme_adi2_syx_for_device(output, sample_rate, Adi2DeviceId::Adi2Dac, target)
}

/// Render a deterministic human-readable / machine-checkable summary of the
/// RME ADI-2 DAC export (used by `render_dsp_graph` and capability checks).
pub(super) fn export_rme_adi2_summary(
    output: &DspGraph,
    sample_rate: f64,
) -> anyhow::Result<String> {
    let (state, headroom_db) = dsp_graph_to_rme_adi2_state(output, sample_rate)?;
    let target = Adi2WriteTarget::Live {
        channel: Adi2OutputChannel::LineOut,
    };
    let frames = encode_write_eq(Adi2DeviceId::Adi2Dac, &target, &state)
        .map_err(|e| anyhow::anyhow!("RmeAdi2 SysEx encoding failed: {e}"))?;
    let mut text = state.format_summary();
    text.push_str(&format!(
        "Recommended max DAC volume: <= -{headroom_db:.1} dB\nSysEx frames ({}):\n{}\n",
        frames.len(),
        sotf_audio_player_midi::profiles::rme_adi2::format_sysex_hex(&frames)
    ));
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use roomeq_model::ChannelDspChain;
    use sotf_audio_player_midi::profiles::rme_adi2::{
        Adi2StateAssembler, decode_sysex_frame, split_syx,
    };

    fn eq_plugin(filters: serde_json::Value) -> PluginConfigWrapper {
        PluginConfigWrapper {
            plugin_type: "eq".into(),
            parameters: serde_json::json!({ "filters": filters }),
        }
    }

    fn gain_plugin(gain_db: f64, safety: bool) -> PluginConfigWrapper {
        let mut params = serde_json::json!({ "gain_db": gain_db });
        if safety {
            params["room_eq_safety_gain"] = serde_json::json!(true);
        }
        PluginConfigWrapper {
            plugin_type: "gain".into(),
            parameters: params,
        }
    }

    fn make_chain(channel: &str, plugins: Vec<PluginConfigWrapper>) -> ChannelDspChain {
        serde_json::from_value(serde_json::json!({
            "channel": channel,
            "plugins": plugins,
        }))
        .unwrap()
    }

    #[test]
    fn stereo_dual_eq_with_shared_bt_exports_valid_syx_and_roundtrips() {
        let mut graph = DspGraph::new("1.3.0");
        graph.channels.insert(
            "L".into(),
            make_chain(
                "L",
                vec![
                    gain_plugin(-3.5, true),
                    eq_plugin(serde_json::json!([
                        {"filter_type": "peak", "freq": 55.0, "q": 6.0, "db_gain": -8.0},
                        {"filter_type": "peak", "freq": 130.0, "q": 3.2, "db_gain": -4.5},
                        {"filter_type": "peak", "freq": 420.0, "q": 1.8, "db_gain": 2.0},
                        {"filter_type": "peak", "freq": 2500.0, "q": 2.0, "db_gain": -1.5},
                        {"filter_type": "peak", "freq": 8000.0, "q": 1.2, "db_gain": 1.0},
                        {"filter_type": "lowshelf", "freq": 80.0, "q": 0.8, "db_gain": 3.0},
                        {"filter_type": "highshelf", "freq": 6500.0, "q": 0.9, "db_gain": -2.0}
                    ])),
                ],
            ),
        );
        graph.channels.insert(
            "R".into(),
            make_chain(
                "R",
                vec![
                    gain_plugin(-3.5, true),
                    eq_plugin(serde_json::json!([
                        {"filter_type": "peak", "freq": 62.0, "q": 5.5, "db_gain": -6.0},
                        {"filter_type": "peak", "freq": 180.0, "q": 2.4, "db_gain": -3.0},
                        {"filter_type": "peak", "freq": 510.0, "q": 1.5, "db_gain": 1.5},
                        {"filter_type": "peak", "freq": 3100.0, "q": 1.8, "db_gain": -2.0},
                        {"filter_type": "peak", "freq": 9500.0, "q": 1.0, "db_gain": 0.5},
                        {"filter_type": "lowshelf", "freq": 80.0, "q": 0.8, "db_gain": 3.0},
                        {"filter_type": "highshelf", "freq": 6500.0, "q": 0.9, "db_gain": -2.0}
                    ])),
                ],
            ),
        );

        let target = Adi2WriteTarget::Live {
            channel: Adi2OutputChannel::LineOut,
        };
        let (state, headroom) = dsp_graph_to_rme_adi2_state(&graph, 48_000.0).unwrap();
        assert!(state.dual_eq);
        assert!(headroom >= 3.5);
        assert_eq!(state.left.bands[0].freq_hz, 55);
        assert_eq!(state.right.as_ref().unwrap().bands[0].freq_hz, 62);
        let bt = state.bass_treble.unwrap();
        assert_eq!(bt.bass.freq_hz, 80);
        assert_eq!(bt.treble.freq_hz, 6_500);

        let syx = export_rme_adi2_syx(&graph, 48_000.0, &target).unwrap();
        let frames = split_syx(&syx).unwrap();
        let mut asm = Adi2StateAssembler::new(target);
        for f in &frames {
            asm.feed(&decode_sysex_frame(f).unwrap());
        }
        assert_eq!(asm.finish().unwrap(), state);
    }

    #[test]
    fn rejects_asymmetric_non_safety_gain_and_extra_channels() {
        let mut graph = DspGraph::new("1.3.0");
        for (name, g) in [("L", -2.0), ("R", 0.0)] {
            graph.channels.insert(
                name.into(),
                make_chain(
                    name,
                    vec![
                        gain_plugin(g, false),
                        eq_plugin(serde_json::json!([
                            {"filter_type": "peak", "freq": 100.0, "q": 2.0, "db_gain": -3.0}
                        ])),
                    ],
                ),
            );
        }
        assert!(dsp_graph_to_rme_adi2_state(&graph, 48_000.0).is_err());

        graph.channels.insert(
            "C".into(),
            make_chain(
                "C",
                vec![eq_plugin(serde_json::json!([
                    {"filter_type": "peak", "freq": 100.0, "q": 2.0, "db_gain": -3.0}
                ]))],
            ),
        );
        assert!(dsp_graph_to_rme_adi2_state(&graph, 48_000.0).is_err());
    }
}
