//! RME TotalMix FX Room EQ (`.tmreq`) exporter for RoomEQ [`DspGraph`] outputs.
//!
//! Supports Fireface UFX+, UFX II, UFX III, UCX II, 802 FS, MADIface XT II, and
//! HDSPe MADI FX (v2): up to 20 mono channels, 9 PEQ bands/channel, 0–42 ms delay,
//! and -24..+3 dB volume calibration.

use super::channel::sorted_channels;
use super::conformance::validate_serial_external_input;
use super::extract::{extract_delay_ms, extract_eq_filters, extract_gain_db};
use super::helpers::parse_biquad_filter_type;
use super::package::ExportPackageMember;
use super::types::ExportFormat;
use math_audio_iir_fir::Biquad;
use roomeq_engine::rme_totalmix::{
    TOTALMIX_MAX_CHANNELS, TotalMixRoomEqState, encode_tmreq_preset, totalmix_channel_from_biquads,
};
use roomeq_model::DspGraph;
use std::path::Path;

fn is_right_channel_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "r" | "fr" | "right" | "front_right" | "front right"
    )
}

/// Convert a validated RoomEQ [`DspGraph`] into a [`TotalMixRoomEqState`] (1..=20 channels).
pub fn dsp_graph_to_rme_totalmix_state(
    output: &DspGraph,
    sample_rate: f64,
) -> anyhow::Result<TotalMixRoomEqState> {
    validate_serial_external_input(output, ExportFormat::RmeTotalMix)?;
    anyhow::ensure!(
        sample_rate.is_finite() && sample_rate > 0.0,
        "RmeTotalMix export requires a finite positive sample rate"
    );

    let mut channels = sorted_channels(output);
    anyhow::ensure!(
        (1..=TOTALMIX_MAX_CHANNELS).contains(&channels.len()),
        "RmeTotalMix export supports 1..={TOTALMIX_MAX_CHANNELS} channels, got {}",
        channels.len()
    );
    if channels.len() == 2
        && is_right_channel_name(channels[0].0)
        && !is_right_channel_name(channels[1].0)
    {
        channels.swap(0, 1);
    }

    let mut out_channels = Vec::with_capacity(channels.len());
    for (name, chain) in channels {
        let filters = extract_eq_filters(&chain.plugins)?;
        let mut biquads = Vec::with_capacity(filters.len());
        for f in filters {
            let kind = parse_biquad_filter_type(&f.filter_type)?;
            biquads.push(Biquad::new(kind, f.freq, sample_rate, f.q, f.gain_db));
        }
        let delay_ms = extract_delay_ms(&chain.plugins)?.unwrap_or(0.0);
        let gain_db = extract_gain_db(&chain.plugins)?;
        let ch = totalmix_channel_from_biquads(name.clone(), &biquads, delay_ms, gain_db)
            .map_err(|e| anyhow::anyhow!("RmeTotalMix channel '{name}' mapping failed: {e}"))?;
        out_channels.push(ch);
    }

    let state = TotalMixRoomEqState {
        channels: out_channels,
    };
    state
        .validate()
        .map_err(|e| anyhow::anyhow!("RmeTotalMix validation failed: {e}"))?;
    Ok(state)
}

/// Render the primary `.tmreq` XML preset (mono or first stereo pair) for `render_dsp_graph`.
pub fn export_rme_totalmix_tmreq(output: &DspGraph, sample_rate: f64) -> anyhow::Result<String> {
    let state = dsp_graph_to_rme_totalmix_state(output, sample_rate)?;
    let left = &state.channels[0];
    let right = state.channels.get(1);
    encode_tmreq_preset(left, right)
        .map_err(|e| anyhow::anyhow!("RmeTotalMix .tmreq encoding failed: {e}"))
}

fn sanitize_channel_filename(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "ch".to_string()
    } else {
        clean
    }
}

/// Build `.tmreq` package member(s) for `build_export_package`.
///
/// - For 1–2 channels (mono/stereo): writes a single `.tmreq` at `main_file_name`.
/// - For 3–20 channels: writes the first stereo pair to `main_file_name`, plus
///   per-channel `.tmreq` files (`<stem>_<channel>.tmreq`) for every remaining channel
///   so each TotalMix FX output channel can load its preset directly.
pub(super) fn build_rme_totalmix_members(
    output: &DspGraph,
    sample_rate: f64,
    main_file_name: &Path,
) -> anyhow::Result<Vec<ExportPackageMember>> {
    let state = dsp_graph_to_rme_totalmix_state(output, sample_rate)?;
    let mut members = Vec::new();

    if state.channels.len() <= 2 {
        let xml = encode_tmreq_preset(&state.channels[0], state.channels.get(1))
            .map_err(|e| anyhow::anyhow!("RmeTotalMix .tmreq encoding failed: {e}"))?;
        members.push(ExportPackageMember::new(main_file_name, xml.into_bytes())?);
        return Ok(members);
    }

    // Main file carries channels 0 & 1 (typically L/R).
    let primary_xml = encode_tmreq_preset(&state.channels[0], Some(&state.channels[1]))
        .map_err(|e| anyhow::anyhow!("RmeTotalMix .tmreq encoding failed: {e}"))?;
    members.push(ExportPackageMember::new(
        main_file_name,
        primary_xml.into_bytes(),
    )?);

    let stem = main_file_name
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("room_eq_totalmix");
    for ch in &state.channels[2..] {
        let xml = encode_tmreq_preset(ch, None)
            .map_err(|e| anyhow::anyhow!("RmeTotalMix .tmreq encoding failed: {e}"))?;
        let fname = format!("{stem}_{}.tmreq", sanitize_channel_filename(&ch.channel_name));
        members.push(ExportPackageMember::new(fname, xml.into_bytes())?);
    }
    Ok(members)
}

#[cfg(test)]
mod tests {
    use super::*;
    use roomeq_engine::rme_totalmix::parse_tmreq_preset;
    use roomeq_model::{ChannelDspChain, PluginConfigWrapper};

    fn make_chain(channel: &str, plugins: Vec<PluginConfigWrapper>) -> ChannelDspChain {
        serde_json::from_value(serde_json::json!({
            "channel": channel,
            "plugins": plugins,
        }))
        .unwrap()
    }

    #[test]
    fn stereo_and_multichannel_totalmix_tmreq_roundtrip() {
        let mut graph = DspGraph::new("1.3.0");
        for (name, delay, gain, f1) in [
            ("L", 0.0, -1.5, 58.0),
            ("R", 0.45, -0.5, 64.0),
            ("Sub1", 4.20, -3.0, 42.0),
        ] {
            graph.channels.insert(
                name.into(),
                make_chain(
                    name,
                    vec![
                        PluginConfigWrapper {
                            plugin_type: "gain".into(),
                            parameters: serde_json::json!({ "gain_db": gain }),
                        },
                        PluginConfigWrapper {
                            plugin_type: "delay".into(),
                            parameters: serde_json::json!({ "delay_ms": delay }),
                        },
                        PluginConfigWrapper {
                            plugin_type: "eq".into(),
                            parameters: serde_json::json!({
                                "filters": [
                                    {"filter_type": "peak", "freq": f1, "q": 4.2, "db_gain": -6.5},
                                    {"filter_type": "highshelf", "freq": 7000.0, "q": 0.8, "db_gain": -1.2}
                                ]
                            }),
                        },
                    ],
                ),
            );
        }

        let members =
            build_rme_totalmix_members(&graph, 48_000.0, Path::new("room_eq_totalmix.tmreq"))
                .unwrap();
        assert_eq!(members.len(), 2);
        let primary_xml = std::str::from_utf8(&members[0].bytes).unwrap();
        let (dec_l, dec_r) = parse_tmreq_preset(primary_xml).unwrap();
        assert_eq!(dec_l.bands[0].freq_hz, 58);
        assert_eq!(dec_l.vol_cal_tenths_db, -15);
        assert_eq!(dec_r.as_ref().unwrap().delay_hundredths_ms, 45);

        let sub_xml = std::str::from_utf8(&members[1].bytes).unwrap();
        let (dec_sub, dec_sub_r) = parse_tmreq_preset(sub_xml).unwrap();
        assert!(dec_sub_r.is_none());
        assert_eq!(dec_sub.delay_hundredths_ms, 420);
        assert_eq!(dec_sub.vol_cal_tenths_db, -30);
    }

    #[test]
    fn rejects_delay_above_42ms_and_excess_gain() {
        let mut graph = DspGraph::new("1.3.0");
        graph.channels.insert(
            "L".into(),
            make_chain(
                "L",
                vec![PluginConfigWrapper {
                    plugin_type: "delay".into(),
                    parameters: serde_json::json!({ "delay_ms": 50.0 }),
                }],
            ),
        );
        assert!(dsp_graph_to_rme_totalmix_state(&graph, 48_000.0).is_err());

        let mut graph2 = DspGraph::new("1.3.0");
        graph2.channels.insert(
            "L".into(),
            make_chain(
                "L",
                vec![PluginConfigWrapper {
                    plugin_type: "gain".into(),
                    parameters: serde_json::json!({ "gain_db": 5.0 }),
                }],
            ),
        );
        assert!(dsp_graph_to_rme_totalmix_state(&graph2, 48_000.0).is_err());
    }
}
