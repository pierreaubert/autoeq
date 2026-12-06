use super::extract::{extract_eq_filters, extract_gain_db};
use super::helpers::easyeffects_band;
use super::types::BiquadExport;
use roomeq_model::{ChannelDspChain, DspGraph};
use serde_json::{Map, Value, json};

/// EasyEffects has two output banks. Other layouts can supply a common preset
/// only when every channel asks for the same chain.
pub(super) fn channel_pair(
    graph: &DspGraph,
) -> anyhow::Result<(&ChannelDspChain, &ChannelDspChain)> {
    let channels = &graph.channels;
    if channels.len() == 2
        && let Some(left) = channels.get("left").or_else(|| channels.get("L"))
        && let Some(right) = channels.get("right").or_else(|| channels.get("R"))
    {
        return Ok((left, right));
    }
    let mut chains = channels.values();
    let first = chains
        .next()
        .ok_or_else(|| anyhow::anyhow!("EasyEffects export requires at least one channel"))?;
    for chain in chains {
        let same = first.plugins.len() == chain.plugins.len()
            && first
                .plugins
                .iter()
                .zip(&chain.plugins)
                .all(|(a, b)| a.plugin_type == b.plugin_type && a.parameters == b.parameters);
        anyhow::ensure!(
            same,
            "EasyEffects needs exactly one left (left or L) and one right (right or R) channel to preserve different per-channel DSP chains"
        );
    }
    Ok((first, first))
}

fn input_gain_and_balance(left_db: f64, right_db: f64) -> (f64, f64) {
    if left_db == right_db {
        return (left_db, 0.0);
    }
    // LSP scales the two amplitudes by (1 - balance/100) and (1 + balance/100).
    let left = 10.0_f64.powf(left_db / 20.0);
    let right = 10.0_f64.powf(right_db / 20.0);
    (
        20.0 * ((left + right) * 0.5).log10(),
        100.0 * (right - left) / (left + right),
    )
}

fn band_bank(
    filters: &[BiquadExport],
    slots: usize,
    max_hz: f64,
) -> anyhow::Result<Map<String, Value>> {
    (0..slots)
        .map(|i| {
            Ok((
                format!("band{i}"),
                easyeffects_band(filters.get(i), max_hz)?,
            ))
        })
        .collect()
}

pub(super) fn render(graph: &DspGraph, sample_rate: f64) -> anyhow::Result<String> {
    anyhow::ensure!(
        sample_rate.is_finite() && sample_rate > 0.0,
        "EasyEffects requires a finite positive playback sample rate"
    );
    let (left, right) = channel_pair(graph)?;
    let (input_gain, balance) = input_gain_and_balance(
        extract_gain_db(&left.plugins)?,
        extract_gain_db(&right.plugins)?,
    );
    let left_filters = extract_eq_filters(&left.plugins)?;
    let right_filters = extract_eq_filters(&right.plugins)?;
    // Both banks share one slot count. Explicit Off bands clear the previous preset.
    let slots = left_filters.len().max(right_filters.len()).max(1);
    let max_hz = (0.49 * sample_rate).min(24_000.0);
    let left = band_bank(&left_filters, slots, max_hz)?;
    let right = band_bank(&right_filters, slots, max_hz)?;
    Ok(serde_json::to_string_pretty(&json!({
        "output": {
            "plugins_order": ["equalizer#0"], "blocklist": [],
            "equalizer#0": {
                "bypass": false, "mode": "IIR", "split-channels": left != right,
                "input-gain": input_gain, "output-gain": 0.0, "balance": balance,
                "pitch-left": 0.0, "pitch-right": 0.0,
                "num-bands": slots, "left": left, "right": right,
            }
        }
    }))?)
}
