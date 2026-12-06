
use super::helpers::number;
use super::helpers::populated;
use super::helpers::ringing_pair;
use crate::report_document::{DiagnosticBlock, diagnostic_html};
use crate::report_helpers::{channel_sort_key, format_ms, python_string};
use crate::report_table::ReportTable;
use serde_json::Value;

pub(super) fn mixed_phase(metadata: &Value, channels: &Value) -> String {
    mixed_phase_block(metadata, channels)
        .map(|block| diagnostic_html(&[block]))
        .unwrap_or_default()
}

pub(crate) fn mixed_phase_block(metadata: &Value, channels: &Value) -> Option<DiagnosticBlock> {
    let phase = &metadata["mixed_phase_per_channel"];
    let mut masking = std::collections::BTreeMap::new();
    if let Some(channels) = channels.as_object() {
        for (name, channel) in channels {
            if populated(&channel["fir_temporal_masking"]) {
                masking.insert(name.clone(), &channel["fir_temporal_masking"]);
            }
        }
    } else if let Some(channels) = channels.as_array() {
        for channel in channels {
            if populated(&channel["channel"]) && populated(&channel["fir_temporal_masking"]) {
                masking.insert(
                    python_string(&channel["channel"]),
                    &channel["fir_temporal_masking"],
                );
            }
        }
    }
    let perceptual = &metadata["perceptual_metrics"];
    let pre = number(&perceptual["fir_pre_ringing_audible_db"]);
    let post = number(&perceptual["fir_post_ringing_audible_db"]);
    let penalty = number(&perceptual["fir_temporal_masking_penalty"]);
    if !populated(phase)
        && masking.is_empty()
        && pre.is_none()
        && post.is_none()
        && penalty.is_none()
    {
        return None;
    }
    let mut names: Vec<_> = phase
        .as_object()
        .into_iter()
        .flatten()
        .map(|(name, _)| name.clone())
        .chain(masking.keys().cloned())
        .collect();
    names.sort_by(|left, right| channel_sort_key(left).cmp(&channel_sort_key(right)));
    names.dedup();
    let mut rows = Vec::new();
    for name in names {
        let report = &phase[&name];
        let empty = Value::Null;
        let mask = masking.get(&name).copied().unwrap_or(&empty);
        let taps = if report["fir_taps"].is_i64()
            || report["fir_taps"].is_u64()
            || report["fir_taps"].is_boolean()
        {
            python_string(&report["fir_taps"])
        } else {
            "-".into()
        };
        let range = match (
            number(&report["residual_excess_phase_min_deg"]),
            number(&report["residual_excess_phase_max_deg"]),
        ) {
            (Some(low), Some(high)) => format!("{low:+.2}° to {high:+.2}°"),
            _ => "-".into(),
        };
        let rms = number(&report["residual_excess_phase_rms_deg"])
            .map(|value| format!("{value:.2}°"))
            .unwrap_or_else(|| "-".into());
        let penalty = number(&mask["penalty"])
            .map(|value| format!("{value:.3}"))
            .unwrap_or_else(|| "-".into());
        let delay = format_ms(report.get("estimated_delay_ms"));
        rows.push(vec![
            name,
            delay,
            taps,
            range,
            rms,
            format_ms(mask.get("main_time_ms")),
            ringing_pair(mask, "pre_ringing_peak_db", "pre_ringing_audible_db"),
            ringing_pair(mask, "post_ringing_peak_db", "post_ringing_audible_db"),
            penalty,
        ]);
    }
    let mut parts = Vec::new();
    if pre.is_some() || post.is_some() {
        parts.push(format!(
            "Worst audible pre/post ringing: {} / {}",
            pre.map(|value| format!("{value:+.2} dB"))
                .unwrap_or_else(|| "-".into()),
            post.map(|value| format!("{value:+.2} dB"))
                .unwrap_or_else(|| "-".into())
        ));
    }
    if let Some(penalty) = penalty {
        parts.push(format!("worst temporal masking penalty: {penalty:.3}"));
    }
    let note = if parts.is_empty() {
        String::new()
    } else {
        format!("{}.", parts.join("; "))
    };
    Some(DiagnosticBlock::MixedPhaseTable(ReportTable {
        title: "Mixed-Phase and FIR Timing".into(),
        note,
        columns: [
            "Channel",
            "Estimated delay",
            "FIR taps",
            "Residual phase range",
            "Residual RMS",
            "Main impulse",
            "Pre peak / audible",
            "Post peak / audible",
            "Penalty",
        ]
        .map(str::to_owned)
        .to_vec(),
        rows,
    }))
}
