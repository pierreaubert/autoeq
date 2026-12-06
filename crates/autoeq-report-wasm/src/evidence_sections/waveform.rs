
use super::helpers::labelled_heading;
use crate::report_document::render_waveform_status;
use crate::report_table::ReportTable;
use serde_json::Value;

pub(super) fn waveform_status_html(data: &Value, label: &str) -> String {
    waveform_status(data, label).map_or_else(String::new, |table| render_waveform_status(&table))
}

pub(super) fn waveform_status(data: &Value, label: &str) -> Option<ReportTable> {
    let title = labelled_heading("Waveform-view availability", label);
    let unavailable = |reason: &str| {
        Some(ReportTable {
            title: title.clone(),
            note: format!("Unavailable: {reason}."),
            columns: Vec::new(),
            rows: Vec::new(),
        })
    };
    if !data.is_object() {
        return unavailable("malformed report data");
    }
    let metadata = &data["metadata"];
    if metadata.is_null() {
        return None;
    }
    if !metadata.is_object() {
        return unavailable("malformed waveform metadata");
    }
    // The legacy Python renderer treats an absent field as an old report with
    // no waveform-view stage. An explicit null remains malformed evidence.
    let outcomes = metadata.get("stage_outcomes")?;
    if !outcomes.is_array()
        || outcomes
            .as_array()
            .is_some_and(|items| items.iter().any(|item| !item.is_object()))
    {
        return unavailable("malformed stage outcomes");
    }
    let stages: Vec<_> = outcomes
        .as_array()
        .into_iter()
        .flatten()
        .filter(|stage| stage["stage"] == "waveform_views")
        .collect();
    if stages.is_empty() {
        return None;
    }
    if stages.len() != 1 {
        return unavailable("conflicting waveform diagnostics");
    }
    let channels = &data["channels"];
    let Some(channel_map) = channels.as_object() else {
        return unavailable("malformed waveform channel inventory");
    };
    if channel_map.values().any(|channel| !channel.is_object()) {
        return unavailable("malformed waveform channel inventory");
    }
    let checks = &stages[0]["checks"];
    let Some(checks) = checks.as_array() else {
        return unavailable("malformed waveform checks");
    };
    if checks.iter().any(|check| !check.is_object()) {
        return unavailable("malformed waveform checks");
    }
    let expected: std::collections::BTreeSet<_> = channel_map
        .keys()
        .flat_map(|channel| [format!("pre_ir:{channel}"), format!("post_ir:{channel}")])
        .collect();
    let ids: Vec<_> = checks
        .iter()
        .filter_map(|check| check["id"].as_str())
        .collect();
    let unique: std::collections::BTreeSet<_> = ids.iter().copied().collect();
    if ids.len() != checks.len()
        || ids.len() != expected.len()
        || unique.len() != ids.len()
        || unique
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            != expected.iter().map(String::as_str).collect()
    {
        return unavailable("waveform checks do not cover each channel and view exactly once");
    }
    let mut sorted = checks.iter().collect::<Vec<_>>();
    sorted.sort_by_key(|check| check["id"].as_str().unwrap_or_default());
    let mut rows = Vec::new();
    for check in sorted {
        let id = check["id"].as_str().unwrap_or_default();
        let Some((view, channel)) = id.split_once(':') else {
            return unavailable("waveform checks do not cover each channel and view exactly once");
        };
        let available = !channel_map[channel][view].is_null();
        let passed = check["passed"].as_bool();
        let state = match passed {
            Some(value) if available != value => {
                "Unavailable: recorded status and saved waveform disagree".to_string()
            }
            Some(true) => {
                let measured = view == "pre_ir"
                    && channel_map[channel]["t60_octaves"]["basis"] == "measured_room_ir";
                if measured {
                    "Measured room impulse response imported".to_string()
                } else if view == "post_ir" {
                    "Calculated impulse response saved — prediction after DSP".to_string()
                } else {
                    "Impulse response reconstructed from the input frequency response".to_string()
                }
            }
            Some(false) => format!(
                "Unavailable: {}",
                check["diagnostic"]
                    .as_str()
                    .filter(|value| !value.is_empty())
                    .unwrap_or("no reason recorded")
            ),
            None => "Unavailable: recorded status and saved waveform disagree".to_string(),
        };
        rows.push(vec![channel.into(), view.into(), state]);
    }
    Some(ReportTable {
        title,
        note: "An impulse response shows amplitude over time. Before DSP uses the imported room IR when supplied; otherwise it is reconstructed from the input response. After DSP is a calculated prediction, not a new microphone measurement. Available means the waveform was saved and can be plotted.".into(),
        columns: ["Channel", "View", "Status / reason"].map(String::from).into(),
        rows,
    })
}
