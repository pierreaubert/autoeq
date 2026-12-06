
use super::helpers::number;
use super::helpers::populated;
use crate::report_helpers::{escape_html, format_ms, python_string};
use serde_json::Value;

pub(super) const OK: &str = "#2ecc71";

pub(super) const BAD: &str = "#e74c3c";

pub(super) const EMPTY_CELL: &str = "<td style=\"color:#999\">-</td>";

pub(super) fn group_delay(metadata: &Value) -> String {
    let gd = &metadata["group_delay"];
    if !populated(gd) {
        return EMPTY_CELL.repeat(5);
    }
    let advisory = gd
        .get("advisory")
        .map(python_string)
        .unwrap_or_else(|| "-".into());
    let advisory_color = if advisory == "success" { OK } else { "#b9770e" };
    let applied = gd["applied"].as_bool();
    let applied_str = match applied {
        Some(true) => "yes",
        Some(false) => "no",
        None => "-",
    };
    let applied_color = if applied == Some(true) { OK } else { "#999" };
    let improvement = number(&gd["improvement_db"]);
    let improvement_str = improvement
        .map(|value| format!("{value:+.2} dB"))
        .unwrap_or_else(|| "-".into());
    let improvement_color = if improvement.is_some_and(|value| value >= 0.0) {
        OK
    } else {
        BAD
    };
    // Python counts integer entries, including booleans, but excludes float entries.
    let ap_total: i128 = gd["per_channel_ap_count"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|value| {
            value
                .as_i64()
                .map(i128::from)
                .or_else(|| value.as_u64().map(i128::from))
                .or_else(|| value.as_bool().map(i128::from))
        })
        .sum();
    let coherence = number(&gd["mean_coherence"])
        .map(|value| format!(", coh={value:.2}"))
        .unwrap_or_default();
    format!(
        "<td style=\"color:{advisory_color};font-weight:600\">{}</td><td style=\"color:{applied_color};font-weight:600\">{applied_str}</td><td>{} → {}</td><td style=\"color:{improvement_color};font-weight:600\">{improvement_str}</td><td>{ap_total}{coherence}</td>",
        escape_html(&advisory),
        format_ms(gd.get("sum_gd_pre_rms_ms")),
        format_ms(gd.get("sum_gd_post_rms_ms"))
    )
}

pub(crate) const EPA_FIELDS: &[(&str, &str, usize)] = &[
    ("preference", "Preference", 2),
    ("evaluation", "Evaluation", 2),
    ("potency", "Potency", 2),
    ("activity", "Activity", 2),
    ("sharpness_acum", "Sharpness (acum)", 2),
    ("roughness", "Roughness", 3),
    ("total_loudness_sone", "Total loudness (sone)", 2),
    ("loudness_balance", "Loudness balance", 3),
];
