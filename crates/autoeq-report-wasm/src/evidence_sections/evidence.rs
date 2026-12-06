
use super::acceptance::acceptance_views_html;
use super::capture::capture_clock_qa_html;
use super::capture::capture_reflections_html;
use super::capture::capture_views_html;
use super::consts::group_delay;
use super::correction::correction_explanation_html;
use super::epa::epa_channel_block;
use super::epa::epa_summary;
use super::helpers::delta;
use super::helpers::finite;
use super::helpers::format_general;
use super::mixed::mixed_phase;
use super::playback::playback_status;
use super::resonance::resonance_summary_html;
use super::waveform::waveform_status_html;
use crate::report_document::diagnostic_html;
use crate::report_helpers::python_string;
use serde_json::{Value, json};

pub(super) fn evidence_band(value: &Value) -> Option<(f64, f64)> {
    let band = value.as_array()?;
    if band.len() != 2 {
        return None;
    }
    let low = finite(&band[0])?;
    let high = finite(&band[1])?;
    (low > 0.0 && low < high).then_some((low, high))
}

pub(super) fn evidence_band_label(band: (f64, f64)) -> String {
    for precision in [6, 10, 15, 17] {
        let low = format_general(band.0, precision);
        let high = format_general(band.1, precision);
        if low != high {
            return format!("{low}–{high} Hz");
        }
    }
    format!(
        "{}–{} Hz",
        format_general(band.0, 17),
        format_general(band.1, 17)
    )
}

pub(super) fn measurement_conditioning_history(stage: &Value) -> Vec<String> {
    let names = [
        (
            "source_overlap_alignment",
            "Aligned source grids within shared support",
        ),
        (
            "source_spatial_power_rms",
            "Averaged spatial magnitudes in the power domain (no averaged phase)",
        ),
        (
            "source_coherent_pressure_mean",
            "Computed a declared coherent pressure mean",
        ),
        (
            "roomeq_dense_grid_conditioning",
            "Executed the dense-grid conditioning policy",
        ),
    ];
    let mut details = Vec::new();
    for check in stage["checks"].as_array().into_iter().flatten() {
        if !check.is_object() || check["passed"] != true {
            continue;
        }
        let parsed = check["diagnostic"]
            .as_str()
            .and_then(|diagnostic| serde_json::from_str::<Value>(diagnostic).ok());
        let Some(payload) =
            parsed.filter(|payload| payload.is_object() && payload["receipt"].is_object())
        else {
            continue;
        };
        let Some(entries) = payload["receipt"]["entries"].as_array() else {
            continue;
        };
        let channel = payload["channel"].as_str().unwrap_or("unknown channel");
        if payload["source_snapshot_binding"] == "verified_parsed_curve_snapshot" {
            details.push(format!("Measurement preparation for {channel}: native response identities match the frozen input snapshot in source order; this does not authenticate the original recording."));
        }
        if entries.is_empty() {
            details.push(format!("Measurement preparation for {channel}: no numerical loading change recorded; this does not describe later processing."));
        }
        for entry in entries {
            if !entry.is_object() {
                continue;
            }
            let operation = entry["operation"].as_str().unwrap_or("unknown operation");
            let mut description = names
                .iter()
                .find(|(known, _)| *known == operation)
                .map(|(_, text)| *text)
                .map(str::to_string)
                .unwrap_or_else(|| format!("Recorded operation: {operation}"));
            if let Some(band) = evidence_band(&entry["parameters"]["declared_valid_band_hz"]) {
                description.push_str(&format!(
                    "; declared usable band {}",
                    evidence_band_label(band)
                ));
            }
            if !entry["parameters"]["input_bins"].is_null()
                && !entry["parameters"]["output_bins"].is_null()
            {
                description.push_str(&format!(
                    "; {} → {} bins",
                    python_string(&entry["parameters"]["input_bins"]),
                    python_string(&entry["parameters"]["output_bins"])
                ));
            }
            details.push(format!(
                "Measurement preparation for {channel}: {description}."
            ));
        }
    }
    if !details.is_empty() {
        details.push("Measurement preparation is partial recorded history, not proof of capture/calibration validity or complete conditioning lineage.".into());
    }
    details
}

/// Produces a display section from saved evidence and verified binding status.
///
/// # Errors
/// Returns an error for an unsupported builder or missing playback binding data.
pub fn evidence_section(request: &Value) -> Result<Value, String> {
    Ok(match request["builder"].as_str().unwrap_or_default() {
        "playback_status" => {
            if !request["binding_verified"].is_boolean() || !request["binding_reason"].is_string() {
                return Err("playback status requires a verified binding result and reason".into());
            }
            json!(playback_status(request))
        }
        "waveform_status" => json!(waveform_status_html(
            &request["data"],
            request["label"].as_str().unwrap_or_default()
        )),
        "capture_clock_qa" => json!(capture_clock_qa_html(&request["data"])),
        "capture_reflections" => json!(capture_reflections_html(&request["data"])),
        "modes_summary" => json!(resonance_summary_html(&request["data"])),
        "capture_views" => json!(capture_views_html(
            &request["report"],
            &request["verification"]
        )),
        "acceptance_views" => json!(acceptance_views_html(request)),
        "correction_explanation" => json!(correction_explanation_html(
            &request["data"],
            request["label"].as_str().unwrap_or_default(),
            request["binding_verified"].as_bool().unwrap_or(false),
            request["binding_reason"]
                .as_str()
                .unwrap_or("Payload binding evidence unavailable.")
        )),
        "group_delay" => json!(group_delay(&request["metadata"])),
        "mixed_phase" => json!(mixed_phase(&request["metadata"], &request["channels"])),
        "epa_channel" => json!(
            epa_channel_block(&request["epa"])
                .map(|block| diagnostic_html(&[block]))
                .unwrap_or_default()
        ),
        "epa_summary" => epa_summary(&request["metadata"]),
        "delta" => json!(
            delta(
                request["field"].as_str().unwrap_or_default(),
                &request["pre"],
                &request["post"]
            )
            .browser_html()
        ),
        other => return Err(format!("unsupported evidence section builder `{other}`")),
    })
}
