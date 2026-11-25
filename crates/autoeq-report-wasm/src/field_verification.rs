//! Displays paired field measurements from a frozen commissioning session.
//!
//! The CLI owns the acoustic decision. The file host hashes the open graph
//! and the session files. This composer checks those observations against the
//! saved report before projecting its verdict into the native or HTML view.

// Rust guideline compliant 2026-10-09

use std::collections::{BTreeMap, BTreeSet};

use autoeq_core::payload_binding::PayloadBinding;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::report_document::{DiagnosticBlock, diagnostic_section};
use crate::report_table::ReportTable;

/// A field report accompanied by observations from the current session directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldAttachment {
    /// Exact field report produced by the commissioning CLI.
    pub report: Value,
    /// Binding computed independently from the displayed native graph.
    pub loaded_graph: PayloadBinding,
    /// Present-day SHA-256 of each requested relative file, or None when unavailable.
    pub files: BTreeMap<String, Option<String>>,
}

/// Preset arm to capture for a protected seat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetakeRole {
    /// Capture the baseline preset.
    Baseline,
    /// Capture the frozen candidate preset.
    Candidate,
    /// Capture another independent baseline repeat.
    BaselineRepeat,
}

/// A retake request presented from the quality owner's saved decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldRetakeRequest {
    /// Registered rig identifier.
    pub rig_id: String,
    /// Logical source identifier.
    pub source_id: String,
    /// Protected seat identifier.
    pub seat_id: String,
    /// Preset arm to capture.
    pub role: RetakeRole,
    /// Frozen preset identifier for the selected arm.
    pub preset_id: String,
    /// Frozen candidate identifier for the comparison.
    pub candidate_id: String,
    /// Why this seat and arm need another take, decided by the quality owner.
    pub reason: String,
}

/// Present the retake needs decided by `roomeq-quality` and saved by the CLI.
///
/// The quality owner decides which seat needs another take and why; this
/// composer only binds that saved decision to the verified report's rig,
/// source and preset identities. Reports saved before the decision was
/// recorded must be regenerated from the session.
///
/// # Errors
/// Rejects stale graphs, changed evidence, and incomplete identities.
pub fn retake_requests(
    attachment: &FieldAttachment,
    prepared: &crate::PreparedReportData,
) -> Result<Vec<FieldRetakeRequest>, String> {
    let data = verified(attachment, prepared, true)?;
    let identity = |key: &str| {
        data[key]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .ok_or_else(|| format!("Missing {key} identity."))
    };
    let rig = identity("rig_id")?;
    let source = identity("source_id")?;
    let candidate = identity("candidate_graph")?;
    let baseline = identity("baseline_graph")?;
    let needs = data["retake_needs"].as_array().ok_or(
        "This comparison predates saved retake decisions. Regenerate it from the session.",
    )?;
    let mut result = Vec::new();
    let mut seen = BTreeSet::new();
    for need in needs {
        let seat = need["seat_id"]
            .as_str()
            .filter(|seat| !seat.trim().is_empty())
            .ok_or("Missing retake seat identity.")?;
        let (role, preset) = match need["role"].as_str() {
            Some("baseline") => (RetakeRole::Baseline, &baseline),
            Some("candidate") => (RetakeRole::Candidate, &candidate),
            Some("baseline_repeat") => (RetakeRole::BaselineRepeat, &baseline),
            _ => return Err("Unknown retake arm in the saved decision.".into()),
        };
        if !seen.insert((seat.to_owned(), role)) {
            return Err("Duplicate retake decision for one seat and arm.".into());
        }
        let reason = need["reason"]
            .as_str()
            .filter(|reason| !reason.trim().is_empty())
            .ok_or("Missing retake reason in the saved decision.")?;
        result.push(FieldRetakeRequest {
            rig_id: rig.clone(),
            source_id: source.clone(),
            seat_id: seat.into(),
            role,
            preset_id: preset.clone(),
            candidate_id: candidate.clone(),
            reason: reason.into(),
        });
    }
    Ok(result)
}

/// Discriminator for the displayed graph before measurement overlays are hydrated.
pub const DISPLAY_GRAPH_CONTEXT: &str = "field-report-native-graph/v1";

/// Bind the native graph before a viewer hydrates its display curves.
pub fn graph_binding(graph: &Value, candidate: &str) -> PayloadBinding {
    let mut slim = graph.clone();
    if let Some(object) = slim.as_object_mut() {
        object.remove("correction_decisions");
    }
    PayloadBinding::new(&slim, candidate)
}

fn verified<'a>(
    attachment: &'a FieldAttachment,
    prepared: &crate::PreparedReportData,
    allow_missing_capture: bool,
) -> Result<&'a Value, String> {
    let report = &attachment.report;
    if report["version"] != "roomeq.field-session-report/v1" {
        return Err("Unrecognized commissioning report version.".into());
    }
    let data = &report["payload"];
    let candidate = data["candidate_graph"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("Missing candidate preset.")?;
    let binding: PayloadBinding = serde_json::from_value(report["payload_binding"].clone())
        .map_err(|_| "Missing commissioning report binding.")?;
    if !binding.matches(data, candidate) {
        return Err("The saved comparison changed. Regenerate it from the session.".into());
    }
    let matches_dataset = match prepared
        .provenance
        .as_ref()
        .and_then(|p| p["field_graph_sha256"].as_str())
    {
        Some(current) => {
            graph_binding(&data["native_graph"], DISPLAY_GRAPH_CONTEXT).sha256 == current
        }
        None => graph_binding(&prepared.graph, candidate) == attachment.loaded_graph,
    };
    if !data["native_graph"].is_object()
        || graph_binding(&data["native_graph"], candidate) != attachment.loaded_graph
        || !matches_dataset
    {
        return Err(
            "This comparison belongs to a different preset. Open the saved candidate graph.".into(),
        );
    }
    let protocol = &data["protocol"];
    if protocol["version"] != "field-decision-v1"
        || data["measured_decision"]["version"] != protocol["version"]
        || protocol["candidate_graph_id"] != candidate
        || protocol["baseline_graph_id"] != data["baseline_graph"]
        || protocol["source_id"] != data["source_id"]
        || protocol["rig_id"] != data["rig_id"]
        || data["stimulus_hash"].as_str().is_none_or(str::is_empty)
    {
        return Err("The measurement protocol does not identify this comparison.".into());
    }
    let deps = data["dependencies"]
        .as_array()
        .filter(|items| !items.is_empty())
        .ok_or("The report has no session file inventory. Reopen the original session.")?;
    let mut checked_digests = BTreeSet::new();
    for file in deps {
        let path = file["path"].as_str().ok_or("Invalid session file path.")?;
        let digest = file["sha256"]
            .as_str()
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or("Invalid session file digest.")?;
        if attachment.files.get(path).and_then(Option::as_deref) != Some(digest) {
            for seat in data["seat_inputs"].as_array().into_iter().flatten() {
                for (arm, label) in [
                    ("baseline", "baseline"),
                    ("candidate", "candidate"),
                    ("baseline_repeat", "baseline repeat"),
                ] {
                    let take = &seat[arm];
                    if take["content_digest"] == digest
                        && let (Some(source), Some(seat_id)) =
                            (take["source_id"].as_str(), take["seat_id"].as_str())
                    {
                        if allow_missing_capture {
                            checked_digests.insert(digest);
                            continue;
                        }
                        return Err(format!(
                            "Session file {path} changed or is missing. Restore it or repeat the {label} sweep for source {source} at seat {seat_id}."
                        ));
                    }
                }
            }
            if allow_missing_capture && checked_digests.contains(digest) {
                continue;
            }
            return Err(format!(
                "Session file {path} changed or is missing. Restore it and reopen the comparison."
            ));
        }
        checked_digests.insert(digest);
    }
    for (key, label) in [
        ("graph_sha256", "candidate preset"),
        ("protocol_sha256", "comparison protocol"),
    ] {
        if !data[key]
            .as_str()
            .is_some_and(|digest| checked_digests.contains(digest))
        {
            return Err(format!(
                "The session inventory is missing the {label} file."
            ));
        }
    }
    for seat in data["seat_inputs"].as_array().into_iter().flatten() {
        for arm in ["baseline", "candidate", "baseline_repeat"] {
            let take = &seat[arm];
            if !take.is_null()
                && !take["content_digest"]
                    .as_str()
                    .is_some_and(|digest| checked_digests.contains(digest))
            {
                return Err(format!(
                    "The session inventory is missing a {arm} take for seat {}.",
                    seat["seat_id"].as_str().unwrap_or("unknown")
                ));
            }
        }
    }
    Ok(data)
}

fn number(value: &Value, signed: bool) -> String {
    value.as_f64().map_or_else(
        || "—".into(),
        |v| {
            if signed {
                format!("{v:+.2}")
            } else {
                format!("{v:.2}")
            }
        },
    )
}

fn notes(value: &Value) -> Vec<String> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect()
}

fn display(data: &Value) -> Result<(Value, Vec<Value>), String> {
    let decision = &data["measured_decision"];
    let (title, action) = match decision["decision"].as_str() {
        Some("accept") if data["provenance"]["operator_observed"] == true => (
            "Measured improvement",
            "Keep the tested preset for the declared source, seats and band.",
        ),
        Some("retain_baseline") if data["provenance"]["operator_observed"] == true => (
            "Retain the baseline preset",
            "Review the seat limits and repeat the affected measurement before changing the preset.",
        ),
        Some("insufficient_evidence") => (
            "Insufficient field evidence",
            "Collect the missing controls or verify playback and regenerate the comparison.",
        ),
        _ => return Err("The report has no eligible measured decision.".into()),
    };
    let protocol = &data["protocol"];
    let source = data["source_id"]
        .as_str()
        .ok_or("Missing comparison source.")?;
    let candidate = data["candidate_graph"]
        .as_str()
        .ok_or("Missing candidate preset.")?;
    let results = decision["seats"]
        .as_array()
        .ok_or("Missing per-seat results.")?;
    // One-screen commissioning header: deployed preset, seats actually
    // checked, worst change with its uncertainty, and one next action.
    let checked: Vec<&str> = results
        .iter()
        .filter(|result| result["improvement_db"].is_number())
        .filter_map(|result| result["seat_id"].as_str())
        .collect();
    let declared = protocol["seats"].as_array().map_or(0, Vec::len);
    let next_action = data["retake_needs"]
        .as_array()
        .and_then(|needs| needs.first())
        .and_then(|need| {
            let seat = need["seat_id"].as_str()?;
            let reason = need["reason"].as_str()?;
            let arm = match need["role"].as_str() {
                Some("candidate") => "candidate",
                Some("baseline_repeat") => "baseline repeat",
                _ => "baseline",
            };
            Some(format!(
                "Next: repeat the {arm} sweep for source {source} at seat {seat} — {reason}."
            ))
        })
        .unwrap_or_else(|| action.to_string());
    let mut blocks = vec![
        DiagnosticBlock::MajorHeading(title.into()),
        DiagnosticBlock::Paragraph(format!(
            "Source {source} · preset {candidate} · {}–{} Hz. \
             Seats checked {} of {declared}: {}. {next_action}",
            number(&protocol["band_hz"][0], false),
            number(&protocol["band_hz"][1], false),
            checked.len(),
            if checked.is_empty() {
                "none".to_string()
            } else {
                checked.join(", ")
            },
        )),
    ];
    if let Some(worst) = decision["worst_protected_seat"].as_str() {
        let worst_result = results
            .iter()
            .find(|result| result["seat_id"].as_str() == Some(worst));
        let uncertainty = worst_result.map_or_else(String::new, |result| {
            format!(
                " Repeat difference {} dB; required benefit {} dB.",
                number(&result["baseline_repeat_difference_db"], false),
                number(&result["required_improvement_db"], false)
            )
        });
        blocks.push(DiagnosticBlock::Paragraph(format!(
            "Worst protected seat {worst} · {} dB change in target error.{uncertainty}",
            number(&decision["worst_protected_improvement_db"], true)
        )));
    }
    if data["provenance"]["operator_observed"] == true {
        let playback = &data["provenance"];
        blocks.push(DiagnosticBlock::Caption(format!(
            "The operator observed playback and routing on {} at {} Hz. Observed output {} dBFS against a limit of {} dBFS.",
            playback["endpoint"].as_str().unwrap_or("an unspecified endpoint"),
            playback["sample_rate_hz"].as_u64().map_or_else(|| "—".into(), |hz| hz.to_string()),
            number(&playback["observed_output_dbfs"], false), number(&protocol["max_output_dbfs"], false),
        )));
    }
    let mut reasons = notes(&decision["reasons"]);
    let mut rows = Vec::new();
    let mut band_rows = Vec::new();
    for result in results {
        let seat = result["seat_id"].as_str().ok_or("Missing seat identity.")?;
        rows.push(vec![
            seat.to_owned(),
            number(&result["baseline_residual_db"], false),
            number(&result["candidate_residual_db"], false),
            number(&result["improvement_db"], true),
            number(&result["baseline_repeat_difference_db"], false),
            number(&result["required_improvement_db"], false),
            number(&result["candidate_worst_abs_residual_db"], false),
            number(&result["candidate_worst_frequency_hz"], false),
        ]);
        for band in result["out_of_band"].as_array().into_iter().flatten() {
            band_rows.push(vec![
                seat.to_owned(),
                number(&band["band_hz"][0], false),
                number(&band["band_hz"][1], false),
                number(&band["change_rms_db"], false),
            ]);
        }
        reasons.extend(
            notes(&result["reasons"])
                .into_iter()
                .map(|reason| format!("{seat}: {reason}")),
        );
    }
    blocks.push(DiagnosticBlock::DecisionTable(ReportTable {
        title: "Paired seat measurements".into(),
        note: "Positive change means lower target error. Levels share the saved calibration. A dash indicates missing evidence.".into(),
        columns: ["Seat", "Baseline error (dB)", "Candidate error (dB)", "Change (dB)",
            "Repeat difference (dB)", "Required benefit (dB)", "Worst residual (dB)", "At (Hz)"]
            .into_iter().map(str::to_owned).collect(), rows,
    }));
    if !band_rows.is_empty() {
        blocks.push(DiagnosticBlock::DecisionTable(ReportTable {
            title: "Changes outside the correction band".into(),
            note: "RMS difference between the paired calibrated sweeps.".into(),
            columns: ["Seat", "From (Hz)", "To (Hz)", "Change (dB)"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            rows: band_rows,
        }));
    }
    if !reasons.is_empty() {
        blocks.push(DiagnosticBlock::EvidenceList(reasons));
    }
    let mut figures = Vec::new();
    for seat in data["seat_inputs"].as_array().into_iter().flatten() {
        let mut series = Vec::new();
        for (key, label, color) in [
            ("baseline", "Baseline", "#d55e00"),
            ("candidate", "Candidate", "#0072b2"),
        ] {
            let take = &seat[key];
            if take["evidence_class"] == "independent_measured"
                && take["frequencies_hz"] == protocol["frequencies_hz"]
                && take["spl_db"]
                    .as_array()
                    .zip(protocol["frequencies_hz"].as_array())
                    .is_some_and(|(a, b)| !a.is_empty() && a.len() == b.len())
            {
                series.push(json!({"name":label,"color":color,"x":take["frequencies_hz"],"y":take["spl_db"]}));
            }
        }
        if series.is_empty() {
            continue;
        }
        series.push(json!({"name":"Target","color":"#808080","dash":"dash","x":protocol["frequencies_hz"],"y":protocol["target_db"]}));
        let label = seat["seat_id"].as_str().ok_or("Missing measured seat.")?;
        figures.push(json!({"kind":"figure","tab":null,
            "field_measurement":{"source_id":source,"seat_id":label},
            "figure":{"title":format!("{source} · {label} · calibrated sweeps"),
            "x":{"label":"Frequency (Hz)","scale":"log"},"y":{"label":"Level (dB SPL)"},"series":series}}));
    }
    Ok((diagnostic_section(blocks), figures))
}

pub(crate) fn sections(
    attachment: &FieldAttachment,
    prepared: &crate::PreparedReportData,
) -> (Value, Vec<Value>, Value) {
    match verified(attachment, prepared, false).and_then(display) {
        Ok((summary, figures)) => (
            summary,
            figures,
            json!({"section":"field_verification","status":"available"}),
        ),
        Err(reason) => (
            diagnostic_section(vec![
                DiagnosticBlock::MajorHeading("Field comparison unavailable".into()),
                DiagnosticBlock::Paragraph(reason.clone()),
            ]),
            Vec::new(),
            json!({"section":"field_verification","status":"unavailable","reason":reason}),
        ),
    }
}

#[cfg(test)]
mod retake_tests {
    use super::*;

    #[test]
    fn retakes_preserve_protected_identity_and_refuse_stale_graph_or_protocol() {
        let graph = json!({"channels": {}});
        let graph_hash = "a".repeat(64);
        let protocol_hash = "b".repeat(64);
        let capture_hash = "c".repeat(64);
        let payload = json!({"candidate_graph":"candidate", "baseline_graph":"baseline", "source_id":"left", "rig_id":"rig-a", "stimulus_hash":"stim", "native_graph":graph,
            "graph_sha256":graph_hash,"protocol_sha256":protocol_hash,
            "protocol":{"version":"field-decision-v1","candidate_graph_id":"candidate","baseline_graph_id":"baseline","source_id":"left","rig_id":"rig-a","seats":[{"seat_id":"protected","protected":true},{"seat_id":"unprotected","protected":false}]},
            "measured_decision":{"version":"field-decision-v1"}, "retake_needs":[{"seat_id":"protected","role":"candidate","reason":"candidate take missing"},{"seat_id":"protected","role":"baseline_repeat","reason":"baseline repeat take missing"}],
            "seat_inputs":[{"seat_id":"protected","candidate":{"source_id":"left","seat_id":"protected","content_digest":capture_hash}}],
            "dependencies":[{"path":"graph.json","sha256":graph_hash},{"path":"protocol.json","sha256":protocol_hash},{"path":"take.wav","sha256":capture_hash}]});
        let prepared = crate::PreparedReportData::new(
            graph.clone(),
            None,
            None,
            None,
            json!({"schema_version":1,"state":"not_configured","target":null}),
            None,
        )
        .unwrap();
        let mut attachment = FieldAttachment {
            report: json!({"version":"roomeq.field-session-report/v1", "payload":payload, "payload_binding":PayloadBinding::new(&payload,"candidate")}),
            loaded_graph: graph_binding(&graph, "candidate"),
            files: BTreeMap::from([
                ("graph.json".into(), Some(graph_hash)),
                ("protocol.json".into(), Some(protocol_hash)),
                ("take.wav".into(), None),
            ]),
        };
        let requests = retake_requests(&attachment, &prepared).unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].seat_id, "protected");
        assert_eq!(requests[0].rig_id, "rig-a");
        assert_eq!(requests[0].preset_id, "candidate");
        assert_eq!(requests[0].reason, "candidate take missing");
        assert_eq!(requests[1].role, RetakeRole::BaselineRepeat);
        assert_eq!(requests[1].preset_id, "baseline");
        attachment.files.insert("protocol.json".into(), None);
        assert!(retake_requests(&attachment, &prepared).is_err());
        attachment
            .files
            .insert("protocol.json".into(), Some("b".repeat(64)));
        attachment.loaded_graph = graph_binding(&json!({"channels":{"other":{}}}), "candidate");
        assert!(retake_requests(&attachment, &prepared).is_err());
    }

    fn same_label_report(
        gain_db: f64,
        candidate_id: &str,
    ) -> (FieldAttachment, crate::PreparedReportData) {
        // Both presets name their only channel "left"; only the graph
        // bytes (here one gain value) tell them apart.
        let graph = json!({"channels": {"left": {"plugins": [
            {"plugin_type": "gain", "parameters": {"gain_db": gain_db}}]}}});
        let graph_hash = "a".repeat(64);
        let protocol_hash = "b".repeat(64);
        let capture_hash = "c".repeat(64);
        let payload = json!({"candidate_graph":candidate_id, "baseline_graph":"baseline", "source_id":"left", "rig_id":"rig-a", "stimulus_hash":"stim", "native_graph":graph,
            "graph_sha256":graph_hash,"protocol_sha256":protocol_hash,
            "protocol":{"version":"field-decision-v1","candidate_graph_id":candidate_id,"baseline_graph_id":"baseline","source_id":"left","rig_id":"rig-a","band_hz":[20.0,20000.0],"frequencies_hz":[],"target_db":[],"max_output_dbfs":-1.0,"seats":[{"seat_id":"protected","protected":true}]},
            "measured_decision":{"version":"field-decision-v1","decision":"insufficient_evidence","seats":[],"reasons":[]},
            "retake_needs":[],
            "provenance":{"operator_observed":false},
            "seat_inputs":[{"seat_id":"protected","candidate":{"source_id":"left","seat_id":"protected","content_digest":capture_hash}}],
            "dependencies":[{"path":"graph.json","sha256":graph_hash},{"path":"protocol.json","sha256":protocol_hash},{"path":"take.wav","sha256":capture_hash}]});
        let prepared = crate::PreparedReportData::new(
            graph.clone(),
            None,
            None,
            None,
            json!({"schema_version":1,"state":"not_configured","target":null}),
            None,
        )
        .unwrap();
        let attachment = FieldAttachment {
            report: json!({"version":"roomeq.field-session-report/v1", "payload":payload, "payload_binding":PayloadBinding::new(&payload,candidate_id)}),
            loaded_graph: graph_binding(&graph, candidate_id),
            files: BTreeMap::from([
                ("graph.json".into(), Some(graph_hash)),
                ("protocol.json".into(), Some(protocol_hash)),
                ("take.wav".into(), Some(capture_hash)),
            ]),
        };
        (attachment, prepared)
    }

    #[test]
    fn commissioning_header_names_checked_seats_uncertainty_and_next_action() {
        let (mut attachment, prepared) = same_label_report(-1.0, "candidate-a");
        let payload = attachment.report["payload"].clone();
        let mut payload = payload;
        payload["measured_decision"] = json!({"version":"field-decision-v1","decision":"insufficient_evidence",
            "worst_protected_seat":"protected","worst_protected_improvement_db":-1.25,
            "seats":[{"seat_id":"protected","baseline_residual_db":4.0,"candidate_residual_db":5.25,
                "improvement_db":-1.25,"baseline_repeat_difference_db":0.4,"required_improvement_db":0.9,
                "candidate_worst_abs_residual_db":6.0,"candidate_worst_frequency_hz":63.0,"out_of_band":[],"reasons":[]}],
            "reasons":[]});
        payload["retake_needs"] =
            json!([{"seat_id":"protected","role":"candidate","reason":"candidate take missing"}]);
        attachment.report = json!({"version":"roomeq.field-session-report/v1", "payload":payload,
            "payload_binding":PayloadBinding::new(&payload,"candidate-a")});
        let (summary, _, status) = sections(&attachment, &prepared);
        assert_eq!(status["status"], "available", "{status}");
        let text = summary.to_string();
        assert!(text.contains("Seats checked 1 of 1: protected"), "{text}");
        assert!(text.contains("Worst protected seat protected"), "{text}");
        assert!(text.contains("Repeat difference 0.40 dB"), "{text}");
        assert!(text.contains("required benefit 0.90 dB"), "{text}");
        assert!(
            text.contains("Next: repeat the candidate sweep for source left at seat protected"),
            "{text}"
        );
    }

    #[test]
    fn same_channel_label_presets_reopen_only_their_own_comparison() {
        let (attachment_a, prepared_a) = same_label_report(-1.0, "candidate-a");
        let (attachment_b, prepared_b) = same_label_report(-2.0, "candidate-b");

        let (summary_a, _, status_a) = sections(&attachment_a, &prepared_a);
        let (summary_b, _, status_b) = sections(&attachment_b, &prepared_b);
        assert_eq!(status_a["status"], "available");
        assert_eq!(status_b["status"], "available");
        // Distinct comparisons: each summary names its own preset.
        assert!(summary_a.to_string().contains("candidate-a"), "{summary_a}");
        assert!(summary_b.to_string().contains("candidate-b"), "{summary_b}");
        assert!(!summary_a.to_string().contains("candidate-b"));

        // Cross-opening either same-label preset against the other
        // preset's report must refuse, never borrow its comparison.
        let (_, _, cross_a) = sections(&attachment_a, &prepared_b);
        let (_, _, cross_b) = sections(&attachment_b, &prepared_a);
        assert_eq!(cross_a["status"], "unavailable", "{cross_a}");
        assert_eq!(cross_b["status"], "unavailable", "{cross_b}");
    }
}
