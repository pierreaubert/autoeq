
use super::evidence::evidence_band;
use super::evidence::evidence_band_label;
use super::evidence::measurement_conditioning_history;
use super::k4::k4_decision_text;
use super::k4::k4_frequency_text;
use super::k4::k4_reason_text;
use super::k4::k4_scope_text;
use super::helpers::finite;
use super::helpers::format_general;
use super::helpers::labelled_heading;
use super::helpers::output_loss_table;
use super::helpers::populated;
use super::helpers::verification_items;
use crate::report_document::{
    DiagnosticBlock, DiagnosticIntroduction, DiagnosticSectionStyle, diagnostic_section,
    section_fragment,
};
use crate::report_helpers::python_string;
use crate::report_table::ReportTable;
use serde_json::{Value, json};

pub(super) fn correction_ledger(
    data: &Value,
    verified: bool,
    binding_reason: &str,
) -> (Vec<DiagnosticBlock>, Vec<String>) {
    let ledger = &data["correction_decisions"];
    let Some(decisions) = ledger["decisions"]
        .as_array()
        .filter(|items| !items.is_empty())
    else {
        return (Vec::new(), Vec::new());
    };
    let metadata = &data["metadata"];
    let acceptance = &metadata["correction_acceptance"];
    let delivery_blocked =
        acceptance["decision"] == "identity_fallback" || acceptance["outcome"] == "rejected";
    let delivered = metadata["delivered_graph_identity"]
        .as_str()
        .filter(|value| !value.trim().is_empty());
    let final_records = decisions
        .iter()
        .filter(|record| record.is_object() && record["stage"] == "final")
        .collect::<Vec<_>>();
    let identities = final_records
        .iter()
        .filter_map(|record| {
            record["final_graph_identity"]
                .as_str()
                .filter(|value| !value.trim().is_empty())
        })
        .collect::<std::collections::BTreeSet<_>>();
    let disagree = identities.len() > 1;
    let payload_identity = ledger["payload_binding"]["graph_identity"]
        .as_str()
        .unwrap_or("");
    let binding_invalid = !verified
        || disagree
        || final_records
            .iter()
            .any(|record| record["final_graph_identity"].as_str() != Some(payload_identity))
        || delivered.is_some_and(|value| value != payload_identity);
    let mut rows = Vec::new();
    let mut history = Vec::new();
    for record in decisions {
        if !record.is_object() {
            history.push(
                "Unverified decision record: unreadable entry; not delivered correction.".into(),
            );
            continue;
        }
        let Some(decision_id) = record["decision_id"]
            .as_str()
            .filter(|value| !value.trim().is_empty())
        else {
            history.push(
                "Unverified decision record: missing decision ID; not delivered correction.".into(),
            );
            continue;
        };
        let scope = k4_scope_text(record);
        let frequency = k4_frequency_text(record);
        let mut decision = k4_decision_text(record);
        let mut reason = k4_reason_text(record);
        if record["stage"] != "final" {
            history.push(format!("Provisional record {decision_id} ({scope}; {frequency}; {decision}): {reason} Final reconciled records above take precedence."));
            continue;
        }
        let identity = record["final_graph_identity"].as_str().unwrap_or("");
        if delivery_blocked
            && matches!(
                record["status"].as_str(),
                Some("applied" | "already_acceptable" | "constrained")
            )
        {
            decision.push_str(" (not delivered correction)");
            reason
                .push_str(" Final rejection or identity fallback overrides this candidate record.");
        }
        let row_verified = verified
            && identity == payload_identity
            && !identity.trim().is_empty()
            && !disagree
            && delivered.is_none_or(|value| identity == value);
        if !row_verified {
            decision.push_str(" (unverified; not a delivery claim)");
            reason.push(' ');
            reason.push_str(binding_reason);
            if identity.trim().is_empty() {
                reason.push_str(" Unverified: final record without a delivered-graph identity is not a delivery claim.");
            } else if disagree {
                reason.push_str(" Unverified: final records disagree on the delivered-graph identity; the explanation cannot be bound to one delivered graph.");
            } else if delivered.is_some_and(|value| identity != value) || verified {
                reason.push_str(" Unverified: record identity does not match the recorded delivered graph; not displayed as applied.");
            }
        }
        rows.push(vec![scope, frequency, decision, reason]);
    }
    if rows.is_empty() && history.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let statuses: [(&str, &[&str]); 3] = [
        ("applied", &["applied", "already_acceptable", "constrained"]),
        ("reverted", &["reverted"]),
        (
            "withheld",
            &[
                "insufficient_evidence",
                "outside_scope",
                "unresolved",
                "advisory",
            ],
        ),
    ];
    let set_labels = [
        ("applied", "applied delivery claims"),
        ("reverted", "reverted (rolled back; not delivered)"),
        ("provisional", "provisional history (not delivery claims)"),
        ("withheld", "withheld (final rows without delivery)"),
    ];
    let mut set_ids: std::collections::BTreeMap<&str, Vec<String>> =
        ["applied", "reverted", "provisional", "withheld"]
            .into_iter()
            .map(|key| (key, Vec::new()))
            .collect();
    let mut set_reasons: std::collections::BTreeMap<&str, Vec<String>> =
        ["applied", "reverted", "provisional", "withheld"]
            .into_iter()
            .map(|key| (key, Vec::new()))
            .collect();
    for record in decisions {
        if !record.is_object() {
            set_ids
                .get_mut("provisional")
                .unwrap()
                .push("unreadable entry".into());
            continue;
        }
        let id = record["decision_id"]
            .as_str()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or("missing decision ID")
            .to_string();
        let bucket = if record["stage"] != "final" {
            "provisional"
        } else {
            statuses
                .iter()
                .find(|(_, allowed)| allowed.iter().any(|status| record["status"] == *status))
                .map(|(bucket, _)| *bucket)
                .unwrap_or("withheld")
        };
        let bucket = if (delivery_blocked || binding_invalid) && bucket == "applied" {
            "withheld"
        } else {
            bucket
        };
        set_ids.get_mut(bucket).unwrap().push(id);
        if let Some(codes) = record["reason_codes"].as_array() {
            for code in codes
                .iter()
                .map(python_string)
                .filter(|value| !value.trim().is_empty())
            {
                let reasons = set_reasons.get_mut(bucket).unwrap();
                if !reasons.contains(&code) {
                    reasons.push(code);
                }
            }
        }
    }
    let summary_rows = set_labels
        .iter()
        .map(|(bucket, label)| {
            let ids = set_ids[*bucket].join(", ");
            let ids = if ids.is_empty() { "none" } else { &ids };
            let reasons = &set_reasons[*bucket];
            let why = if reasons.is_empty() {
                " No reason recorded.".into()
            } else {
                format!(" Reasons: {}.", reasons.join(", "))
            };
            format!("{} {label} ({ids}).{why}", set_ids[*bucket].len())
        })
        .collect();
    let mut blocks = vec![
        DiagnosticBlock::Heading("Recorded final correction decisions".into()),
        DiagnosticBlock::Subheading("Final acceptance sets:".into()),
        DiagnosticBlock::AcceptanceSets(summary_rows),
        DiagnosticBlock::Emphasis(binding_reason.into()),
    ];
    if disagree {
        blocks.push(DiagnosticBlock::Emphasis("Final records disagree on the delivered-graph identity; this explanation is unverified and nothing below is shown as delivered.".into()));
    }
    if rows.is_empty() {
        blocks.push(DiagnosticBlock::Paragraph("No final reconciled decisions recorded; provisional history below is not delivered correction.".into()));
    } else {
        blocks.push(DiagnosticBlock::DecisionTable(ReportTable {
            title: String::new(),
            note: String::new(),
            columns: ["Channel / output / seat", "Frequency", "Decision", "Why"]
                .map(str::to_owned)
                .to_vec(),
            rows,
        }));
    }
    (blocks, history)
}

pub(super) fn correction_explanation_html(
    data: &Value,
    label: &str,
    binding_verified: bool,
    binding_reason: &str,
) -> String {
    section_fragment(correction_explanation_section(
        data,
        label,
        binding_verified,
        binding_reason,
    ))
    .expect("correction explanation is serialized by AutoEQ")
}

pub(super) fn correction_explanation_section(
    data: &Value,
    label: &str,
    binding_verified: bool,
    binding_reason: &str,
) -> Value {
    let metadata = &data["metadata"];
    let acceptance = &metadata["correction_acceptance"];
    let quality = &acceptance["acoustic_quality"];
    let optimizer = &metadata["effective_config"]["optimizer"];
    let requested = if optimizer["correction_band"].is_null() {
        evidence_band(&json!([optimizer["min_freq"], optimizer["max_freq"]]))
    } else {
        evidence_band(&json!([
            optimizer["correction_band"]["min_hz"],
            optimizer["correction_band"]["max_hz"]
        ]))
    };
    let recorded = evidence_band(&quality["correction_band_hz"]);
    let mut observation = evidence_band(
        &optimizer["min_freq"]
            .as_f64()
            .zip(optimizer["max_freq"].as_f64())
            .map(|(a, b)| json!([a, b]))
            .unwrap_or(Value::Null),
    );
    observation = evidence_band(&quality["evaluated_band_hz"]).or(observation);
    let mut rows = Vec::new();
    let outcome = acceptance["outcome"].as_str();
    let mut outcome_message = match outcome {
        Some("accepted") if acceptance["accepted"] != true || acceptance["decision"] != "accepted" => "The acceptance record is incomplete or inconsistent; final correction is not verified.".to_string(),
        Some("accepted") => "The final correction passed the recorded acceptance checks. This is not a listening-benefit claim.".into(),
        Some("unchanged") => "The final outcome is unchanged; earlier correction attempts are not proof of delivered correction.".into(),
        Some("rejected") => "The final correction was rejected. Earlier applied stages do not establish an accepted result.".into(),
        Some("insufficient_evidence") => "The available evidence was insufficient to accept the final correction.".into(),
        _ => "No final correction decision was recorded.".into(),
    };
    if matches!(outcome, Some("accepted" | "unchanged"))
        && populated(&data["correction_decisions"])
        && !binding_verified
    {
        outcome_message = format!(
            "Recorded outcome: {}; not verified for this payload. {binding_reason}",
            outcome.unwrap_or_default()
        );
    }
    if acceptance["decision"] == "identity_fallback" {
        outcome_message = "The final outcome is unchanged: it fell back to identity; no applied correction records can override that outcome. The fallback withheld correction; candidate records below are not delivered correction.".into();
    }
    rows.push(vec![
        "System".into(),
        "All assessed frequencies".into(),
        "Final outcome".into(),
        outcome_message,
    ]);
    let correction = recorded.or(requested);
    if let Some(correction) = correction {
        rows.push(vec![
                "System".into(),
                evidence_band_label(correction),
                "Correction scope".into(),
                if recorded.is_some() {
                    "Recorded active-correction band.".into()
                } else {
                    "The configuration permits response shaping in this band; it does not prove that every frequency was corrected.".into()
                },
            ]);
        if let (Some(requested), Some(recorded)) = (requested, recorded)
            && requested != recorded
        {
            rows.push(vec!["System".into(), evidence_band_label(requested), "Requested scope".into(), "The requested correction band differs from the recorded active-correction band shown above.".into()]);
        }
        if let Some(observation) = observation {
            for outside in [
                (observation.0, correction.0.min(observation.1)),
                (correction.1.max(observation.0), observation.1),
            ] {
                if outside.0 > 0.0 && outside.0 < outside.1 {
                    rows.push(vec!["System".into(), evidence_band_label(outside), "Outside correction scope".into(), "Excluded from the active correction band. Routing, crossovers, gain and filter tails can still affect playback here.".into()]);
                }
            }
        }
    } else {
        rows.push(vec!["System".into(), "Frequency range unavailable".into(), "Scope not recorded".into(), "This output does not provide an explicit correction band. It is not inferred from the response curves.".into()]);
    }
    if let Some(seats) = quality["final_seats"].as_array() {
        for seat in seats {
            let scope = format!(
                "{} / {} / seat {}",
                seat["logical_input"].as_str().unwrap_or("Unknown input"),
                seat["partition"].as_str().unwrap_or("unknown partition"),
                seat.get("seat_index")
                    .map(python_string)
                    .unwrap_or_else(|| "?".into())
            );
            if let Some(bands) = seat["unassessed_bands_hz"].as_array() {
                for band in bands.iter().filter_map(evidence_band) {
                    rows.push(vec![scope.clone(), evidence_band_label(band), "Not assessed".into(), "Final playback was not assessed in this band. This does not establish that correction was absent or unnecessary.".into()]);
                }
            }
        }
    }
    let (ledger, ledger_history) = correction_ledger(data, binding_verified, binding_reason);
    if ledger.is_empty() {
        rows.push(vec!["System".into(), "Individual decisions unavailable".into(), "Reason unavailable".into(), "No versioned decision ledger was recorded with this output. Detailed reasons for individual peaks and dips are unavailable.".into()]);
    }
    let verification = verification_items(metadata);
    let output_loss = output_loss_table(quality);
    let veto_reasons = [
        (
            "SubJnd",
            "Below the configured level-difference proxy threshold.",
        ),
        (
            "SubErbWidth",
            "Below the configured affected-width proxy threshold.",
        ),
        (
            "HighQAboveGuard",
            "Exceeds the configured high-frequency Q guard.",
        ),
        (
            "ModeProximityBan",
            "Flagged by the recorded mode-proximity rule.",
        ),
        (
            "Audible",
            "Passed the configured veto rules; this is not proof of audibility.",
        ),
    ];
    if let Some(channels) = metadata["audibility_veto"].as_object() {
        for (channel, verdicts) in channels {
            if let Some(verdicts) = verdicts.as_array() {
                for verdict in verdicts {
                    let Some(frequency) = finite(&verdict["center_hz"]).filter(|v| *v > 0.0) else {
                        continue;
                    };
                    let decision = if verdict["decision"] == "Remove" {
                        "Removal nominated"
                    } else {
                        "Recorded veto decision"
                    };
                    let action = format!(
                        "{decision} ({})",
                        if verdict["enforced"] == true {
                            "stage history"
                        } else {
                            "advisory"
                        }
                    );
                    let reason = veto_reasons
                        .iter()
                        .find(|(code, _)| verdict["reason"] == *code)
                        .map(|(_, text)| *text)
                        .map(str::to_string)
                        .unwrap_or_else(|| {
                            format!(
                                "Recorded reason: {}.",
                                verdict["reason"].as_str().unwrap_or("unknown")
                            )
                        });
                    let assessment = &verdict["acceptance"];
                    let reason = format!(
                        "{reason} Confidence: {}. This filter-center record does not establish a frequency interval or the final exported filter set.",
                        assessment["confidence"].as_str().unwrap_or("unknown")
                    );
                    rows.push(vec![
                        channel.clone(),
                        format!("{} Hz (filter center)", format_general(frequency, 6)),
                        action,
                        reason,
                    ]);
                }
            }
        }
    }
    let mut details = ledger_history;
    if let Some(violations) = acceptance["violations"].as_array() {
        details.extend(
            violations
                .iter()
                .map(|value| format!("Final acceptance constraint: {}", python_string(value))),
        );
    }
    if let Some(stages) = acceptance["reverted_stages"].as_array() {
        details.extend(
            stages
                .iter()
                .map(|value| format!("Reverted stage: {}", python_string(value))),
        );
    }
    if let Some(stages) = metadata["stage_outcomes"].as_array() {
        for stage in stages {
            let name = stage["stage"].as_str().unwrap_or("unknown");
            let status = stage["status"].as_str().unwrap_or("unknown");
            if name == "measurement_input_conditioning" {
                details.extend(measurement_conditioning_history(stage));
            }
            if let Some(advisories) = stage["advisories"].as_array() {
                details.extend(advisories.iter().map(|advisory| {
                    format!("Stage {name} ({status}): {}", python_string(advisory))
                }));
            }
            let mut has_failure = false;
            if let Some(checks) = stage["checks"].as_array() {
                for check in checks {
                    if check["passed"] == false {
                        has_failure = true;
                        details.push(format!(
                            "Stage {name} ({status}), {}: {}",
                            check["id"].as_str().unwrap_or("unknown check"),
                            check["diagnostic"]
                                .as_str()
                                .filter(|value| !value.is_empty())
                                .unwrap_or("Check failed; no explanation recorded.")
                        ));
                    }
                }
            }
            if matches!(status, "skipped" | "degraded" | "failed")
                && stage["advisories"].as_array().is_none_or(Vec::is_empty)
                && !has_failure
            {
                details.push(format!("Stage {name}: {status}; no reason recorded."));
            }
        }
    }
    let mut blocks = vec![DiagnosticBlock::DecisionTable(ReportTable {
        title: String::new(),
        note: String::new(),
        columns: ["Channel / scope", "Frequency", "Decision", "Why"]
            .map(str::to_owned)
            .to_vec(),
        rows,
    })];
    blocks.extend(ledger);
    if !verification.is_empty() {
        blocks.push(DiagnosticBlock::Heading(
            "Recorded playback and listening verification".into(),
        ));
        blocks.push(DiagnosticBlock::EvidenceList(verification));
    }
    if let Some(table) = output_loss {
        blocks.push(DiagnosticBlock::DecisionTable(table));
    }
    if !details.is_empty() {
        blocks.push(DiagnosticBlock::StageHistory {
            title: "Recorded constraints and stage history".into(),
            note: "Stage history may describe attempts that were later reverted. The final outcome above takes precedence.".into(),
            items: details,
        });
    }
    blocks.push(DiagnosticBlock::Paragraph("Detailed reasons for individual peaks and dips are unavailable unless recorded above. An unchanged response alone does not identify a cancellation, poor measurement, or an already acceptable result.".into()));
    let mut section = diagnostic_section(blocks);
    section["introduction"] = json!(DiagnosticIntroduction {
        title: labelled_heading("Why this correction?", label),
        text: "Recorded reasons for correction scope, limitations and the final outcome.".into(),
        style: DiagnosticSectionStyle::CorrectionExplanation,
    });
    section
}
