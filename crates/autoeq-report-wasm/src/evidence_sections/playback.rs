use super::helpers::number;
use crate::report_document::{NoticeTone, ReportNotice, playback_notices_html};
use serde_json::Value;

pub(super) fn playback_status(request: &Value) -> String {
    playback_notices_html(&playback_notices(request))
}

pub(crate) fn playback_notices(request: &Value) -> Vec<ReportNotice> {
    let metadata = &request["metadata"];
    let acceptance = &metadata["correction_acceptance"];
    let outcome = acceptance["outcome"].as_str();
    let eligible = outcome == Some("unchanged")
        || (outcome == Some("accepted")
            && acceptance["accepted"] == true
            && acceptance["decision"] == "accepted");
    let verified = request["binding_verified"] == true;
    let approved = eligible && verified;
    let label = request["label"].as_str().unwrap_or_default();
    let prefix = if label.is_empty() {
        String::new()
    } else {
        format!("{label} — ")
    };
    let title = format!(
        "{prefix}Saved DSP playback eligibility: {}",
        outcome
            .filter(|value| !value.is_empty())
            .unwrap_or("unverified")
    );
    let (eligibility_color, detail) = match outcome {
        Some("accepted" | "unchanged") if eligible => (
            NoticeTone::Success,
            format!("Recorded verdict: {}.", outcome.unwrap_or_default()),
        ),
        Some("accepted" | "unchanged") => (
            NoticeTone::Error,
            format!(
                "Recorded verdict is contradictory: outcome '{}' without matching accepted/decision flags.",
                outcome.unwrap_or_default()
            ),
        ),
        Some("rejected") => (NoticeTone::Error, "Recorded verdict: rejected.".into()),
        None => (
            NoticeTone::Warning,
            "No recorded acceptance verdict (legacy or unverified output).".into(),
        ),
        Some(value) => (
            NoticeTone::Warning,
            format!("Recorded verdict: {value} — no playback approval."),
        ),
    };
    let mut eligibility = vec![detail];
    let violations: Vec<_> = acceptance["violations"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .collect();
    if !violations.is_empty() {
        eligibility.push(format!("Recorded violations: {}.", violations.join("; ")));
    }
    let binding_title = format!(
        "{prefix}Delivered payload: {}",
        if verified { "verified" } else { "not verified" }
    );
    let mut playback = vec![if approved {
        "Approved for playback under the declared contract.".to_string()
    } else {
        "Not approved for playback. These curves are diagnostic only.".to_string()
    }];
    if approved {
        playback.push("Recorded validation is evidence for the saved graph and its declared playback contract, not an independent replay by this report.".into());
    }
    let policy = &metadata["effective_config"]["optimizer"]["finalization"];
    let mut peaks = std::collections::BTreeMap::new();
    peaks.insert(
        "default",
        policy
            .get("default_input_peak")
            .and_then(number)
            .unwrap_or(1.0),
    );
    if let Some(limits) = policy["input_peak_limits"].as_object() {
        for (name, value) in limits {
            if let Some(value) = number(value) {
                peaks.insert(name.as_str(), value);
            } else {
                peaks.remove(name.as_str());
            }
        }
    }
    let reduced: Vec<_> = peaks
        .into_iter()
        .filter(|(_, value)| *value > 0.0 && *value < 1.0)
        .collect();
    if !reduced.is_empty() {
        let values = reduced
            .iter()
            .map(|(name, peak)| format!("{name}: {:.2} dBFS", 20.0 * peak.log10()))
            .collect::<Vec<_>>()
            .join(", ");
        playback.push(format!("Conditional on enforced input-peak ceilings ({values}). This report does not enforce them; full-scale input safety is not established."));
    }
    let limited: Vec<_> = metadata["stage_outcomes"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|stage| stage["checks"].as_array().into_iter().flatten())
        .filter_map(|check| {
            check["id"]
                .as_str()?
                .strip_prefix("runtime_limiter_physical_output:")
        })
        .collect();
    if !limited.is_empty() {
        playback.push(format!("Runtime limiter required on physical outputs: {}. Response curves describe small-signal playback below limiting. Loud bass peaks may be reduced dynamically. Protection is sample-peak, not a true-peak or loudspeaker-excursion guarantee. Do not bypass the limiter or add downstream gain.", limited.join(", ")));
    }
    let playback_color = if !approved {
        NoticeTone::Error
    } else if !reduced.is_empty() || !limited.is_empty() {
        NoticeTone::Warning
    } else {
        NoticeTone::Success
    };
    let mut notices = vec![
        ReportNotice {
            title,
            tone: eligibility_color,
            paragraphs: eligibility,
        },
        ReportNotice {
            title: binding_title,
            tone: if verified {
                NoticeTone::Success
            } else {
                NoticeTone::Warning
            },
            paragraphs: vec![
                request["binding_reason"]
                    .as_str()
                    .unwrap_or("Binding evidence unavailable.")
                    .to_string(),
            ],
        },
        ReportNotice {
            title: format!("{prefix}Playback approval"),
            tone: playback_color,
            paragraphs: playback,
        },
    ];
    let sub_ctrl = &metadata["subwoofer_controllability"];
    if sub_ctrl["collinear_excitation_detected"] == true
        && let Some(advisory) = sub_ctrl["advisory"]
            .as_str()
            .filter(|text| !text.trim().is_empty())
    {
        notices.push(ReportNotice {
            title: format!("{prefix}Subwoofer placement controllability advisory"),
            tone: NoticeTone::Warning,
            paragraphs: vec![advisory.to_string()],
        });
    }
    notices
}
