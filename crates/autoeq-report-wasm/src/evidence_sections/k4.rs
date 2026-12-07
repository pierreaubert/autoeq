
use super::evidence::evidence_band;
use super::evidence::evidence_band_label;
use super::helpers::finite;
use super::helpers::format_general;
use super::helpers::quantity;
use crate::report_helpers::python_string;
use serde_json::Value;

pub(super) fn k4_frequency_text(record: &Value) -> String {
    if let Some(band) = evidence_band(&record["frequency_band_hz"]) {
        return evidence_band_label(band);
    }
    finite(&record["filter_center_hz"])
        .filter(|value| *value > 0.0)
        .map(|value| format!("{} Hz (filter center)", format_general(value, 6)))
        .unwrap_or_else(|| "Frequency unavailable".into())
}

pub(super) fn k4_scope_text(record: &Value) -> String {
    let logical = record["logical_input"]
        .as_str()
        .filter(|value| !value.is_empty())
        .unwrap_or("Unknown input");
    let physical = record["physical_output"]
        .as_str()
        .filter(|value| !value.is_empty())
        .unwrap_or("unknown output");
    let mut scope = format!("{logical} / {physical}");
    let seats = record["seat_refs"]
        .as_array()
        .into_iter()
        .flatten()
        .map(python_string)
        .filter(|value| !value.trim().is_empty())
        .collect::<Vec<_>>();
    if !seats.is_empty() {
        scope.push_str(&format!(" / seat {}", seats.join(", ")));
    }
    let measurements = record["measurement_refs"]
        .as_array()
        .into_iter()
        .flatten()
        .map(python_string)
        .filter(|value| !value.trim().is_empty())
        .collect::<Vec<_>>();
    if !measurements.is_empty() {
        scope.push_str(&format!(" (measured: {})", measurements.join(", ")));
    }
    scope
}

pub(super) fn k4_decision_text(record: &Value) -> String {
    let action = match record["action"].as_str() {
        Some("equalize") => "Equalize",
        Some("phase_correct") => "Phase correction",
        Some("gain_adjust") => "Gain adjustment",
        Some("reroute") => "Reroute",
        Some("prune") => "Prune",
        _ => "Recorded action unavailable",
    };
    let status = match record["status"].as_str() {
        Some("applied") => "Applied",
        Some("already_acceptable") => "Already acceptable (no correction needed)",
        Some("insufficient_evidence") => "Insufficient evidence (no correction applied)",
        Some("outside_scope") => "Outside scope (no correction applied)",
        Some("constrained") => "Constrained (partial correction only; remainder withheld)",
        Some("reverted") => "Reverted (attempted correction rolled back; not delivered)",
        Some("unresolved") => "Unresolved (no decision reached)",
        Some("advisory") => "Advisory nomination only (nothing applied or removed)",
        _ => "Recorded status unavailable",
    };
    if record["stage"] == "final" {
        format!("{action} — {status} (final)")
    } else {
        format!("{action} — {status} (provisional; not a delivery claim)")
    }
}

pub(super) fn k4_reason_text(record: &Value) -> String {
    let reason_names = [
        ("serialized_final_gain", "Gain present in the delivered DSP"),
        (
            "final_electrical_headroom",
            "Attenuation for the configured digital headroom ceiling and any declared physical-drive limits",
        ),
        (
            "final_channel_level_alignment",
            "Final channel-level alignment",
        ),
        (
            "branch_gain_not_acoustic_benefit_or_net_parallel_gain",
            "Scalar gain on this input/output branch; not net parallel-path gain or measured acoustic benefit",
        ),
        (
            "joint_array_proposal_reverted",
            "Joint subwoofer gain/delay proposal reverted",
        ),
        (
            "joint_shared_eq_proposal_reverted",
            "Shared subwoofer EQ proposal reverted",
        ),
        (
            "stage_history_not_final_route_acceptance",
            "This is stage history, not approval of later routing or recorded playback",
        ),
        (
            "optimizer_selected_magnitude_correction",
            "Applied parametric EQ filters to reduce audible frequency-response deviations",
        ),
        (
            "narrow_null_protected",
            "Wall reflection cancellation dip left unboosted to avoid amplifier overload and distortion",
        ),
        (
            "excess_group_delay_non_minimum_phase",
            "Non-minimum-phase reflection dip left unboosted to avoid introducing phase ringing",
        ),
        (
            "sub_f3_excursion_protection",
            "Protected speaker below its natural low-frequency rolloff (F3) against driver over-excursion",
        ),
        (
            "multi_seat_spatial_backoff",
            "Reduced correction depth where seats disagree so fixing one seat does not worsen another",
        ),
        (
            "low_coherence_snr_gate",
            "Skipped low-coherence / noisy frequency band to avoid fitting filters to room noise",
        ),
        (
            "above_schroeder_direct_sound_guard",
            "Preserved crisp direct sound above the room transition frequency (Schroeder f_S)",
        ),
        (
            "headroom_boost_ceiling",
            "Capped maximum boost to preserve clean digital headroom and prevent clipping",
        ),
        (
            "within_audibility_jnd_deadband",
            "Already within human hearing tolerance — no additional filter needed",
        ),
        (
            "sub_threshold_group_delay",
            "Group delay variation is below human audibility — zero-latency IIR kept",
        ),
        (
            "masked_lf_modal_decay",
            "Bass modal decay is already masked by normal music (Fazenda et al. 2015)",
        ),
        (
            "backward_masked_pre_ringing",
            "FIR pre-echo lies beneath the Fastl-Zwicker backward-masking threshold",
        ),
        (
            "diminishing_return_filter_pruned",
            "Extra filter pruned because its audible improvement was below measurement repeatability",
        ),
    ];
    let codes = record["reason_codes"]
        .as_array()
        .into_iter()
        .flatten()
        .map(python_string)
        .filter(|value| !value.trim().is_empty())
        .collect::<Vec<_>>();
    let labels = codes
        .iter()
        .map(|code| {
            reason_names
                .iter()
                .find(|(known, _)| *known == code)
                .map(|(_, text)| (*text).to_string())
                .unwrap_or_else(|| {
                    // Convert any unknown snake_case token into readable sentence case.
                    let words = code.replace('_', " ");
                    let mut chars = words.chars();
                    match chars.next() {
                        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                        None => String::new(),
                    }
                })
        })
        .collect::<Vec<_>>();
    let mut reason = if labels.is_empty() {
        "No reason recorded.".into()
    } else {
        format!("Recorded reason: {}.", labels.join(", "))
    };
    reason.push_str(&format!(
        " Confidence: {}.",
        record["confidence"]
            .as_str()
            .filter(|value| !value.is_empty())
            .unwrap_or("unknown")
    ));
    let quantity_list = |key: &str| -> String {
        record[key]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|item| {
                let value = quantity(&item["value"], item["unit"].as_str().unwrap_or(""))?;
                let name = item["name"]
                    .as_str()
                    .filter(|name| !name.trim().is_empty())?;
                Some(format!("{}: {}", name.trim(), value))
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    let observed = quantity_list("observed");
    if !observed.is_empty() {
        reason.push_str(&format!(" Observed: {observed}."));
    }
    let limits = quantity_list("limits");
    if !limits.is_empty() {
        reason.push_str(&format!(" Limit: {limits}."));
    }
    let evidence = record["evidence_refs"]
        .as_array()
        .into_iter()
        .flatten()
        .map(python_string)
        .filter(|value| !value.trim().is_empty())
        .collect::<Vec<_>>();
    if evidence.is_empty() {
        reason.push_str(" Evidence: unavailable.");
    } else {
        reason.push_str(&format!(" Evidence: {}.", evidence.join(", ")));
    }
    for (key, template) in [
        (
            "related_decision_ids",
            "Linked record: {}. Both the applied partial correction and its constrained remainder stay visible.",
        ),
        (
            "supersedes_ids",
            "Supersedes: {}. The superseded attempt is not delivered correction.",
        ),
    ] {
        let linked = record[key]
            .as_array()
            .into_iter()
            .flatten()
            .map(python_string)
            .filter(|value| !value.trim().is_empty())
            .collect::<Vec<_>>();
        if !linked.is_empty() {
            reason.push(' ');
            reason.push_str(&template.replace("{}", &linked.join(", ")));
        }
    }
    reason
}
