
use super::helpers::mergeable_band;
use super::types::GroupKey;
use roomeq_model::decision_ledger::DecisionRecord;

/// Merge adjacent rows only under the K4-exact grouping rules.
///
/// Two rows merge only when channel/seat scope, action, status, reasons,
/// constraints, evidence, stage, and graph binding are identical, and their
/// explicit bands overlap or touch. A gap between bands, different seats, or
/// any differing reason/evidence keeps rows separate. Merged rows take the
/// band hull and a deterministic joined decision ID; linkage (`related`,
/// `supersedes`) is unioned so no history is lost.
pub fn group_decision_rows(records: &[DecisionRecord]) -> Vec<DecisionRecord> {
    let mut grouped: Vec<DecisionRecord> = Vec::new();
    for record in records {
        let mut absorbed = false;
        for existing in grouped.iter_mut() {
            if group_key(existing) == group_key(record)
                && let Some(hull) =
                    mergeable_band(existing.frequency_band_hz, record.frequency_band_hz)
            {
                existing.frequency_band_hz = hull;
                existing.decision_id = format!("{}+{}", existing.decision_id, record.decision_id);
                for related in record
                    .related_decision_ids
                    .iter()
                    .chain(record.supersedes_ids.iter())
                {
                    if !existing.related_decision_ids.contains(related)
                        && !existing.supersedes_ids.contains(related)
                    {
                        existing.related_decision_ids.push(related.clone());
                    }
                }
                for observed in &record.observed {
                    if !existing.observed.contains(observed) {
                        existing.observed.push(observed.clone());
                    }
                }
                absorbed = true;
                break;
            }
        }
        if !absorbed {
            grouped.push(record.clone());
        }
    }
    grouped
}

pub(super) fn group_key(record: &DecisionRecord) -> GroupKey {
    let mut seats = record.seat_refs.clone();
    seats.sort();
    let mut reasons = record.reason_codes.clone();
    reasons.sort();
    let mut evidence = record.evidence_refs.clone();
    evidence.sort();
    let mut limits: Vec<(String, f64, String)> = record
        .limits
        .iter()
        .map(|limit| (limit.name.clone(), limit.value, limit.unit.clone()))
        .collect();
    limits.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then(left.1.total_cmp(&right.1))
            .then(left.2.cmp(&right.2))
    });
    (
        record.logical_input.clone(),
        record.physical_output.clone(),
        seats,
        record.action,
        record.status,
        reasons,
        limits,
        evidence,
        record.stage,
        record.final_graph_identity.clone(),
        record.filter_center_hz,
    )
}
