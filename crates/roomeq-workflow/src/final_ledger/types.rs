
use super::helpers::observed;
use roomeq_model::CorrectionAcceptanceReport;
#[doc = " Canonical delivered-payload identity lives with the ledger contract in"]
#[doc = " the model so the export lane can rebind carried ledgers after"]
#[doc = " reference rewriting without depending on workflow."]
pub use roomeq_model::decision_ledger::GraphIdentity;
use roomeq_model::decision_ledger::{
    CorrectionDecisionLedger, DECISION_LEDGER_VERSION, DecisionAction, DecisionRecord,
    DecisionStage, DecisionStatus, operational_summaries,
};
use serde::{Deserialize, Serialize};

/// Events consumed by reconciliation after the provisional stages ran.
#[derive(Debug, Clone, Default)]
pub struct ReconciliationEvents {
    /// Decision IDs rolled back: each gains a final `Reverted` record.
    pub rolled_back_ids: Vec<String>,
    /// Physical outputs that fell back to the identity chain.
    pub fallback_outputs: Vec<String>,
    /// Level trims applied after the provisional stages, in dB per output.
    pub post_stage_trims_db: Vec<(String, f64)>,
    /// Final resource revision (export/package build); bound into the ledger.
    pub resource_revision: Option<String>,
    /// Final authoritative acceptance for the delivered graph.
    pub final_acceptance: Option<CorrectionAcceptanceReport>,
}

/// Reconcile provisional K4 records against the delivered graph.
///
/// Every provisional record is retained as history. Final records are bound
/// to `delivered_identity`:
/// - provisional records untouched by any event are retained as final claims
///   with their status preserved;
/// - rolled-back IDs gain a final `Reverted` record that supersedes the
///   attempted record (F10: the attempted benefit is never delivered);
/// - identity-fallback outputs gain a final `Reverted` record: the
///   candidate was not retained, which does not establish that the baseline
///   is acoustically acceptable;
/// - post-stage trims are recorded as linked final `GainAdjust` observations
///   so the delivered chain (with trims) matches the ledger.
///
/// Records that cannot be verified against the delivered graph stay
/// provisional (`Unresolved`): reconciled output never invents a final claim.
pub fn reconcile_ledger(
    provisional: &[DecisionRecord],
    delivered_identity: &GraphIdentity,
    events: &ReconciliationEvents,
) -> CorrectionDecisionLedger {
    let mut decisions: Vec<DecisionRecord> = Vec::new();
    let identity = delivered_identity.fingerprint.clone();

    for record in provisional {
        let mut retained = record.clone();
        if let Some(acceptance) = &events.final_acceptance {
            let reason = match acceptance.derived_outcome() {
                roomeq_model::RoomEqOutcome::Accepted => "final_acceptance_accepted",
                roomeq_model::RoomEqOutcome::Unchanged => "final_acceptance_unchanged",
                roomeq_model::RoomEqOutcome::SafeFallback => "final_acceptance_safe_fallback",
                roomeq_model::RoomEqOutcome::Rejected => "final_acceptance_rejected",
                roomeq_model::RoomEqOutcome::InsufficientEvidence => {
                    "final_acceptance_insufficient_evidence"
                }
            };
            // Applied describes processing, not a demonstrated benefit. An
            // acoustic failure alone does not prove retained protection was
            // removed. Only the explicit mutation events below claim reversion.
            if !retained.reason_codes.iter().any(|code| code == reason) {
                retained.reason_codes.push(reason.to_owned());
            }
        }
        // Only delivery claims become final: applied (or constrained
        // partial) corrections bound to the delivered graph. Attempts that
        // cannot stand as delivery (insufficient evidence, outside scope,
        // advisory, unresolved) stay provisional history — the model
        // contract forbids a final stage without a delivered-graph
        // identity, and history must never read as delivered EQ.
        if matches!(
            record.status,
            DecisionStatus::Applied
                | DecisionStatus::AlreadyAcceptable
                | DecisionStatus::Constrained
        ) {
            retained.stage = DecisionStage::Final;
            retained.final_graph_identity = Some(identity.clone());
        } else {
            retained.stage = DecisionStage::Provisional;
            retained.final_graph_identity = None;
        }
        decisions.push(retained);
    }

    // A rolled-back or fallback-superseded candidate must not remain a
    // final delivery claim: demote the retained copy to provisional
    // history so the reversion/fallback record alone speaks for delivery.
    for demoted in &events.rolled_back_ids {
        for retained in decisions.iter_mut() {
            if &retained.decision_id == demoted {
                retained.stage = DecisionStage::Provisional;
                retained.final_graph_identity = None;
            }
        }
    }
    for output in &events.fallback_outputs {
        for retained in decisions.iter_mut() {
            if retained.physical_output == *output
                && matches!(
                    retained.status,
                    DecisionStatus::Applied | DecisionStatus::Constrained
                )
            {
                // Superseded by the identity-fallback record below, which
                // lists this candidate in its own `supersedes_ids`.
                retained.stage = DecisionStage::Provisional;
                retained.final_graph_identity = None;
            }
        }
    }

    for rolled_back in &events.rolled_back_ids {
        let superseded = provisional
            .iter()
            .find(|record| &record.decision_id == rolled_back);
        let (logical_input, physical_output, measurement_refs, seat_refs, evidence_refs) =
            superseded.map_or_else(
                || {
                    (
                        String::from("unknown"),
                        String::from("unknown"),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                    )
                },
                |record| {
                    (
                        record.logical_input.clone(),
                        record.physical_output.clone(),
                        record.measurement_refs.clone(),
                        record.seat_refs.clone(),
                        record.evidence_refs.clone(),
                    )
                },
            );
        decisions.push(DecisionRecord {
            decision_id: format!("{rolled_back}-reverted"),
            ledger_version: DECISION_LEDGER_VERSION.to_string(),
            stage: DecisionStage::Final,
            logical_input,
            physical_output,
            measurement_refs,
            seat_refs,
            frequency_band_hz: superseded.and_then(|record| record.frequency_band_hz),
            filter_center_hz: None,
            action: superseded.map_or(DecisionAction::Equalize, |record| record.action),
            status: DecisionStatus::Reverted,
            reason_codes: vec![if superseded.is_some_and(|record| {
                record
                    .reason_codes
                    .iter()
                    .any(|reason| reason == "phase_fir_removed_before_delivery")
            }) {
                String::from("phase_fir_removed_before_delivery")
            } else {
                String::from("rollback_after_acceptance_failure")
            }],
            observed: if superseded
                .is_some_and(|record| record.action == DecisionAction::PhaseCorrect)
            {
                vec![observed("phase_fir_retained", 0.0, "ratio")]
            } else {
                vec![observed("delivered_correction_db", 0.0, "db")]
            },
            limits: Vec::new(),
            evidence_refs,
            confidence: roomeq_model::AssessmentConfidence::High,
            related_decision_ids: Vec::new(),
            supersedes_ids: vec![rolled_back.clone()],
            // A reversion is a final reconciliation fact about the
            // delivered graph (which carries no correction from the
            // rolled-back candidate), so it binds the delivery identity
            // without claiming delivered EQ.
            final_graph_identity: Some(identity.clone()),
        });
    }

    for output in &events.fallback_outputs {
        decisions.push(DecisionRecord {
            decision_id: format!("identity-fallback-{output}"),
            ledger_version: DECISION_LEDGER_VERSION.to_string(),
            stage: DecisionStage::Final,
            logical_input: output.clone(),
            physical_output: output.clone(),
            measurement_refs: Vec::new(),
            seat_refs: Vec::new(),
            frequency_band_hz: None,
            filter_center_hz: None,
            action: DecisionAction::Equalize,
            status: DecisionStatus::Reverted,
            reason_codes: vec![String::from("structural_identity_fallback")],
            observed: vec![observed("delivered_correction_db", 0.0, "db")],
            limits: Vec::new(),
            evidence_refs: Vec::new(),
            confidence: roomeq_model::AssessmentConfidence::High,
            related_decision_ids: Vec::new(),
            supersedes_ids: provisional
                .iter()
                .filter(|record| &record.physical_output == output)
                .map(|record| record.decision_id.clone())
                .collect(),
            final_graph_identity: Some(identity.clone()),
        });
    }

    for (output, trim_db) in &events.post_stage_trims_db {
        if !trim_db.is_finite() {
            decisions.push(DecisionRecord {
                decision_id: format!("trim-{output}-unverified"),
                ledger_version: DECISION_LEDGER_VERSION.to_string(),
                stage: DecisionStage::Provisional,
                logical_input: output.clone(),
                physical_output: output.clone(),
                measurement_refs: Vec::new(),
                seat_refs: Vec::new(),
                frequency_band_hz: None,
                filter_center_hz: None,
                action: DecisionAction::GainAdjust,
                status: DecisionStatus::Unresolved,
                reason_codes: vec![String::from("nonfinite_post_stage_trim")],
                observed: Vec::new(),
                limits: Vec::new(),
                evidence_refs: Vec::new(),
                confidence: roomeq_model::AssessmentConfidence::Unknown,
                related_decision_ids: Vec::new(),
                supersedes_ids: Vec::new(),
                final_graph_identity: None,
            });
            continue;
        }
        decisions.push(DecisionRecord {
            decision_id: format!("trim-{output}"),
            ledger_version: DECISION_LEDGER_VERSION.to_string(),
            stage: DecisionStage::Final,
            logical_input: output.clone(),
            physical_output: output.clone(),
            measurement_refs: Vec::new(),
            seat_refs: Vec::new(),
            frequency_band_hz: None,
            filter_center_hz: None,
            action: DecisionAction::GainAdjust,
            status: DecisionStatus::Applied,
            reason_codes: vec![String::from("post_stage_level_trim")],
            observed: vec![observed("post_stage_trim_db", *trim_db, "db")],
            limits: Vec::new(),
            evidence_refs: Vec::new(),
            confidence: roomeq_model::AssessmentConfidence::High,
            related_decision_ids: Vec::new(),
            supersedes_ids: Vec::new(),
            final_graph_identity: Some(identity.clone()),
        });
    }

    // Per-channel delivered-scope shares (req R6) derive from the reconciled
    // final records: they inherit the delivery binding below without changing
    // the bound payload identity (ledgers never cover themselves).
    let channel_summaries = operational_summaries(&decisions);
    CorrectionDecisionLedger {
        acceptance_evidence: None,
        payload_binding: None,
        ledger_version: DECISION_LEDGER_VERSION.to_string(),
        decisions,
        channel_summaries,
    }
}

pub(super) type GroupKey = (
    String,
    String,
    Vec<String>,
    DecisionAction,
    DecisionStatus,
    Vec<String>,
    Vec<(String, f64, String)>,
    Vec<String>,
    DecisionStage,
    Option<String>,
    Option<f64>,
);

/// Useful-output regression assessment for one measured band.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutputRegressionAssessment {
    /// Band label, e.g. `"bass"` or `"upper_measured"`.
    pub band: String,
    /// Unnormalized loss in dB (positive means the EQ lowered output).
    /// Always retained, even when display gain hides it.
    pub unnormalized_loss_db: f64,
    /// Display gain applied after EQ in dB.
    pub display_gain_db: f64,
    /// Violation reason when display gain hides a real regression.
    pub violation: Option<String>,
}

/// Keep unnormalized useful-output loss visible (F11/F14).
///
/// `bands` carries per-band `(label, pre_output_db, post_output_unnormalized_db)`
/// triples over the *measured* bands, so damage outside the corrected band
/// is still caught (F14). A band violates when its unnormalized loss exceeds
/// `max_loss_db` while the displayed level (post + display gain) looks
/// intact — the exact "normalization hides it" failure (F11).
pub fn assess_output_regression(
    bands: &[(&str, f64, f64)],
    display_gain_db: f64,
    max_loss_db: f64,
) -> Result<Vec<OutputRegressionAssessment>, String> {
    if !display_gain_db.is_finite() || !max_loss_db.is_finite() || max_loss_db < 0.0 {
        return Err(String::from(
            "display gain and max loss must be finite; max loss non-negative",
        ));
    }
    let mut assessments = Vec::new();
    for (band, pre_db, post_db) in bands {
        if !pre_db.is_finite() || !post_db.is_finite() {
            return Err(format!("band '{band}' outputs must be finite"));
        }
        let unnormalized_loss_db = pre_db - post_db;
        let displayed_loss_db = unnormalized_loss_db - display_gain_db;
        let violation = if unnormalized_loss_db > max_loss_db && displayed_loss_db <= max_loss_db {
            Some(format!(
                "band '{band}' lost {unnormalized_loss_db:.2} dB of useful output \
                 but {display_gain_db:.2} dB display gain hides it"
            ))
        } else if unnormalized_loss_db > max_loss_db {
            Some(format!(
                "band '{band}' lost {unnormalized_loss_db:.2} dB of useful output \
                 beyond the {max_loss_db:.2} dB limit"
            ))
        } else {
            None
        };
        assessments.push(OutputRegressionAssessment {
            band: (*band).to_string(),
            unnormalized_loss_db,
            display_gain_db,
            violation,
        });
    }
    Ok(assessments)
}
