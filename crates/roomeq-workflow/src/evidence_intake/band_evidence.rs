
use super::boundary_budgets::BoundaryBudgets;
use super::helpers::provenance_capture_kind;
use super::types::BandEvidence;
use super::types::ChannelEvidence;
use roomeq_model::decision_ledger::CaptureKind;
use roomeq_model::eligibility::{
    CorrectionOperation, EligibilityRecord, EligibilityVerdict, EvidencePolicy,
};
use roomeq_model::{AppliedThreshold, AssessmentRecord};

/// Apply K2 eligibility at one operation boundary.
///
/// This is the workflow-side boundary owner: it maps intake evidence
/// (capture kind, timing reference, band SNR, calibration attribution) onto
/// the model K2 verdict vocabulary for the exact operation about to run.
/// It never upgrades unknown evidence, and an absent policy keeps legacy
/// behavior (unknown verdicts, no new ceiling) while structural exclusions
/// (spatial-magnitude phase claims, nominal-phon loudness claims) still hold.
///
/// magnitude averaging and common-reference checks stay separate: callers
/// pass `common_reference_matched` for the phase-critical coherent path, and
/// the magnitude path never consults it.
#[allow(clippy::too_many_arguments)]
pub fn apply_operation_boundary(
    record_id: impl Into<String>,
    operation: CorrectionOperation,
    evidence: &BandEvidence,
    policy: Option<&EvidencePolicy>,
    budgets: &BoundaryBudgets,
    common_reference_matched: bool,
) -> EligibilityRecord {
    let record_id = record_id.into();
    let mut observations = Vec::new();
    let mut policy_limits = Vec::new();
    let band = Some(evidence.band_hz);

    let unsupported = |observations: Vec<String>| EligibilityRecord {
        record_id: record_id.clone(),
        operation,
        verdict: EligibilityVerdict::Unsupported,
        measurement_id: evidence.measurement_id.clone(),
        seat_ids: evidence.seat_ids.clone(),
        band_hz: band,
        observations,
        policy_limits: Vec::new(),
        evidence_refs: Vec::new(),
        assessment: AssessmentRecord::default(),
    };
    let unknown = |observations: Vec<String>| EligibilityRecord {
        record_id: record_id.clone(),
        operation,
        verdict: EligibilityVerdict::Unknown,
        measurement_id: evidence.measurement_id.clone(),
        seat_ids: evidence.seat_ids.clone(),
        band_hz: band,
        observations,
        policy_limits: Vec::new(),
        evidence_refs: Vec::new(),
        assessment: AssessmentRecord::default(),
    };
    // Permission verdicts must cite evidence (model invariant). When the
    // caller supplies no references, degrade to unknown instead of
    // manufacturing a permission.
    let permission = |verdict: EligibilityVerdict,
                      observations: Vec<String>,
                      policy_limits: Vec<AppliedThreshold>| {
        if evidence.evidence_refs.is_empty() {
            let mut observations = observations;
            observations.push(String::from(
                "no evidence references supplied; permission requires cited evidence",
            ));
            unknown(observations)
        } else {
            EligibilityRecord {
                record_id: record_id.clone(),
                operation,
                verdict,
                measurement_id: evidence.measurement_id.clone(),
                seat_ids: evidence.seat_ids.clone(),
                band_hz: band,
                observations,
                policy_limits,
                evidence_refs: evidence.evidence_refs.clone(),
                assessment: AssessmentRecord::default(),
            }
        }
    };

    // Legacy input degrades to unknown, never to eligible.
    if operation == CorrectionOperation::Unknown {
        return unknown(vec![String::from(
            "operation unstated; legacy input degrades to unknown, never eligible",
        )]);
    }

    let phase_critical = matches!(
        operation,
        CorrectionOperation::CoherentSummation | CorrectionOperation::ExcessPhaseCorrection
    );
    if phase_critical {
        // F07: a spatial magnitude capture has no stationary timing
        // reference, so magnitude analysis is possible but coherent and
        // excess-phase claims are unsupported — even when the broadband
        // median quality looks good.
        if evidence.capture_kind == CaptureKind::SpatialMagnitude {
            return unsupported(vec![String::from(
                "spatial magnitude capture cannot supply stationary phase: \
                 magnitude analysis possible, coherent/excess-phase claims unsupported",
            )]);
        }
        if evidence.capture_kind == CaptureKind::Unknown {
            return unknown(vec![String::from(
                "capture kind unknown; a timing-reference declaration alone does not establish stationary phase",
            )]);
        }
        if !evidence.has_timing_ref {
            return unknown(vec![String::from(
                "no stationary timing reference; phase-critical operation unassessed",
            )]);
        }
        if !common_reference_matched {
            return unsupported(vec![String::from(
                "phase-critical common-reference check failed; kept separate from magnitude averaging",
            )]);
        }
    }

    match operation {
        CorrectionOperation::MagnitudeCorrection => {
            let Some(snr_db) = evidence.snr_db else {
                return unknown(vec![String::from(
                    "band SNR unassessed; magnitude correction unknown, never assumed good",
                )]);
            };
            if !snr_db.is_finite() {
                return unknown(vec![String::from("band SNR nonfinite; unassessed")]);
            }
            // F06: a low-SNR band restricts the operation even when the
            // broadband median quality is good. The band SNR here is local.
            if snr_db < budgets.min_band_snr_db {
                observations.push(format!(
                    "band-local SNR {snr_db:.1} dB below limit {:.1} dB; restricted to policy limits",
                    budgets.min_band_snr_db
                ));
                policy_limits.push(AppliedThreshold {
                    name: String::from("min_band_snr_db"),
                    value: budgets.min_band_snr_db,
                    unit: String::from("db"),
                });
                return permission(EligibilityVerdict::Limited, observations, policy_limits);
            }
            observations.push(format!(
                "band-local SNR {snr_db:.1} dB meets limit {:.1} dB",
                budgets.min_band_snr_db
            ));
            permission(EligibilityVerdict::Eligible, observations, policy_limits)
        }
        CorrectionOperation::AbsoluteLoudnessAnalysis => {
            // Nominal phon is never measured SPL.
            if !evidence.has_measured_spl {
                if policy.is_some_and(EvidencePolicy::has_measured_spl) {
                    return unknown(vec![String::from(
                        "policy claims measured SPL but the band carries no measured-SPL evidence",
                    )]);
                }
                return unknown(vec![String::from(
                    "no measured-SPL attribution; absolute loudness unassessed",
                )]);
            }
            observations.push(String::from("measured-SPL attribution present"));
            permission(EligibilityVerdict::Eligible, observations, policy_limits)
        }
        CorrectionOperation::DirectSoundSpeakerCorrection => {
            if evidence.capture_kind != CaptureKind::DirectSound {
                return unknown(vec![String::from(
                    "no direct-sound capture; direct-sound correction unassessed",
                )]);
            }
            observations.push(String::from("direct-sound capture present"));
            permission(EligibilityVerdict::Eligible, observations, policy_limits)
        }
        CorrectionOperation::DecayAnalysis => match evidence.decay_noise_range_db {
            None => unknown(vec![String::from(
                "decay tail reaches the floor or range unknown; decay unassessed",
            )]),
            Some(range_db) if !range_db.is_finite() => {
                unknown(vec![String::from("decay range nonfinite; unassessed")])
            }
            Some(range_db) if range_db < budgets.min_decay_noise_range_db => {
                observations.push(format!(
                    "usable decay range {range_db:.1} dB below limit {:.1} dB",
                    budgets.min_decay_noise_range_db
                ));
                permission(EligibilityVerdict::Limited, observations, policy_limits)
            }
            Some(_) => {
                observations.push(String::from("usable decay range meets limit"));
                permission(EligibilityVerdict::Eligible, observations, policy_limits)
            }
        },
        CorrectionOperation::CoherentSummation | CorrectionOperation::ExcessPhaseCorrection => {
            observations.push(String::from(
                "stationary timing reference and common reference scope hold",
            ));
            permission(EligibilityVerdict::Eligible, observations, policy_limits)
        }
        CorrectionOperation::Unknown => unknown(vec![String::from("operation unstated")]),
    }
}

pub(super) fn channel_band_evidence(evidence: &ChannelEvidence, band_hz: [f64; 2]) -> BandEvidence {
    BandEvidence {
        measurement_id: evidence.measurement_id.clone(),
        seat_ids: Vec::new(),
        band_hz,
        capture_kind: provenance_capture_kind(evidence.provenance.capture_kind),
        has_timing_ref: evidence
            .provenance
            .timing_reference_id
            .as_ref()
            .is_some_and(|id| !id.trim().is_empty()),
        snr_db: None,
        decay_noise_range_db: None,
        has_measured_spl: evidence.provenance.has_measured_spl,
        evidence_refs: vec![evidence.measurement_id.clone()],
    }
}
