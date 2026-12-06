
use super::band_evidence::apply_operation_boundary;
use super::band_evidence::channel_band_evidence;
use super::boundary_budgets::BoundaryBudgets;
use super::boundary_budgets::INTAKE_BOUNDARY_BUDGETS;
use super::helpers::assess_direct_capture;
use super::helpers::unsupported_record;
use super::source::rew_facts_for_source;
use super::source::source_measurement_id;
use super::types::ChannelEvidence;
use super::types::ChannelGateInput;
use super::types::build_channel_evidence;
use autoeq_core::ProvenanceCaptureKind;
use roomeq_model::eligibility::{
    ChannelOperationGate, CorrectionOperation, EligibilityVerdict, EvidencePolicy,
};

/// Evaluate operation boundaries for every channel with cross-channel scope.
///
/// Excess-phase authorization is per-channel: one stationary source with its
/// own timing reference is self-consistent. Coherent summation additionally
/// requires every gated channel to share one timing-reference identity;
/// mismatched or missing references refuse the coherent operation while
/// per-channel excess-phase verdicts stand on their own evidence. Evidence
/// that fails to build yields a refused gate recording the reason instead of
/// an error: the pipeline keeps running the supported magnitude path while
/// phase work stays refused.
pub fn gate_all_channels(
    inputs: &[ChannelGateInput<'_>],
    policy: Option<&EvidencePolicy>,
) -> Vec<ChannelOperationGate> {
    let mut timing_ids: Vec<String> = Vec::new();
    let mut all_stated = !inputs.is_empty();
    for input in inputs {
        match input.source {
            Some(source) => {
                let provenance = source.provenance();
                match provenance.timing_reference_id {
                    Some(id) => {
                        if !timing_ids.contains(&id) {
                            timing_ids.push(id);
                        }
                    }
                    None => all_stated = false,
                }
            }
            None => all_stated = false,
        }
    }
    let coherent_matched = all_stated && timing_ids.len() == 1;
    inputs
        .iter()
        .map(|input| gate_one_channel(input, policy, coherent_matched))
        .collect()
}

pub(super) fn gate_one_channel(
    input: &ChannelGateInput<'_>,
    policy: Option<&EvidencePolicy>,
    coherent_matched: bool,
) -> ChannelOperationGate {
    let measurement_id = input
        .source
        .map(source_measurement_id)
        .unwrap_or_else(|| input.channel.to_string());
    let refused = |reason: String| ChannelOperationGate {
        channel: input.channel.to_string(),
        measurement_id: measurement_id.clone(),
        records: vec![unsupported_record(
            input.channel,
            &measurement_id,
            CorrectionOperation::ExcessPhaseCorrection,
            [20.0, 20_000.0],
            reason,
        )],
        rew_header_facts: None,
    };
    let source = match input.source {
        Some(source) => source,
        None => {
            return refused(String::from(
                "no single measurement source declares provenance for this channel; phase-critical work refused without declared evidence",
            ));
        }
    };
    let evidence =
        match build_channel_evidence(input.channel, source, input.freq_hz, input.has_phase_data) {
            Ok(evidence) => evidence,
            Err(reason) => return refused(reason),
        };
    // Single-channel excess-phase work is self-consistent with its own
    // timing reference; coherent summation needs the cross-channel match.
    let mut gate = gate_channel_operations(
        &evidence,
        policy,
        &INTAKE_BOUNDARY_BUDGETS,
        evidence.provenance.timing_reference_id.is_some(),
    );
    if !coherent_matched {
        gate.records
            .retain(|record| record.operation != CorrectionOperation::CoherentSummation);
        gate.records.push(unsupported_record(
            &evidence.channel,
            &evidence.measurement_id,
            CorrectionOperation::CoherentSummation,
            evidence.valid_band_hz,
            String::from(
                "coherent summation refused: gated channels do not share one timing-reference identity",
            ),
        ));
    }
    // Report-only provenance: cite what the source file declared. Attached
    // after verdict computation so header text can never influence a gate.
    gate.rew_header_facts = rew_facts_for_source(source);
    gate
}

/// Evaluate operation boundaries for one channel from its evidence.
///
/// Phase-critical operations additionally require loaded phase data, run on
/// the evidence-authorized valid band, and record an explicit refusal for
/// any measured support outside that band. Direct-sound detail requires
/// assessed gate/geometry and angular coverage beyond the capture kind. Magnitude, decay, and
/// loudness verdicts are assessment records: they never authorize operations
/// on their own, and unknown never passes a gate.
pub fn gate_channel_operations(
    evidence: &ChannelEvidence,
    policy: Option<&EvidencePolicy>,
    budgets: &BoundaryBudgets,
    common_reference_matched: bool,
) -> ChannelOperationGate {
    use roomeq_engine::analysis::quasi_anechoic::{DetailVerdict, PhaseSourceVerdict};

    if evidence.valid_bands_hz.len() > 1 {
        let mut records = Vec::new();
        for band in &evidence.valid_bands_hz {
            let mut segment = evidence.clone();
            segment.support_hz = *band;
            segment.valid_band_hz = *band;
            segment.valid_bands_hz = vec![*band];
            records.extend(
                gate_channel_operations(&segment, policy, budgets, common_reference_matched)
                    .records,
            );
        }
        for adjacent in evidence.valid_bands_hz.windows(2) {
            let gap = [adjacent[0][1], adjacent[1][0]];
            for operation in [
                CorrectionOperation::ExcessPhaseCorrection,
                CorrectionOperation::CoherentSummation,
                CorrectionOperation::DirectSoundSpeakerCorrection,
                CorrectionOperation::MagnitudeCorrection,
                CorrectionOperation::DecayAnalysis,
                CorrectionOperation::AbsoluteLoudnessAnalysis,
            ] {
                records.push(unsupported_record(
                    &evidence.channel,
                    &evidence.measurement_id,
                    operation,
                    gap,
                    String::from("internal gap outside declared usable measurement support"),
                ));
            }
        }
        // Existing correction dispatch consumes a channel-wide authorization
        // boolean. Until it requests an explicit band, a successful segment
        // verdict could incorrectly authorize correction inside the gap.
        for record in &mut records {
            if matches!(
                record.verdict,
                EligibilityVerdict::Eligible | EligibilityVerdict::Limited
            ) {
                record.verdict = EligibilityVerdict::Unsupported;
                record.observations.push(String::from(
                    "disjoint support requires band-aware correction dispatch",
                ));
            }
        }
        return ChannelOperationGate {
            channel: evidence.channel.clone(),
            measurement_id: evidence.measurement_id.clone(),
            records,
            rew_header_facts: None,
        };
    }

    let direct_required = evidence.provenance.capture_kind == ProvenanceCaptureKind::DirectSound
        || evidence.provenance.direct_sound.is_some();
    let direct = assess_direct_capture(
        &evidence.provenance,
        evidence.valid_band_hz,
        &evidence.measurement_id,
    );
    let direct_phase_supported = direct
        .as_ref()
        .is_ok_and(|report| report.phase_source == PhaseSourceVerdict::Supported);
    let valid_band_hz = direct
        .as_ref()
        .ok()
        .filter(|report| report.phase_source == PhaseSourceVerdict::Supported)
        .and_then(|report| report.valid_lower_hz.zip(report.valid_upper_hz))
        .map_or(evidence.valid_band_hz, |(lo, hi)| [lo, hi]);
    let direct_note = match &direct {
        Ok(report) => format!(
            "quasi-anechoic assessment: detail={:?}, phase={:?}, reflection_free_interval_s={:?}, valid_band_hz={:?}, reasons={:?}; policy={:?}",
            report.detail,
            report.phase_source,
            report.reflection_free_interval_s,
            [report.valid_lower_hz, report.valid_upper_hz],
            report.reason_codes,
            evidence
                .provenance
                .direct_sound
                .as_ref()
                .and_then(|direct| direct.policy.as_ref()),
        ),
        Err(reason) => format!(
            "direct-sound assessment unavailable: {reason}; broad restrained magnitude shaping remains separately assessed"
        ),
    };
    let mut records = Vec::new();
    let record_id = |operation: CorrectionOperation, band: [f64; 2]| {
        format!(
            "intake-{}-{operation:?}-{:.0}-{:.0}",
            evidence.channel, band[0], band[1]
        )
    };
    // Phase-critical operations on the authorized valid band.
    for operation in [
        CorrectionOperation::ExcessPhaseCorrection,
        CorrectionOperation::CoherentSummation,
    ] {
        if direct_required && !direct_phase_supported {
            records.push(unsupported_record(
                &evidence.channel,
                &evidence.measurement_id,
                operation,
                evidence.support_hz,
                direct_note.clone(),
            ));
            continue;
        }
        if let Some(capture) = &evidence.provenance.capture
            && let Err(reason) =
                capture.coherent_reference_at_frequency(capture.takes.len(), valid_band_hz[1])
        {
            records.push(unsupported_record(
                &evidence.channel,
                &evidence.measurement_id,
                operation,
                valid_band_hz,
                reason,
            ));
            continue;
        }
        if !evidence.has_phase_data {
            records.push(unsupported_record(
                &evidence.channel,
                &evidence.measurement_id,
                operation,
                valid_band_hz,
                String::from(
                    "no phase data loaded; phase-critical work refused without measured phase",
                ),
            ));
            continue;
        }
        let mut record = apply_operation_boundary(
            record_id(operation, valid_band_hz),
            operation,
            &channel_band_evidence(evidence, valid_band_hz),
            policy,
            budgets,
            common_reference_matched,
        );
        if direct_required {
            record.observations.push(direct_note.clone());
        }
        records.push(record);
    }
    // Measured support outside the authorized band is explicitly refused.
    if valid_band_hz != evidence.support_hz {
        for operation in [
            CorrectionOperation::ExcessPhaseCorrection,
            CorrectionOperation::CoherentSummation,
            CorrectionOperation::DirectSoundSpeakerCorrection,
        ] {
            if evidence.support_hz[0] < valid_band_hz[0] {
                records.push(unsupported_record(
                    &evidence.channel,
                    &evidence.measurement_id,
                    operation,
                    [evidence.support_hz[0], valid_band_hz[0]],
                    String::from(
                        "band outside the gate-limited valid band; short-gate evidence authorizes its valid band only",
                    ),
                ));
            }
            if valid_band_hz[1] < evidence.support_hz[1] {
                records.push(unsupported_record(
                    &evidence.channel,
                    &evidence.measurement_id,
                    operation,
                    [valid_band_hz[1], evidence.support_hz[1]],
                    String::from(
                        "band outside the gate-limited valid band; short-gate evidence authorizes its valid band only",
                    ),
                ));
            }
        }
    }
    // Direct-sound detail on the authorized band with angular discipline.
    let mut detail = apply_operation_boundary(
        record_id(
            CorrectionOperation::DirectSoundSpeakerCorrection,
            valid_band_hz,
        ),
        CorrectionOperation::DirectSoundSpeakerCorrection,
        &channel_band_evidence(evidence, valid_band_hz),
        policy,
        budgets,
        common_reference_matched,
    );
    if detail.verdict == EligibilityVerdict::Eligible
        && !direct
            .as_ref()
            .is_ok_and(|report| report.detail == DetailVerdict::DetailEligible)
    {
        detail.verdict = EligibilityVerdict::Unknown;
    }
    detail.observations.push(direct_note);
    records.push(detail);
    // These assessments use declared usable support, not the potentially
    // narrower direct-sound phase/detail band from the gate assessment.
    for operation in [
        CorrectionOperation::MagnitudeCorrection,
        CorrectionOperation::DecayAnalysis,
        CorrectionOperation::AbsoluteLoudnessAnalysis,
    ] {
        records.push(apply_operation_boundary(
            record_id(operation, evidence.valid_band_hz),
            operation,
            &channel_band_evidence(evidence, evidence.valid_band_hz),
            policy,
            budgets,
            common_reference_matched,
        ));
        for band in [
            [evidence.support_hz[0], evidence.valid_band_hz[0]],
            [evidence.valid_band_hz[1], evidence.support_hz[1]],
        ]
        .into_iter()
        .filter(|band| band[0] < band[1])
        {
            records.push(unsupported_record(
                &evidence.channel,
                &evidence.measurement_id,
                operation,
                band,
                String::from("band outside the declared usable measurement band"),
            ));
        }
    }
    ChannelOperationGate {
        channel: evidence.channel.clone(),
        measurement_id: evidence.measurement_id.clone(),
        records,
        rew_header_facts: None,
    }
}
