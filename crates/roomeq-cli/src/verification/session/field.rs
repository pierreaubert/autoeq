//! Measured field inputs, attestation, and paired evaluation.

use super::super::ir;
use super::{Artifact, Baseline, Revision, affected, artifact, current, read_artifact};
use anyhow::{Context, Result, bail};
use roomeq_model::quality::field_decision::{FieldEvidenceClass, FieldTakeV1};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct FieldProtocolInput {
    version: String,
    stimulus_hash: String,
    sample_rate_hz: u32,
    baseline_repeat_id: String,
    protocol: roomeq_model::quality::field_decision::FieldProtocolV1,
}

#[derive(Debug, Deserialize)]
struct FieldEvidenceInput {
    version: String,
    operator_id: String,
    rig_id: String,
    stimulus_hash: String,
    calibration_id: String,
    level_reference_id: String,
    sample_rate_hz: u32,
    takes: Vec<FieldEvidenceTake>,
}

#[derive(Debug, Deserialize)]
struct FieldEvidenceTake {
    source: String,
    seat: String,
    graph_id: String,
    file_sha256: String,
    evidence_class: String,
}

/// Register a validated field protocol, or reuse a previously frozen protocol.
pub(super) fn freeze_protocol(
    root: &Path,
    revision: &mut Revision,
    bundle: &roomeq_workflow::verification::VerificationBundle,
    path: &Path,
    has_manifest: bool,
) -> Result<usize> {
    let item = artifact(root, path)?;
    let input: FieldProtocolInput = serde_json::from_slice(&read_artifact(root, &item)?)?;
    let p = &input.protocol;
    p.validate().map_err(anyhow::Error::msg)?;
    if p.frequencies_hz
        .last()
        .is_some_and(|f| *f >= f64::from(input.sample_rate_hz) / 2.0)
    {
        bail!("Field protocol frequencies must be below half the capture sample rate");
    }
    if input.version != "roomeq.field-session-protocol/v1"
        || input.stimulus_hash != bundle.manifest.stimulus_hash
        || f64::from(input.sample_rate_hz) != bundle.manifest.sample_rate_hz
        || p.baseline_graph_id != bundle.baseline_graph
        || p.candidate_graph_id != bundle.candidate_graph
        || p.calibration_id != bundle.manifest.calibration_id
        || !bundle.manifest.source_ids.contains(&p.source_id)
        || p.seats
            .iter()
            .any(|seat| !bundle.manifest.seat_ids.contains(&seat.seat_id))
        || input.baseline_repeat_id.trim().is_empty()
    {
        bail!(
            "Field protocol does not match the frozen session graph, source, seats, rate, stimulus or calibration"
        );
    }
    if let Some(index) = revision
        .field_protocols
        .iter()
        .position(|old| old.sha256 == item.sha256)
    {
        return Ok(index);
    }
    if !revision.takes.is_empty() || has_manifest {
        bail!("Freeze the field protocol in a separate step before importing candidate takes");
    }
    let index = revision.field_protocols.len();
    revision.field_protocols.push(item);
    Ok(index)
}

enum FieldArm {
    Baseline,
    Candidate,
    Repeat,
}

struct FieldCapture<'a> {
    item: &'a Artifact,
    settings: &'a ir::IrAnalysisSettings,
    band: [f64; 2],
    synthetic: bool,
}

fn field_take(
    root: &Path,
    envelope: &FieldProtocolInput,
    trusted_evidence: Option<&FieldEvidenceInput>,
    seat: &str,
    arm: FieldArm,
    capture: FieldCapture<'_>,
) -> Result<Option<FieldTakeV1>> {
    let FieldCapture {
        item,
        settings,
        band,
        synthetic,
    } = capture;
    let protocol = &envelope.protocol;
    let (role, graph) = match arm {
        FieldArm::Candidate => ("candidate", &protocol.candidate_graph_id),
        FieldArm::Baseline => ("baseline", &protocol.baseline_graph_id),
        FieldArm::Repeat => ("repeat", &protocol.baseline_graph_id),
    };
    let rate = envelope.sample_rate_hz;
    let freqs = &protocol.frequencies_hz;
    if !current(root, item)
        || freqs.len() < 2
        || !band.iter().all(|value| value.is_finite())
        || band[0] <= 0.0
        || band[1] <= band[0]
        || freqs
            .iter()
            .any(|f| !f.is_finite() || *f <= 0.0 || *f >= f64::from(rate) / 2.0)
        || freqs.windows(2).any(|w| w[0] >= w[1])
        || band[0] > freqs[0]
        || band[1] < *freqs.last().unwrap_or(&f64::INFINITY)
        || settings.method != ir::IR_ANALYSIS_METHOD
        || !settings.magnitude_offset_db.is_finite()
    {
        return Ok(None);
    }
    let samples = ir::decode_ir(&read_artifact(root, item)?, f64::from(rate))?;
    if samples
        .len()
        .checked_mul(freqs.len())
        .is_none_or(|work| work > ir::MAX_DTFT_WORK)
    {
        bail!("Field IR exceeds direct response work limit");
    }
    let grid = freqs.iter().copied().collect();
    let response =
        roomeq_engine::response::try_compute_fir_complex_response(&samples, &grid, f64::from(rate))
            .map_err(|e| anyhow::anyhow!("Field IR response refused: {e}"))?;
    if response
        .iter()
        .any(|value| !value.norm().is_finite() || value.norm() <= 0.0)
    {
        return Ok(None);
    }
    let attested = trusted_evidence.is_some_and(|evidence| {
        evidence
            .takes
            .iter()
            .filter(|take| {
                take.source == protocol.source_id
                    && take.seat == seat
                    && take.graph_id == *graph
                    && take.file_sha256 == item.sha256
                    && take.evidence_class == "independent_measured"
            })
            .count()
            == 1
    });
    let class = if synthetic {
        FieldEvidenceClass::SyntheticOrDerived
    } else if attested {
        FieldEvidenceClass::IndependentMeasured
    } else {
        FieldEvidenceClass::Unknown
    };
    Ok(Some(FieldTakeV1 {
        take_id: format!("{role}:{seat}:{}", item.sha256),
        content_digest: item.sha256.clone(),
        evidence_class: class,
        rig_id: protocol.rig_id.clone(),
        source_id: protocol.source_id.clone(),
        seat_id: seat.into(),
        calibration_id: settings.calibration_id.clone(),
        level_reference_id: protocol.level_reference_id.clone(),
        graph_id: graph.clone(),
        frequencies_hz: freqs.clone(),
        spl_db: response
            .iter()
            .map(|value| 20.0 * value.norm().log10() + settings.magnitude_offset_db)
            .collect(),
    }))
}

pub(super) fn evaluate_field(
    root: &Path,
    revision: &Revision,
    protocol_index: usize,
    baseline: Option<&Baseline>,
    evidence_path: Option<&Path>,
) -> Result<(serde_json::Value, Vec<Artifact>, i32)> {
    use roomeq_model::quality::field_decision::{
        FieldDecisionV1, FieldSeatInputV1, evaluate_field_decision, field_retake_needs,
    };
    let protocol_artifact = revision
        .field_protocols
        .get(protocol_index)
        .context("The selected field protocol is missing from this revision")?;
    if !current(root, protocol_artifact) {
        bail!(
            "Frozen field protocol is missing or changed; affected: {}",
            affected(revision)
        );
    }
    let envelope: FieldProtocolInput =
        serde_json::from_slice(&read_artifact(root, protocol_artifact)?)?;
    let p = &envelope.protocol;
    let mut dependencies = vec![
        revision.plan.clone(),
        revision.graph.clone(),
        protocol_artifact.clone(),
    ];
    dependencies.extend(revision.resources.clone());
    let evidence = if let Some(path) = evidence_path {
        let item = artifact(root, path)?;
        let value: FieldEvidenceInput = serde_json::from_slice(&read_artifact(root, &item)?)?;
        dependencies.push(item);
        Some(value)
    } else {
        None
    };
    let deployment = revision.deployments.last();
    if let Some(item) = deployment.and_then(|d| d.readback.as_ref()) {
        if !current(root, item) {
            bail!("Deployment observation is stale");
        }
        dependencies.push(item.clone());
    }
    let setup = baseline.map(|b| &b.setup);
    if let Some(item) = setup.and_then(|s| s.calibration.as_ref()) {
        dependencies.push(item.clone());
    }
    let trusted = match (setup, evidence.as_ref(), deployment) {
        (Some(s), Some(e), Some(d)) => {
            e.version == "roomeq.field-capture-handoff/v1"
                && s.rig_id.as_deref() == Some(p.rig_id.as_str())
                && s.level_reference_id.as_deref() == Some(p.level_reference_id.as_str())
                && s.operator_id.as_deref() == Some(e.operator_id.as_str())
                && !e.operator_id.trim().is_empty()
                && d.evidence_kind == "operator_observed"
                && d.operator_id.as_deref() == Some(e.operator_id.as_str())
                && s.calibration.as_ref().is_some_and(|c| current(root, c))
                && e.rig_id == p.rig_id
                && e.level_reference_id == p.level_reference_id
                && e.calibration_id == p.calibration_id
                && e.stimulus_hash == envelope.stimulus_hash
                && e.sample_rate_hz == envelope.sample_rate_hz
        }
        _ => false,
    };
    let trusted_evidence = evidence.as_ref().filter(|_| trusted);
    let mut inputs = Vec::new();
    for seat in &p.seats {
        let mut result = FieldSeatInputV1 {
            seat_id: seat.seat_id.clone(),
            baseline: None,
            candidate: None,
            baseline_repeat: None,
        };
        let take = revision
            .takes
            .iter()
            .rev()
            .find(|take| take.entry.source == p.source_id && take.entry.seat == seat.seat_id);
        if let Some(take) = take
            && let Some(ir) = &take.entry.ir_analysis
            && let Some(item) = take.current_capture(root)
        {
            result.candidate = field_take(
                root,
                &envelope,
                trusted_evidence,
                &seat.seat_id,
                FieldArm::Candidate,
                FieldCapture {
                    item,
                    settings: &ir.settings,
                    band: ir.valid_band_hz,
                    synthetic: take.entry.synthetic,
                },
            )?;
            dependencies.push(item.clone());
            if let Some(base) = &ir.baseline
                && let Some(item) = take
                    .dependencies
                    .iter()
                    .find(|item| item.sha256 == base.file_sha256)
            {
                result.baseline = field_take(
                    root,
                    &envelope,
                    trusted_evidence,
                    &seat.seat_id,
                    FieldArm::Baseline,
                    FieldCapture {
                        item,
                        settings: &base.settings,
                        band: base.valid_band_hz,
                        synthetic: base.synthetic,
                    },
                )?;
                dependencies.push(item.clone());
            }
        }
        if let Some(take) = baseline.and_then(|baseline| {
            baseline.takes.iter().find(|take| {
                take.source == p.source_id
                    && take.seat == seat.seat_id
                    && take.repeat_id == envelope.baseline_repeat_id
            })
        }) {
            result.baseline_repeat = field_take(
                root,
                &envelope,
                trusted_evidence,
                &seat.seat_id,
                FieldArm::Repeat,
                FieldCapture {
                    item: &take.artifact,
                    settings: &take.settings,
                    band: take.valid_band_hz,
                    synthetic: take.synthetic,
                },
            )?;
            dependencies.push(take.artifact.clone());
        }
        inputs.push(result);
    }
    let output = deployment.and_then(|d| d.observed_output_dbfs);
    let measured = evaluate_field_decision(p, &inputs, output);
    let retake_needs = field_retake_needs(p, &inputs, &measured);
    let mut diagnostic_inputs = inputs.clone();
    for take in diagnostic_inputs
        .iter_mut()
        .flat_map(|seat| {
            [
                &mut seat.baseline,
                &mut seat.candidate,
                &mut seat.baseline_repeat,
            ]
        })
        .flatten()
    {
        take.evidence_class = FieldEvidenceClass::IndependentMeasured;
    }
    let diagnostic = evaluate_field_decision(p, &diagnostic_inputs, output);
    let code = if measured.decision == FieldDecisionV1::Accept {
        0
    } else {
        1
    };
    let native_graph: serde_json::Value =
        serde_json::from_slice(&read_artifact(root, &revision.graph)?)?;
    let payload = serde_json::json!({"baseline_graph":p.baseline_graph_id, "candidate_graph":revision.candidate_graph,
        "stimulus_hash":envelope.stimulus_hash, "protocol_sha256":protocol_artifact.sha256, "protocol":p,
        "source_id":p.source_id, "rig_id":p.rig_id,
        "provenance":{"operator_id":evidence.as_ref().map(|e| &e.operator_id), "deployment_evidence":deployment.map(|d| &d.evidence_kind), "operator_observed":trusted,
            "endpoint":deployment.map(|d| &d.endpoint), "sample_rate_hz":deployment.map(|d| d.sample_rate_hz),
            "output_assignments":deployment.map(|d| &d.output_assignments), "observed_output_dbfs":deployment.and_then(|d| d.observed_output_dbfs)},
        "seat_inputs":inputs, "measured_decision":measured, "retake_needs":retake_needs, "unverified_numerical_diagnostic":diagnostic,
        "native_graph":native_graph, "graph_sha256":revision.graph.sha256, "dependencies":dependencies,
        "diagnostic_scope":"Numerical diagnostic only; synthetic or unattested inputs do not establish a measured room outcome."});
    let binding =
        roomeq_model::payload_binding::PayloadBinding::new(&payload, &revision.candidate_graph);
    let document = serde_json::json!({"version":"roomeq.field-session-report/v1", "payload":payload, "payload_binding":binding});
    Ok((document, dependencies, code))
}
