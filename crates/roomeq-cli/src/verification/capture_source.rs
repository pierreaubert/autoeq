
use super::capture_manifest::load_and_validate_manifest;
use super::capture_manifest::request_trial_label;
use super::helpers::refuse_raw_take_overwrite;
use super::sha256::sha256_bytes_hex;
use super::types::VerificationReport;
use super::types::VerifyRequest;
use super::types::probe_capture_wav;
use super::verification_summary;
use anyhow::{Context, Result, bail};

/// Capture source vocabulary for CLI display.
///
/// Predicted transfer, exported-backend simulation, and actual acoustic
/// capture are distinct evidence kinds; a synthetic capture is never a
/// real playback validation, and no modeled score is a listener result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureSource {
    /// Model-predicted transfer through the candidate graph.
    Predicted,
    /// Simulation through the exported backend (not acoustic proof).
    BackendSimulation,
    /// Microphone capture of real playback.
    Recorded,
    /// Deterministic fixture capture (regression only, never validation).
    Synthetic,
}

impl CaptureSource {
    /// Machine-readable label; synthetic sources never read as real playback.
    pub fn as_label(self) -> &'static str {
        match self {
            CaptureSource::Predicted => "predicted",
            CaptureSource::BackendSimulation => "backend_simulation",
            CaptureSource::Recorded => "recorded_capture",
            CaptureSource::Synthetic => "synthetic_capture",
        }
    }

    /// Only a microphone capture of real playback counts as playback evidence.
    pub fn is_real_playback(self) -> bool {
        matches!(self, CaptureSource::Recorded)
    }
}

/// Classify a capture for display: fixture captures stay synthetic and are
/// never labelled as real playback.
pub fn classify_capture_kind(synthetic: bool) -> CaptureSource {
    if synthetic {
        CaptureSource::Synthetic
    } else {
        CaptureSource::Recorded
    }
}

pub(super) fn evaluate_operator_captures(request: &VerifyRequest) -> Result<VerificationReport> {
    refuse_raw_take_overwrite(&request.manifest, &request.report)
        .context("Verification report must not replace its capture manifest")?;
    if let Some(plan) = &request.coverage_plan {
        refuse_raw_take_overwrite(plan, &request.report)
            .context("Verification report must not replace its comparison plan")?;
    }
    let manifest = load_and_validate_manifest(
        &request.manifest,
        request.expected_graph.as_deref(),
        request.expected_stimulus.as_deref(),
    )?;
    if manifest.entries.is_empty() {
        bail!(
            "Verification manifest {:?} holds no captures; nothing to verify",
            request.manifest
        );
    }
    let mut detail = vec![format!("validated {} capture(s)", manifest.entries.len())];
    for entry in &manifest.entries {
        if let Some(noise) = entry
            .ir_analysis
            .as_ref()
            .and_then(|analysis| analysis.ambient_noise.as_ref())
        {
            for path in [&noise.path, &noise.calibration_path] {
                refuse_raw_take_overwrite(
                    &super::ir_views::capture_path(entry, path),
                    &request.report,
                )
                .context("Verification report must not replace its noise capture or calibration")?;
            }
        }
        if let Some(baseline) = entry
            .ir_analysis
            .as_ref()
            .and_then(|analysis| analysis.baseline.as_ref())
        {
            refuse_raw_take_overwrite(
                &super::ir_views::baseline_path(entry, baseline),
                &request.report,
            )
            .context("Verification report must not replace its baseline capture")?;
        }
    }
    if let Some(plan_path) = &request.coverage_plan {
        let raw = std::fs::read_to_string(plan_path)
            .with_context(|| format!("Cannot read coverage plan {plan_path:?}"))?;
        let bundle: roomeq_workflow::verification::VerificationBundle = serde_json::from_str(&raw)
            .with_context(|| format!("Malformed coverage plan {plan_path:?}"))?;
        if bundle.bundle_version != roomeq_workflow::verification::VERIFICATION_BUNDLE_VERSION {
            bail!(
                "Coverage plan {:?} has unsupported bundle version {:?}; expected {:?}",
                plan_path,
                bundle.bundle_version,
                roomeq_workflow::verification::VERIFICATION_BUNDLE_VERSION
            );
        }
        // The manifest must claim this plan's candidate graph and
        // stimulus: a stale plan binding is rejected, not compared.
        if manifest.graph_id != bundle.candidate_graph {
            bail!(
                "Verification manifest claims graph {:?} but the bundle plan binds candidate {:?}; re-record against the planned graph",
                manifest.graph_id,
                bundle.candidate_graph
            );
        }
        if manifest.stimulus_hash != bundle.manifest.stimulus_hash {
            bail!(
                "Verification manifest claims stimulus {:?} but the bundle plan requires {:?}; mismatched stimuli are never compared",
                manifest.stimulus_hash,
                bundle.manifest.stimulus_hash
            );
        }
        let manifest_trial = request_trial_label(&request.manifest)?;
        if manifest_trial.as_deref() != Some(bundle.trial_level.as_label()) {
            bail!(
                "Trial type mismatch: manifest declares {:?} but the bundle plan requires {:?}; small-signal and limiter trials are separate evidence",
                manifest_trial,
                bundle.trial_level.as_label()
            );
        }
        let mut missing = Vec::new();
        for source in &bundle.manifest.source_ids {
            for seat in &bundle.manifest.seat_ids {
                if !manifest
                    .entries
                    .iter()
                    .any(|entry| &entry.source == source && &entry.seat == seat)
                {
                    missing.push(format!("{source}/{seat}"));
                }
            }
        }
        if !missing.is_empty() {
            bail!(
                "Capture coverage misses required source/seat pairs: {}; record every planned pair before comparing",
                missing.join(", ")
            );
        }
        for entry in &manifest.entries {
            let probed = probe_capture_wav(&entry.path)?;
            if f64::from(probed.sample_rate_hz) != bundle.manifest.sample_rate_hz {
                bail!(
                    "Capture {:?} sample rate {} Hz does not match the bundle plan {} Hz; unmatched settings are never compared",
                    entry.path,
                    probed.sample_rate_hz,
                    bundle.manifest.sample_rate_hz
                );
            }
        }
        detail.push(format!(
            "trial {} matches plan; required source/seat coverage present; sample rates match {} Hz",
            bundle.trial_level.as_label(),
            bundle.manifest.sample_rate_hz
        ));
        let document: serde_json::Value = serde_json::from_str(&raw)?;
        super::prediction::validate_generated_bundle(&document, &bundle)?;
        if let Some(plans) = document.get("ir_comparisons") {
            let plans: Vec<super::ir::IrComparisonPlan> = serde_json::from_value(plans.clone())
                .context("Invalid predeclared IR comparison plans")?;
            for entry in &manifest.entries {
                refuse_raw_take_overwrite(&entry.path, &request.report)?;
            }
            let mut report = super::ir_compare::compare_capture_set(&bundle, &manifest, &plans)?;
            report.coverage_plan_sha256 = Some(sha256_bytes_hex(raw.as_bytes()));
            return Ok(report);
        }
    } else {
        for entry in &manifest.entries {
            probe_capture_wav(&entry.path)?;
        }
        detail.push(String::from(
            "no coverage plan given: files decode; trial, coverage, and settings unchecked",
        ));
    }
    for entry in &manifest.entries {
        refuse_raw_take_overwrite(&entry.path, &request.report)?;
    }
    let synthetic = manifest
        .entries
        .iter()
        .all(|entry| entry.declared_source == CaptureSource::Synthetic);
    if synthetic {
        detail.push(String::from(
            "synthetic_capture: deterministic fixtures only; never real playback validation",
        ));
    }
    detail.push(String::from(
        "prediction comparison outstanding: validated captures are not a playback pass",
    ));
    Ok(verification_summary(
        &manifest,
        None,
        Some(detail.join("; ")),
    ))
}
