
use super::consts::VERIFICATION_COMPARISON_POLICY;
use super::helpers::decode_wav_frames;
use super::types::BundleRequest;
use anyhow::{Context, Result, anyhow, bail};
use std::path::{Path, PathBuf};

/// Generate a small-signal verification bundle from a finalized graph.
///
/// Sources come from the graph's channel names; seats, baseline,
/// calibration, and stimulus come from the operator request. Convolution
/// sidecars resolve against `source_dir` and are hashed with tap counts;
/// a missing or undecodable sidecar fails generation. Driver-level convolution
/// requires a prediction manifest with explicit physical-output assignments;
/// legacy channel-only snapshots cannot represent those paths.
/// With a prediction manifest, the bundle carries generated IR comparisons.
/// The legacy scalar expected-output list stays empty; it is not an SPL verdict.
/// Writes `<dest_dir>/verification-bundle.json` and returns its path.
///
/// # Errors
/// Rejects missing identities, unsupported graphs/measurements, invalid resources,
/// or an occupied destination. Never overwrites an existing bundle or recording.
pub fn generate_verification_bundle(
    dsp_output: &roomeq_model::DspGraph,
    request: &BundleRequest,
    source_dir: &Path,
    dest_dir: &Path,
) -> Result<PathBuf> {
    let resources = roomeq_workflow::export::load_convolution_resources(dsp_output, source_dir)?;
    generate_verification_bundle_with_resources(dsp_output, request, &resources, dest_dir)
}

pub(crate) fn generate_verification_bundle_with_resources(
    dsp_output: &roomeq_model::DspGraph,
    request: &BundleRequest,
    captured: &[roomeq_workflow::export_formats::ConvolutionResource],
    dest_dir: &Path,
) -> Result<PathBuf> {
    if request.baseline_graph.trim().is_empty() {
        bail!(
            "Verification bundle needs a baseline graph fingerprint (pass --baseline-graph <FINGERPRINT>)"
        );
    }
    if request.calibration_id.trim().is_empty() {
        bail!("Verification bundle needs a calibration identity (pass --calibration-id <ID>)");
    }
    if request.stimulus_hash.trim().is_empty() {
        bail!("Verification bundle needs a stimulus content hash (pass --stimulus-hash <HASH>)");
    }
    let seats: Vec<String> = request
        .seats
        .iter()
        .map(|seat| seat.trim().to_string())
        .filter(|seat| !seat.is_empty())
        .collect();
    if seats.is_empty() {
        bail!("Verification bundle needs at least one seat ID (pass --verification-seats <SEATS>)");
    }
    let mut sources: Vec<String> = dsp_output.channels.keys().cloned().collect();
    if sources.is_empty() {
        bail!("Verification bundle needs at least one channel in the finalized graph");
    }
    sources.sort();
    // Decision metadata must not create a second, self-referential graph identity.
    let mut processing_graph = dsp_output.clone();
    processing_graph.correction_decisions = None;
    let candidate = roomeq_workflow::final_ledger::canonical_graph_identity(&processing_graph);
    // The baseline fingerprint is operator-supplied: only its format is
    // checked here (16 lowercase hex chars, matching the fingerprint
    // scheme); the canonical bytes live in the referenced run.
    if request.baseline_graph.len() != 16
        || !request
            .baseline_graph
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        bail!(
            "Baseline graph fingerprint {:?} is not a 16-digit hex fingerprint",
            request.baseline_graph
        );
    }
    let baseline = roomeq_workflow::final_ledger::GraphIdentity {
        canonical_json: String::new(),
        fingerprint: request.baseline_graph.clone(),
    };
    let resources = captured
        .iter()
        .map(|resource| {
            Ok(roomeq_workflow::verification::BundleResource {
                resource_id: resource.reference.clone(),
                taps: decode_wav_frames(&resource.bytes, &resource.reference)?,
                content_hash: resource.sha256(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    for channel in &sources {
        let chain = dsp_output.channels.get(channel).expect("channel listed");
        if request.prediction_manifest.is_none()
            && let Some(drivers) = chain.drivers.as_ref()
            && drivers
                .iter()
                .flat_map(|driver| driver.plugins.iter())
                .any(|plugin| plugin.plugin_type == "convolution")
        {
            bail!(
                "Channel '{channel}' carries driver-level convolution: the bundle snapshot covers channel-level plugins only, so a driver FIR would be silently absent"
            );
        }
    }
    let prediction = request
        .prediction_manifest
        .as_ref()
        .map(|manifest| super::prediction::generate(dsp_output, request, manifest, captured))
        .transpose()?;
    if let Some((plans, _)) = &prediction {
        sources = plans
            .iter()
            .map(|plan| plan.source.clone())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
    }
    let bundle = roomeq_workflow::verification::VerificationBundle::build(
        &baseline,
        &candidate,
        dsp_output,
        sources,
        seats,
        Vec::new(),
        request.sample_rate_hz,
        request.calibration_id.clone(),
        request.stimulus_hash.clone(),
        VERIFICATION_COMPARISON_POLICY.to_string(),
        roomeq_workflow::verification::TrialLevel::SmallSignal,
        resources,
    )
    .map_err(|reason| anyhow!("Verification bundle refused the finalized graph: {reason}"))?;
    std::fs::create_dir_all(dest_dir)
        .with_context(|| format!("Cannot create verification bundle dir {dest_dir:?}"))?;
    let path = dest_dir.join("verification-bundle.json");
    let mut document = serde_json::to_value(&bundle)?;
    if let Some((plans, provenance)) = prediction {
        document["ir_comparisons"] = serde_json::to_value(plans)?;
        document["prediction_provenance"] = provenance;
        document["prediction_graph"] = serde_json::from_str(&candidate.canonical_json)?;
        let binding =
            roomeq_model::payload_binding::PayloadBinding::new(&document, &candidate.fingerprint);
        document["prediction_binding"] = serde_json::to_value(binding)?;
    }
    let json = serde_json::to_vec_pretty(&document)?;
    use std::io::Write;
    let mut file = tempfile::NamedTempFile::new_in(dest_dir)?;
    file.write_all(&json)
        .with_context(|| format!("Failed to write verification bundle to {path:?}"))?;
    file.persist_noclobber(&path)
        .with_context(|| format!("Verification bundle destination must be new: {path:?}"))?;
    Ok(path)
}
