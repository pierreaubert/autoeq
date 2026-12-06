
use super::frozen_bundle_resource::FrozenBundleResource;
use super::frozen_output_bundle::FrozenOutputBundle;
use super::helpers::io_invalid;
use super::types::BundleManifest;
use super::types::CapturedBundleFiles;
use super::types::OutputBundleVerification;
use crate::artifacts::sha256_hex;
use crate::export_formats::checked_convolution_resource_references;
use roomeq_model::{DspGraph, decision_ledger::GraphIdentity};
use std::collections::BTreeMap;
use std::io::{self};
use std::sync::Arc;

pub(super) fn frozen_convolution_resources(
    output: &DspGraph,
    manifest: Option<&BundleManifest>,
    captured_files: &CapturedBundleFiles,
) -> io::Result<BTreeMap<String, FrozenBundleResource>> {
    let Some(manifest) = manifest else {
        return Ok(BTreeMap::new());
    };
    let references = checked_convolution_resource_references(output)
        .map_err(|error| io_invalid(format!("invalid convolution references: {error}")))?;
    let inventory = output
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.final_convolution_sha256.as_ref());
    let mut resources = BTreeMap::new();
    for reference in references {
        let key = reference.replace('\\', "/");
        let record = manifest.files.get(&key).ok_or_else(|| {
            io_invalid(format!(
                "manifested graph convolution reference is not a bundled file: {reference}"
            ))
        })?;
        let expected = inventory
            .and_then(|inventory| inventory.get(&reference))
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                io_invalid(format!(
                    "manifested convolution reference has no SHA-256 binding: {reference}"
                ))
            })?;
        if expected != &record.sha256 {
            return Err(io_invalid(format!(
                "manifested convolution reference and final SHA-256 inventory disagree: {reference}"
            )));
        }
        let bytes = captured_files.get(&key).ok_or_else(|| {
            io_invalid(format!(
                "manifested convolution resource is missing from the captured snapshot: {reference}"
            ))
        })?;
        if bytes.len() as u64 != record.size_bytes || sha256_hex(bytes) != *expected {
            return Err(io_invalid(format!(
                "manifested convolution resource failed integrity validation: {reference}"
            )));
        }
        resources.insert(
            reference.clone(),
            FrozenBundleResource {
                relative_path: reference,
                sha256: expected.clone(),
                bytes: Arc::clone(bytes),
            },
        );
    }
    Ok(resources)
}

pub(super) fn frozen_output_bundle(
    output: DspGraph,
    slim_graph_bytes: Vec<u8>,
    slim_graph_identity: GraphIdentity,
    verification: OutputBundleVerification,
    resources: BTreeMap<String, FrozenBundleResource>,
    measurement_index_json: Option<Arc<[u8]>>,
    measurement_sidecars: BTreeMap<String, Arc<[u8]>>,
) -> FrozenOutputBundle {
    let raw_graph_sha256 = sha256_hex(&slim_graph_bytes);
    FrozenOutputBundle {
        output,
        slim_graph_bytes: Arc::from(slim_graph_bytes),
        raw_graph_sha256,
        slim_graph_identity,
        verification,
        resources,
        measurement_index_json,
        measurement_sidecars,
    }
}
