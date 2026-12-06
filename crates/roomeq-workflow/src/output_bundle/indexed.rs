
use super::helpers::checked_bundle_member;
use super::helpers::io_invalid;
use super::types::BundleManifest;
use super::types::CapturedBundleFiles;
use crate::artifacts::safe_artifact_path;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) fn indexed_member_path(
    assets: &Path,
    relative_text: &str,
    manifest: Option<&BundleManifest>,
    captured_files: Option<&CapturedBundleFiles>,
) -> io::Result<PathBuf> {
    let relative = PathBuf::from(relative_text);
    crate::artifacts::validate_relative_artifact_path(&relative)?;
    if let Some(manifest) = manifest {
        let key = relative
            .to_str()
            .ok_or_else(|| io_invalid("artifact member path is not valid UTF-8"))?
            .replace('\\', "/");
        if !manifest.files.contains_key(&key) {
            return Err(io_invalid(format!(
                "measurement index references unhashed bundle member: {relative_text}"
            )));
        }
        if let Some(captured_files) = captured_files {
            if !captured_files.contains_key(&key) {
                return Err(io_invalid(format!(
                    "measurement index references uncaptured bundle member: {relative_text}"
                )));
            }
            return Ok(assets.join(relative));
        }
        checked_bundle_member(assets, &relative)
    } else {
        safe_artifact_path(assets, &relative)
    }
}

pub(super) fn indexed_member_is_available(
    assets: &Path,
    relative_text: &str,
    manifest: Option<&BundleManifest>,
    captured_files: Option<&CapturedBundleFiles>,
) -> io::Result<bool> {
    if let Some(manifest) = manifest {
        let key = relative_text.replace('\\', "/");
        if !manifest.files.contains_key(&key) {
            return Err(io_invalid(format!(
                "measurement index references unhashed bundle member: {relative_text}"
            )));
        }
        if let Some(captured_files) = captured_files {
            return Ok(captured_files.contains_key(&key));
        }
    }
    if let Some(captured_files) = captured_files {
        let key = relative_text.replace('\\', "/");
        return Ok(captured_files.contains_key(&key));
    }
    Ok(indexed_member_path(assets, relative_text, manifest, captured_files)?.is_file())
}

pub(super) fn indexed_measurement_paths(index: &serde_json::Value) -> BTreeSet<String> {
    let mut paths = BTreeSet::new();
    if let Some(channels) = index.get("channels").and_then(serde_json::Value::as_object) {
        for entry in channels.values() {
            if let Some(fields) = entry.as_object() {
                paths.extend(
                    fields
                        .values()
                        .filter_map(serde_json::Value::as_str)
                        .map(str::to_owned),
                );
            }
        }
    }
    for key in ["deployed_source_curves", "deployed_source_curve_metadata"] {
        if let Some(curves) = index.get(key).and_then(serde_json::Value::as_object) {
            paths.extend(
                curves
                    .values()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::to_owned),
            );
        }
    }
    paths
}

pub(super) fn indexed_measurement_sidecars(
    index: &serde_json::Value,
    captured_files: &CapturedBundleFiles,
) -> io::Result<BTreeMap<String, Arc<[u8]>>> {
    let mut sidecars = BTreeMap::new();
    for relative_text in indexed_measurement_paths(index) {
        let relative = PathBuf::from(&relative_text);
        crate::artifacts::validate_relative_artifact_path(&relative)?;
        let key = relative_text.replace('\\', "/");
        if let Some(bytes) = captured_files.get(&key) {
            sidecars.insert(key, Arc::clone(bytes));
        }
    }
    Ok(sidecars)
}
