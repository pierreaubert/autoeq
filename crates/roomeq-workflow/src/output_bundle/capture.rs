
use super::consts::ARTIFACT_BUNDLE_MANIFEST_FILENAME;
use super::consts::MAX_BUNDLE_MANIFEST_BYTES;
use super::consts::MAX_BUNDLE_MANIFEST_FILES;
use super::consts::MAX_BUNDLE_MEMBER_BYTES;
use super::consts::MAX_BUNDLE_TOTAL_BYTES;
use super::consts::MAX_NATIVE_GRAPH_BYTES;
use super::consts::manifested_member_label;
use super::indexed::indexed_measurement_paths;
use super::load::load_manifest;
use super::load::load_output_bundle_frozen_snapshot;
use super::helpers::assets_dir_for;
use super::helpers::checked_bundle_member;
use super::helpers::io_invalid;
use super::output_bundle_locks::lock_output_bundle_paths;
use super::read::read_bounded_file;
use super::recover::recover_output_bundle_transactions_locked;
use super::types::BundleContentIdentity;
use super::types::BundleManifest;
use super::types::CapturedBundleFiles;
use super::verify::verify_bundle_tree_matches_manifest;
use crate::artifacts::{safe_artifact_path, sha256_hex};
use std::collections::BTreeMap;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) fn capture_manifested_bundle_files(
    assets: &Path,
    manifest: &BundleManifest,
) -> io::Result<CapturedBundleFiles> {
    let mut captured = BTreeMap::new();
    for (name, expected) in &manifest.files {
        let relative = PathBuf::from(name);
        let path = checked_bundle_member(assets, &relative)?;
        let metadata = std::fs::symlink_metadata(&path)?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(io_invalid(format!(
                "artifact bundle member is not a regular file: {name}"
            )));
        }
        if expected.size_bytes > MAX_BUNDLE_MEMBER_BYTES {
            return Err(io_invalid(format!(
                "artifact bundle member exceeds its size limit: {name}"
            )));
        }
        let file = std::fs::File::open(&path)?;
        let mut bytes = Vec::with_capacity(expected.size_bytes as usize);
        file.take(expected.size_bytes.saturating_add(1))
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 != expected.size_bytes || sha256_hex(&bytes) != expected.sha256 {
            return Err(io_invalid(format!(
                "{} failed artifact bundle integrity validation",
                manifested_member_label(name)
            )));
        }
        captured.insert(name.clone(), Arc::<[u8]>::from(bytes));
    }
    Ok(captured)
}

/// Hash validated manifest content independently of its A11 transaction generation.
///
/// A11 creates a new generation identifier when it republishes an otherwise
/// identical graph and support tree. Recovery compares this canonical content
/// digest while A11 remains responsible for validating the actual generation.
///
/// # Errors
/// Returns an error when the graph, manifest, or manifested support tree is
/// malformed, inconsistent, oversized, or changes while being inspected.
pub(crate) fn capture_bundle_content_identity(
    output_path: &Path,
    require_manifest: bool,
) -> io::Result<Option<BundleContentIdentity>> {
    let _locks = lock_output_bundle_paths(&[output_path])?;
    recover_output_bundle_transactions_locked(output_path)?;
    capture_bundle_content_identity_locked(output_path, require_manifest)
}

pub(super) fn capture_bundle_content_identity_locked(
    output_path: &Path,
    require_manifest: bool,
) -> io::Result<Option<BundleContentIdentity>> {
    let graph_bytes =
        match read_bounded_file(output_path, MAX_NATIVE_GRAPH_BYTES, "native output graph") {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
    let graph_sha256 = sha256_hex(&graph_bytes);
    let assets = assets_dir_for(output_path);
    let manifest_path = assets.join(ARTIFACT_BUNDLE_MANIFEST_FILENAME);
    let manifest_bytes = match read_bounded_file(
        &manifest_path,
        MAX_BUNDLE_MANIFEST_BYTES,
        "artifact bundle manifest",
    ) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound && !require_manifest => {
            if read_bounded_file(output_path, MAX_NATIVE_GRAPH_BYTES, "native output graph")?
                != graph_bytes
            {
                return Err(io_invalid(
                    "native output graph changed during identity capture",
                ));
            }
            return Ok(Some(BundleContentIdentity {
                graph_sha256,
                manifest_content_sha256: None,
            }));
        }
        Err(error) => return Err(error),
    };
    let manifest: BundleManifest = serde_json::from_slice(&manifest_bytes)
        .map_err(|error| io_invalid(format!("invalid artifact bundle manifest: {error}")))?;
    let checked_manifest = load_manifest(&assets)?
        .ok_or_else(|| io_invalid("artifact bundle manifest disappeared during validation"))?;
    if checked_manifest != manifest {
        return Err(io_invalid(
            "artifact bundle manifest changed during validation",
        ));
    }
    if manifest.graph_sha256 != graph_sha256 {
        return Err(io_invalid(
            "native output graph does not match artifact bundle manifest",
        ));
    }
    verify_bundle_tree_matches_manifest(&assets, &manifest)?;

    if require_manifest {
        load_output_bundle_frozen_snapshot(output_path, |_| Ok(()), |_| Ok(()))
            .map_err(|error| io_invalid(format!("manifested bundle validation failed: {error}")))?;
    }

    let mut content_identity = manifest;
    // This identifier is assigned by each A11 publication transaction and is
    // intentionally excluded from recovery's content identity.
    content_identity.generation.clear();
    let canonical_bytes = serde_json::to_vec(&content_identity).map_err(io::Error::other)?;

    if read_bounded_file(
        &manifest_path,
        MAX_BUNDLE_MANIFEST_BYTES,
        "artifact bundle manifest",
    )? != manifest_bytes
        || read_bounded_file(output_path, MAX_NATIVE_GRAPH_BYTES, "native output graph")?
            != graph_bytes
    {
        return Err(io_invalid(
            "native output graph or artifact manifest changed during identity capture",
        ));
    }
    Ok(Some(BundleContentIdentity {
        graph_sha256,
        manifest_content_sha256: Some(sha256_hex(&canonical_bytes)),
    }))
}

pub(super) fn capture_legacy_indexed_measurement_sidecars(
    assets: &Path,
    index: &serde_json::Value,
    captured_files: &mut CapturedBundleFiles,
) -> io::Result<()> {
    let mut total_bytes = 0_u64;
    for relative_text in indexed_measurement_paths(index) {
        let relative = PathBuf::from(&relative_text);
        crate::artifacts::validate_relative_artifact_path(&relative)?;
        let path = safe_artifact_path(assets, &relative)?;
        let metadata = match std::fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(io_invalid(format!(
                "indexed measurement member is not a regular file: {relative_text}"
            )));
        }
        if metadata.len() > MAX_BUNDLE_MEMBER_BYTES {
            return Err(io_invalid(
                "indexed measurement member exceeds its size limit",
            ));
        }
        total_bytes = total_bytes
            .checked_add(metadata.len())
            .ok_or_else(|| io_invalid("measurement sidecar size overflow"))?;
        if total_bytes > MAX_BUNDLE_TOTAL_BYTES || captured_files.len() >= MAX_BUNDLE_MANIFEST_FILES
        {
            return Err(io_invalid("indexed measurement files exceed bundle limits"));
        }
        let bytes = read_bounded_file(&path, MAX_BUNDLE_MEMBER_BYTES, "measurement sidecar")?;
        if bytes.len() as u64 != metadata.len() {
            return Err(io_invalid(
                "indexed measurement member changed while being captured",
            ));
        }
        let key = relative_text.replace('\\', "/");
        captured_files.insert(key, Arc::<[u8]>::from(bytes));
    }
    Ok(())
}
