
use super::consts::ARTIFACT_BUNDLE_MANIFEST_FILENAME;
use super::consts::MAX_BUNDLE_MANIFEST_BYTES;
use super::consts::MAX_BUNDLE_MANIFEST_FILES;
use super::consts::MAX_BUNDLE_MEMBER_BYTES;
use super::consts::MAX_BUNDLE_TOTAL_BYTES;
use super::consts::MAX_NATIVE_GRAPH_BYTES;
use super::consts::MAX_RUN_LOG_BYTES;
use super::consts::MAX_RUN_MANIFEST_BYTES;
use super::consts::RUN_LOG_FILENAME;
use super::consts::RUN_MANIFEST_FILENAME;
use super::load::load_manifest;
use super::helpers::checked_bundle_member;
use super::helpers::io_invalid;
use super::read::read_bounded_file;
use super::types::AssetCopyBudget;
use super::types::BundleFileRecord;
use super::types::BundleManifest;
use super::verify::verify_bundle_tree_matches_manifest;
use crate::artifacts::{safe_artifact_path, sha256_hex, write_file_atomically};
use sha2::{Digest, Sha256};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

pub(super) fn copy_asset_tree(
    source: &Path,
    destination: &Path,
    budget: &mut AssetCopyBudget,
) -> io::Result<()> {
    let metadata = std::fs::symlink_metadata(source)?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(io_invalid(format!(
            "artifact support path is not a regular directory: {}",
            source.display()
        )));
    }
    std::fs::create_dir_all(destination)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let target = destination.join(entry.file_name());
        if file_type.is_symlink() {
            return Err(io_invalid(format!(
                "artifact support directory contains a symlink: {}",
                entry.path().display()
            )));
        }
        if file_type.is_dir() {
            copy_asset_tree(&entry.path(), &target, budget)?;
        } else if file_type.is_file() {
            let metadata = std::fs::symlink_metadata(entry.path())?;
            if metadata.len() > MAX_BUNDLE_MEMBER_BYTES {
                return Err(io_invalid("artifact support member exceeds its size limit"));
            }
            budget.files = budget
                .files
                .checked_add(1)
                .ok_or_else(|| io_invalid("artifact support file count overflow"))?;
            budget.total_bytes = budget
                .total_bytes
                .checked_add(metadata.len())
                .ok_or_else(|| io_invalid("artifact support size overflow"))?;
            if budget.files > MAX_BUNDLE_MANIFEST_FILES
                || budget.total_bytes > MAX_BUNDLE_TOTAL_BYTES
            {
                return Err(io_invalid(
                    "artifact support tree exceeds its size or file-count limit",
                ));
            }
            let source_file = std::fs::File::open(entry.path())?;
            let opened_metadata = source_file.metadata()?;
            if !opened_metadata.is_file() || opened_metadata.len() != metadata.len() {
                return Err(io_invalid(
                    "artifact support member changed while being opened",
                ));
            }
            let mut destination_file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(target)?;
            let copied = io::copy(
                &mut source_file.take(metadata.len().saturating_add(1)),
                &mut destination_file,
            )?;
            if copied != metadata.len() {
                return Err(io_invalid(
                    "artifact support member changed while being copied",
                ));
            }
            destination_file.sync_all()?;
        } else {
            return Err(io_invalid(format!(
                "artifact support directory contains a non-file entry: {}",
                entry.path().display()
            )));
        }
    }
    Ok(())
}

pub(super) fn copy_existing_asset_tree(
    source: &Path,
    destination: &Path,
    require_manifest: bool,
    root_graph: Option<&Path>,
) -> io::Result<()> {
    match load_manifest(source)? {
        Some(manifest) => {
            let manifest_path = source.join(ARTIFACT_BUNDLE_MANIFEST_FILENAME);
            let manifest_bytes = read_bounded_file(
                &manifest_path,
                MAX_BUNDLE_MANIFEST_BYTES,
                "artifact bundle manifest",
            )?;
            verify_bundle_tree_matches_manifest(source, &manifest)?;
            if let Some(root_graph) = root_graph {
                let root_bytes =
                    read_bounded_file(root_graph, MAX_NATIVE_GRAPH_BYTES, "native graph")?;
                if sha256_hex(&root_bytes) != manifest.graph_sha256 {
                    return Err(io_invalid(
                        "native graph does not match its artifact manifest",
                    ));
                }
            }
            copy_manifested_asset_tree(source, destination, &manifest, &manifest_bytes)?;
            verify_bundle_tree_matches_manifest(destination, &manifest)
        }
        None if require_manifest => Err(io_invalid(
            "marked artifact bundle is missing its integrity manifest",
        )),
        None => copy_asset_tree(source, destination, &mut AssetCopyBudget::default()),
    }
}

pub(super) fn copy_manifested_member(
    source_assets: &Path,
    destination_assets: &Path,
    relative: &Path,
    expected: &BundleFileRecord,
) -> io::Result<()> {
    if expected.size_bytes > MAX_BUNDLE_MEMBER_BYTES {
        return Err(io_invalid("artifact bundle member exceeds its size limit"));
    }
    let source = checked_bundle_member(source_assets, relative)?;
    let destination = safe_artifact_path(destination_assets, relative)?;
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let reader = std::fs::File::open(source)?;
    let mut reader = reader.take(expected.size_bytes.saturating_add(1));
    let mut writer = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    let mut digest = Sha256::new();
    let mut total = 0_u64;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        total = total
            .checked_add(read as u64)
            .ok_or_else(|| io_invalid("artifact bundle member size overflow"))?;
        if total > expected.size_bytes {
            return Err(io_invalid("artifact bundle member changed during copy"));
        }
        digest.update(&buffer[..read]);
        writer.write_all(&buffer[..read])?;
    }
    let actual_digest = digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    if total != expected.size_bytes || actual_digest != expected.sha256 {
        return Err(io_invalid("artifact bundle member changed during copy"));
    }
    writer.sync_all()?;
    Ok(())
}

pub(super) fn copy_optional_mutable_member(
    source_assets: &Path,
    destination_assets: &Path,
    name: &str,
    maximum_bytes: u64,
) -> io::Result<()> {
    let source = source_assets.join(name);
    match std::fs::symlink_metadata(&source) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {}
        Ok(_) => {
            return Err(io_invalid(format!(
                "mutable bundle member is not a file: {name}"
            )));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    }
    let bytes = read_bounded_file(&source, maximum_bytes, "mutable bundle metadata")?;
    std::fs::write(destination_assets.join(name), bytes)
}

pub(super) fn copy_manifested_asset_tree(
    source_assets: &Path,
    destination_assets: &Path,
    manifest: &BundleManifest,
    manifest_bytes: &[u8],
) -> io::Result<()> {
    let metadata = std::fs::symlink_metadata(source_assets)?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(io_invalid(
            "source artifact support path is not a regular directory",
        ));
    }
    std::fs::create_dir_all(destination_assets)?;
    for (name, record) in &manifest.files {
        let relative = PathBuf::from(name);
        crate::artifacts::validate_relative_artifact_path(&relative)?;
        copy_manifested_member(source_assets, destination_assets, &relative, record)?;
    }
    for (name, maximum_bytes) in [
        (RUN_MANIFEST_FILENAME, MAX_RUN_MANIFEST_BYTES),
        (RUN_LOG_FILENAME, MAX_RUN_LOG_BYTES),
    ] {
        copy_optional_mutable_member(source_assets, destination_assets, name, maximum_bytes)?;
    }
    write_file_atomically(
        &destination_assets.join(ARTIFACT_BUNDLE_MANIFEST_FILENAME),
        manifest_bytes,
    )
}
