
use super::consts::ARTIFACT_BUNDLE_MANIFEST_FILENAME;
use super::consts::BUNDLE_MANIFEST_SCHEMA_VERSION;
use super::consts::clear_previous_measurement_overlay;
use super::copy::copy_existing_asset_tree;
use super::extract::extract_measurements_to_assets;
use super::helpers::assets_dir_for;
use super::helpers::io_invalid;
use super::output_bundle_locks::lock_output_bundle_paths;
use super::publish::publish_prepared_bundle;
use super::recover::recover_output_bundle_transactions_locked;
use super::recover::recover_pending_bundle;
use super::rewrite::bind_convolution_resources;
#[cfg(not(unix))]
use super::sync::sync_directory;
#[cfg(unix)]
use super::sync::sync_directory;
use super::types::BundleDestinationExpectation;
use super::types::BundleHooks;
use super::types::PreparedBundle;
use super::validate::validate_extraction_complete;
use super::write::write_bundle_manifest;
use crate::artifacts::{ArtifactBundleStaging, sha256_hex, write_file_atomically};
use crate::export_formats::checked_convolution_resource_references;
use roomeq_model::DspGraph;
use std::io::{self};
use std::path::Path;

/// Save a DSP output as a small JSON plus sibling assets directory.
///
/// Publication uses unique staging, a durable journal, and atomic root JSON
/// replacement. Interrupted writes are recovered before a native loader
/// returns. The root JSON remains the binding referenced by existing
/// consumers; support assets are swapped at the canonical stem-files path.
/// Readers and writers whose roots share a canonical parent directory share
/// an advisory lock, so loaders do not observe the short directory-swap
/// window. This intentionally serializes separate bundles in that directory.
/// The persistent sibling file `.autoeq-bundle-directory.lock` must not be
/// removed while the process holds the lock.
pub fn save_output_bundle(
    output: &mut DspGraph,
    output_path: &Path,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let _locks = lock_output_bundle_paths(&[output_path])?;
    recover_output_bundle_transactions_locked(output_path)?;
    save_output_bundle_using(
        output,
        output_path,
        &mut |from: &Path, to: &Path| std::fs::rename(from, to),
        &mut |path: &Path, bytes: &[u8]| write_file_atomically(path, bytes),
    )
}

/// Save a self-contained native bundle, binding every convolution resource
/// into the sibling support directory before publication.
///
/// The graph must carry a matching `final_convolution_sha256` entry for each
/// declared `ir_file`. Resource references are rewritten to portable,
/// content-addressed paths before the root JSON and support files are
/// published. Use this API for graphs that contain convolution stages.
///
/// # Errors
/// Returns an error when a referenced asset is unavailable or does not match
/// its final graph-bound digest, or when the bundle cannot be published.
pub fn save_output_bundle_with_resources(
    output: &mut DspGraph,
    output_path: &Path,
    source_assets: &Path,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    save_output_bundle_with_resources_and_prepare(
        output,
        output_path,
        source_assets,
        &mut |_, _| Ok(()),
    )
}

/// Resource-aware bundle save with a callback that runs on the finalized
/// staged graph immediately before its bytes are manifested and published.
///
/// The callback runs after measurement extraction and convolution-reference
/// rewriting, so graph-bound evidence can be finalized against exactly the
/// bytes that will be committed. Returning an error leaves the prior root and
/// support directory unchanged.
///
/// # Errors
/// Returns an error when resource binding, callback validation, or bundle
/// publication fails.
pub fn save_output_bundle_with_resources_and_prepare(
    output: &mut DspGraph,
    output_path: &Path,
    source_assets: &Path,
    prepare: &mut impl FnMut(&mut DspGraph, &Path) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let _locks = lock_output_bundle_paths(&[output_path])?;
    recover_output_bundle_transactions_locked(output_path)?;
    let mut rename = |from: &Path, to: &Path| std::fs::rename(from, to);
    let mut write_root = |path: &Path, bytes: &[u8]| write_file_atomically(path, bytes);
    let mut write_journal = |path: &Path, bytes: &[u8]| write_file_atomically(path, bytes);
    let mut sync_parent = |path: &Path| sync_directory(path);
    let mut hooks = BundleHooks {
        prepare,
        rename: &mut rename,
        write_root: &mut write_root,
        write_journal: &mut write_journal,
        sync_parent: &mut sync_parent,
    };
    save_output_bundle_using_hooks_and_assets(
        output,
        output_path,
        Some(source_assets),
        true,
        &mut hooks,
    )
}

pub(super) fn save_output_bundle_using(
    output: &mut DspGraph,
    output_path: &Path,
    rename: &mut impl FnMut(&Path, &Path) -> io::Result<()>,
    write_root: &mut impl FnMut(&Path, &[u8]) -> io::Result<()>,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    save_output_bundle_using_hooks(
        output,
        output_path,
        rename,
        write_root,
        &mut |path: &Path, bytes: &[u8]| write_file_atomically(path, bytes),
        &mut |path: &Path| sync_directory(path),
    )
}

pub(super) fn save_output_bundle_using_hooks(
    output: &mut DspGraph,
    output_path: &Path,
    rename: &mut impl FnMut(&Path, &Path) -> io::Result<()>,
    write_root: &mut impl FnMut(&Path, &[u8]) -> io::Result<()>,
    write_journal: &mut impl FnMut(&Path, &[u8]) -> io::Result<()>,
    sync_parent: &mut impl FnMut(&Path) -> io::Result<()>,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let mut prepare = |_: &mut DspGraph, _: &Path| Ok(());
    let mut hooks = BundleHooks {
        prepare: &mut prepare,
        rename,
        write_root,
        write_journal,
        sync_parent,
    };
    save_output_bundle_using_hooks_and_assets(output, output_path, None, false, &mut hooks)
}

pub(super) fn save_output_bundle_using_hooks_and_assets(
    output: &mut DspGraph,
    output_path: &Path,
    source_assets: Option<&Path>,
    allow_convolution_resources: bool,
    hooks: &mut BundleHooks<'_>,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    recover_pending_bundle(output_path)?;
    output.validate().map_err(io_invalid)?;
    let references = checked_convolution_resource_references(output)
        .map_err(|error| io_invalid(format!("invalid convolution references: {error}")))?;
    if !allow_convolution_resources && !references.is_empty() {
        return Err(
            io_invalid("convolution resources require save_output_bundle_with_resources").into(),
        );
    }
    let parent = output_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let assets = assets_dir_for(output_path);
    let had_assets = match std::fs::symlink_metadata(&assets) {
        Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => true,
        Ok(_) => {
            return Err(io_invalid(format!(
                "artifact support path is not a regular directory: {}",
                assets.display()
            ))
            .into());
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => false,
        Err(error) => return Err(error.into()),
    };
    let staging = ArtifactBundleStaging::new(parent)?;
    let transaction_root = staging.root().to_path_buf();
    let stage_assets = transaction_root.join("next_assets");
    std::fs::create_dir(&stage_assets)?;
    let require_source_manifest = output.artifact_bundle_schema_version.is_some();
    if let Some(source_assets) = source_assets {
        match std::fs::symlink_metadata(source_assets) {
            Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => {
                copy_existing_asset_tree(
                    source_assets,
                    &stage_assets,
                    require_source_manifest,
                    None,
                )?;
            }
            Ok(_) => {
                return Err(io_invalid(format!(
                    "source artifact support path is not a regular directory: {}",
                    source_assets.display()
                ))
                .into());
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    } else if had_assets {
        copy_existing_asset_tree(
            &assets,
            &stage_assets,
            require_source_manifest,
            Some(output_path),
        )?;
    }
    clear_previous_measurement_overlay(&stage_assets)?;

    let mut candidate = output.clone();
    candidate.artifact_bundle_schema_version = Some(BUNDLE_MANIFEST_SCHEMA_VERSION);
    let extracted = extract_measurements_to_assets(&mut candidate, &stage_assets);
    validate_extraction_complete(&candidate, &extracted)?;
    let mut files = extracted.files;
    if allow_convolution_resources {
        let source_assets = source_assets.ok_or_else(|| {
            io_invalid("resource-aware bundle save requires a source support directory")
        })?;
        files.extend(bind_convolution_resources(
            &mut candidate,
            source_assets,
            &stage_assets,
        )?);
    }
    candidate.validate().map_err(io_invalid)?;
    (hooks.prepare)(&mut candidate, &stage_assets)?;
    candidate.artifact_bundle_schema_version = Some(BUNDLE_MANIFEST_SCHEMA_VERSION);
    candidate.validate().map_err(io_invalid)?;
    let output_value = serde_json::to_value(&candidate)?;
    let output_bytes = serde_json::to_vec_pretty(&output_value)?;
    let generation = transaction_root
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| io_invalid("transaction directory name is not valid UTF-8"))?
        .to_string();
    write_bundle_manifest(
        &stage_assets,
        &generation,
        &candidate.version,
        &sha256_hex(&output_bytes),
    )?;
    files.push(ARTIFACT_BUNDLE_MANIFEST_FILENAME.to_string());
    files.sort();
    publish_prepared_bundle(
        PreparedBundle {
            output_path,
            staging,
            stage_assets: &stage_assets,
            output_bytes: &output_bytes,
            generation,
            had_assets,
        },
        hooks,
        &BundleDestinationExpectation::Any,
    )?;
    *output = candidate;
    Ok(files)
}
