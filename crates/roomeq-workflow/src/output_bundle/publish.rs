
use super::consts::ARTIFACT_BUNDLE_MANIFEST_FILENAME;
use super::consts::BUNDLE_MANIFEST_SCHEMA_VERSION;
use super::consts::MAX_BUNDLE_MANIFEST_BYTES;
use super::consts::MAX_NATIVE_GRAPH_BYTES;
use super::consts::bundle_transaction_path;
use super::copy::copy_manifested_asset_tree;
use super::load::load_manifest;
use super::load::load_output_bundle_frozen_snapshot;
use super::helpers::assets_dir_for;
use super::helpers::io_invalid;
#[cfg(test)]
use super::helpers::pause_after_test_publication_phase;
use super::helpers::remove_if_exists;
use super::output_bundle_locks::lock_output_bundle_paths;
use super::read::read_bounded_file;
use super::recover::recover_output_bundle_transactions_locked;
use super::recover::recover_pending_bundle;
#[cfg(not(unix))]
use super::sync::sync_directory;
#[cfg(unix)]
use super::sync::sync_directory;
use super::sync::sync_file;
use super::sync::sync_tree;
use super::types::BundleContentIdentity;
use super::types::BundleDestinationExpectation;
use super::types::BundleHooks;
use super::types::BundleTransactionJournal;
use super::types::PreparedBundle;
use super::verify::verify_bundle_tree_matches_manifest;
use super::verify::verify_destination_expectation;
use super::write::write_bundle_manifest;
use crate::artifacts::{ArtifactBundleStaging, sha256_hex, write_file_atomically};
use roomeq_model::DspGraph;
use std::io::{self};
use std::path::Path;

/// Publish an already validated native bundle to a new root path without
/// changing its graph bytes or ledger identity.
///
/// The source bundle must have a valid integrity manifest. Its support tree
/// and exact root JSON bytes are staged and installed with the same recovery
/// journal used by normal bundle saves.
///
/// # Errors
/// Returns an error when the source bundle is invalid or the destination
/// transaction cannot complete.
pub fn publish_output_bundle_from(
    source_output_path: &Path,
    destination_output_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let _locks = lock_output_bundle_paths(&[source_output_path, destination_output_path])?;
    recover_output_bundle_transactions_locked(source_output_path)?;
    recover_output_bundle_transactions_locked(destination_output_path)?;
    publish_output_bundle_from_with_expectation(
        source_output_path,
        destination_output_path,
        |_, _| Ok(()),
        BundleDestinationExpectation::Any,
    )
}

/// Publish a staged bundle only if the canonical destination still has the
/// recorded prior identity. This comparison and the A11 transaction run under
/// one canonical-path lock, so another A11 writer cannot replace the prior
/// output between validation and publication.
pub(crate) fn publish_output_bundle_from_if_previous(
    source_output_path: &Path,
    destination_output_path: &Path,
    expected_previous: Option<BundleContentIdentity>,
) -> Result<(), Box<dyn std::error::Error>> {
    let _locks = lock_output_bundle_paths(&[source_output_path, destination_output_path])?;
    recover_output_bundle_transactions_locked(source_output_path)?;
    recover_output_bundle_transactions_locked(destination_output_path)?;
    publish_output_bundle_from_with_expectation(
        source_output_path,
        destination_output_path,
        |_, _| Ok(()),
        BundleDestinationExpectation::Matches(expected_previous),
    )
}

/// Publish the native half of a coupled transaction without first resolving
/// its external journal. The caller must already have resolved any previous
/// publication and durably recorded the new external intent.
///
/// This API is intended for the workflow export adapter. Ordinary consumers
/// should call [`publish_output_bundle_from`], which recovers both journals.
pub fn publish_output_bundle_from_during_external_transaction_with_source_recovery(
    source_output_path: &Path,
    destination_output_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let _locks = lock_output_bundle_paths(&[source_output_path, destination_output_path])?;
    recover_output_bundle_transactions_locked(source_output_path)?;
    recover_pending_bundle(destination_output_path)?;
    super::external_journal::validate_pending_external_export_source(
        destination_output_path,
        source_output_path,
    )?;
    publish_output_bundle_from_with_expectation(
        source_output_path,
        destination_output_path,
        |_, _| Ok(()),
        BundleDestinationExpectation::Any,
    )
}

pub(super) fn publish_output_bundle_from_with_expectation(
    source_output_path: &Path,
    destination_output_path: &Path,
    after_source_validation: impl FnOnce(&Path, &Path) -> io::Result<()>,
    destination_expectation: BundleDestinationExpectation,
) -> Result<(), Box<dyn std::error::Error>> {
    recover_pending_bundle(source_output_path)?;
    if source_output_path == destination_output_path {
        verify_destination_expectation(destination_output_path, &destination_expectation)?;
        let _ = load_output_bundle_frozen_snapshot(source_output_path, |_| Ok(()), |_| Ok(()))?;
        return Ok(());
    }
    let root_bytes = read_bounded_file(
        source_output_path,
        MAX_NATIVE_GRAPH_BYTES,
        "source native output graph",
    )?;
    let source_assets = assets_dir_for(source_output_path);
    let source_manifest_path = source_assets.join(ARTIFACT_BUNDLE_MANIFEST_FILENAME);
    let source_manifest_bytes = read_bounded_file(
        &source_manifest_path,
        MAX_BUNDLE_MANIFEST_BYTES,
        "source artifact bundle manifest",
    )?;
    let source_manifest = load_manifest(&source_assets)?
        .ok_or_else(|| io_invalid("source bundle has no integrity manifest"))?;
    if read_bounded_file(
        &source_manifest_path,
        MAX_BUNDLE_MANIFEST_BYTES,
        "source artifact bundle manifest",
    )? != source_manifest_bytes
    {
        return Err(io_invalid("source artifact bundle manifest changed during validation").into());
    }
    if source_manifest.graph_sha256 != sha256_hex(&root_bytes) {
        return Err(io_invalid("source graph does not match its artifact bundle manifest").into());
    }
    let graph: DspGraph = serde_json::from_slice(&root_bytes)?;
    let _ = load_output_bundle_frozen_snapshot(source_output_path, |_| Ok(()), |_| Ok(()))?;
    if read_bounded_file(
        source_output_path,
        MAX_NATIVE_GRAPH_BYTES,
        "source native output graph",
    )? != root_bytes
        || read_bounded_file(
            &source_manifest_path,
            MAX_BUNDLE_MANIFEST_BYTES,
            "source artifact bundle manifest",
        )? != source_manifest_bytes
    {
        return Err(io_invalid("source bundle changed during validation").into());
    }
    after_source_validation(source_output_path, &source_assets)?;
    if read_bounded_file(
        source_output_path,
        MAX_NATIVE_GRAPH_BYTES,
        "source native output graph",
    )? != root_bytes
    {
        return Err(io_invalid("source graph changed after bundle validation").into());
    }
    if read_bounded_file(
        &source_manifest_path,
        MAX_BUNDLE_MANIFEST_BYTES,
        "source artifact bundle manifest",
    )? != source_manifest_bytes
    {
        return Err(io_invalid("source manifest changed after bundle validation").into());
    }
    verify_bundle_tree_matches_manifest(&source_assets, &source_manifest)?;

    recover_pending_bundle(destination_output_path)?;
    verify_destination_expectation(destination_output_path, &destination_expectation)?;
    let parent = destination_output_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let had_assets = match std::fs::symlink_metadata(assets_dir_for(destination_output_path)) {
        Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => true,
        Ok(_) => {
            return Err(io_invalid("destination support path is not a regular directory").into());
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => false,
        Err(error) => return Err(error.into()),
    };
    let staging = ArtifactBundleStaging::new(parent)?;
    let transaction_root = staging.root().to_path_buf();
    let stage_assets = transaction_root.join("next_assets");
    copy_manifested_asset_tree(
        &source_assets,
        &stage_assets,
        &source_manifest,
        &source_manifest_bytes,
    )?;
    verify_bundle_tree_matches_manifest(&stage_assets, &source_manifest)?;
    let generation = transaction_root
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| io_invalid("transaction directory name is not valid UTF-8"))?
        .to_string();
    write_bundle_manifest(
        &stage_assets,
        &generation,
        &graph.version,
        &sha256_hex(&root_bytes),
    )?;
    let mut prepare = |_: &mut DspGraph, _: &Path| Ok(());
    let mut rename = |from: &Path, to: &Path| std::fs::rename(from, to);
    let mut write_root = |path: &Path, bytes: &[u8]| write_file_atomically(path, bytes);
    let mut write_journal = |path: &Path, bytes: &[u8]| write_file_atomically(path, bytes);
    let mut sync_parent = |path: &Path| sync_directory(path);
    let mut hooks = BundleHooks {
        prepare: &mut prepare,
        rename: &mut rename,
        write_root: &mut write_root,
        write_journal: &mut write_journal,
        sync_parent: &mut sync_parent,
    };
    publish_prepared_bundle(
        PreparedBundle {
            output_path: destination_output_path,
            staging,
            stage_assets: &stage_assets,
            output_bytes: &root_bytes,
            generation,
            had_assets,
        },
        &mut hooks,
        &destination_expectation,
    )?;
    Ok(())
}

pub(super) fn publish_prepared_bundle(
    prepared: PreparedBundle<'_>,
    hooks: &mut BundleHooks<'_>,
    destination_expectation: &BundleDestinationExpectation,
) -> io::Result<()> {
    let PreparedBundle {
        output_path,
        staging,
        stage_assets,
        output_bytes,
        generation,
        had_assets,
    } = prepared;
    let parent = output_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let assets = assets_dir_for(output_path);
    let transaction_root = staging.root().to_path_buf();
    verify_destination_expectation(output_path, destination_expectation)?;
    let output_hash = sha256_hex(output_bytes);
    let old_output = match std::fs::read(output_path) {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    let old_output_hash = old_output.as_deref().map(sha256_hex);
    if let Some(bytes) = old_output.as_deref() {
        let backup = transaction_root.join("previous_output.json");
        std::fs::write(&backup, bytes)?;
        sync_file(&backup)?;
        #[cfg(test)]
        pause_after_test_publication_phase("previous_output_backup_synced");
    }
    sync_tree(stage_assets)?;
    #[cfg(test)]
    pause_after_test_publication_phase("stage_assets_synced");
    sync_directory(&transaction_root)?;
    #[cfg(test)]
    pause_after_test_publication_phase("transaction_root_synced");
    let transaction_directory_name = generation.clone();
    let journal = BundleTransactionJournal {
        schema_version: BUNDLE_MANIFEST_SCHEMA_VERSION,
        transaction_directory: transaction_directory_name,
        generation,
        had_assets,
        had_output: old_output.is_some(),
        old_output_sha256: old_output_hash,
        new_output_sha256: output_hash,
    };
    let journal_bytes = serde_json::to_vec_pretty(&journal)?;
    // Recheck at A11's durable reservation boundary while the canonical path
    // lock is still held. A stale RoomEQ recovery attempt must never install
    // over a bundle that changed after its recovery journal was opened.
    verify_destination_expectation(output_path, destination_expectation)?;
    let kept_transaction_root = staging.keep();
    let journal_path = bundle_transaction_path(output_path);
    if let Err(error) = (hooks.write_journal)(&journal_path, &journal_bytes) {
        if std::fs::symlink_metadata(&journal_path)
            .is_err_and(|error| error.kind() == io::ErrorKind::NotFound)
        {
            let _ = remove_if_exists(&kept_transaction_root);
        }
        return Err(error);
    }
    #[cfg(test)]
    pause_after_test_publication_phase("journal_written");
    // The journal may already be visible even when its parent sync fails.
    // Keep the transaction directory and backups so the next loader can
    // recover it; deleting them here would leave a durable dangling journal.
    (hooks.sync_parent)(parent)?;
    #[cfg(test)]
    pause_after_test_publication_phase("journal_parent_synced");

    let transaction = (|| -> io::Result<()> {
        if had_assets {
            (hooks.rename)(&assets, &kept_transaction_root.join("previous_assets"))?;
            #[cfg(test)]
            pause_after_test_publication_phase("previous_assets_renamed");
        }
        (hooks.rename)(stage_assets, &assets)?;
        #[cfg(test)]
        pause_after_test_publication_phase("candidate_assets_installed");
        (hooks.sync_parent)(parent)?;
        #[cfg(test)]
        pause_after_test_publication_phase("assets_parent_synced");
        (hooks.write_root)(output_path, output_bytes)?;
        #[cfg(test)]
        pause_after_test_publication_phase("root_written");
        (hooks.sync_parent)(parent)?;
        #[cfg(test)]
        pause_after_test_publication_phase("root_parent_synced");
        Ok(())
    })();
    if let Err(error) = transaction {
        recover_pending_bundle(output_path)?;
        let committed = std::fs::read(output_path)
            .ok()
            .is_some_and(|bytes| sha256_hex(&bytes) == journal.new_output_sha256)
            && load_manifest(&assets)
                .ok()
                .flatten()
                .is_some_and(|manifest| {
                    manifest.generation == journal.generation
                        && manifest.graph_sha256 == journal.new_output_sha256
                });
        if !committed {
            return Err(error);
        }
    }

    if remove_if_exists(&kept_transaction_root).is_ok() {
        #[cfg(test)]
        pause_after_test_publication_phase("transaction_directory_removed");
        if remove_if_exists(&bundle_transaction_path(output_path)).is_ok() {
            #[cfg(test)]
            pause_after_test_publication_phase("journal_removed");
            if sync_directory(parent).is_ok() {
                #[cfg(test)]
                pause_after_test_publication_phase("cleanup_parent_synced");
            }
        }
    }
    Ok(())
}
