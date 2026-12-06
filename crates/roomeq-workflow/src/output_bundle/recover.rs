
use super::consts::BUNDLE_MANIFEST_SCHEMA_VERSION;
use super::consts::MAX_BUNDLE_JOURNAL_BYTES;
use super::consts::bundle_transaction_path;
use super::load::load_manifest;
use super::helpers::assets_dir_for;
use super::helpers::io_invalid;
use super::helpers::is_sha256_hex;
use super::helpers::remove_if_exists;
use super::helpers::transaction_directory;
use super::output_bundle_locks::lock_output_bundle_paths;
use super::read::read_bounded_file;
#[cfg(not(unix))]
use super::sync::sync_directory;
#[cfg(unix)]
use super::sync::sync_directory;
use super::types::BundleTransactionJournal;
use super::types::rollback_transaction;
use crate::artifacts::sha256_hex;
use std::io::{self};
use std::path::Path;

/// Recover an interrupted publication before any loader returns bundle data.
///
/// A matching new root JSON and verified support manifest completes cleanup.
/// Otherwise, the prior root and support directory are restored. If the
/// journal or paths are inconsistent, loading fails without returning a
/// partial graph.
pub(super) fn recover_pending_bundle(output_path: &Path) -> io::Result<()> {
    let journal_path = bundle_transaction_path(output_path);
    let bytes = match read_bounded_file(
        &journal_path,
        MAX_BUNDLE_JOURNAL_BYTES,
        "bundle transaction journal",
    ) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    let journal: BundleTransactionJournal = serde_json::from_slice(&bytes)
        .map_err(|error| io_invalid(format!("invalid bundle transaction journal: {error}")))?;
    if journal.schema_version != BUNDLE_MANIFEST_SCHEMA_VERSION {
        return Err(io_invalid(format!(
            "unsupported bundle transaction schema {}",
            journal.schema_version
        )));
    }
    if journal.had_output != journal.old_output_sha256.is_some() {
        return Err(io_invalid(
            "bundle transaction journal has inconsistent prior-output metadata",
        ));
    }
    if !is_sha256_hex(&journal.new_output_sha256)
        || journal
            .old_output_sha256
            .as_deref()
            .is_some_and(|digest| !is_sha256_hex(digest))
    {
        return Err(io_invalid(
            "bundle transaction journal has invalid output digests",
        ));
    }
    let parent = output_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let transaction_root = transaction_directory(parent, &journal.transaction_directory)?;
    let assets = assets_dir_for(output_path);
    let current_output = match std::fs::read(output_path) {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    let current_hash = current_output.as_deref().map(sha256_hex);
    let root_is_new = current_hash.as_deref() == Some(journal.new_output_sha256.as_str());
    let committed_assets = load_manifest(&assets)
        .ok()
        .flatten()
        .is_some_and(|manifest| {
            manifest.generation == journal.generation
                && manifest.graph_sha256 == journal.new_output_sha256
        });
    if root_is_new && committed_assets {
        if remove_if_exists(&transaction_root).is_ok() && remove_if_exists(&journal_path).is_ok() {
            let _ = sync_directory(parent);
        }
        return Ok(());
    }
    if current_hash.as_deref() != journal.old_output_sha256.as_deref() && !root_is_new {
        return Err(io_invalid(
            "cannot recover bundle transaction: output JSON changed independently",
        ));
    }
    if root_is_new && journal.had_output {
        let expected = journal.old_output_sha256.as_deref().ok_or_else(|| {
            io_invalid("cannot recover bundle transaction: prior output hash is missing")
        })?;
        let backup = std::fs::read(transaction_root.join("previous_output.json"))?;
        if sha256_hex(&backup) != expected {
            return Err(io_invalid(
                "cannot recover bundle transaction: prior output backup failed integrity validation",
            ));
        }
    }
    rollback_transaction(output_path, &assets, &transaction_root, &journal)?;
    remove_if_exists(&transaction_root)?;
    remove_if_exists(&journal_path)?;
    sync_directory(parent)?;
    Ok(())
}

/// Recover pending native-bundle and coupled external-export publications.
///
/// The native bundle is resolved first because its root digest decides whether
/// the external package should be rolled back or completed.
pub fn recover_output_bundle_transactions(output_path: &Path) -> io::Result<()> {
    let _locks = lock_output_bundle_paths(&[output_path])?;
    recover_output_bundle_transactions_locked(output_path)
}

pub(super) fn recover_output_bundle_transactions_locked(output_path: &Path) -> io::Result<()> {
    recover_pending_bundle(output_path)?;
    super::external_journal::recover_pending_external_export_transaction(output_path)
        .map_err(|error| io_invalid(format!("external export recovery failed: {error:#}")))
}
