//! Read the graph and FIR data used to deliver a stored correction.

// Rust guideline compliant 2026-10-09
use super::external_journal::{external_export_journal_path, load_convolution_resources_with};
use super::{
    BUNDLE_DIRECTORY_LOCK_FILE_NAME, OutputBundleVerification, assets_dir_for,
    bundle_transaction_path, load_output_bundle_frozen_snapshot, lock_output_bundle_paths,
    native_output_sha256, recover_output_bundle_transactions_locked,
};
use anyhow::{Context, Result, anyhow, ensure};
use crate::export_formats::ConvolutionResource;
use roomeq_model::DspGraph;
use std::io::ErrorKind;
use std::path::Path;

/// Capture the saved playback graph and all of its referenced FIR bytes.
///
/// Managed bundles supply their verified graph and filter bytes. For legacy files,
/// look up each reference in the sibling assets directory first, then beside the JSON.
/// A read-only copy can be used when it has no unfinished publication.
///
/// # Errors
/// Rejects inconsistent bundles, busy or unfinished publications, and unavailable filters.
pub fn load_playback_graph(graph_path: &Path) -> Result<(DspGraph, Vec<ConvolutionResource>)> {
    let parent = graph_path.parent().unwrap_or_else(|| Path::new("."));
    let writer_lock = match lock_output_bundle_paths(&[graph_path]) {
        Ok(lock) => {
            recover_output_bundle_transactions_locked(graph_path)?;
            Some(lock)
        }
        Err(error)
            if matches!(
                error.kind(),
                ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem
            ) =>
        {
            None
        }
        Err(error) => return Err(error.into()),
    };
    // A distributed read-only copy may omit the persistent writer lock.
    let _reader_lock = if writer_lock.is_none() {
        let lock = match std::fs::File::open(parent.join(BUNDLE_DIRECTORY_LOCK_FILE_NAME)) {
            Ok(lock) => {
                lock.try_lock_shared().context("native bundle is busy")?;
                Some(lock)
            }
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        require_committed_bundle(graph_path)?;
        lock
    } else {
        None
    };
    let snapshot = load_output_bundle_frozen_snapshot(graph_path, |_| Ok(()), |_| Ok(()))
        .map_err(|error| anyhow!(error.to_string()))
        .with_context(|| format!("cannot open stored RoomEQ graph '{}'", graph_path.display()))?;
    // Hydration adds measurement arrays. Decisions refer to the saved graph.
    let graph = serde_json::from_slice(snapshot.slim_graph_bytes())?;
    let resources = match snapshot.verification() {
        OutputBundleVerification::ManifestVerified => snapshot.convolution_resources(),
        OutputBundleVerification::LegacyUnverified => {
            let assets = assets_dir_for(graph_path);
            load_convolution_resources_with(&graph, |reference| {
                let candidate = assets.join(reference);
                match std::fs::symlink_metadata(&candidate) {
                    Err(error) if error.kind() == ErrorKind::NotFound => parent.join(reference),
                    _ => candidate,
                }
            })?
        }
    };
    if writer_lock.is_none() {
        require_committed_bundle(graph_path)?;
        ensure!(
            native_output_sha256(graph_path)?.as_deref() == Some(snapshot.raw_graph_sha256()),
            "read-only RoomEQ graph changed during capture"
        );
    }
    Ok((graph, resources))
}

fn require_committed_bundle(graph_path: &Path) -> Result<()> {
    for journal in [
        bundle_transaction_path(graph_path),
        external_export_journal_path(graph_path)?,
    ] {
        match std::fs::symlink_metadata(&journal) {
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
            Ok(_) => anyhow::bail!(
                "read-only RoomEQ bundle has an unfinished publication at '{}'",
                journal.display()
            ),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::load_playback_graph;
    use crate::output_bundle::{assets_dir_for, save_output_bundle};
    use roomeq_model::DspGraph;
    use serde_json::json;
    use std::fs;

    #[test]
    fn stored_playback_requires_the_published_support_directory() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("room.json");
        let mut graph = DspGraph::new("1.3.0");
        graph.add_channel("L", vec![]);
        save_output_bundle(&mut graph, &path).unwrap();
        let (saved, _) = load_playback_graph(&path).expect("the complete bundle must reopen");
        assert_eq!(saved.artifact_bundle_schema_version, Some(1));
        fs::rename(assets_dir_for(&path), root.path().join("detached")).unwrap();
        let error = load_playback_graph(&path)
            .expect_err("managed preset was accepted without its support directory");
        assert!(format!("{error:#}").contains("missing artifact bundle manifest"));
    }

    #[test]
    fn legacy_firs_resolve_each_reference_and_keep_the_bytes_used_for_playback() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("room.json");
        let assets = assets_dir_for(&path);
        fs::create_dir(&assets).unwrap();
        fs::create_dir(root.path().join("old")).unwrap();
        fs::write(root.path().join("old/left.wav"), b"left").unwrap();
        fs::write(root.path().join("right.wav"), b"old right").unwrap();
        fs::write(assets.join("right.wav"), b"current right").unwrap();
        let plugin =
            |file: &str| json!({"plugin_type": "convolution", "parameters": {"ir_file": file}});
        let graph = json!({"version":"1.3.0", "channels": {
            "L": {"channel":"L","plugins":[plugin("old/left.wav")]},
            "R": {"channel":"R","plugins":[plugin("right.wav")]}
        }});
        fs::write(&path, serde_json::to_vec(&graph).unwrap()).unwrap();
        let (_, filters) = load_playback_graph(&path).unwrap();
        fs::write(assets.join("right.wav"), b"replacement").unwrap();
        let captured: std::collections::BTreeMap<_, _> = filters
            .iter()
            .map(|filter| (filter.reference.as_str(), filter.bytes.as_ref()))
            .collect();
        assert_eq!(captured["old/left.wav"], b"left");
        assert_eq!(captured["right.wav"], b"current right");
    }
}
