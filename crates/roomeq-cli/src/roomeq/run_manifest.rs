
use super::helpers::manifest_path_for;
use super::read::read_run_manifest_text;
use super::run::owned_assets;
use super::types::RunManifest;
use anyhow::{Context, Result};
use log::warn;
use std::path::PathBuf;

/// Persist a run manifest; returns the path written.
pub(super) fn write_run_manifest(
    output_path: &std::path::Path,
    manifest: &RunManifest,
) -> Result<PathBuf> {
    let path = manifest_path_for(output_path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create manifest directory {:?}", parent))?;
    }
    let json = serde_json::to_string_pretty(manifest)?;
    std::fs::write(&path, json)
        .with_context(|| format!("Failed to write run manifest to {:?}", path))?;
    Ok(path)
}

/// Persist a run manifest without failing an otherwise good run.
pub(super) fn persist_run_manifest_best_effort(
    output_path: &std::path::Path,
    manifest: &RunManifest,
) {
    if let Err(error) = write_run_manifest(output_path, manifest) {
        warn!("Failed to write run manifest: {:#}", error);
    }
}

pub(super) fn relocate_published_run_manifest(
    candidate_path: &std::path::Path,
    output_path: &std::path::Path,
    export_path: Option<&std::path::Path>,
    staged_export_path: Option<&std::path::Path>,
) {
    let manifest_path = manifest_path_for(candidate_path);
    let text = match read_run_manifest_text(&manifest_path) {
        Ok(text) => text,
        Err(error) => {
            warn!(
                "Could not read candidate run manifest {:?}: {error}",
                manifest_path
            );
            return;
        }
    };
    let mut manifest: RunManifest = match serde_json::from_str(&text) {
        Ok(manifest) => manifest,
        Err(error) => {
            warn!(
                "Could not parse candidate run manifest {:?}: {error}",
                manifest_path
            );
            return;
        }
    };
    manifest.native_graph = output_path.to_path_buf();
    manifest.export_path = export_path.map(std::path::Path::to_path_buf);
    if manifest.export_path.is_some() {
        manifest.export_status = Some("saved".to_string());
    }
    manifest.assets_owned = owned_assets(output_path, manifest.export_path.as_deref());
    if let (Some(staged), Some(destination)) = (staged_export_path, manifest.export_path.as_deref())
    {
        let staged_dir = staged.parent().unwrap_or_else(|| std::path::Path::new("."));
        let destination_dir = destination
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."));
        if let Ok(entries) = std::fs::read_dir(staged_dir) {
            for entry in entries.flatten() {
                if entry.file_type().is_ok_and(|kind| kind.is_file()) {
                    let member = destination_dir.join(entry.file_name());
                    if !manifest.assets_owned.contains(&member) {
                        manifest.assets_owned.push(member);
                    }
                }
            }
        }
    }
    persist_run_manifest_best_effort(output_path, &manifest);
}
