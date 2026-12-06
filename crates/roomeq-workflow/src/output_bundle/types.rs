
use super::load::load_manifest;
use super::helpers::io_invalid;
use super::helpers::remove_if_exists;
use crate::artifacts::{ArtifactBundleStaging, sha256_hex, write_file_atomically};
use roomeq_model::DspGraph;
use std::collections::BTreeMap;
use std::io::{self};
use std::path::Path;
use std::sync::Arc;

/// Describes whether a loaded bundle has a verified content manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputBundleVerification {
    /// A supported manifest bound the slim graph and every listed member.
    ManifestVerified,
    /// A legacy graph loaded without a supported content manifest.
    LegacyUnverified,
}

#[derive(serde::Serialize)]
pub(super) struct CurveDataMetadata<'a> {
    pub(super) freq: &'a [f64],
    pub(super) spl: &'a [f64],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) phase: Option<&'a [f64]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) norm_range: Option<(f64, f64)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) noise_floor_db: Option<&'a [f64]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) coherence: Option<&'a [f64]>,
}

/// Files extracted from one slimmed output, relative to the assets directory.
#[derive(Debug, Default)]
pub struct ExtractedMeasurementFiles {
    /// Relative file names written into the assets directory.
    pub files: Vec<String>,
    /// Per-channel curve/IR/diagnostic file mapping, also written as
    /// `measurements_index.json` when non-empty.
    pub index: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) struct BundleFileRecord {
    pub(super) size_bytes: u64,
    pub(super) sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) struct BundleManifest {
    pub(super) schema_version: u32,
    pub(super) producer: String,
    pub(super) producer_version: String,
    pub(super) graph_schema_version: String,
    pub(super) generation: String,
    pub(super) graph_sha256: String,
    pub(super) files: BTreeMap<String, BundleFileRecord>,
}

/// Stable content identity for the native graph and its optional integrity manifest.
///
/// The manifest digest omits only A11's transaction-local generation field.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BundleContentIdentity {
    pub(crate) graph_sha256: String,
    pub(crate) manifest_content_sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) enum BundleDestinationExpectation {
    Any,
    Matches(Option<BundleContentIdentity>),
}

pub(super) type CapturedBundleFiles = BTreeMap<String, Arc<[u8]>>;

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct BundleTransactionJournal {
    pub(super) schema_version: u32,
    pub(super) transaction_directory: String,
    pub(super) generation: String,
    pub(super) had_assets: bool,
    pub(super) had_output: bool,
    pub(super) old_output_sha256: Option<String>,
    pub(super) new_output_sha256: String,
}

pub(super) type PrepareHook<'a> =
    dyn FnMut(&mut DspGraph, &Path) -> Result<(), Box<dyn std::error::Error>> + 'a;

pub(super) type RenameHook<'a> = dyn FnMut(&Path, &Path) -> io::Result<()> + 'a;

pub(super) type WriteHook<'a> = dyn FnMut(&Path, &[u8]) -> io::Result<()> + 'a;

pub(super) type SyncHook<'a> = dyn FnMut(&Path) -> io::Result<()> + 'a;

pub(super) struct BundleHooks<'a> {
    pub(super) prepare: &'a mut PrepareHook<'a>,
    pub(super) rename: &'a mut RenameHook<'a>,
    pub(super) write_root: &'a mut WriteHook<'a>,
    pub(super) write_journal: &'a mut WriteHook<'a>,
    pub(super) sync_parent: &'a mut SyncHook<'a>,
}

pub(super) struct PreparedBundle<'a> {
    pub(super) output_path: &'a Path,
    pub(super) staging: ArtifactBundleStaging,
    pub(super) stage_assets: &'a Path,
    pub(super) output_bytes: &'a [u8],
    pub(super) generation: String,
    pub(super) had_assets: bool,
}

#[derive(Default)]
pub(super) struct AssetCopyBudget {
    pub(super) files: usize,
    pub(super) total_bytes: u64,
}

pub(super) fn rollback_transaction(
    output_path: &Path,
    assets: &Path,
    transaction_root: &Path,
    journal: &BundleTransactionJournal,
) -> io::Result<()> {
    let previous_assets = transaction_root.join("previous_assets");
    let current_assets_generation = load_manifest(assets)?.map(|manifest| manifest.generation);
    if previous_assets.exists() {
        if assets.exists() {
            if current_assets_generation.as_deref() != Some(journal.generation.as_str()) {
                return Err(io_invalid(
                    "cannot recover bundle transaction: current support directory is unknown",
                ));
            }
            remove_if_exists(assets)?;
        }
        std::fs::rename(&previous_assets, assets)?;
    } else if !journal.had_assets {
        if current_assets_generation.as_deref() == Some(journal.generation.as_str()) {
            remove_if_exists(assets)?;
        } else if assets.exists() {
            return Err(io_invalid(
                "cannot recover bundle transaction: unexpected support directory",
            ));
        }
    } else if !assets.exists()
        || current_assets_generation.as_deref() == Some(journal.generation.as_str())
    {
        return Err(io_invalid(
            "cannot recover bundle transaction: previous support directory is missing",
        ));
    }

    let output_bytes = match std::fs::read(output_path) {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    let output_hash = output_bytes.as_deref().map(sha256_hex);
    if output_hash.as_deref() == Some(journal.new_output_sha256.as_str()) {
        if journal.had_output {
            let old_output = transaction_root.join("previous_output.json");
            let bytes = std::fs::read(old_output)?;
            if journal.old_output_sha256.as_deref() != Some(sha256_hex(&bytes).as_str()) {
                return Err(io_invalid(
                    "cannot recover bundle transaction: previous output backup failed integrity validation",
                ));
            }
            write_file_atomically(output_path, &bytes)?;
        } else {
            remove_if_exists(output_path)?;
        }
    } else if output_hash.as_deref() != journal.old_output_sha256.as_deref() {
        return Err(io_invalid(
            "cannot recover bundle transaction: output JSON changed independently",
        ));
    }
    Ok(())
}
