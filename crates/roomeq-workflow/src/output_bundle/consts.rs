
use super::collect::collect_previous_measurement_files;
use super::helpers::assets_dir_for;
use super::helpers::io_invalid;
use crate::artifacts::safe_artifact_path;
use roomeq_model::IrWaveform;
use std::io::{self};
use std::path::{Path, PathBuf};

/// Name of the run log written inside the assets directory.
pub const RUN_LOG_FILENAME: &str = "roomeq.log";

/// Name of the run manifest written inside the assets directory.
pub const RUN_MANIFEST_FILENAME: &str = "manifest.json";

/// Manifest path for a pipeline output. The manifest always lives inside the
/// sibling assets directory, e.g. `dsp.json` -> `dsp_files/manifest.json`.
pub fn manifest_path_for(output_path: &Path) -> PathBuf {
    assets_dir_for(output_path).join(RUN_MANIFEST_FILENAME)
}

/// Run-log path for a pipeline output, e.g. `dsp.json` -> `dsp_files/roomeq.log`.
pub fn run_log_path_for(output_path: &Path) -> PathBuf {
    assets_dir_for(output_path).join(RUN_LOG_FILENAME)
}

pub(super) const MAX_IR_DISPLAY_POINTS: usize = 4096;

pub(super) const IR_F64_MAGIC: &[u8; 8] = b"AEQIR64\0";

pub(super) const IR_F64_HEADER_BYTES: usize = 16;

pub(super) const IR_F64_SAMPLE_BYTES: usize = 16;

pub(super) fn ir_display_indices(ir: &IrWaveform) -> Vec<usize> {
    let count = ir.time_ms.len();
    if count <= MAX_IR_DISPLAY_POINTS {
        return (0..count).collect();
    }
    let buckets = (MAX_IR_DISPLAY_POINTS - 2) / 2;
    let mut indices = vec![0, count - 1];
    for bucket in 0..buckets {
        let start = bucket * count / buckets;
        let end = (bucket + 1) * count / buckets;
        let mut minimum = start;
        let mut maximum = start;
        for index in start + 1..end {
            if ir.amplitude[index] < ir.amplitude[minimum] {
                minimum = index;
            }
            if ir.amplitude[index] > ir.amplitude[maximum] {
                maximum = index;
            }
        }
        indices.extend([minimum, maximum]);
    }
    indices.sort_unstable();
    indices.dedup();
    indices
}

/// Name of the measurement index written into the assets directory.
pub const MEASUREMENTS_INDEX_FILENAME: &str = "measurements_index.json";

/// File name of the integrity manifest for a published artifact bundle.
pub const ARTIFACT_BUNDLE_MANIFEST_FILENAME: &str = "artifact_bundle_manifest.json";

pub(super) const BUNDLE_TRANSACTION_SUFFIX: &str = ".autoeq-transaction.json";

pub(super) const BUNDLE_DIRECTORY_LOCK_FILE_NAME: &str = ".autoeq-bundle-directory.lock";

pub(super) const BUNDLE_MANIFEST_SCHEMA_VERSION: u32 = 1;

pub(super) const MAX_NATIVE_GRAPH_BYTES: u64 = 512 * 1024 * 1024;

pub(super) const MAX_BUNDLE_MEMBER_BYTES: u64 = 256 * 1024 * 1024;

pub(super) const MAX_BUNDLE_TOTAL_BYTES: u64 = 512 * 1024 * 1024;

pub(super) const MAX_RUN_MANIFEST_BYTES: u64 = 2 * 1024 * 1024;

pub(super) const MAX_RUN_LOG_BYTES: u64 = 16 * 1024 * 1024;

pub(super) const MAX_BUNDLE_MANIFEST_BYTES: u64 = 2 * 1024 * 1024;

pub(super) const MAX_BUNDLE_MANIFEST_FILES: usize = 50_000;

pub(super) const MAX_BUNDLE_MEMBER_PATH_BYTES: usize = 1_024;

pub(super) const MAX_BUNDLE_JOURNAL_BYTES: u64 = 64 * 1024;

pub(super) fn bundle_transaction_path(output_path: &Path) -> PathBuf {
    let mut file_name = output_path
        .file_name()
        .map(std::ffi::OsString::from)
        .unwrap_or_else(|| std::ffi::OsString::from("dsp.json"));
    file_name.push(BUNDLE_TRANSACTION_SUFFIX);
    output_path.with_file_name(file_name)
}

pub(super) fn canonical_output_path_for_lock(output_path: &Path) -> io::Result<PathBuf> {
    let absolute = if output_path.is_absolute() {
        output_path.to_path_buf()
    } else {
        std::env::current_dir()?.join(output_path)
    };
    // Resolve the parent as the OS does before deriving a lock identity.
    // Lexically popping `..` first is incorrect when an earlier component is
    // a symlink: `a/link/../room.json` can name `b/room.json`, not `a/room.json`.
    let file_name = absolute
        .file_name()
        .ok_or_else(|| io_invalid("native output path must include a file name"))?
        .to_os_string();
    if file_name == std::ffi::OsStr::new(BUNDLE_DIRECTORY_LOCK_FILE_NAME) {
        return Err(io_invalid(
            "native output path is reserved for the bundle directory lock",
        ));
    }
    let parent = absolute
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let canonical_parent = std::fs::canonicalize(parent)?;
    let requested_output = canonical_parent.join(file_name);
    // When the output exists, canonicalize its spelling where the platform
    // exposes the canonical directory entry name. Parent locking below still
    // serializes different root names in the same directory.
    let canonical_output = match std::fs::symlink_metadata(&requested_output) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(io_invalid("native output root cannot be a symbolic link"));
        }
        Ok(_) => std::fs::canonicalize(&requested_output)?,
        Err(error) if error.kind() == io::ErrorKind::NotFound => requested_output,
        Err(error) => return Err(error),
    };
    if std::fs::symlink_metadata(&canonical_output)
        .is_ok_and(|metadata| metadata.file_type().is_symlink())
    {
        return Err(io_invalid("native output root cannot be a symbolic link"));
    }
    Ok(canonical_output)
}

pub(super) fn clear_previous_measurement_overlay(assets: &Path) -> io::Result<()> {
    let index_path = assets.join(MEASUREMENTS_INDEX_FILENAME);
    let previous_index = match std::fs::read(&index_path) {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    if let Some(bytes) = previous_index {
        let index: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|error| io_invalid(format!("invalid previous measurement index: {error}")))?;
        for relative in collect_previous_measurement_files(&index)? {
            let member = safe_artifact_path(assets, &relative)?;
            match std::fs::symlink_metadata(&member) {
                Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
                    return Err(io_invalid(format!(
                        "previous measurement member is not a regular file: {}",
                        member.display()
                    )));
                }
                Ok(_) => std::fs::remove_file(member)?,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
    }
    match std::fs::symlink_metadata(&index_path) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
            Err(io_invalid(format!(
                "previous measurement index is not a regular file: {}",
                index_path.display()
            )))
        }
        Ok(_) => std::fs::remove_file(index_path),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

pub(super) fn manifested_member_label(name: &str) -> &'static str {
    if name == MEASUREMENTS_INDEX_FILENAME {
        "measurement index"
    } else if name.ends_with(".csv.json") {
        "curve metadata sidecar"
    } else if name.ends_with(".csv") {
        "curve CSV sidecar"
    } else {
        "bundle sidecar"
    }
}
