
use super::helpers::output_parent;
use super::helpers::rollback_product_publication_error;
use super::read_mod::read_existing_product_file;
use super::read_mod::read_product_file_bounded;
use super::verify_apo_preset_binding;
use super::write::restore_product_file_if_unchanged;
use super::write::write_product_output;
use super::write::write_staged_product_file;
use std::fs::{self};
use std::io::{self};
use std::path::Path;

/// Publish a verified APO preset and its provenance sidecar as one product operation.
///
/// Both files are staged and checked before either destination changes. If a
/// returned write error follows a successful first replacement, the previous
/// file is restored only while the destination still contains transaction
/// bytes. The two renames are not power-loss atomic as a pair.
///
/// # Errors
///
/// Returns an error when paths are invalid, staging or verification fails, an
/// output exceeds the rollback limit, or publication/rollback encounters a
/// filesystem error or concurrent replacement.
pub fn publish_apo_preset_pair<V>(
    preset_path: &Path,
    preset_bytes: &[u8],
    sidecar_path: &Path,
    sidecar_bytes: &[u8],
    verify_staged_preset: V,
) -> io::Result<()>
where
    V: FnOnce(&[u8]) -> io::Result<()>,
{
    publish_apo_preset_pair_with_hook(
        preset_path,
        preset_bytes,
        sidecar_path,
        sidecar_bytes,
        verify_staged_preset,
        write_product_output,
    )
}

pub(super) fn publish_apo_preset_pair_with_hook<V, F>(
    preset_path: &Path,
    preset_bytes: &[u8],
    sidecar_path: &Path,
    sidecar_bytes: &[u8],
    verify_staged_preset: V,
    publish_sidecar: F,
) -> io::Result<()>
where
    V: FnOnce(&[u8]) -> io::Result<()>,
    F: FnOnce(&Path, &[u8]) -> io::Result<()>,
{
    let parent = output_parent(preset_path);
    let sidecar_parent = output_parent(sidecar_path);
    if parent != sidecar_parent {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "profiled APO preset and sidecar must share a directory",
        ));
    }
    let canonical_parent = fs::canonicalize(parent)?;
    if canonical_parent != fs::canonicalize(sidecar_parent)? {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "profiled APO preset and sidecar must share a directory",
        ));
    }
    let preset_name = preset_path.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "APO preset path has no file name",
        )
    })?;
    let sidecar_name = sidecar_path.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "APO sidecar path has no file name",
        )
    })?;
    if canonical_parent.join(preset_name) == canonical_parent.join(sidecar_name) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "profiled APO preset and sidecar must be distinct files",
        ));
    }

    let staging = tempfile::Builder::new()
        .prefix(".autoeq-product-pair-")
        .tempdir_in(parent)?;
    let staged_preset = staging.path().join("preset.txt");
    let staged_sidecar = staging.path().join("provenance.json");
    write_staged_product_file(&staged_preset, preset_bytes)?;
    write_staged_product_file(&staged_sidecar, sidecar_bytes)?;
    let staged_preset_bytes = read_product_file_bounded(&staged_preset)?;
    let staged_sidecar_bytes = read_product_file_bounded(&staged_sidecar)?;
    verify_staged_preset(&staged_preset_bytes)?;
    verify_apo_preset_binding(&staged_preset_bytes, &staged_sidecar_bytes)
        .map_err(|message| io::Error::new(io::ErrorKind::InvalidData, message))?;

    let previous_preset = read_existing_product_file(preset_path)?;
    let previous_sidecar = read_existing_product_file(sidecar_path)?;
    if let Err(publish_error) = write_product_output(preset_path, &staged_preset_bytes) {
        return Err(rollback_product_publication_error(
            "APO preset",
            publish_error,
            restore_product_file_if_unchanged(
                preset_path,
                previous_preset.as_deref(),
                &staged_preset_bytes,
            ),
        ));
    }

    let sidecar_publish = publish_sidecar(sidecar_path, &staged_sidecar_bytes);
    if let Err(publish_error) = sidecar_publish {
        let sidecar_rollback = restore_product_file_if_unchanged(
            sidecar_path,
            previous_sidecar.as_deref(),
            &staged_sidecar_bytes,
        );
        if let Err(rollback_error) = sidecar_rollback {
            return Err(io::Error::other(format!(
                "failed to publish product provenance sidecar ({publish_error}); sidecar changed concurrently or could not be restored ({rollback_error}); APO preset was left untouched"
            )));
        }
        if let Err(rollback_error) = restore_product_file_if_unchanged(
            preset_path,
            previous_preset.as_deref(),
            &staged_preset_bytes,
        ) {
            return Err(io::Error::other(format!(
                "failed to publish product provenance sidecar ({publish_error}); failed to restore the prior APO preset ({rollback_error})"
            )));
        }
        return Err(io::Error::other(format!(
            "failed to publish product provenance sidecar; prior APO preset pair was restored: {publish_error}"
        )));
    }
    Ok(())
}
