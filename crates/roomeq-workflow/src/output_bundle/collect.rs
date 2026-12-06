
use super::consts::ARTIFACT_BUNDLE_MANIFEST_FILENAME;
use super::consts::RUN_LOG_FILENAME;
use super::consts::RUN_MANIFEST_FILENAME;
use super::helpers::io_invalid;
use super::sha256::sha256_file;
use super::types::BundleFileRecord;
use std::collections::BTreeMap;
use std::io::{self};
use std::path::{Path, PathBuf};

pub(super) fn collect_previous_measurement_files(
    index: &serde_json::Value,
) -> io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for key in [
        "channels",
        "deployed_source_curves",
        "deployed_source_curve_metadata",
    ] {
        if let Some(entries) = index.get(key).and_then(serde_json::Value::as_object) {
            for value in entries.values() {
                if let Some(fields) = value.as_object() {
                    for filename in fields.values().filter_map(serde_json::Value::as_str) {
                        let path = PathBuf::from(filename);
                        crate::artifacts::validate_relative_artifact_path(&path)?;
                        files.push(path);
                    }
                } else if let Some(filename) = value.as_str() {
                    let path = PathBuf::from(filename);
                    crate::artifacts::validate_relative_artifact_path(&path)?;
                    files.push(path);
                }
            }
        }
    }
    Ok(files)
}

pub(super) fn collect_bundle_files(
    root: &Path,
    current: &Path,
    files: &mut BTreeMap<String, BundleFileRecord>,
) -> io::Result<()> {
    for entry in std::fs::read_dir(current)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            return Err(io_invalid(format!(
                "artifact bundle contains a symlink: {}",
                entry.path().display()
            )));
        }
        if file_type.is_dir() {
            collect_bundle_files(root, &entry.path(), files)?;
        } else if file_type.is_file() {
            let relative = entry
                .path()
                .strip_prefix(root)
                .map_err(|error| io_invalid(error.to_string()))?
                .to_path_buf();
            if relative == Path::new(ARTIFACT_BUNDLE_MANIFEST_FILENAME)
                || relative == Path::new(RUN_MANIFEST_FILENAME)
                || relative == Path::new(RUN_LOG_FILENAME)
            {
                continue;
            }
            let (size_bytes, sha256) = sha256_file(&entry.path())?;
            let name = relative
                .to_str()
                .ok_or_else(|| io_invalid("artifact member path is not valid UTF-8"))?
                .replace('\\', "/");
            crate::artifacts::validate_relative_artifact_path(Path::new(&name))?;
            files.insert(name, BundleFileRecord { size_bytes, sha256 });
        } else {
            return Err(io_invalid(format!(
                "artifact bundle contains a non-file entry: {}",
                entry.path().display()
            )));
        }
    }
    Ok(())
}
