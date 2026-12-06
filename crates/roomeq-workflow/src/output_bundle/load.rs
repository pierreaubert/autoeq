
use super::capture::capture_legacy_indexed_measurement_sidecars;
use super::capture::capture_manifested_bundle_files;
use super::consts::ARTIFACT_BUNDLE_MANIFEST_FILENAME;
use super::consts::BUNDLE_MANIFEST_SCHEMA_VERSION;
use super::consts::MAX_BUNDLE_MANIFEST_BYTES;
use super::consts::MAX_BUNDLE_MANIFEST_FILES;
use super::consts::MAX_BUNDLE_MEMBER_BYTES;
use super::consts::MAX_BUNDLE_MEMBER_PATH_BYTES;
use super::consts::MAX_BUNDLE_TOTAL_BYTES;
use super::consts::MAX_NATIVE_GRAPH_BYTES;
use super::consts::MEASUREMENTS_INDEX_FILENAME;
use super::frozen::frozen_convolution_resources;
use super::frozen::frozen_output_bundle;
use super::frozen_output_bundle::FrozenOutputBundle;
use super::indexed::indexed_measurement_sidecars;
use super::indexed::indexed_member_is_available;
use super::indexed::indexed_member_path;
use super::helpers::assets_dir_for;
use super::helpers::checked_bundle_member;
use super::helpers::io_invalid;
use super::helpers::is_sha256_hex;
use super::helpers::optional_sidecar;
use super::helpers::slim_graph_identity_and_validate_ledger;
use super::output_bundle_locks::lock_output_bundle_paths;
use super::read::read_bounded_file;
use super::read::read_bundle_member_bytes;
use super::read::read_indexed_curve;
use super::read::read_ir_member;
use super::read::read_json_member;
use super::recover::recover_output_bundle_transactions_locked;
use super::sha256::sha256_file_bounded;
use super::types::BundleManifest;
use super::types::CapturedBundleFiles;
use super::types::OutputBundleVerification;
use super::validate::validate_manifested_convolution_resources;
use crate::artifacts::sha256_hex;
use roomeq_model::{
    ChannelEarlyLateCurves, ChannelResonanceDecays, ChannelWaterfall, ChannelWavelet, DspGraph,
    MeasuredRoomAcoustics,
};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) fn load_manifest(assets: &Path) -> io::Result<Option<BundleManifest>> {
    let path = assets.join(ARTIFACT_BUNDLE_MANIFEST_FILENAME);
    let metadata = match std::fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => metadata,
        Ok(_) => return Err(io_invalid("artifact bundle manifest is not a regular file")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    if metadata.len() > MAX_BUNDLE_MANIFEST_BYTES {
        return Err(io_invalid(
            "artifact bundle manifest exceeds its size limit",
        ));
    }
    let bytes = read_bounded_file(&path, MAX_BUNDLE_MANIFEST_BYTES, "artifact bundle manifest")?;
    let manifest: BundleManifest = serde_json::from_slice(&bytes)
        .map_err(|error| io_invalid(format!("invalid artifact bundle manifest: {error}")))?;
    if manifest.schema_version != BUNDLE_MANIFEST_SCHEMA_VERSION {
        return Err(io_invalid(format!(
            "unsupported artifact bundle manifest schema {}",
            manifest.schema_version
        )));
    }
    if manifest.producer != "roomeq-workflow"
        || manifest.producer_version.is_empty()
        || manifest.graph_schema_version.is_empty()
        || manifest.generation.is_empty()
        || !is_sha256_hex(&manifest.graph_sha256)
    {
        return Err(io_invalid(
            "artifact bundle manifest has invalid provenance metadata",
        ));
    }
    if manifest.files.len() > MAX_BUNDLE_MANIFEST_FILES {
        return Err(io_invalid("artifact bundle manifest has too many files"));
    }
    let mut folded_names = BTreeSet::new();
    let mut total_member_bytes = 0_u64;
    for (name, expected) in &manifest.files {
        if name.len() > MAX_BUNDLE_MEMBER_PATH_BYTES
            || !folded_names.insert(name.to_lowercase())
            || !is_sha256_hex(&expected.sha256)
        {
            return Err(io_invalid(format!(
                "artifact bundle manifest has an invalid or duplicate file entry: {name}"
            )));
        }
        let relative = PathBuf::from(name);
        crate::artifacts::validate_relative_artifact_path(&relative)?;
        let path = checked_bundle_member(assets, &relative)?;
        let metadata = std::fs::symlink_metadata(&path)?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(io_invalid(format!(
                "artifact bundle member is not a regular file: {}",
                path.display()
            )));
        }
        if metadata.len() != expected.size_bytes {
            return Err(io_invalid(format!(
                "artifact bundle member failed integrity validation: {name}"
            )));
        }
        if expected.size_bytes > MAX_BUNDLE_MEMBER_BYTES {
            return Err(io_invalid(format!(
                "artifact bundle member exceeds its size limit: {name}"
            )));
        }
        total_member_bytes = total_member_bytes
            .checked_add(expected.size_bytes)
            .ok_or_else(|| io_invalid("artifact bundle total size overflow"))?;
        if total_member_bytes > MAX_BUNDLE_TOTAL_BYTES {
            return Err(io_invalid("artifact bundle exceeds its total size limit"));
        }
        let (actual_size, actual_digest) = sha256_file_bounded(&path, expected.size_bytes)?;
        if actual_size != expected.size_bytes || actual_digest != expected.sha256 {
            return Err(io_invalid(format!(
                "artifact bundle member failed integrity validation: {name}"
            )));
        }
    }
    Ok(Some(manifest))
}

/// Load a native output, re-injecting measurement blobs extracted into the
/// sibling `<stem>_files` directory.
///
/// Legacy outputs with embedded curves load unchanged: only fields that are
/// absent from the JSON are restored from `measurements_index.json`, and
/// missing asset files are skipped rather than treated as errors.
///
/// New manifested bundles are parsed from the same captured bytes that were
/// checked against their manifest. Use [`load_output_bundle_frozen`] when a
/// native consumer must retain graph identity and convolution bytes.
///
/// # Errors
/// Returns an error when graph JSON, a required manifest, or a listed bundle
/// member is invalid or fails integrity validation.
pub fn load_output_bundle(output_path: &Path) -> Result<DspGraph, Box<dyn std::error::Error>> {
    Ok(load_output_bundle_frozen(output_path)?.output)
}

#[cfg(test)]
pub(super) fn load_output_bundle_with_hook(
    output_path: &Path,
    after_manifest_check: impl FnOnce(&Path) -> io::Result<()>,
) -> Result<DspGraph, Box<dyn std::error::Error>> {
    Ok(load_output_bundle_frozen_with_hooks(output_path, after_manifest_check, |_| Ok(()))?.output)
}

/// Load one immutable snapshot of a native graph and its manifested resources.
///
/// The returned graph is hydrated for existing report consumers. Its canonical
/// identity and resource map remain bound to the slim graph bytes before
/// hydration. The measurement index and indexed measurement sidecars are also
/// retained from the same load snapshot. Legacy outputs load with
/// [`OutputBundleVerification::LegacyUnverified`] and do not expose trusted
/// convolution resources. Reads share the persistent parent-directory lock
/// used by writers; separate bundles in one directory therefore serialize
/// during capture and publication.
///
/// # Errors
/// Returns an error when the graph, ledger, evidence, manifest, or any listed
/// resource is invalid or changes before the immutable snapshot is captured.
pub fn load_output_bundle_frozen(
    output_path: &Path,
) -> Result<FrozenOutputBundle, Box<dyn std::error::Error>> {
    load_output_bundle_frozen_with_hooks(output_path, |_| Ok(()), |_| Ok(()))
}

pub(super) fn load_output_bundle_frozen_with_hooks(
    output_path: &Path,
    after_manifest_check: impl FnOnce(&Path) -> io::Result<()>,
    after_snapshot_capture: impl FnOnce(&Path) -> io::Result<()>,
) -> Result<FrozenOutputBundle, Box<dyn std::error::Error>> {
    let _locks = lock_output_bundle_paths(&[output_path])?;
    recover_output_bundle_transactions_locked(output_path)?;
    load_output_bundle_frozen_snapshot(output_path, after_manifest_check, after_snapshot_capture)
}

pub(super) fn load_output_bundle_frozen_snapshot(
    output_path: &Path,
    after_manifest_check: impl FnOnce(&Path) -> io::Result<()>,
    after_snapshot_capture: impl FnOnce(&Path) -> io::Result<()>,
) -> Result<FrozenOutputBundle, Box<dyn std::error::Error>> {
    let root_bytes = read_bounded_file(output_path, MAX_NATIVE_GRAPH_BYTES, "native output graph")?;
    let assets_dir = assets_dir_for(output_path);
    match std::fs::symlink_metadata(&assets_dir) {
        Ok(metadata) if !metadata.is_dir() || metadata.file_type().is_symlink() => {
            return Err(io_invalid("artifact support path is not a regular directory").into());
        }
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let manifest = load_manifest(&assets_dir)?;
    if let Some(manifest) = &manifest
        && manifest.graph_sha256 != sha256_hex(&root_bytes)
    {
        return Err(io_invalid("native output graph failed bundle integrity validation").into());
    }
    after_manifest_check(&assets_dir)?;
    let mut captured_files = match manifest.as_ref() {
        Some(manifest) => capture_manifested_bundle_files(&assets_dir, manifest)?,
        None => CapturedBundleFiles::new(),
    };
    after_snapshot_capture(&assets_dir)?;
    let root_value: serde_json::Value = serde_json::from_slice(&root_bytes)?;
    match root_value.get("artifact_bundle_schema_version") {
        None | Some(serde_json::Value::Null) => {}
        Some(value) if value.as_u64() == Some(BUNDLE_MANIFEST_SCHEMA_VERSION as u64) => {
            if manifest.is_none() {
                return Err(io_invalid(
                    "native output requires a missing artifact bundle manifest",
                )
                .into());
            }
        }
        Some(_) => {
            return Err(io_invalid(
                "native output has an unsupported artifact bundle schema marker",
            )
            .into());
        }
    }
    let mut output: DspGraph = serde_json::from_slice(&root_bytes)?;
    if manifest.is_some() || output.artifact_bundle_schema_version.is_some() {
        output.validate().map_err(io_invalid)?;
    }
    let slim_graph_identity = if manifest.is_some() {
        slim_graph_identity_and_validate_ledger(&output)?
    } else {
        let mut slim_graph = output.clone();
        slim_graph.correction_decisions = None;
        crate::final_ledger::canonical_graph_identity(&slim_graph)
    };
    validate_manifested_convolution_resources(
        &output,
        &assets_dir,
        manifest.as_ref(),
        Some(&captured_files),
    )?;
    let resources = frozen_convolution_resources(&output, manifest.as_ref(), &captured_files)?;
    let verification = if manifest.is_some() {
        OutputBundleVerification::ManifestVerified
    } else {
        OutputBundleVerification::LegacyUnverified
    };
    let index_path = assets_dir.join(MEASUREMENTS_INDEX_FILENAME);
    if manifest.is_some() {
        if !captured_files.contains_key(MEASUREMENTS_INDEX_FILENAME) {
            match std::fs::symlink_metadata(&index_path) {
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    return Ok(frozen_output_bundle(
                        output,
                        root_bytes,
                        slim_graph_identity,
                        verification,
                        resources,
                        None,
                        BTreeMap::new(),
                    ));
                }
                Ok(_) => {
                    return Err(io_invalid(
                        "measurement index is not bound by the bundle manifest",
                    )
                    .into());
                }
                Err(error) => return Err(error.into()),
            }
        }
    } else {
        match std::fs::symlink_metadata(&index_path) {
            Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {}
            Ok(_) => return Err(io_invalid("measurement index is not a regular file").into()),
            // Legacy outputs may omit the measurement index entirely.
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(frozen_output_bundle(
                    output,
                    root_bytes,
                    slim_graph_identity,
                    verification,
                    resources,
                    None,
                    BTreeMap::new(),
                ));
            }
            Err(error) => return Err(error.into()),
        }
    }
    let index_bytes = read_bundle_member_bytes(
        &assets_dir,
        Path::new(MEASUREMENTS_INDEX_FILENAME),
        manifest.as_ref(),
        Some(&captured_files),
        MAX_BUNDLE_MANIFEST_BYTES,
        "measurement index",
    )?;
    let index: serde_json::Value = serde_json::from_slice(index_bytes.as_ref())?;
    let measurement_index_json = Arc::<[u8]>::from(index_bytes.as_ref());
    drop(index_bytes);
    if manifest.is_none() {
        captured_files.insert(
            MEASUREMENTS_INDEX_FILENAME.to_owned(),
            Arc::clone(&measurement_index_json),
        );
        capture_legacy_indexed_measurement_sidecars(&assets_dir, &index, &mut captured_files)?;
    }
    let measurement_sidecars = indexed_measurement_sidecars(&index, &captured_files)?;
    let channels = index
        .get("channels")
        .and_then(|value| value.as_object())
        .cloned()
        .unwrap_or_default();
    for (name, entry) in &channels {
        let Some(chain) = output.channels.get_mut(name) else {
            if manifest.is_some() {
                return Err(io_invalid(format!(
                    "measurement index references unknown graph channel '{name}'"
                ))
                .into());
            }
            continue;
        };
        let Some(fields) = entry.as_object() else {
            if manifest.is_some() {
                return Err(
                    io_invalid(format!("measurement index entry for '{name}' is invalid")).into(),
                );
            }
            continue;
        };
        for (kind, file) in fields {
            let Some(file) = file.as_str() else {
                if manifest.is_some() {
                    return Err(io_invalid(format!(
                        "measurement index path for '{kind}' is invalid"
                    ))
                    .into());
                }
                continue;
            };
            let path =
                indexed_member_path(&assets_dir, file, manifest.as_ref(), Some(&captured_files))?;
            if !indexed_member_is_available(
                &assets_dir,
                file,
                manifest.as_ref(),
                Some(&captured_files),
            )? {
                if manifest.is_some() {
                    return Err(
                        io_invalid(format!("missing measurement bundle member: {file}")).into(),
                    );
                }
                continue;
            }
            match kind.as_str() {
                "initial_curve" if chain.initial_curve.is_none() => {
                    let curve = read_indexed_curve(
                        &assets_dir,
                        fields,
                        kind,
                        &path,
                        manifest.as_ref(),
                        Some(&captured_files),
                    );
                    chain.initial_curve = if manifest.is_some() {
                        Some(curve?)
                    } else {
                        curve.ok()
                    };
                }
                "final_curve" if chain.final_curve.is_none() => {
                    let curve = read_indexed_curve(
                        &assets_dir,
                        fields,
                        kind,
                        &path,
                        manifest.as_ref(),
                        Some(&captured_files),
                    );
                    chain.final_curve = if manifest.is_some() {
                        Some(curve?)
                    } else {
                        curve.ok()
                    };
                }
                "eq_response" if chain.eq_response.is_none() => {
                    let curve = read_indexed_curve(
                        &assets_dir,
                        fields,
                        kind,
                        &path,
                        manifest.as_ref(),
                        Some(&captured_files),
                    );
                    chain.eq_response = if manifest.is_some() {
                        Some(curve?)
                    } else {
                        curve.ok()
                    };
                }
                "target_curve" if chain.target_curve.is_none() => {
                    let curve = read_indexed_curve(
                        &assets_dir,
                        fields,
                        kind,
                        &path,
                        manifest.as_ref(),
                        Some(&captured_files),
                    );
                    chain.target_curve = if manifest.is_some() {
                        Some(curve?)
                    } else {
                        curve.ok()
                    };
                }
                "pre_ir" if chain.pre_ir.is_none() => {
                    chain.pre_ir = optional_sidecar(
                        read_ir_member(
                            &assets_dir,
                            &path,
                            manifest.as_ref(),
                            Some(&captured_files),
                        ),
                        manifest.is_some(),
                    )?;
                }
                "post_ir" if chain.post_ir.is_none() => {
                    chain.post_ir = optional_sidecar(
                        read_ir_member(
                            &assets_dir,
                            &path,
                            manifest.as_ref(),
                            Some(&captured_files),
                        ),
                        manifest.is_some(),
                    )?;
                }
                "early_late_curves" if chain.early_late_curves.is_none() => {
                    chain.early_late_curves = optional_sidecar(
                        read_json_member::<ChannelEarlyLateCurves>(
                            &assets_dir,
                            &path,
                            manifest.as_ref(),
                            Some(&captured_files),
                        ),
                        manifest.is_some(),
                    )?;
                }
                "waterfall" if chain.waterfall.is_none() => {
                    chain.waterfall = optional_sidecar(
                        read_json_member::<ChannelWaterfall>(
                            &assets_dir,
                            &path,
                            manifest.as_ref(),
                            Some(&captured_files),
                        ),
                        manifest.is_some(),
                    )?;
                }
                "resonance_decays" if chain.resonance_decays.is_none() => {
                    chain.resonance_decays = optional_sidecar(
                        read_json_member::<ChannelResonanceDecays>(
                            &assets_dir,
                            &path,
                            manifest.as_ref(),
                            Some(&captured_files),
                        ),
                        manifest.is_some(),
                    )?;
                }
                "wavelet" if chain.wavelet.is_none() => {
                    chain.wavelet = optional_sidecar(
                        read_json_member::<ChannelWavelet>(
                            &assets_dir,
                            &path,
                            manifest.as_ref(),
                            Some(&captured_files),
                        ),
                        manifest.is_some(),
                    )?;
                }
                _ => {
                    if let Some(rest) = kind.strip_prefix("driver")
                        && let Some((index_text, suffix)) = rest.split_once('_')
                        && suffix.ends_with("_measured_acoustics")
                        && let Ok(driver_index) = index_text.parse::<usize>()
                        && let Some(drivers) = chain.drivers.as_mut()
                        && let Some(driver) = drivers.get_mut(driver_index)
                        && driver.measured_acoustics.is_none()
                    {
                        driver.measured_acoustics = optional_sidecar(
                            read_json_member::<MeasuredRoomAcoustics>(
                                &assets_dir,
                                &path,
                                manifest.as_ref(),
                                Some(&captured_files),
                            ),
                            manifest.is_some(),
                        )?;
                    }
                    if let Some(rest) = kind.strip_prefix("driver")
                        && let Some((index_text, suffix)) = rest.split_once('_')
                        && suffix.ends_with("_initial_curve")
                        && let Ok(driver_index) = index_text.parse::<usize>()
                        && let Some(drivers) = chain.drivers.as_mut()
                        && let Some(driver) = drivers.get_mut(driver_index)
                        && driver.initial_curve.is_none()
                    {
                        let curve = read_indexed_curve(
                            &assets_dir,
                            fields,
                            kind,
                            &path,
                            manifest.as_ref(),
                            Some(&captured_files),
                        );
                        driver.initial_curve = if manifest.is_some() {
                            Some(curve?)
                        } else {
                            curve.ok()
                        };
                    }
                }
            }
        }
    }
    if let Some(deployed) = index
        .get("deployed_source_curves")
        .and_then(|v| v.as_object())
    {
        for (name, file) in deployed {
            if output.deployed_source_curves.contains_key(name) {
                continue;
            }
            let Some(file) = file.as_str() else {
                if manifest.is_some() {
                    return Err(
                        io_invalid(format!("deployed curve path for '{name}' is invalid")).into(),
                    );
                }
                continue;
            };
            let path =
                indexed_member_path(&assets_dir, file, manifest.as_ref(), Some(&captured_files))?;
            if !indexed_member_is_available(
                &assets_dir,
                file,
                manifest.as_ref(),
                Some(&captured_files),
            )? {
                if manifest.is_some() {
                    return Err(
                        io_invalid(format!("missing measurement bundle member: {file}")).into(),
                    );
                }
                continue;
            }
            let metadata_file = index
                .get("deployed_source_curve_metadata")
                .and_then(serde_json::Value::as_object)
                .and_then(|metadata| metadata.get(name));
            let mut metadata_fields = serde_json::Map::new();
            if let Some(metadata_file) = metadata_file {
                metadata_fields.insert(
                    "deployed_source_curves_metadata".into(),
                    metadata_file.clone(),
                );
            } else if manifest.is_some() && index.get("deployed_source_curve_metadata").is_some() {
                return Err(io_invalid(format!(
                    "deployed curve metadata path for '{name}' is invalid"
                ))
                .into());
            }
            let curve = read_indexed_curve(
                &assets_dir,
                &metadata_fields,
                "deployed_source_curves",
                &path,
                manifest.as_ref(),
                Some(&captured_files),
            );
            if manifest.is_some() {
                output.deployed_source_curves.insert(name.clone(), curve?);
            } else if let Ok(curve) = curve {
                output.deployed_source_curves.insert(name.clone(), curve);
            }
        }
    }
    Ok(frozen_output_bundle(
        output,
        root_bytes,
        slim_graph_identity,
        verification,
        resources,
        Some(measurement_index_json),
        measurement_sidecars,
    ))
}
