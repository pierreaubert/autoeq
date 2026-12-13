use super::helpers::io_invalid;
use super::helpers::source_convolution_path;
use crate::artifacts::{safe_artifact_path, sha256_hex, write_file_atomically};
use crate::export_formats::checked_convolution_resource_references;
use roomeq_model::DspGraph;
use std::collections::{BTreeMap, HashMap};
use std::io::{self};
use std::path::{Path, PathBuf};

pub(super) fn rewrite_convolution_plugin_resources(
    plugins: &mut [roomeq_model::PluginConfigWrapper],
    rewritten: &HashMap<String, String>,
) -> io::Result<()> {
    for plugin in plugins {
        if plugin.plugin_type != "convolution" {
            continue;
        }
        let value = plugin
            .parameters
            .get("ir_file")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| io_invalid("convolution stage requires string field 'ir_file'"))?
            .to_owned();
        let replacement = rewritten.get(&value).ok_or_else(|| {
            io_invalid(format!(
                "convolution resource was not staged for reference '{value}'"
            ))
        })?;
        plugin.parameters["ir_file"] = serde_json::Value::String(replacement.clone());
    }
    Ok(())
}

pub(super) fn rewrite_convolution_resource_references(
    output: &mut DspGraph,
    rewritten: &HashMap<String, String>,
) -> io::Result<()> {
    rewrite_convolution_plugin_resources(&mut output.global_plugins, rewritten)?;
    for chain in output.channels.values_mut() {
        rewrite_convolution_plugin_resources(&mut chain.plugins, rewritten)?;
        if let Some(drivers) = chain.drivers.as_mut() {
            for driver in drivers {
                rewrite_convolution_plugin_resources(&mut driver.plugins, rewritten)?;
            }
        }
    }
    if let Some(mimo) = output
        .metadata
        .as_mut()
        .and_then(|metadata| metadata.mimo_active_damping.as_mut())
        .filter(|mimo| mimo.enabled)
    {
        for route in &mut mimo.routes {
            if let Some(ref value) = route.fir_wav_path {
                let replacement = rewritten.get(value).ok_or_else(|| {
                    io_invalid(format!(
                        "convolution resource was not staged for MIMO reference '{value}'"
                    ))
                })?;
                route.fir_wav_path = Some(replacement.clone());
            }
        }
    }
    Ok(())
}

pub(super) fn bind_convolution_resources(
    output: &mut DspGraph,
    source_assets: &Path,
    staged_assets: &Path,
) -> io::Result<Vec<String>> {
    let references = checked_convolution_resource_references(output)
        .map_err(|error| io_invalid(format!("invalid convolution references: {error}")))?;
    if references.is_empty() {
        return Ok(Vec::new());
    }
    let inventory = output
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.final_convolution_sha256.as_ref())
        .ok_or_else(|| {
            io_invalid("convolution resources are not bound by final_convolution_sha256")
        })?;
    if inventory.len() != references.len() {
        return Err(io_invalid(
            "final convolution inventory does not exactly match graph references",
        ));
    }

    let mut rewritten = HashMap::new();
    let mut next_inventory = BTreeMap::new();
    let mut files = Vec::new();
    for reference in references {
        let expected = inventory
            .get(&reference)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                io_invalid(format!(
                    "convolution resource '{reference}' has no final SHA-256 binding"
                ))
            })?;
        let source_path = source_convolution_path(&reference, source_assets);
        let metadata = std::fs::symlink_metadata(&source_path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!(
                    "cannot read graph-bound convolution resource '{reference}' at '{}': {error}",
                    source_path.display()
                ),
            )
        })?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(io_invalid(format!(
                "convolution resource '{reference}' is not a regular file"
            )));
        }
        let bytes = std::fs::read(&source_path)?;
        let digest = sha256_hex(&bytes);
        if &digest != expected {
            return Err(io_invalid(format!(
                "convolution resource '{reference}' failed final SHA-256 validation"
            )));
        }
        let rewritten_reference = format!("resources/{digest}.wav");
        let relative = PathBuf::from(&rewritten_reference);
        let destination = safe_artifact_path(staged_assets, &relative)?;
        if let Some(parent) = destination.parent() {
            std::fs::create_dir_all(parent)?;
        }
        match std::fs::read(&destination) {
            Ok(existing) if existing == bytes => {}
            Ok(_) => {
                return Err(io_invalid(format!(
                    "staged convolution resource content conflicts at '{rewritten_reference}'"
                )));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                write_file_atomically(&destination, &bytes)?;
            }
            Err(error) => return Err(error),
        }
        rewritten.insert(reference, rewritten_reference.clone());
        next_inventory.insert(rewritten_reference.clone(), Some(digest));
        files.push(rewritten_reference);
    }
    rewrite_convolution_resource_references(output, &rewritten)?;
    if let Some(metadata) = output.metadata.as_mut() {
        metadata.final_convolution_sha256 = Some(next_inventory);
    } else {
        return Err(io_invalid(
            "convolution resources require optimization metadata for final hashes",
        ));
    }
    files.sort();
    files.dedup();
    Ok(files)
}
