
use super::consts::MAX_BUNDLE_MEMBER_BYTES;
use super::consts::MEASUREMENTS_INDEX_FILENAME;
use super::helpers::has_inline_measurement_data;
use super::helpers::io_invalid;
use super::read::read_bundle_member_bytes;
use super::types::BundleManifest;
use super::types::CapturedBundleFiles;
use super::types::ExtractedMeasurementFiles;
use crate::artifacts::sha256_hex;
use crate::export_formats::checked_convolution_resource_references;
use roomeq_model::{CurveData, DspGraph, IrWaveform};
use std::io::{self};
use std::path::{Path, PathBuf};

pub(super) fn validate_curve_data(curve: &CurveData) -> io::Result<()> {
    if curve.freq.len() != curve.spl.len() {
        return Err(io_invalid(
            "curve frequency and SPL arrays have different lengths",
        ));
    }
    if let Some(phase) = &curve.phase
        && phase.len() != curve.freq.len()
    {
        return Err(io_invalid(
            "curve phase array length does not match frequency data",
        ));
    }
    if curve
        .noise_floor_db
        .as_ref()
        .is_some_and(|values| values.len() != curve.freq.len())
        || curve
            .coherence
            .as_ref()
            .is_some_and(|values| values.len() != curve.freq.len())
    {
        return Err(io_invalid(
            "curve noise-floor and coherence arrays must match frequency data",
        ));
    }
    if curve
        .freq
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
        || curve.spl.iter().any(|value| !value.is_finite())
        || curve
            .phase
            .as_ref()
            .is_some_and(|phase| phase.iter().any(|value| !value.is_finite()))
        || curve
            .noise_floor_db
            .as_ref()
            .is_some_and(|values| values.iter().any(|value| !value.is_finite()))
        || curve
            .coherence
            .as_ref()
            .is_some_and(|values| values.iter().any(|value| !value.is_finite()))
        || curve
            .norm_range
            .is_some_and(|(start, end)| !start.is_finite() || !end.is_finite())
    {
        return Err(io_invalid("curve data must contain only finite values"));
    }
    if curve
        .coherence
        .as_ref()
        .is_some_and(|values| values.iter().any(|value| !(0.0..=1.0).contains(value)))
    {
        return Err(io_invalid(
            "curve coherence values must be between zero and one",
        ));
    }
    if curve
        .norm_range
        .is_some_and(|(start, end)| start <= 0.0 || start >= end)
    {
        return Err(io_invalid(
            "curve normalization range must be positive and ordered",
        ));
    }
    if curve.freq.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(io_invalid("curve frequencies must be strictly increasing"));
    }
    Ok(())
}

pub(super) fn validate_ir_data(ir: &IrWaveform) -> io::Result<()> {
    if ir.time_ms.len() != ir.amplitude.len() {
        return Err(io_invalid(
            "IR time and amplitude arrays have different lengths",
        ));
    }
    if ir.time_ms.iter().any(|value| !value.is_finite())
        || ir.amplitude.iter().any(|value| !value.is_finite())
    {
        return Err(io_invalid("IR data must contain only finite values"));
    }
    if ir.time_ms.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(io_invalid("IR sample times must be strictly increasing"));
    }
    Ok(())
}

pub(super) fn validate_extraction_complete(
    output: &DspGraph,
    extracted: &ExtractedMeasurementFiles,
) -> io::Result<()> {
    if has_inline_measurement_data(output)
        || (extracted.index != serde_json::Value::Null
            && !extracted
                .files
                .iter()
                .any(|file| file == MEASUREMENTS_INDEX_FILENAME))
    {
        return Err(io_invalid(
            "failed to extract every measurement asset; the prior output bundle is unchanged",
        ));
    }
    let mut unique = std::collections::HashSet::new();
    if extracted.files.iter().any(|file| !unique.insert(file)) {
        return Err(io_invalid(
            "measurement asset names collide after sanitization",
        ));
    }
    Ok(())
}

pub(super) fn validate_manifested_convolution_resources(
    output: &DspGraph,
    assets: &Path,
    manifest: Option<&BundleManifest>,
    captured_files: Option<&CapturedBundleFiles>,
) -> io::Result<()> {
    let references = checked_convolution_resource_references(output)
        .map_err(|error| io_invalid(format!("invalid convolution references: {error}")))?;
    let Some(manifest) = manifest else {
        // Legacy native outputs are allowed to reference external FIR files.
        return Ok(());
    };
    if references.is_empty() {
        if output
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.final_convolution_sha256.as_ref())
            .is_some_and(|inventory| !inventory.is_empty())
        {
            return Err(io_invalid(
                "bundle convolution inventory contains unreferenced resources",
            ));
        }
        return Ok(());
    }
    let inventory = output
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.final_convolution_sha256.as_ref())
        .ok_or_else(|| {
            io_invalid("manifested convolution resources lack final SHA-256 bindings")
        })?;
    if inventory.len() != references.len() {
        return Err(io_invalid(
            "manifested convolution inventory does not exactly match graph references",
        ));
    }
    for reference in references {
        let relative = PathBuf::from(&reference);
        crate::artifacts::validate_relative_artifact_path(&relative)?;
        let key = reference.replace('\\', "/");
        let record = manifest.files.get(&key).ok_or_else(|| {
            io_invalid(format!(
                "manifested graph convolution reference is not a bundled file: {reference}"
            ))
        })?;
        let expected = inventory
            .get(&reference)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                io_invalid(format!(
                    "manifested graph convolution reference has no SHA-256 binding: {reference}"
                ))
            })?;
        if expected != &record.sha256 {
            return Err(io_invalid(format!(
                "manifested convolution reference and final SHA-256 inventory disagree: {reference}"
            )));
        }
        let bytes = read_bundle_member_bytes(
            assets,
            &relative,
            Some(manifest),
            captured_files,
            MAX_BUNDLE_MEMBER_BYTES,
            "convolution resource",
        )?;
        if sha256_hex(bytes.as_ref()) != *expected {
            return Err(io_invalid(format!(
                "manifested convolution resource failed integrity validation: {reference}"
            )));
        }
    }
    Ok(())
}
