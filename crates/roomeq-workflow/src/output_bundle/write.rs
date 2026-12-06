
use super::collect::collect_bundle_files;
use super::consts::ARTIFACT_BUNDLE_MANIFEST_FILENAME;
use super::consts::BUNDLE_MANIFEST_SCHEMA_VERSION;
use super::consts::IR_F64_HEADER_BYTES;
use super::consts::IR_F64_MAGIC;
use super::consts::IR_F64_SAMPLE_BYTES;
use super::consts::MAX_BUNDLE_MANIFEST_BYTES;
use super::consts::MAX_BUNDLE_MANIFEST_FILES;
use super::consts::MAX_BUNDLE_MEMBER_PATH_BYTES;
use super::consts::MAX_BUNDLE_TOTAL_BYTES;
use super::consts::MAX_IR_DISPLAY_POINTS;
use super::consts::ir_display_indices;
use super::helpers::io_invalid;
use super::types::BundleManifest;
use super::types::CurveDataMetadata;
use super::validate::validate_curve_data;
use super::validate::validate_ir_data;
use crate::artifacts::write_file_atomically;
use roomeq_model::{CurveData, IrWaveform};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self};
use std::path::Path;

pub(super) fn write_curve_csv(path: &Path, curve: &CurveData) -> std::io::Result<()> {
    validate_curve_data(curve)?;
    let mut out = String::with_capacity(curve.freq.len() * 32);
    let has_phase = curve.phase.is_some();
    if has_phase {
        out.push_str("freq,spl,phase\n");
    } else {
        out.push_str("freq,spl\n");
    }
    for (index, (freq, spl)) in curve.freq.iter().zip(curve.spl.iter()).enumerate() {
        if has_phase {
            let phase = curve.phase.as_ref().expect("phase presence checked")[index];
            out.push_str(&format!("{freq},{spl},{phase}\n"));
        } else {
            out.push_str(&format!("{freq},{spl}\n"));
        }
    }
    std::fs::write(path, out)
}

pub(super) fn write_curve_metadata_json(path: &Path, curve: &CurveData) -> io::Result<()> {
    let metadata = CurveDataMetadata {
        freq: &curve.freq,
        spl: &curve.spl,
        phase: curve.phase.as_deref(),
        norm_range: curve.norm_range,
        noise_floor_db: curve.noise_floor_db.as_deref(),
        coherence: curve.coherence.as_deref(),
    };
    write_json_file(path, &metadata)
}

pub(super) fn write_ir_f64(path: &Path, ir: &IrWaveform) -> io::Result<()> {
    validate_ir_data(ir)?;
    let size = ir
        .time_ms
        .len()
        .checked_mul(IR_F64_SAMPLE_BYTES)
        .and_then(|size| size.checked_add(IR_F64_HEADER_BYTES))
        .ok_or_else(|| io_invalid("IR64 payload size overflow"))?;
    let mut bytes = Vec::with_capacity(size);
    bytes.extend_from_slice(IR_F64_MAGIC);
    bytes.extend_from_slice(&(ir.time_ms.len() as u64).to_le_bytes());
    for (time, amplitude) in ir.time_ms.iter().zip(&ir.amplitude) {
        bytes.extend_from_slice(&time.to_le_bytes());
        bytes.extend_from_slice(&amplitude.to_le_bytes());
    }
    std::fs::write(path, bytes)
}

pub(super) fn write_ir_csv(path: &Path, ir: &IrWaveform) -> std::io::Result<()> {
    validate_ir_data(ir)?;
    let mut out = String::with_capacity(ir.time_ms.len().min(MAX_IR_DISPLAY_POINTS) * 32);
    out.push_str("time_ms,amplitude\n");
    for index in ir_display_indices(ir) {
        let time = ir.time_ms[index];
        let amplitude = ir.amplitude[index];
        // Default float formatting round-trips; fixed decimal precision can
        // erase low-level native IR tails and shift capture time origins.
        out.push_str(&format!("{time},{amplitude}\n"));
    }
    std::fs::write(path, out)
}

pub(super) fn write_json_file(path: &Path, value: &impl serde::Serialize) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(value).map_err(std::io::Error::other)?;
    std::fs::write(path, json)
}

pub(super) fn write_bundle_manifest(
    assets: &Path,
    generation: &str,
    graph_schema_version: &str,
    graph_sha256: &str,
) -> io::Result<()> {
    let mut files = BTreeMap::new();
    collect_bundle_files(assets, assets, &mut files)?;
    if files.len() > MAX_BUNDLE_MANIFEST_FILES {
        return Err(io_invalid("artifact bundle has too many files"));
    }
    let mut folded_names = BTreeSet::new();
    let mut total_bytes = 0_u64;
    for name in files.keys() {
        if name.len() > MAX_BUNDLE_MEMBER_PATH_BYTES || !folded_names.insert(name.to_lowercase()) {
            return Err(io_invalid(format!(
                "artifact bundle has an invalid or case-insensitive duplicate path: {name}"
            )));
        }
        let record = files
            .get(name)
            .ok_or_else(|| io_invalid("artifact member record disappeared"))?;
        total_bytes = total_bytes
            .checked_add(record.size_bytes)
            .ok_or_else(|| io_invalid("artifact bundle total size overflow"))?;
        if total_bytes > MAX_BUNDLE_TOTAL_BYTES {
            return Err(io_invalid("artifact bundle exceeds its total size limit"));
        }
    }
    let manifest = BundleManifest {
        schema_version: BUNDLE_MANIFEST_SCHEMA_VERSION,
        producer: "roomeq-workflow".to_owned(),
        producer_version: env!("CARGO_PKG_VERSION").to_owned(),
        graph_schema_version: graph_schema_version.to_owned(),
        generation: generation.to_owned(),
        graph_sha256: graph_sha256.to_owned(),
        files,
    };
    let bytes = serde_json::to_vec_pretty(&manifest).map_err(io::Error::other)?;
    if bytes.len() as u64 > MAX_BUNDLE_MANIFEST_BYTES {
        return Err(io_invalid(
            "artifact bundle manifest exceeds its size limit",
        ));
    }
    write_file_atomically(&assets.join(ARTIFACT_BUNDLE_MANIFEST_FILENAME), &bytes)
}
