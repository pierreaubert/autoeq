
use super::consts::IR_F64_HEADER_BYTES;
use super::consts::IR_F64_MAGIC;
use super::consts::IR_F64_SAMPLE_BYTES;
use super::consts::MAX_BUNDLE_MEMBER_BYTES;
use super::consts::MAX_NATIVE_GRAPH_BYTES;
use super::helpers::candidate_asset_dirs;
use super::helpers::checked_bundle_member;
use super::helpers::io_invalid;
use super::helpers::parse_f64_cell;
use super::helpers::portable_relative_path;
use super::types::BundleManifest;
use super::types::CapturedBundleFiles;
use super::validate::validate_curve_data;
use super::validate::validate_ir_data;
use crate::artifacts::{safe_artifact_path, sha256_hex};
use roomeq_model::{CurveData, IrWaveform};
use std::borrow::Cow;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// Read legacy convolution bytes from a path derived from the graph reference.
///
/// This compatibility helper performs an unbound filesystem read and does not
/// verify a bundle manifest. Strict native consumers must use
/// [`FrozenOutputBundle::resource`] from [`load_output_bundle_frozen`].
///
/// # Errors
/// Returns the underlying filesystem error when neither candidate path can be read.
pub fn read_convolution_bytes(reference: &str, output_path: &Path) -> std::io::Result<Vec<u8>> {
    let direct = Path::new(reference);
    if direct.is_absolute() {
        return std::fs::read(direct);
    }
    let mut last_error = None;
    for dir in candidate_asset_dirs(output_path) {
        match std::fs::read(dir.join(direct)) {
            Ok(bytes) => return Ok(bytes),
            Err(error) => last_error = Some(error),
        }
    }
    Err(last_error.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("convolution resource '{reference}' was not found"),
        )
    }))
}

pub(super) fn read_bounded_file(
    path: &Path,
    maximum_bytes: u64,
    label: &str,
) -> io::Result<Vec<u8>> {
    let metadata = std::fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(io_invalid(format!("{label} is not a regular file")));
    }
    if metadata.len() > maximum_bytes {
        return Err(io_invalid(format!("{label} exceeds its size limit")));
    }
    let file = std::fs::File::open(path)?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(maximum_bytes + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > maximum_bytes {
        return Err(io_invalid(format!("{label} exceeds its size limit")));
    }
    Ok(bytes)
}

pub(super) fn read_bundle_member_bytes<'a>(
    assets: &Path,
    relative: &Path,
    manifest: Option<&BundleManifest>,
    captured_files: Option<&'a CapturedBundleFiles>,
    maximum_bytes: u64,
    label: &str,
) -> io::Result<Cow<'a, [u8]>> {
    // Callers may hand us a native relative path (e.g. from `strip_prefix`);
    // artifact members are stored and validated in portable `/` form.
    let portable = portable_relative_path(relative)?;
    let relative = &portable;
    let path = if let Some(manifest) = manifest {
        let key = relative
            .to_str()
            .ok_or_else(|| io_invalid("artifact member path is not valid UTF-8"))?
            .replace('\\', "/");
        let expected = manifest.files.get(&key).ok_or_else(|| {
            io_invalid(format!(
                "{label} is not bound by the artifact bundle manifest"
            ))
        })?;
        if expected.size_bytes > maximum_bytes {
            return Err(io_invalid(format!("{label} exceeds its size limit")));
        }
        if let Some(captured_files) = captured_files {
            let bytes = captured_files.get(&key).ok_or_else(|| {
                io_invalid(format!(
                    "{label} is missing from the captured bundle snapshot"
                ))
            })?;
            if bytes.len() as u64 != expected.size_bytes || sha256_hex(bytes) != expected.sha256 {
                return Err(io_invalid(format!(
                    "{label} failed artifact bundle integrity validation"
                )));
            }
            if bytes.len() as u64 > maximum_bytes {
                return Err(io_invalid(format!("{label} exceeds its size limit")));
            }
            return Ok(Cow::Borrowed(bytes));
        }
        let path = checked_bundle_member(assets, relative)?;
        let bytes = read_bounded_file(&path, expected.size_bytes, label)?;
        if bytes.len() as u64 != expected.size_bytes || sha256_hex(&bytes) != expected.sha256 {
            return Err(io_invalid(format!(
                "{label} failed artifact bundle integrity validation"
            )));
        }
        return Ok(Cow::Owned(bytes));
    } else {
        if let Some(captured_files) = captured_files {
            let key = relative
                .to_str()
                .ok_or_else(|| io_invalid("artifact member path is not valid UTF-8"))?
                .replace('\\', "/");
            if let Some(bytes) = captured_files.get(&key) {
                if bytes.len() as u64 > maximum_bytes {
                    return Err(io_invalid(format!("{label} exceeds its size limit")));
                }
                return Ok(Cow::Borrowed(bytes));
            }
        }
        safe_artifact_path(assets, relative)?
    };
    Ok(Cow::Owned(read_bounded_file(&path, maximum_bytes, label)?))
}

pub(super) fn read_bundle_path_bytes<'a>(
    assets: &Path,
    path: &Path,
    manifest: Option<&BundleManifest>,
    captured_files: Option<&'a CapturedBundleFiles>,
    maximum_bytes: u64,
    label: &str,
) -> io::Result<Cow<'a, [u8]>> {
    let relative = path
        .strip_prefix(assets)
        .map_err(|_| io_invalid("artifact member path escapes its support directory"))?;
    read_bundle_member_bytes(
        assets,
        relative,
        manifest,
        captured_files,
        maximum_bytes,
        label,
    )
}

/// Return the bounded SHA-256 identity of a native root file, or `None` when
/// the root does not exist.
pub fn native_output_sha256(output_path: &Path) -> io::Result<Option<String>> {
    let bytes = match read_bounded_file(output_path, MAX_NATIVE_GRAPH_BYTES, "native output graph")
    {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    Ok(Some(sha256_hex(&bytes)))
}

pub(super) fn read_curve_csv_bytes(
    bytes: &[u8],
    label: &str,
) -> Result<CurveData, Box<dyn std::error::Error>> {
    let text = std::str::from_utf8(bytes)?;
    let mut lines = text.lines();
    let header = lines.next().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("curve CSV '{label}' is empty"),
        )
    })?;
    let columns: Vec<&str> = header.split(',').collect();
    if columns.len() < 2 || columns[0] != "freq" || columns[1] != "spl" {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("curve CSV '{label}' has an unexpected header"),
        )
        .into());
    }
    let has_phase = columns.get(2) == Some(&"phase");
    let mut freq = Vec::new();
    let mut spl = Vec::new();
    let mut phase = Vec::new();
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let cells: Vec<&str> = line.split(',').collect();
        freq.push(parse_f64_cell(
            cells.first().copied().unwrap_or(""),
            "frequency",
        )?);
        spl.push(parse_f64_cell(cells.get(1).copied().unwrap_or(""), "SPL")?);
        if has_phase {
            phase.push(parse_f64_cell(
                cells.get(2).copied().unwrap_or(""),
                "phase",
            )?);
        }
    }
    Ok(CurveData {
        freq,
        spl,
        phase: has_phase.then_some(phase),
        norm_range: None,
        noise_floor_db: None,
        coherence: None,
    })
}

pub(super) fn read_indexed_curve(
    assets: &Path,
    fields: &serde_json::Map<String, serde_json::Value>,
    kind: &str,
    csv_path: &Path,
    manifest: Option<&BundleManifest>,
    captured_files: Option<&CapturedBundleFiles>,
) -> io::Result<CurveData> {
    let has_metadata = fields.contains_key(&format!("{kind}_metadata"));
    let curve = if let Some(metadata) = fields.get(&format!("{kind}_metadata")) {
        let metadata = metadata.as_str().ok_or_else(|| {
            io_invalid(format!("measurement metadata path for '{kind}' is invalid"))
        })?;
        let relative = PathBuf::from(metadata);
        let bytes = read_bundle_member_bytes(
            assets,
            &relative,
            manifest,
            captured_files,
            MAX_BUNDLE_MEMBER_BYTES,
            "curve metadata sidecar",
        )?;
        serde_json::from_slice::<CurveData>(bytes.as_ref())
            .map_err(|error| io_invalid(format!("invalid curve metadata sidecar: {error}")))?
    } else {
        let bytes = read_bundle_path_bytes(
            assets,
            csv_path,
            manifest,
            captured_files,
            MAX_BUNDLE_MEMBER_BYTES,
            "curve CSV sidecar",
        )?;
        read_curve_csv_bytes(bytes.as_ref(), &csv_path.display().to_string())
            .map_err(|error| io_invalid(format!("invalid curve CSV sidecar: {error}")))?
    };
    if manifest.is_some() || has_metadata {
        validate_curve_data(&curve)?;
    }
    Ok(curve)
}

pub(super) fn read_ir_csv_bytes(
    bytes: &[u8],
    label: &str,
) -> Result<IrWaveform, Box<dyn std::error::Error>> {
    if bytes.starts_with(IR_F64_MAGIC) {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("IR64 '{label}' has invalid length"),
            )
        };
        let count_bytes: [u8; 8] = bytes
            .get(8..IR_F64_HEADER_BYTES)
            .ok_or_else(invalid)?
            .try_into()?;
        let count = usize::try_from(u64::from_le_bytes(count_bytes))?;
        let expected = count
            .checked_mul(IR_F64_SAMPLE_BYTES)
            .and_then(|size| size.checked_add(IR_F64_HEADER_BYTES))
            .ok_or_else(invalid)?;
        if bytes.len() != expected {
            return Err(invalid().into());
        }
        let mut time_ms = Vec::with_capacity(count);
        let mut amplitude = Vec::with_capacity(count);
        for pair in bytes[IR_F64_HEADER_BYTES..]
            .as_chunks::<IR_F64_SAMPLE_BYTES>()
            .0
        {
            time_ms.push(f64::from_le_bytes(pair[..8].try_into()?));
            amplitude.push(f64::from_le_bytes(pair[8..].try_into()?));
        }
        let ir = IrWaveform { time_ms, amplitude };
        validate_ir_data(&ir)?;
        return Ok(ir);
    }
    let text = std::str::from_utf8(bytes)?;
    let mut lines = text.lines();
    let header = lines.next().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("IR CSV '{label}' is empty"),
        )
    })?;
    if header != "time_ms,amplitude" {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("IR CSV '{label}' has an unexpected header"),
        )
        .into());
    }
    let mut time_ms = Vec::new();
    let mut amplitude = Vec::new();
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let cells: Vec<&str> = line.split(',').collect();
        time_ms.push(parse_f64_cell(
            cells.first().copied().unwrap_or(""),
            "time",
        )?);
        amplitude.push(parse_f64_cell(
            cells.get(1).copied().unwrap_or(""),
            "amplitude",
        )?);
    }
    let ir = IrWaveform { time_ms, amplitude };
    validate_ir_data(&ir)?;
    Ok(ir)
}

pub(super) fn read_json_blob_bytes<T>(bytes: &[u8]) -> Result<T, Box<dyn std::error::Error>>
where
    T: serde::de::DeserializeOwned,
{
    Ok(serde_json::from_slice(bytes)?)
}

pub(super) fn read_ir_member(
    assets: &Path,
    path: &Path,
    manifest: Option<&BundleManifest>,
    captured_files: Option<&CapturedBundleFiles>,
) -> Result<IrWaveform, Box<dyn std::error::Error>> {
    let bytes = read_bundle_path_bytes(
        assets,
        path,
        manifest,
        captured_files,
        MAX_BUNDLE_MEMBER_BYTES,
        "IR waveform sidecar",
    )?;
    read_ir_csv_bytes(bytes.as_ref(), &path.display().to_string())
}

pub(super) fn read_json_member<T>(
    assets: &Path,
    path: &Path,
    manifest: Option<&BundleManifest>,
    captured_files: Option<&CapturedBundleFiles>,
) -> Result<T, Box<dyn std::error::Error>>
where
    T: serde::de::DeserializeOwned,
{
    let bytes = read_bundle_path_bytes(
        assets,
        path,
        manifest,
        captured_files,
        MAX_BUNDLE_MEMBER_BYTES,
        "bundle sidecar",
    )?;
    read_json_blob_bytes(bytes.as_ref())
}
