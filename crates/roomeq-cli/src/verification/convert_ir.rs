//! Convert declared linear-transfer CSV captures to a calibrated IR handoff.

// Rust guideline compliant 2026-10-09
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::{
    io::{Cursor, Write},
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    version: String,
    source_csv: PathBuf,
    output_wav: PathBuf,
    handoff_json: PathBuf,
    sample_rate_hz: u32,
    sample_units: String,
    calibration_id: String,
    level_reference_id: String,
    magnitude_offset_db: f64,
    valid_band_hz: [f64; 2],
    #[serde(default)]
    timing_reference_id: Option<String>,
}

fn resolved(parent: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_owned()
    } else {
        parent.join(path)
    }
}

fn destination(path: &Path) -> Result<PathBuf> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path.file_name().context("Output needs a filename")?;
    Ok(parent.canonicalize()?.join(name))
}

fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.exists() {
        if std::fs::read(path)? == bytes {
            return Ok(());
        }
        bail!("Output already exists with different contents: {path:?}");
    }
    let parent = path.parent().context("Output needs a directory")?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    temp.write_all(bytes)?;
    temp.as_file().sync_all()?;
    match temp.persist_noclobber(path) {
        Ok(_) => {}
        Err(error) if path.exists() && std::fs::read(path)? == bytes => {
            drop(error);
        }
        Err(error) => return Err(error.error.into()),
    }
    #[cfg(unix)]
    std::fs::File::open(parent)?.sync_all()?;
    Ok(())
}

/// Convert a time/amplitude CSV without inventing calibration.
///
/// # Errors
/// Rejects missing calibration declarations, invalid grids, and conflicting outputs.
pub fn convert(spec_path: &Path) -> Result<PathBuf> {
    let request: Request = serde_json::from_slice(&std::fs::read(spec_path)?)?;
    if request.version != "roomeq.csv-ir-conversion/v1"
        || request.sample_units != "linear_transfer"
        || request.sample_rate_hz < 1000
        || request.sample_rate_hz > 192000
        || request.calibration_id.trim().is_empty()
        || request.level_reference_id.trim().is_empty()
        || !request.magnitude_offset_db.is_finite()
        || !request.valid_band_hz.iter().all(|v| v.is_finite())
        || request.valid_band_hz[0] <= 0.0
        || request.valid_band_hz[1] <= request.valid_band_hz[0]
        || request.valid_band_hz[1] >= f64::from(request.sample_rate_hz) / 2.0
        || request
            .timing_reference_id
            .as_ref()
            .is_some_and(|id| id.trim().is_empty())
    {
        bail!(
            "CSV IR conversion needs linear_transfer units, explicit rate, calibration, level reference, finite offset and supported band"
        );
    }
    let parent = spec_path.parent().unwrap_or(Path::new("."));
    let source_path = resolved(parent, &request.source_csv).canonicalize()?;
    let output = destination(&resolved(parent, &request.output_wav))?;
    let handoff = destination(&resolved(parent, &request.handoff_json))?;
    if source_path == output
        || source_path == handoff
        || output == handoff
        || spec_path.canonicalize()? == output
        || spec_path.canonicalize()? == handoff
    {
        bail!("Conversion outputs must not overwrite the input CSV or declaration");
    }
    let source = roomeq_model::MeasuredIrSource {
        output_channel: None,
        driver: None,
        path: source_path.clone(),
        sample_rate_hz: Some(f64::from(request.sample_rate_hz)),
        timing_reference_id: None,
        session_id: None,
        seat_id: None,
        repeat_id: None,
        report_primary: false,
    };
    let source_hash = super::sha256_file_hex(&source_path)?;
    let measured = roomeq_workflow::measured_ir::load_measured_ir("conversion", &source, parent)
        .map_err(anyhow::Error::msg)?;
    if super::sha256_file_hex(&source_path)? != source_hash {
        bail!("CSV source changed during conversion");
    }
    if measured
        .waveform
        .time_ms
        .first()
        .is_none_or(|time| time.abs() > 1e-9)
    {
        bail!("CSV IR must start at time zero; the converter does not shift timing");
    }
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(
            &mut cursor,
            hound::WavSpec {
                channels: 1,
                sample_rate: request.sample_rate_hz,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )?;
        for sample in &measured.waveform.amplitude {
            let converted = *sample as f32;
            if !converted.is_finite() || (*sample != 0.0 && converted == 0.0) {
                bail!("CSV IR amplitude exceeds finite WAV representation");
            }
            writer.write_sample(converted)?;
        }
        writer.finalize()?;
    }
    let wav = cursor.into_inner();
    let wav_hash = super::sha256_bytes_hex(&wav);
    let declaration = serde_json::json!({"version":"roomeq.csv-ir-handoff/v1", "source_csv_sha256":source_hash,
        "output_wav": request.output_wav, "file_sha256":wav_hash, "sample_rate_hz":request.sample_rate_hz,
        "sample_units":request.sample_units, "level_reference_id":request.level_reference_id,
        "settings":{"method":super::ir::IR_ANALYSIS_METHOD,"calibration_id":request.calibration_id,
            "timing_reference_id":request.timing_reference_id.unwrap_or_else(|| "unknown".into()),"magnitude_offset_db":request.magnitude_offset_db},
        "valid_band_hz":request.valid_band_hz,
        "scope":"Calibration and level reference are operator declarations; conversion does not establish physical calibration."});
    let json = serde_json::to_vec_pretty(&declaration)?;
    if handoff.exists() && std::fs::read(&handoff)? != json {
        bail!("Handoff already exists with different contents: {handoff:?}");
    }
    publish(&output, &wav)?;
    publish(&handoff, &json)?;
    Ok(handoff)
}
