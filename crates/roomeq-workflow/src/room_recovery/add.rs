
use super::helpers::configured_measurement_curve_sha256;
use super::sha256::sha256_bytes;
use super::sha256::sha256_file;
use autoeq_core::{MeasurementRef, MeasurementSource};
use roomeq_model::{RoomConfig, SpeakerConfig, TargetCurveConfig};
use std::collections::BTreeMap;
use std::path::Path;

pub(super) fn config_and_input_identity(
    config: &RoomConfig,
    reject_preloaded: bool,
) -> Result<(String, BTreeMap<String, String>, String), String> {
    // Workflow input snapshots wrap the declared source reference with a
    // parsed response. Hash the exact loaded curve as well as the original
    // declaration so Path -> Loaded remains stable without trusting a caller's
    // preloaded numerical response.
    let measurement_curve_sha256 = configured_measurement_curve_sha256(config, reject_preloaded)?;
    let mut identity_config = config.clone();
    if let Some(SpeakerConfig::Single(MeasurementSource::Single(single))) =
        identity_config.speakers.values_mut().next()
    {
        single.measurement = single.measurement.original().clone();
    }
    let config_value = serde_json::to_value(&identity_config)
        .map_err(|error| format!("cannot serialize exact RoomEQ config identity: {error}"))?;
    let config_bytes = serde_json::to_vec(&config_value)
        .map_err(|error| format!("cannot encode exact RoomEQ config identity: {error}"))?;
    let config_sha256 = sha256_bytes(&config_bytes);
    let mut inputs = BTreeMap::new();
    let speaker = identity_config
        .speakers
        .values()
        .next()
        .ok_or("RoomEQ exact recovery requires one configured speaker")?;
    let SpeakerConfig::Single(MeasurementSource::Single(single)) = speaker else {
        return Err("RoomEQ exact recovery requires one serializable single measurement".into());
    };
    add_measurement_reference_files(&single.measurement, &mut inputs)?;
    if let MeasurementRef::Inline(inline) = single.measurement.original() {
        if let Some(path) = &inline.csv_path {
            add_file(Path::new(path), &mut inputs)?;
        }
        if let Some(path) = &inline.wav_path {
            add_file(Path::new(path), &mut inputs)?;
        }
    }
    if let Some(TargetCurveConfig::Path(path)) = &config.target_curve {
        add_file(Path::new(path), &mut inputs)?;
    }
    for source in config.measured_impulse_responses.values() {
        add_file(&source.path, &mut inputs)?;
    }
    if let Some(recording) = &config.recording_config {
        if let Some(path) = &recording.mic_calibration_path {
            add_file(Path::new(path), &mut inputs)?;
        }
        for path in recording.mic_calibration_paths.iter().flatten().flatten() {
            add_file(Path::new(path), &mut inputs)?;
        }
    }
    Ok((config_sha256, inputs, measurement_curve_sha256))
}

pub(super) fn add_measurement_reference_files(
    measurement: &MeasurementRef,
    inputs: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    if let Some(path) = measurement.path() {
        add_file(path, inputs)?;
    }
    Ok(())
}

pub(super) fn add_file(path: &Path, inputs: &mut BTreeMap<String, String>) -> Result<(), String> {
    let name = path.to_string_lossy().into_owned();
    if !inputs.contains_key(&name) {
        inputs.insert(name.clone(), sha256_file(path)?);
    }
    Ok(())
}
