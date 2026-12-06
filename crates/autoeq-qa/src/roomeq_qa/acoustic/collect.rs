
use super::helpers::add_config_path;
use super::helpers::capture_artifact_role_name;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

pub(super) fn collect_measurement_reference_paths(
    reference: &roomeq_model::MeasurementRef,
    config_dir: &Path,
    variant: &str,
    paths: &mut Vec<(String, PathBuf)>,
) {
    use roomeq_model::MeasurementRef;

    match reference.original() {
        MeasurementRef::Loaded { .. } => unreachable!("original removes loaded snapshots"),
        MeasurementRef::Path(path) | MeasurementRef::Named { path, .. } => {
            paths.push((format!("{variant}_training_measurement"), path.clone()));
        }
        MeasurementRef::Inline(inline) => {
            if let Some(path) = &inline.csv_path {
                add_config_path(
                    paths,
                    format!("{variant}_inline_measurement_csv"),
                    path,
                    config_dir,
                );
            }
            if let Some(path) = &inline.wav_path {
                add_config_path(
                    paths,
                    format!("{variant}_inline_measurement_wav"),
                    path,
                    config_dir,
                );
            }
        }
    }
}

pub(super) fn collect_capture_handoff_paths(
    config: &roomeq_model::RoomConfig,
    config_path: &Path,
    variant: &str,
    paths: &mut Vec<(String, PathBuf)>,
) -> Result<()> {
    let Some(marker) = config
        .recording_config
        .as_ref()
        .and_then(|recording| recording.capture_handoff_file.as_deref())
    else {
        return Ok(());
    };
    let config_dir = config_path.parent().unwrap_or(Path::new("."));
    let handoff_path = config_dir.join(marker);
    paths.push((format!("{variant}_capture_handoff"), handoff_path.clone()));
    let handoff: autoeq_core::capture_handoff::CaptureHandoff =
        serde_json::from_slice(&std::fs::read(&handoff_path).with_context(|| {
            format!(
                "failed to read declared capture handoff {}",
                handoff_path.display()
            )
        })?)
        .with_context(|| format!("failed to parse capture handoff {}", handoff_path.display()))?;
    handoff.validate().map_err(anyhow::Error::msg)?;
    for artifact in handoff.artifacts {
        paths.push((
            format!(
                "{variant}_capture_artifact:{}",
                capture_artifact_role_name(artifact.role)
            ),
            config_dir.join(artifact.file),
        ));
    }
    Ok(())
}

pub(super) fn collect_room_config_file_references(
    config: &roomeq_model::RoomConfig,
    config_path: &Path,
    variant: &str,
    paths: &mut Vec<(String, PathBuf)>,
) -> Result<()> {
    use roomeq_model::TargetCurveConfig;

    let config_dir = config_path.parent().unwrap_or(Path::new("."));
    for speaker in config.speakers.values() {
        for source in roomeq_model::validation_rules::collect_sources(speaker) {
            match source {
                roomeq_model::MeasurementSource::Single(single) => {
                    collect_measurement_reference_paths(
                        &single.measurement,
                        config_dir,
                        variant,
                        paths,
                    );
                }
                roomeq_model::MeasurementSource::Multiple(multiple) => {
                    for reference in &multiple.measurements {
                        collect_measurement_reference_paths(reference, config_dir, variant, paths);
                    }
                }
                roomeq_model::MeasurementSource::InMemory(_)
                | roomeq_model::MeasurementSource::InMemoryMultiple(_) => {}
            }
        }
    }
    if let Some(TargetCurveConfig::Path(path)) = &config.target_curve {
        paths.push((format!("{variant}_target_curve"), path.clone()));
    }
    if let Some(path) = config
        .optimizer
        .target_response
        .as_ref()
        .and_then(|target| target.curve_path.as_ref())
    {
        paths.push((format!("{variant}_target_response_curve"), path.clone()));
    }
    for reference in config.provenance.measurements.values() {
        if let Some(path) = &reference.sidecar_path {
            paths.push((format!("{variant}_measurement_provenance"), path.clone()));
        }
    }
    if let Some(recording) = &config.recording_config {
        for path in recording
            .mic_calibration_path
            .iter()
            .chain(recording.mic_calibration_paths.iter().flatten().flatten())
            .chain(recording.mic_phase_calibration_path.iter())
            .chain(
                recording
                    .mic_phase_calibration_paths
                    .iter()
                    .flatten()
                    .flatten(),
            )
            .chain(recording.probe_wav_relative.iter())
            .chain(recording.bass_anchor_wav_relative.iter())
        {
            add_config_path(
                paths,
                format!("{variant}_recording_resource"),
                path,
                config_dir,
            );
        }
    }
    for source in config.measured_impulse_responses.values() {
        paths.push((
            format!("{variant}_measured_impulse_response"),
            source.path.clone(),
        ));
    }
    if let Some(ctc) = &config.ctc {
        if let Some(path) = &ctc.reference_sweep {
            paths.push((format!("{variant}_ctc_reference_sweep"), path.clone()));
        }
        if let Some(hrtf) = &ctc.hrtf {
            paths.push((format!("{variant}_ctc_hrtf"), hrtf.hrtf_file.clone()));
        }
        if let Some(measurements) = &ctc.measurements {
            for measurement in &measurements.files {
                for path in [
                    measurement.ir.as_ref(),
                    measurement.raw_sweep.as_ref(),
                    measurement.loopback.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    paths.push((format!("{variant}_ctc_measurement"), path.clone()));
                }
            }
        }
    }
    collect_capture_handoff_paths(config, config_path, variant, paths)
}
