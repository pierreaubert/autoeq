use super::consts::GD_QA_SYNTHETIC_COHERENCE;
use super::consts::set_gd_adaptive_fixture_phase;
use super::group_delay_qa_profile::GroupDelayQaProfile;
use super::helpers::gd_trusted_measurement_paths;
use super::helpers::source_base_measurement_path;
use anyhow::{Result, anyhow};
use roomeq_model::{
    MeasurementMultiple, MeasurementRef, MeasurementSingle, MeasurementSource, RoomConfig,
    SpeakerConfig,
};
use roomeq_workflow::load_measurement;
use std::collections::HashMap;
use std::path::Path;

/// For multi-measurement tests, swap single CSV paths to MeasurementMultiple
/// with all 3 listening positions (lp0, lp1, lp2).
pub(super) fn enable_multi_measurement_paths(
    config: &mut RoomConfig,
    fem_dir: &Path,
    fem_subdir: &str,
) {
    let data_dir = fem_dir.join(fem_subdir);
    let mut new_speakers = HashMap::new();

    for key in config.speakers.keys() {
        // e.g. key="left" -> files: left_lp0.csv, left_lp1.csv, left_lp2.csv
        let mut measurements = Vec::new();
        for lp in 0..3 {
            let filename = format!("{}_lp{}.csv", key, lp);
            let path = data_dir.join(&filename);
            if path.exists() {
                measurements.push(MeasurementRef::Path(path));
            }
        }

        let source = if measurements.len() > 1 {
            MeasurementSource::Multiple(MeasurementMultiple {
                measurements,
                speaker_name: None,
                provenance: Default::default(),
                estimated_position: None,
            })
        } else if measurements.len() == 1 {
            MeasurementSource::Single(MeasurementSingle {
                measurement: measurements.remove(0),
                speaker_name: None,
                provenance: Default::default(),
            })
        } else {
            // Keep original if no lp files found
            continue;
        };

        new_speakers.insert(key.clone(), SpeakerConfig::Single(source));
    }

    for (key, speaker) in new_speakers {
        config.speakers.insert(key, speaker);
    }
}

pub(super) fn enable_multisub_multi_seat_paths(
    config: &mut RoomConfig,
    fem_dir: &Path,
    fem_subdir: &str,
) {
    let data_dir = fem_dir.join(fem_subdir);

    for speaker in config.speakers.values_mut() {
        let SpeakerConfig::MultiSub(group) = speaker else {
            continue;
        };

        for (sub_idx, source) in group.subwoofers.iter_mut().enumerate() {
            if matches!(
                source,
                MeasurementSource::Multiple(multiple) if multiple.measurements.len() > 1
            ) {
                continue;
            }

            let base_path = source_base_measurement_path(source)
                .unwrap_or_else(|| data_dir.join(format!("sub{}_lp0.csv", sub_idx + 1)));
            let Some(file_name) = base_path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            let extension = base_path
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or("csv");
            let stem = base_path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or(file_name);
            let prefix = stem.rfind("_lp").map(|idx| &stem[..idx]).unwrap_or(stem);

            let mut measurements = Vec::new();
            for lp in 0..4 {
                let candidate =
                    base_path.with_file_name(format!("{}_lp{}.{}", prefix, lp, extension));
                if candidate.exists() {
                    measurements.push(MeasurementRef::Path(candidate));
                }
            }

            if measurements.len() > 1 {
                *source = MeasurementSource::Multiple(MeasurementMultiple {
                    measurements,
                    speaker_name: None,
                    provenance: Default::default(),
                    estimated_position: None,
                });
            }
        }
    }
}

pub(super) fn enable_gd_trusted_measurements(
    config: &mut RoomConfig,
    fem_dir: &Path,
    fem_subdir: &str,
    multi_position: bool,
    profile: Option<GroupDelayQaProfile>,
) -> Result<()> {
    enable_gd_measurements(
        config,
        fem_dir,
        fem_subdir,
        multi_position,
        profile,
        Some(GD_QA_SYNTHETIC_COHERENCE),
    )
}

pub(super) fn enable_gd_missing_coherence_measurements(
    config: &mut RoomConfig,
    fem_dir: &Path,
    fem_subdir: &str,
) -> Result<()> {
    enable_gd_measurements(
        config,
        fem_dir,
        fem_subdir,
        false,
        Some(GroupDelayQaProfile::MissingCoherenceDelayOnly),
        None,
    )
}

fn enable_gd_measurements(
    config: &mut RoomConfig,
    fem_dir: &Path,
    fem_subdir: &str,
    multi_position: bool,
    profile: Option<GroupDelayQaProfile>,
    coherence: Option<f64>,
) -> Result<()> {
    let data_dir = fem_dir.join(fem_subdir);
    let speaker_keys: Vec<String> = config.speakers.keys().cloned().collect();
    let adaptive_ap_key = if profile == Some(GroupDelayQaProfile::AdaptiveAllPass) {
        let mut keys = speaker_keys.clone();
        keys.sort();
        keys.get(1).cloned()
    } else {
        None
    };
    let mut new_speakers = HashMap::new();

    for key in speaker_keys {
        let mut curves = Vec::new();
        for (sweep_idx, path) in
            gd_trusted_measurement_paths(config, &key, &data_dir, multi_position)
                .into_iter()
                .enumerate()
        {
            if !path.exists() {
                continue;
            }

            let mut curve = load_measurement(&MeasurementRef::Path(path.clone()))
                .map_err(|e| anyhow!("failed to load {}: {}", path.display(), e))?;
            // These cases isolate temporal correction. Keep the measured phase
            // and frequency grid but flatten magnitude so FIR/all-pass
            // acceptance is not dominated by an unrelated, deliberately
            // under-budget spectral inversion.
            if !curve.spl.is_empty() {
                let mean = curve.spl.iter().sum::<f64>() / curve.spl.len() as f64;
                curve.spl.fill(mean);
            }
            curve.coherence =
                coherence.map(|value| ndarray::Array1::from_elem(curve.freq.len(), value));
            if adaptive_ap_key.as_deref() == Some(key.as_str()) {
                set_gd_adaptive_fixture_phase(&mut curve, 2.0 + sweep_idx as f64 * 0.02, true);
            } else if adaptive_ap_key.is_some() {
                set_gd_adaptive_fixture_phase(&mut curve, 2.0 + sweep_idx as f64 * 0.02, false);
            }
            curves.push(curve);
        }

        let source = match curves.len() {
            0 => continue,
            1 => MeasurementSource::InMemory(curves.remove(0)),
            _ => MeasurementSource::InMemoryMultiple(curves),
        };
        new_speakers.insert(key, SpeakerConfig::Single(source));
    }

    if new_speakers.is_empty() {
        return Err(anyhow!(
            "no GD trusted measurement files found in {}",
            data_dir.display()
        ));
    }

    for (key, speaker) in new_speakers {
        config.speakers.insert(key, speaker);
    }

    Ok(())
}

pub(super) fn prepare_option_measurement_paths(
    config: &mut RoomConfig,
    fem_dir: &Path,
    fem_subdir: &str,
    needs_multi_measurement: bool,
    needs_gd_trusted_measurements: bool,
    needs_multisub_multi_seat: bool,
    gd_profile: Option<GroupDelayQaProfile>,
) -> Result<()> {
    if needs_multisub_multi_seat {
        enable_multisub_multi_seat_paths(config, fem_dir, fem_subdir);
    }
    if gd_profile == Some(GroupDelayQaProfile::MissingCoherenceDelayOnly) {
        enable_gd_missing_coherence_measurements(config, fem_dir, fem_subdir)?;
    } else if needs_gd_trusted_measurements {
        enable_gd_trusted_measurements(
            config,
            fem_dir,
            fem_subdir,
            needs_multi_measurement,
            gd_profile,
        )?;
    } else if needs_multi_measurement {
        enable_multi_measurement_paths(config, fem_dir, fem_subdir);
    }
    Ok(())
}
