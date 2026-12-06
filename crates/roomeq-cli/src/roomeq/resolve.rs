
use super::helpers::destination_is_within;
use super::helpers::normalize_destination_file;
use super::helpers::paths_alias;
use super::helpers::source_kind;
use super::types::SeatSource;
use anyhow::Result;
use roomeq_model::{MeasurementRef, MeasurementSource, SpeakerConfig};
use roomeq_workflow::{
    ExportFormat,
    output_bundle::{self as bundle},
};
use std::path::PathBuf;

pub(super) fn resolve_optimization_destinations(
    output_path: &std::path::Path,
    export_format: Option<ExportFormat>,
    export_path: Option<&std::path::Path>,
) -> Result<(PathBuf, Option<PathBuf>)> {
    let output_path = normalize_destination_file(output_path)?;
    let export_path = export_format
        .map(|format| {
            let requested = export_path
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| format.default_export_path(&output_path));
            resolve_external_destination(&output_path, &requested)
        })
        .transpose()?;
    Ok((output_path, export_path))
}

pub(super) fn resolve_external_destination(
    native_path: &std::path::Path,
    requested: &std::path::Path,
) -> Result<PathBuf> {
    let destination = normalize_destination_file(requested)?;
    anyhow::ensure!(
        !paths_alias(&destination, native_path),
        "external export path must differ from the native output path"
    );
    let assets_dir = bundle::assets_dir_for(native_path);
    let assets_dir = std::fs::canonicalize(&assets_dir).unwrap_or(assets_dir);
    anyhow::ensure!(
        !destination_is_within(&destination, &assets_dir),
        "external export path cannot be inside the native bundle assets directory"
    );
    Ok(destination)
}

/// Resolve every source x seat slot of one speaker without touching disk.
pub(super) fn resolve_seat_sources(speaker_name: &str, config: &SpeakerConfig) -> Vec<SeatSource> {
    fn describe_source(
        speaker: &str,
        seat_base: String,
        source: &MeasurementSource,
        out: &mut Vec<SeatSource>,
    ) {
        match source {
            MeasurementSource::Single(single) => {
                let named = single.measurement.name();
                let seat = named.unwrap_or(&seat_base).to_string();
                out.push(SeatSource {
                    speaker: speaker.to_string(),
                    seat,
                    kind: source_kind(&single.measurement),
                    path: single.measurement.path().cloned(),
                    reference: Some(single.measurement.clone()),
                    named: named.is_some(),
                });
            }
            MeasurementSource::Multiple(multiple) => {
                for (index, measurement) in multiple.measurements.iter().enumerate() {
                    let name = measurement.name();
                    let seat = name
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("{seat_base} {}", index + 1));
                    out.push(SeatSource {
                        speaker: speaker.to_string(),
                        seat,
                        kind: source_kind(measurement),
                        path: measurement.path().cloned(),
                        reference: Some(measurement.clone()),
                        named: name.is_some(),
                    });
                }
            }
            MeasurementSource::InMemory(_) => out.push(SeatSource {
                speaker: speaker.to_string(),
                seat: seat_base,
                kind: "in-memory",
                path: None,
                reference: None,
                named: false,
            }),
            MeasurementSource::InMemoryMultiple(curves) => {
                for (index, _) in curves.iter().enumerate() {
                    out.push(SeatSource {
                        speaker: speaker.to_string(),
                        seat: format!("{seat_base} {}", index + 1),
                        kind: "in-memory",
                        path: None,
                        reference: None,
                        named: false,
                    });
                }
            }
        }
    }

    let mut out = Vec::new();
    match config {
        SpeakerConfig::Single(source) => {
            describe_source(speaker_name, "main".to_string(), source, &mut out);
        }
        SpeakerConfig::Group(group) => {
            for (index, source) in group.measurements.iter().enumerate() {
                describe_source(
                    speaker_name,
                    format!("member {}", index + 1),
                    source,
                    &mut out,
                );
            }
        }
        SpeakerConfig::Topology(topology) => {
            for (index, driver) in topology.drivers.iter().enumerate() {
                describe_source(
                    speaker_name,
                    format!("driver {}", index + 1),
                    &driver.measurement,
                    &mut out,
                );
            }
        }
        SpeakerConfig::MultiSub(multisub) => {
            // Qualify named seats with their subwoofer: bare seat names
            // repeat across subs by design (each sub measures the same
            // seats), so unqualified names would false-positive the
            // duplicate check on correct configs and hide a swapped order.
            // Cross-sub order itself is checked by
            // `multisub_seat_order_mismatch`.
            for (index, source) in multisub.subwoofers.iter().enumerate() {
                let before = out.len();
                describe_source(speaker_name, format!("sub {}", index + 1), source, &mut out);
                for entry in &mut out[before..] {
                    if entry.named {
                        entry.seat = format!("sub {} / {}", index + 1, entry.seat);
                    }
                }
            }
        }
        SpeakerConfig::Dba(dba) => {
            for (index, source) in dba.front.iter().enumerate() {
                describe_source(
                    speaker_name,
                    format!("front {}", index + 1),
                    source,
                    &mut out,
                );
            }
            for (index, source) in dba.rear.iter().enumerate() {
                describe_source(
                    speaker_name,
                    format!("rear {}", index + 1),
                    source,
                    &mut out,
                );
            }
        }
        SpeakerConfig::Cardioid(cardioid) => {
            describe_source(speaker_name, "front".to_string(), &cardioid.front, &mut out);
            describe_source(speaker_name, "rear".to_string(), &cardioid.rear, &mut out);
        }
        SpeakerConfig::SupportingSource(group) => {
            describe_source(
                speaker_name,
                "primary".to_string(),
                &group.primary,
                &mut out,
            );
            describe_source(
                speaker_name,
                "support".to_string(),
                &group.support,
                &mut out,
            );
        }
    }
    out
}

/// Resolve a file-backed reference against the config directory when the raw
/// path does not exist (configs usually store paths relative to the config).
pub(super) fn resolve_reference_path(
    reference: &MeasurementRef,
    config_dir: &std::path::Path,
) -> Option<PathBuf> {
    let raw = reference.path()?;
    if raw.exists() {
        return Some(raw.clone());
    }
    let joined = config_dir.join(raw);
    if joined.exists() {
        return Some(joined);
    }
    None
}
