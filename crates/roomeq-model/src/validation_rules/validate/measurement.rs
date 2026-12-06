
use super::super::helpers::collect_sources;
use crate::MeasurementSource;
use crate::config::RoomConfig;
use std::path::PathBuf;

pub(super) fn measurement_paths(source: &MeasurementSource) -> Vec<PathBuf> {
    match source {
        MeasurementSource::Single(single) => {
            measurement_path(&single.measurement).into_iter().collect()
        }
        MeasurementSource::Multiple(multiple) => multiple
            .measurements
            .iter()
            .filter_map(measurement_path)
            .collect(),
        MeasurementSource::InMemory(_) | MeasurementSource::InMemoryMultiple(_) => Vec::new(),
    }
}

pub(super) fn measurement_path(measurement: &crate::MeasurementRef) -> Option<PathBuf> {
    match measurement {
        crate::MeasurementRef::Loaded { .. } => None,
        crate::MeasurementRef::Path(path) | crate::MeasurementRef::Named { path, .. } => {
            Some(path.clone())
        }
        crate::MeasurementRef::Inline(inline)
            if inline.frequencies.is_empty() || inline.magnitude_db.is_empty() =>
        {
            inline
                .csv_path
                .as_deref()
                .filter(|path| !path.trim().is_empty())
                .map(PathBuf::from)
        }
        crate::MeasurementRef::Inline(_) => None,
    }
}

pub(super) fn acoustic_inputs_require_loading(config: &RoomConfig) -> bool {
    config.speakers.values().any(|speaker| {
        collect_sources(speaker)
            .into_iter()
            .any(source_requires_acoustic_loading)
    })
}

pub(super) fn source_requires_acoustic_loading(source: &MeasurementSource) -> bool {
    match source {
        MeasurementSource::Single(single) => measurement_path(&single.measurement).is_some(),
        MeasurementSource::Multiple(multiple) => multiple
            .measurements
            .iter()
            .any(|measurement| measurement_path(measurement).is_some()),
        MeasurementSource::InMemory(_) | MeasurementSource::InMemoryMultiple(_) => false,
    }
}
