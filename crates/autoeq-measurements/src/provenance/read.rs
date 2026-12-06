
use super::consts::MAX_SIDECAR_BYTES;
use super::error::ProvenanceError;
use super::measurement_record::MeasurementRecord;
use super::measurement_record::migrate_sidecar;
use super::helpers::sidecar_path;
use std::{fs, path::Path};

pub fn read_sidecar(data_path: &Path) -> Result<MeasurementRecord, ProvenanceError> {
    read_sidecar_file(&sidecar_path(data_path))
}

/// Read a provenance document from its explicit sidecar path.
pub fn read_sidecar_file(path: &Path) -> Result<MeasurementRecord, ProvenanceError> {
    let metadata = fs::metadata(path)?;
    if metadata.len() > MAX_SIDECAR_BYTES {
        return Err(ProvenanceError::SidecarTooLarge);
    }
    migrate_sidecar(serde_json::from_slice(&fs::read(path)?)?)
}
