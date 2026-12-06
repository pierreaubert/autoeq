
use super::consts::PROVENANCE_SCHEMA;
use super::consts::PROVENANCE_SCHEMA_VERSION;
use super::error::ProvenanceError;
use super::measurement_provenance::MeasurementProvenance;
use super::helpers::hash_bytes;
use super::helpers::is_sensitive_key;
use super::helpers::sidecar_path;
use super::schema::schema_name;
use super::types::LedgerEntry;
use super::types::MeasurementOrigin;
use super::types::OperationContext;
use super::types::RedactionProfile;
use super::types::SourceArtifact;
use super::types::ValidationMode;
use super::validation_report::ValidationReport;
use crate::Curve;
/// How the underlying acoustic data was captured.
///
/// Reuses core contract K1 [`autoeq_core::evidence::CaptureKind`] verbatim:
/// stationary IR (full impulse-response timing), spatial magnitude (no
/// stationary timing reference), direct sound, or unknown. Unknown is the
/// default and means no temporal/coherent claim may be derived. Shared
/// (not duplicated) per the G2 mapping record in
/// `reviews/plan-20260921.md` §4; the serialized form is unchanged.
pub use autoeq_core::evidence::CaptureKind;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasurementRecord {
    pub id: String,
    pub curve: Curve,
    pub provenance: MeasurementProvenance,
}

impl MeasurementRecord {
    pub fn legacy(curve: Curve) -> Result<Self, ProvenanceError> {
        let provenance = MeasurementProvenance::legacy(&curve)?;
        let id = format!("legacy:{}", provenance.content_hash);
        Ok(Self {
            id,
            curve,
            provenance,
        })
    }

    /// Wrap a locally acquired curve while retaining an integrity reference to
    /// the original artifact. The path is retained only in the private profile.
    pub fn from_source_path(
        curve: Curve,
        origin: MeasurementOrigin,
        path: &Path,
    ) -> Result<Self, ProvenanceError> {
        let mut record = Self::legacy(curve)?;
        record.id = format!("{:?}:{}", origin, record.provenance.content_hash).to_lowercase();
        record.provenance.origin = origin;
        let source = fs::read(path)?;
        record.provenance.source_artifacts.push(SourceArtifact {
            content_hash: Some(hash_bytes(&source)),
            media_type: path
                .extension()
                .and_then(|extension| extension.to_str())
                .map(|extension| format!("application/{extension}")),
            byte_length: Some(source.len() as u64),
            uri: Some(path.to_string_lossy().into_owned()),
        });
        Ok(record)
    }

    /// Wrap a curve acquired from an API. The response URL is evidence rather
    /// than a guarantee of availability; validation never fetches it.
    pub fn from_api(curve: Curve, uri: impl Into<String>) -> Result<Self, ProvenanceError> {
        let mut record = Self::legacy(curve)?;
        record.id = format!("api:{}", record.provenance.content_hash);
        record.provenance.origin = MeasurementOrigin::Api;
        record.provenance.source_artifacts.push(SourceArtifact {
            uri: Some(uri.into()),
            media_type: Some("application/json".into()),
            ..Default::default()
        });
        Ok(record)
    }

    /// Return a derived record and append an immutable transformation entry
    /// linking its new curve hash to the prior content hash.
    pub fn transformed(
        &self,
        curve: Curve,
        operation: impl Into<String>,
        parameters: BTreeMap<String, Value>,
        lossy: bool,
    ) -> Result<Self, ProvenanceError> {
        self.transformed_with_context(curve, operation, parameters, lossy, None)
    }

    /// Like [`Self::transformed`], while recording execution identity for a
    /// platform-sensitive or externally configured material operation.
    pub fn transformed_with_context(
        &self,
        curve: Curve,
        operation: impl Into<String>,
        parameters: BTreeMap<String, Value>,
        lossy: bool,
        context: Option<OperationContext>,
    ) -> Result<Self, ProvenanceError> {
        let mut record = self.clone();
        record.curve = curve;
        record.provenance.origin = MeasurementOrigin::Derived;
        record.append_operation_with_context(operation, parameters, lossy, context)?;
        Ok(record)
    }

    pub fn validate(&self, mode: ValidationMode) -> ValidationReport {
        if matches!(mode, ValidationMode::Off) {
            return ValidationReport::default();
        }
        let mut report = ValidationReport::default();
        if self.provenance.schema != PROVENANCE_SCHEMA {
            report.errors.push(format!(
                "unsupported provenance schema {}",
                self.provenance.schema
            ));
        }
        if self.provenance.schema_version != PROVENANCE_SCHEMA_VERSION {
            report.errors.push(format!(
                "unsupported provenance schema version {}",
                self.provenance.schema_version
            ));
        }
        match self.curve.content_hash() {
            Ok(hash) if hash == self.provenance.content_hash => {}
            Ok(_) => report
                .errors
                .push("curve content hash does not match provenance".into()),
            Err(error) => report.errors.push(format!("invalid curve: {error}")),
        }
        if self.id.is_empty() {
            report.errors.push("measurement record id is empty".into());
        }
        if let Some(rig) = &self.provenance.measurement_rig
            && let Err(error) = rig.validate()
        {
            report.errors.push(error.to_string());
        }
        if self.provenance.source_artifacts.is_empty() {
            report
                .warnings
                .push("measurement has no source artifact evidence".into());
        }
        if self.provenance.capture_kind == CaptureKind::Unknown {
            report
                .warnings
                .push("measurement capture kind is unknown".into());
        }
        if self.provenance.evidence.is_fully_unknown() {
            report
                .warnings
                .push("measurement evidence is unknown".into());
        }
        if self.provenance.calibration_applied && self.provenance.calibration_id.is_none() {
            report.errors.push(
                "measurement claims applied calibration without a calibration identity".into(),
            );
        }
        if matches!(mode, ValidationMode::Strict)
            && self.provenance.origin == MeasurementOrigin::Legacy
        {
            report
                .errors
                .push("strict mode does not accept legacy/unknown provenance".into());
        }
        report
    }

    pub fn append_operation(
        &mut self,
        operation: impl Into<String>,
        parameters: BTreeMap<String, Value>,
        lossy: bool,
    ) -> Result<(), ProvenanceError> {
        self.append_operation_with_context(operation, parameters, lossy, None)
    }

    /// Append an immutable operation with optional execution evidence.
    pub fn append_operation_with_context(
        &mut self,
        operation: impl Into<String>,
        parameters: BTreeMap<String, Value>,
        lossy: bool,
        context: Option<OperationContext>,
    ) -> Result<(), ProvenanceError> {
        let output_hash = self.curve.content_hash().map_err(ProvenanceError::Curve)?;
        let input_hashes = self
            .provenance
            .ledger
            .last()
            .map(|entry| vec![entry.output_hash.clone()])
            .unwrap_or_else(|| vec![self.provenance.content_hash.clone()]);
        let context = context.unwrap_or_default();
        self.provenance.ledger.push(LedgerEntry {
            operation: operation.into(),
            version: 1,
            parameters,
            input_hashes,
            output_hash: output_hash.clone(),
            lossy,
            executed_at: context.executed_at,
            tool: context.tool,
            determinism: context.determinism,
        });
        self.provenance.content_hash = output_hash;
        Ok(())
    }

    pub fn redacted(&self, profile: RedactionProfile) -> Self {
        let mut record = self.clone();
        if !matches!(profile, RedactionProfile::Private) {
            for artifact in &mut record.provenance.source_artifacts {
                artifact.uri = None;
            }
            record
                .provenance
                .extensions
                .retain(|key, _| !is_sensitive_key(key));
        }
        if matches!(profile, RedactionProfile::Anonymous) {
            record.id = format!("anonymous:{}", record.provenance.content_hash);
            record.provenance.source_artifacts.clear();
        }
        record
    }
}

pub fn write_sidecar(
    data_path: &Path,
    record: &MeasurementRecord,
) -> Result<PathBuf, ProvenanceError> {
    let path = sidecar_path(data_path);
    fs::write(&path, serde_json::to_vec_pretty(record)?)?;
    Ok(path)
}

/// Deterministically upgrade a parsed sidecar. Version zero existed only in
/// early migration fixtures and omitted the schema name; preserving this small
/// upgrader makes old fixtures and third-party writers interoperable without
/// making every consumer understand multiple shapes.
pub fn migrate_sidecar(
    mut record: MeasurementRecord,
) -> Result<MeasurementRecord, ProvenanceError> {
    match record.provenance.schema_version {
        0 => {
            record.provenance.schema = schema_name();
            record.provenance.schema_version = PROVENANCE_SCHEMA_VERSION;
        }
        PROVENANCE_SCHEMA_VERSION => {}
        version => return Err(ProvenanceError::UnsupportedSchemaVersion(version)),
    }
    Ok(record)
}
