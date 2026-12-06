
use super::super::{CaptureEntry, probe_capture_wav};
use super::artifact::artifact;
use super::artifact::current;
use super::helpers::legacy_repeat;
use super::helpers::write_atomic;
use super::take::Take;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct Session {
    pub(super) version: String,
    pub(super) baseline_graph: String,
    #[serde(default)]
    pub(super) baseline: Option<Baseline>,
    pub(super) active_revision: usize,
    pub(super) revisions: Vec<Revision>,
    #[serde(default)]
    pub(super) failed_attempts: Vec<FailedAttempt>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct FailedAttempt {
    pub(super) action: String,
    pub(super) input: Option<String>,
    pub(super) reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct BaselineSetup {
    pub(super) baseline_graph: String,
    pub(super) stimulus_hash: String,
    pub(super) calibration_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) rig_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) level_reference_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) operator_id: Option<String>,
    pub(super) sample_rate_hz: u32,
    pub(super) source_ids: Vec<String>,
    pub(super) seat_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) calibration: Option<Artifact>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) rig: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub(super) struct BaselineImport {
    pub(super) version: String,
    pub(super) setup: BaselineSetup,
    pub(super) captures: Vec<BaselineInput>,
}

#[derive(Debug, Deserialize)]
pub(super) struct BaselineInput {
    pub(super) source: String,
    pub(super) seat: String,
    #[serde(default = "legacy_repeat")]
    pub(super) repeat_id: String,
    pub(super) path: PathBuf,
    pub(super) file_sha256: String,
    pub(super) settings: super::super::ir::IrAnalysisSettings,
    pub(super) valid_band_hz: [f64; 2],
    pub(super) synthetic: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct Baseline {
    pub(super) setup: BaselineSetup,
    pub(super) takes: Vec<BaselineTake>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct BaselineTake {
    pub(super) source: String,
    pub(super) seat: String,
    pub(super) repeat_id: String,
    pub(super) artifact: Artifact,
    pub(super) settings: super::super::ir::IrAnalysisSettings,
    pub(super) valid_band_hz: [f64; 2],
    pub(super) synthetic: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct Revision {
    pub(super) plan: Artifact,
    pub(super) graph: Artifact,
    pub(super) resources: Vec<Artifact>,
    pub(super) candidate_graph: String,
    pub(super) sources: Vec<String>,
    pub(super) seats: Vec<String>,
    pub(super) takes: Vec<Take>,
    pub(super) reports: Vec<Report>,
    #[serde(default)]
    pub(super) deployments: Vec<Deployment>,
    #[serde(default)]
    pub(super) field_protocols: Vec<Artifact>,
    #[serde(default)]
    pub(super) field_reports: Vec<FieldReport>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct FieldReport {
    pub(super) artifact: Artifact,
    pub(super) dependencies: Vec<Artifact>,
    pub(super) protocol_index: usize,
    pub(super) deployment_index: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub(super) struct DeploymentInput {
    pub(super) graph_id: String,
    pub(super) endpoint: String,
    pub(super) sample_rate_hz: u32,
    pub(super) output_assignments: serde_json::Value,
    pub(super) evidence: DeploymentEvidenceInput,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum DeploymentEvidenceInput {
    OperatorDeclared,
    Readback {
        path: PathBuf,
        file_sha256: String,
    },
    OperatorObserved {
        operator_id: String,
        path: PathBuf,
        file_sha256: String,
    },
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Deployment {
    pub(super) graph_id: String,
    pub(super) endpoint: String,
    pub(super) sample_rate_hz: u32,
    pub(super) output_assignments: serde_json::Value,
    pub(super) evidence_kind: String,
    pub(super) readback: Option<Artifact>,
    #[serde(default)]
    pub(super) operator_id: Option<String>,
    #[serde(default)]
    pub(super) observed_output_dbfs: Option<f64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct Report {
    pub(super) artifact: Artifact,
    pub(super) dependencies: Vec<Artifact>,
    pub(super) captures: Vec<CaptureEntry>,
    #[serde(default)]
    pub(super) deployment_index: Option<usize>,
    #[serde(default)]
    pub(super) baseline_repeats: Vec<SelectedBaseline>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct SelectedBaseline {
    pub(super) source: String,
    pub(super) seat: String,
    pub(super) repeat_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Artifact {
    pub(super) path: PathBuf,
    pub(super) sha256: String,
}

pub(super) fn affected(revision: &Revision) -> String {
    revision
        .sources
        .iter()
        .flat_map(|source| {
            revision
                .seats
                .iter()
                .map(move |seat| format!("source {source}, seat {seat}"))
        })
        .collect::<Vec<_>>()
        .join("; ")
}

pub(super) fn save(path: &Path, session: &Session) -> Result<()> {
    write_atomic(path, &serde_json::to_vec_pretty(session)?)
}

pub(super) fn import_baseline(
    root: &Path,
    path: &Path,
    input: BaselineImport,
    session: &mut Session,
) -> Result<()> {
    if input
        .setup
        .calibration
        .as_ref()
        .is_some_and(|calibration| !current(root, calibration))
    {
        bail!("Baseline calibration artifact is missing or differs from its declared hash");
    }
    if input.setup.baseline_graph != session.baseline_graph {
        bail!("Baseline graph differs from session");
    }
    let baseline = session.baseline.get_or_insert_with(|| Baseline {
        setup: input.setup.clone(),
        takes: Vec::new(),
    });
    if baseline.setup != input.setup {
        bail!("Baseline setup changed; start a separate session");
    }
    let parent = path.parent().unwrap_or(Path::new("."));
    for take in input.captures {
        if !baseline.setup.source_ids.contains(&take.source)
            || !baseline.setup.seat_ids.contains(&take.seat)
            || take.repeat_id.trim().is_empty()
            || take.settings.method != super::super::ir::IR_ANALYSIS_METHOD
            || take.settings.calibration_id != baseline.setup.calibration_id
            || !take.settings.magnitude_offset_db.is_finite()
            || !take.valid_band_hz.iter().all(|v| v.is_finite())
            || take.valid_band_hz[0] <= 0.0
            || take.valid_band_hz[1] <= take.valid_band_hz[0]
            || take.valid_band_hz[1] >= f64::from(baseline.setup.sample_rate_hz) / 2.0
        {
            bail!(
                "Invalid baseline source {:?}, seat {:?}, repeat {:?} or acquisition settings",
                take.source,
                take.seat,
                take.repeat_id
            );
        }
        let item = artifact(root, &parent.join(&take.path))?;
        if item.sha256 != take.file_sha256
            || probe_capture_wav(&root.join(&item.path))?.sample_rate_hz
                != baseline.setup.sample_rate_hz
        {
            bail!(
                "Baseline hash or rate mismatch for source {:?}, seat {:?}, repeat {:?}",
                take.source,
                take.seat,
                take.repeat_id
            );
        }
        if let Some(existing) = baseline.takes.iter_mut().find(|old| {
            old.source == take.source && old.seat == take.seat && old.repeat_id == take.repeat_id
        }) {
            if existing.artifact.sha256 == item.sha256
                && existing.settings == take.settings
                && existing.valid_band_hz == take.valid_band_hz
                && existing.synthetic == take.synthetic
            {
                existing.artifact = item;
                continue;
            }
            bail!(
                "Duplicate baseline repeat identity for source {:?}, seat {:?}, repeat {:?}",
                take.source,
                take.seat,
                take.repeat_id
            );
        }
        if baseline
            .takes
            .iter()
            .any(|old| old.artifact.sha256 == item.sha256)
        {
            bail!(
                "Copied baseline bytes are not an independent take for source {:?}, seat {:?}, repeat {:?}",
                take.source,
                take.seat,
                take.repeat_id
            );
        }
        baseline.takes.push(BaselineTake {
            source: take.source,
            seat: take.seat,
            repeat_id: take.repeat_id,
            artifact: item,
            settings: take.settings,
            valid_band_hz: take.valid_band_hz,
            synthetic: take.synthetic,
        });
    }
    Ok(())
}

pub(crate) struct SessionInputs<'a> {
    pub(crate) plan: Option<&'a Path>,
    pub(crate) graph: Option<&'a Path>,
    pub(crate) baseline_input: Option<&'a Path>,
    pub(crate) baseline_repeat: Option<&'a str>,
    pub(crate) deployment_input: Option<&'a Path>,
    pub(crate) field_protocol: Option<&'a Path>,
    pub(crate) field_evidence: Option<&'a Path>,
    pub(crate) field_report: Option<&'a Path>,
    pub(crate) manifest: Option<&'a Path>,
    pub(crate) report: Option<&'a Path>,
}
