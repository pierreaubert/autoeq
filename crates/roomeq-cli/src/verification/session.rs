//! Resumable operator verification sessions backed by immutable evidence identities.

// Rust guideline compliant 2026-10-09
use super::{
    CaptureEntry, CaptureManifest, VerificationReport, VerifyRequest, evaluate_operator_captures,
    load_and_validate_manifest, probe_capture_wav, sha256_file_hex,
};
use anyhow::{Context, Result, bail};
use roomeq_workflow::verification::{VERIFICATION_BUNDLE_VERSION, VerificationBundle};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

mod field;
mod report;

use field::{evaluate_field, freeze_protocol};
use report::{persist_session_report, report_member};

const VERSION: &str = "roomeq.commissioning-session/v1";

#[derive(Debug, Serialize, Deserialize)]
struct Session {
    version: String,
    baseline_graph: String,
    #[serde(default)]
    baseline: Option<Baseline>,
    active_revision: usize,
    revisions: Vec<Revision>,
    #[serde(default)]
    failed_attempts: Vec<FailedAttempt>,
}

#[derive(Debug, Serialize, Deserialize)]
struct FailedAttempt {
    action: String,
    input: Option<String>,
    reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct BaselineSetup {
    baseline_graph: String,
    stimulus_hash: String,
    calibration_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rig_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    level_reference_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    operator_id: Option<String>,
    sample_rate_hz: u32,
    source_ids: Vec<String>,
    seat_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    calibration: Option<Artifact>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rig: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct BaselineImport {
    version: String,
    setup: BaselineSetup,
    captures: Vec<BaselineInput>,
}

#[derive(Debug, Deserialize)]
struct BaselineInput {
    source: String,
    seat: String,
    #[serde(default = "legacy_repeat")]
    repeat_id: String,
    path: PathBuf,
    file_sha256: String,
    settings: super::ir::IrAnalysisSettings,
    valid_band_hz: [f64; 2],
    synthetic: bool,
}

fn legacy_repeat() -> String {
    "legacy-single-take".into()
}

#[derive(Debug, Serialize, Deserialize)]
struct Baseline {
    setup: BaselineSetup,
    takes: Vec<BaselineTake>,
}

#[derive(Debug, Serialize, Deserialize)]
struct BaselineTake {
    source: String,
    seat: String,
    repeat_id: String,
    artifact: Artifact,
    settings: super::ir::IrAnalysisSettings,
    valid_band_hz: [f64; 2],
    synthetic: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct Revision {
    plan: Artifact,
    graph: Artifact,
    resources: Vec<Artifact>,
    candidate_graph: String,
    sources: Vec<String>,
    seats: Vec<String>,
    takes: Vec<Take>,
    reports: Vec<Report>,
    #[serde(default)]
    deployments: Vec<Deployment>,
    #[serde(default)]
    field_protocols: Vec<Artifact>,
    #[serde(default)]
    field_reports: Vec<FieldReport>,
}

#[derive(Debug, Serialize, Deserialize)]
struct FieldReport {
    artifact: Artifact,
    dependencies: Vec<Artifact>,
    protocol_index: usize,
    deployment_index: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct DeploymentInput {
    graph_id: String,
    endpoint: String,
    sample_rate_hz: u32,
    output_assignments: serde_json::Value,
    evidence: DeploymentEvidenceInput,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum DeploymentEvidenceInput {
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
struct Deployment {
    graph_id: String,
    endpoint: String,
    sample_rate_hz: u32,
    output_assignments: serde_json::Value,
    evidence_kind: String,
    readback: Option<Artifact>,
    #[serde(default)]
    operator_id: Option<String>,
    #[serde(default)]
    observed_output_dbfs: Option<f64>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Report {
    artifact: Artifact,
    dependencies: Vec<Artifact>,
    captures: Vec<CaptureEntry>,
    #[serde(default)]
    deployment_index: Option<usize>,
    #[serde(default)]
    baseline_repeats: Vec<SelectedBaseline>,
}

#[derive(Debug, Serialize, Deserialize)]
struct SelectedBaseline {
    source: String,
    seat: String,
    repeat_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Artifact {
    path: PathBuf,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct Take {
    entry: CaptureEntry,
    dependencies: Vec<Artifact>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    baseline_repeat: Option<String>,
}

impl Take {
    fn has_same_dependencies(&self, other: &[Artifact]) -> bool {
        self.dependencies.iter().all(|item| other.contains(item))
            && other.iter().all(|item| self.dependencies.contains(item))
    }

    fn capture_artifact(&self) -> Option<&Artifact> {
        self.dependencies
            .iter()
            .find(|item| item.path == Path::new(&self.entry.path))
    }

    fn capture_digest(&self) -> Option<&str> {
        self.entry
            .ir_analysis
            .as_ref()
            .map(|ir| ir.file_sha256.as_str())
            .or_else(|| self.capture_artifact().map(|item| item.sha256.as_str()))
    }

    fn current_capture(&self, root: &Path) -> Option<&Artifact> {
        let capture = self.capture_artifact()?;
        if !self.dependencies.iter().all(|item| current(root, item)) {
            return None;
        }
        if let Some(ir) = &self.entry.ir_analysis {
            let parent = root.join(capture.path.parent()?);
            let attached = |path: &str, sha256: &str| {
                !Path::new(path).is_absolute()
                    && parent.join(path).canonicalize().is_ok_and(|full| {
                        self.dependencies.iter().any(|item| {
                            item.sha256 == sha256
                                && full.strip_prefix(root) == Ok(item.path.as_path())
                        })
                    })
            };
            if ir.file_sha256 != capture.sha256
                || ir
                    .baseline
                    .as_ref()
                    .is_some_and(|base| !attached(&base.path, &base.file_sha256))
                || ir.ambient_noise.as_ref().is_some_and(|noise| {
                    !attached(&noise.path, &noise.file_sha256)
                        || !attached(&noise.calibration_path, &noise.calibration_sha256)
                })
            {
                return None;
            }
        }
        Some(capture)
    }
}

fn root(path: &Path) -> Result<PathBuf> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    parent
        .canonicalize()
        .with_context(|| format!("Cannot access session directory {parent:?}"))
}

fn artifact(root: &Path, path: &Path) -> Result<Artifact> {
    let full = path
        .canonicalize()
        .with_context(|| format!("Cannot access artifact {path:?}"))?;
    let relative = full.strip_prefix(root).with_context(|| {
        format!("Artifact {path:?} must be inside the session directory for relocation")
    })?;
    Ok(Artifact {
        path: relative.to_owned(),
        sha256: sha256_file_hex(&full)?,
    })
}

fn current(root: &Path, item: &Artifact) -> bool {
    artifact_path(root, item)
        .and_then(|path| sha256_file_hex(&path))
        .is_ok_and(|digest| digest == item.sha256)
}

fn artifact_path(root: &Path, item: &Artifact) -> Result<PathBuf> {
    if item.path.is_absolute()
        || !item
            .path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
    {
        bail!("Invalid session artifact path {:?}", item.path);
    }
    let path = root.join(&item.path).canonicalize()?;
    if !path.starts_with(root) {
        bail!("Session artifact escapes its directory: {:?}", item.path);
    }
    Ok(path)
}

fn read_artifact(root: &Path, item: &Artifact) -> Result<Vec<u8>> {
    let bytes = std::fs::read(artifact_path(root, item)?)?;
    if super::sha256_bytes_hex(&bytes) != item.sha256 {
        bail!("Session artifact content changed: {:?}", item.path);
    }
    Ok(bytes)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    temp.write_all(bytes)?;
    temp.as_file().sync_all()?;
    temp.persist(path).map_err(|e| e.error)?;
    #[cfg(unix)]
    std::fs::File::open(parent)?.sync_all()?;
    Ok(())
}

fn parse_plan(bytes: &[u8]) -> Result<VerificationBundle> {
    let bundle: VerificationBundle = serde_json::from_slice(bytes)?;
    if bundle.bundle_version != VERIFICATION_BUNDLE_VERSION
        || bundle.manifest.source_ids.is_empty()
        || bundle.manifest.seat_ids.is_empty()
        || !bundle.manifest.sample_rate_hz.is_finite()
        || bundle.manifest.sample_rate_hz <= 0.0
        || bundle.baseline_graph.trim().is_empty()
        || bundle.candidate_graph.trim().is_empty()
        || bundle.manifest.calibration_id.trim().is_empty()
        || bundle.manifest.stimulus_hash.trim().is_empty()
    {
        bail!(
            "Invalid verification plan: version, graph, source, seat, rate, calibration and stimulus are required"
        );
    }
    Ok(bundle)
}

fn affected(revision: &Revision) -> String {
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

fn graph_artifact(root: &Path, path: &Path, expected: &str) -> Result<Artifact> {
    let item = artifact(root, path)?;
    let mut graph: roomeq_model::DspGraph = serde_json::from_slice(&read_artifact(root, &item)?)?;
    graph.correction_decisions = None;
    let actual = roomeq_workflow::final_ledger::canonical_graph_identity(&graph);
    if actual.fingerprint != expected {
        bail!(
            "Candidate graph fingerprint {} does not match plan {}",
            actual.fingerprint,
            expected
        );
    }
    Ok(item)
}

fn graph_resources(root: &Path, graph: &Path, plan: &VerificationBundle) -> Result<Vec<Artifact>> {
    let mut result = Vec::new();
    for resource in &plan.resources {
        let relative = Path::new(&resource.resource_id);
        if relative.is_absolute() {
            bail!("Graph resource paths must be relative for relocation");
        }
        let item = artifact(
            root,
            &graph.parent().unwrap_or(Path::new(".")).join(relative),
        )?;
        if item.sha256 != resource.content_hash {
            bail!(
                "Graph resource {:?} differs from the frozen plan",
                resource.resource_id
            );
        }
        result.push(item);
    }
    Ok(result)
}

fn save(path: &Path, session: &Session) -> Result<()> {
    write_atomic(path, &serde_json::to_vec_pretty(session)?)
}

fn read_baseline(path: &Path) -> Result<BaselineImport> {
    let input: BaselineImport = serde_json::from_slice(&std::fs::read(path)?)?;
    let setup = &input.setup;
    if input.version != "roomeq.baseline-import/v1"
        || setup.baseline_graph.trim().is_empty()
        || setup.stimulus_hash.trim().is_empty()
        || setup.calibration_id.trim().is_empty()
        || setup.sample_rate_hz == 0
        || setup.source_ids.is_empty()
        || setup.seat_ids.is_empty()
        || setup
            .source_ids
            .iter()
            .chain(&setup.seat_ids)
            .any(|id| id.trim().is_empty())
    {
        bail!(
            "Invalid baseline declaration: version, graph, stimulus, calibration, rate, sources and seats are required"
        );
    }
    for ids in [&setup.source_ids, &setup.seat_ids] {
        let unique: std::collections::HashSet<_> = ids.iter().collect();
        if unique.len() != ids.len() {
            bail!("Baseline source and seat identities must be unique");
        }
    }
    Ok(input)
}

fn import_baseline(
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
            || take.settings.method != super::ir::IR_ANALYSIS_METHOD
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

fn relative_to(from: &Path, target: &Path) -> PathBuf {
    let from: Vec<_> = from.components().collect();
    let target: Vec<_> = target.components().collect();
    let common = from.iter().zip(&target).take_while(|(a, b)| a == b).count();
    let mut result = PathBuf::new();
    for _ in common..from.len() {
        result.push("..");
    }
    for part in &target[common..] {
        result.push(part.as_os_str());
    }
    result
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

/// Open or update a commissioning session, and return its outstanding actions.
///
/// Artifacts must reside beneath the session directory. Supplying a new plan
/// selects or adds a candidate revision while preserving previous evidence.
///
/// # Errors
/// Returns an error for invalid identities, unsafe paths, or failed I/O.
#[expect(
    clippy::too_many_arguments,
    reason = "Preserve the public positional API for existing library callers"
)]
pub fn run(
    path: &Path,
    plan: Option<&Path>,
    graph: Option<&Path>,
    baseline_input: Option<&Path>,
    baseline_repeat: Option<&str>,
    deployment_input: Option<&Path>,
    field_protocol: Option<&Path>,
    field_evidence: Option<&Path>,
    field_report: Option<&Path>,
    manifest: Option<&Path>,
    report: Option<&Path>,
) -> Result<(Vec<String>, i32)> {
    run_session(
        path,
        &SessionInputs {
            plan,
            graph,
            baseline_input,
            baseline_repeat,
            deployment_input,
            field_protocol,
            field_evidence,
            field_report,
            manifest,
            report,
        },
    )
}

pub(crate) fn run_session(path: &Path, inputs: &SessionInputs<'_>) -> Result<(Vec<String>, i32)> {
    let parent = root(path)?;
    let name = path
        .file_name()
        .context("Session path needs a filename")?
        .to_string_lossy();
    if std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink()) {
        bail!("Session file cannot be a symbolic link");
    }
    let lock_path = parent.join(format!(".{name}.lock"));
    let lock = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)?;
    lock.lock().context("Cannot lock commissioning session")?;
    let result = run_locked(path, parent, inputs);
    if let Err(error) = &result {
        let attempt = inputs
            .baseline_input
            .map(|path| ("baseline_import", path))
            .or_else(|| inputs.manifest.map(|path| ("candidate_import", path)))
            .or_else(|| {
                inputs
                    .deployment_input
                    .map(|path| ("deployment_import", path))
            });
        if let Some((action, input)) = attempt
            && let Ok(bytes) = std::fs::read(path)
            && let Ok(mut session) = serde_json::from_slice::<Session>(&bytes)
            && session.version == VERSION
        {
            let reason = format!("{error:#}");
            let input = input
                .file_name()
                .map(|name| name.to_string_lossy().into_owned());
            if !session
                .failed_attempts
                .iter()
                .any(|old| old.action == action && old.input == input && old.reason == reason)
            {
                session.failed_attempts.push(FailedAttempt {
                    action: action.into(),
                    input,
                    reason,
                });
                if let Err(failure) = save(path, &session) {
                    eprintln!("Could not persist failed attempt: {failure:#}");
                }
            }
        }
    }
    drop(lock);
    result
}

fn run_locked(
    path: &Path,
    root: PathBuf,
    inputs: &SessionInputs<'_>,
) -> Result<(Vec<String>, i32)> {
    let existing = if path.exists() {
        let value: Session = serde_json::from_slice(&std::fs::read(path)?)?;
        if value.version != VERSION
            || (!value.revisions.is_empty() && value.active_revision >= value.revisions.len())
        {
            bail!("Invalid commissioning session version or revision");
        }
        for failure in &value.failed_attempts {
            eprintln!(
                "Previous {} failure ({}): {}",
                failure.action,
                failure.input.as_deref().unwrap_or("unknown"),
                failure.reason
            );
        }
        Some(value)
    } else {
        None
    };
    let baseline_import = inputs
        .baseline_input
        .map(|path| read_baseline(path).map(|import| (path, import)))
        .transpose()?;
    let candidate_plan = inputs
        .plan
        .map(|path| -> Result<_> {
            let item = artifact(&root, path)?;
            let bundle = parse_plan(&read_artifact(&root, &item)?)?;
            Ok((item, bundle))
        })
        .transpose()?;
    let new_from_plan = existing.is_none() && baseline_import.is_none();
    let mut session = if let Some(session) = existing {
        session
    } else {
        let baseline_graph = baseline_import
            .as_ref()
            .map(|(_, input)| &input.setup.baseline_graph)
            .or_else(|| {
                candidate_plan
                    .as_ref()
                    .map(|(_, plan)| &plan.baseline_graph)
            })
            .context("A new session requires --verification-baseline or --coverage-plan")?;
        Session {
            version: VERSION.into(),
            baseline_graph: baseline_graph.clone(),
            baseline: None,
            active_revision: 0,
            revisions: Vec::new(),
            failed_attempts: Vec::new(),
        }
    };
    if let Some((path, input)) = baseline_import {
        import_baseline(&root, path, input, &mut session)?;
    }
    let session_relative = Path::new(path.file_name().context("Session path needs a filename")?);
    if session.baseline.as_ref().is_some_and(|baseline| {
        baseline
            .setup
            .calibration
            .as_ref()
            .is_some_and(|item| item.path == session_relative)
            || baseline
                .takes
                .iter()
                .any(|take| take.artifact.path == session_relative)
    }) {
        bail!("Session cannot overwrite baseline evidence");
    }
    if let Some((item, parsed)) = candidate_plan {
        if parsed.baseline_graph != session.baseline_graph {
            bail!("New plan has a different baseline graph; start a separate session");
        }
        if let Some(baseline) = &session.baseline
            && (parsed.manifest.stimulus_hash != baseline.setup.stimulus_hash
                || parsed.manifest.calibration_id != baseline.setup.calibration_id
                || parsed.manifest.sample_rate_hz != f64::from(baseline.setup.sample_rate_hz))
        {
            bail!("Candidate plan stimulus, calibration or rate differs from the baseline session");
        }
        if let Some(index) = session
            .revisions
            .iter()
            .position(|r| r.plan.sha256 == item.sha256)
        {
            session.active_revision = index;
        } else {
            let graph = inputs.graph.context(if new_from_plan {
                "A new session requires --verification-session-graph"
            } else {
                "A new candidate requires --verification-session-graph"
            })?;
            session.revisions.push(Revision {
                plan: item,
                graph: graph_artifact(&root, graph, &parsed.candidate_graph)?,
                resources: graph_resources(&root, graph, &parsed)?,
                sources: parsed.manifest.source_ids,
                seats: parsed.manifest.seat_ids,
                candidate_graph: parsed.candidate_graph,
                takes: Vec::new(),
                reports: Vec::new(),
                deployments: Vec::new(),
                field_protocols: Vec::new(),
                field_reports: Vec::new(),
            });
            session.active_revision = session.revisions.len() - 1;
        }
    }
    if session.revisions.is_empty() {
        if inputs.manifest.is_some()
            || inputs.report.is_some()
            || inputs.deployment_input.is_some()
            || inputs.field_protocol.is_some()
            || inputs.field_report.is_some()
            || inputs.field_evidence.is_some()
        {
            bail!(
                "Freeze a candidate plan before deployment, importing candidate captures or comparing"
            );
        }
        let baseline = session
            .baseline
            .as_ref()
            .context("Session has no baseline declaration")?;
        let mut actions = Vec::new();
        for source in &baseline.setup.source_ids {
            for seat in &baseline.setup.seat_ids {
                if baseline
                    .setup
                    .calibration
                    .as_ref()
                    .is_some_and(|item| !current(&root, item))
                {
                    actions.push(format!(
                        "Restore stale calibration for baseline source {source}, seat {seat}"
                    ));
                }
                let matching: Vec<_> = baseline
                    .takes
                    .iter()
                    .filter(|take| &take.source == source && &take.seat == seat)
                    .collect();
                if matching.is_empty() {
                    actions.push(format!("Record baseline source {source}, seat {seat}"));
                }
                for take in matching {
                    if !current(&root, &take.artifact) {
                        actions.push(format!(
                            "Restore stale baseline source {source}, seat {seat}, repeat {}",
                            take.repeat_id
                        ));
                    }
                }
            }
        }
        if actions.is_empty() {
            actions.push(
                "Baseline coverage recorded; freeze a candidate plan before comparison".into(),
            );
        }
        save(path, &session)?;
        return Ok((actions, 0));
    }
    let baseline = &session.baseline;
    let revision = &mut session.revisions[session.active_revision];
    if baseline
        .as_ref()
        .and_then(|value| value.setup.calibration.as_ref())
        .is_some_and(|item| !current(&root, item))
    {
        bail!(
            "Baseline calibration changed or is missing; stale: {}",
            affected(revision)
        );
    }
    if !current(&root, &revision.plan) {
        bail!(
            "Active verification plan is missing or changed: {:?}; affected: {}; select the original plan or add a new revision",
            revision.plan.path,
            affected(revision)
        );
    }
    let bundle = parse_plan(&read_artifact(&root, &revision.plan)?)?;
    if !current(&root, &revision.graph) {
        bail!(
            "Candidate graph {} changed or is missing; stale: {}",
            revision.candidate_graph,
            affected(revision)
        );
    }
    if !revision.resources.iter().all(|item| current(&root, item)) {
        bail!(
            "Candidate graph resource changed or is missing; stale: {}",
            affected(revision)
        );
    }
    let selected_protocol = inputs
        .field_protocol
        .map(|path| freeze_protocol(&root, revision, &bundle, path, inputs.manifest.is_some()))
        .transpose()?;
    if let Some(path) = inputs.deployment_input {
        let input: DeploymentInput = serde_json::from_slice(&std::fs::read(path)?)?;
        if input.graph_id != bundle.candidate_graph
            || input.endpoint.trim().is_empty()
            || f64::from(input.sample_rate_hz) != bundle.manifest.sample_rate_hz
            || input
                .output_assignments
                .as_object()
                .is_none_or(|outputs| outputs.is_empty())
        {
            bail!(
                "Deployment graph, endpoint, output assignments or sample rate does not match the candidate"
            );
        }
        let (kind, readback, operator_id, observed_output_dbfs) = match input.evidence {
            DeploymentEvidenceInput::OperatorDeclared => ("operator_declared", None, None, None),
            DeploymentEvidenceInput::Readback {
                path: readback_path,
                file_sha256,
            } => {
                let item = artifact(
                    &root,
                    &path.parent().unwrap_or(Path::new(".")).join(readback_path),
                )?;
                if item.sha256 != file_sha256 {
                    bail!("Deployment readback hash mismatch");
                }
                ("readback_attached_uninterpreted", Some(item), None, None)
            }
            DeploymentEvidenceInput::OperatorObserved {
                operator_id,
                path: observation_path,
                file_sha256,
            } => {
                let item = artifact(
                    &root,
                    &path
                        .parent()
                        .unwrap_or(Path::new("."))
                        .join(observation_path),
                )?;
                if item.sha256 != file_sha256 || operator_id.trim().is_empty() {
                    bail!("Invalid operator observation identity or hash");
                }
                let observation: serde_json::Value =
                    serde_json::from_slice(&read_artifact(&root, &item)?)?;
                let level = observation
                    .get("observed_output_dbfs")
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite());
                if observation.get("version").and_then(|v| v.as_str())
                    != Some("roomeq.operator-playback-check/v1")
                    || observation.get("operator_id").and_then(|v| v.as_str())
                        != Some(operator_id.as_str())
                    || observation.get("graph_id").and_then(|v| v.as_str())
                        != Some(input.graph_id.as_str())
                    || observation.get("endpoint").and_then(|v| v.as_str())
                        != Some(input.endpoint.as_str())
                    || observation.get("sample_rate_hz").and_then(|v| v.as_u64())
                        != Some(u64::from(input.sample_rate_hz))
                    || observation.get("output_assignments") != Some(&input.output_assignments)
                    || observation
                        .get("playback_and_routing_observed")
                        .and_then(|v| v.as_bool())
                        != Some(true)
                    || level.is_none()
                {
                    bail!(
                        "Operator playback check does not bind graph, endpoint, rate, routing and observed output"
                    );
                }
                ("operator_observed", Some(item), Some(operator_id), level)
            }
        };
        let deployment = Deployment {
            graph_id: input.graph_id,
            endpoint: input.endpoint,
            sample_rate_hz: input.sample_rate_hz,
            output_assignments: input.output_assignments,
            evidence_kind: kind.into(),
            readback,
            operator_id,
            observed_output_dbfs,
        };
        if !revision.deployments.iter().any(|old| old == &deployment) {
            revision.deployments.push(deployment);
        }
    }
    if let Some(manifest_path) = inputs.manifest {
        let validated = load_and_validate_manifest(
            manifest_path,
            Some(&bundle.candidate_graph),
            Some(&bundle.manifest.stimulus_hash),
        )?;
        let raw: CaptureManifest = serde_json::from_slice(&std::fs::read(manifest_path)?)?;
        if raw.trial_level.as_deref() != Some(bundle.trial_level.as_label()) {
            bail!("Capture trial does not match the active plan");
        }
        for (mut entry, resolved) in raw.captures.into_iter().zip(validated.entries) {
            if !bundle.manifest.source_ids.contains(&entry.source)
                || !bundle.manifest.seat_ids.contains(&entry.seat)
            {
                bail!(
                    "Unexpected source {:?}, seat {:?} in capture manifest",
                    entry.source,
                    entry.seat
                );
            }
            let capture = artifact(&root, &resolved.path)?;
            if f64::from(probe_capture_wav(&resolved.path)?.sample_rate_hz)
                != bundle.manifest.sample_rate_hz
            {
                bail!(
                    "Wrong sample rate for source {:?}, seat {:?}",
                    entry.source,
                    entry.seat
                );
            }
            let mut dependencies = vec![capture.clone()];
            let mut bound_repeat = None;
            if let (Some(baseline), Some(ir)) = (baseline.as_ref(), entry.ir_analysis.as_mut())
                && ir.baseline.is_none()
            {
                let candidates: Vec<_> = baseline
                    .takes
                    .iter()
                    .filter(|take| {
                        take.source == entry.source
                            && take.seat == entry.seat
                            && take.settings == ir.settings
                            && take.valid_band_hz == ir.valid_band_hz
                            && current(&root, &take.artifact)
                            && inputs
                                .baseline_repeat
                                .is_none_or(|repeat| take.repeat_id == repeat)
                    })
                    .collect();
                if candidates.len() > 1 {
                    bail!(
                        "Multiple baseline repeats for source {:?}, seat {:?}; select --verification-baseline-repeat",
                        entry.source,
                        entry.seat
                    );
                }
                if inputs.baseline_repeat.is_some() && candidates.is_empty() {
                    bail!(
                        "Selected baseline repeat is unavailable or incompatible for source {:?}, seat {:?}",
                        entry.source,
                        entry.seat
                    );
                }
                if let Some(take) = candidates.first() {
                    let parent = capture.path.parent().unwrap_or(Path::new(""));
                    ir.baseline = Some(super::ir_views::BaselineIrCapture {
                        path: relative_to(parent, &take.artifact.path)
                            .to_string_lossy()
                            .into_owned(),
                        file_sha256: take.artifact.sha256.clone(),
                        graph_id: bundle.baseline_graph.clone(),
                        source: entry.source.clone(),
                        seat: entry.seat.clone(),
                        stimulus_hash: bundle.manifest.stimulus_hash.clone(),
                        settings: take.settings.clone(),
                        valid_band_hz: take.valid_band_hz,
                        synthetic: take.synthetic,
                    });
                    bound_repeat = Some(take.repeat_id.clone());
                }
            }
            if let Some(ir) = &entry.ir_analysis {
                if ir.file_sha256 != capture.sha256
                    || ir.settings.calibration_id != bundle.manifest.calibration_id
                {
                    bail!(
                        "Capture hash or calibration mismatch for source {:?}, seat {:?}",
                        entry.source,
                        entry.seat
                    );
                }
                let parent = resolved.path.parent().unwrap_or(Path::new("."));
                if let Some(base) = &ir.baseline {
                    if Path::new(&base.path).is_absolute() {
                        bail!(
                            "Baseline path must be relative to its candidate capture for relocation"
                        );
                    }
                    if base.source != entry.source
                        || base.seat != entry.seat
                        || base.graph_id != bundle.baseline_graph
                        || base.stimulus_hash != bundle.manifest.stimulus_hash
                        || base.settings != ir.settings
                        || base.valid_band_hz != ir.valid_band_hz
                    {
                        bail!(
                            "Baseline identity mismatch for source {:?}, seat {:?}",
                            entry.source,
                            entry.seat
                        );
                    }
                    let item = artifact(&root, &parent.join(&base.path))?;
                    if item.sha256 != base.file_sha256 || item.sha256 == capture.sha256 {
                        bail!(
                            "Baseline hash mismatch or duplicate capture for source {:?}, seat {:?}",
                            entry.source,
                            entry.seat
                        );
                    }
                    if f64::from(probe_capture_wav(&root.join(&item.path))?.sample_rate_hz)
                        != bundle.manifest.sample_rate_hz
                    {
                        bail!(
                            "Baseline sample rate mismatch for source {:?}, seat {:?}",
                            entry.source,
                            entry.seat
                        );
                    }
                    dependencies.push(item);
                }
                if let Some(noise) = &ir.ambient_noise {
                    for (path, expected) in [
                        (&noise.path, &noise.file_sha256),
                        (&noise.calibration_path, &noise.calibration_sha256),
                    ] {
                        if Path::new(path).is_absolute() {
                            bail!(
                                "Noise dependency paths must be relative to the capture for relocation"
                            );
                        }
                        let item = artifact(&root, &parent.join(path))?;
                        if &item.sha256 != expected {
                            bail!(
                                "Noise dependency hash mismatch for source {:?}, seat {:?}",
                                entry.source,
                                entry.seat
                            );
                        }
                        dependencies.push(item);
                    }
                }
            }
            if revision.takes.iter().any(|take| {
                take.capture_digest() == Some(capture.sha256.as_str())
                    && (take.entry.source != entry.source || take.entry.seat != entry.seat)
            }) {
                bail!(
                    "A copied take cannot supply independent evidence for source {:?}, seat {:?}",
                    entry.source,
                    entry.seat
                );
            }
            entry.path = capture.path.to_string_lossy().into_owned();
            if let Some(existing) = revision
                .takes
                .iter()
                .rev()
                .find(|take| take.entry.source == entry.source && take.entry.seat == entry.seat)
                && existing.has_same_dependencies(&dependencies)
                && existing.baseline_repeat == bound_repeat
                && serde_json::to_value(&existing.entry)? == serde_json::to_value(&entry)?
            {
                continue;
            }
            revision.takes.push(Take {
                entry,
                dependencies,
                baseline_repeat: bound_repeat,
            });
        }
    }
    let mut actions = Vec::new();
    let mut selected = Vec::new();
    for source in &bundle.manifest.source_ids {
        for seat in &bundle.manifest.seat_ids {
            let take = revision
                .takes
                .iter()
                .rev()
                .find(|t| &t.entry.source == source && &t.entry.seat == seat);
            match take {
                None => actions.push(format!("Record candidate source {source}, seat {seat}")),
                Some(take) if take.current_capture(&root).is_none() => actions.push(format!(
                    "Re-record or restore stale capture for source {source}, seat {seat}"
                )),
                Some(take) => {
                    if take
                        .entry
                        .ir_analysis
                        .as_ref()
                        .and_then(|ir| ir.baseline.as_ref())
                        .is_none()
                    {
                        actions.push(format!(
                            "Add matched baseline IR for source {source}, seat {seat}"
                        ));
                    }
                    if take.entry.ir_analysis.as_ref().is_some_and(|ir| {
                        ir.settings.timing_reference_id.trim().is_empty()
                            || ir
                                .settings
                                .timing_reference_id
                                .trim()
                                .eq_ignore_ascii_case("unknown")
                    }) {
                        actions.push(format!("Declare common timing for prediction comparison of source {source}, seat {seat}; magnitude-only diagnostics may still be possible"));
                    }
                    selected.push(take.entry.clone());
                }
            }
        }
    }
    for old in &revision.reports {
        if !current(&root, &old.artifact)
            || !old.dependencies.iter().all(|item| current(&root, item))
        {
            eprintln!(
                "Historical report {:?} is stale or missing",
                old.artifact.path
            );
        }
    }
    for old in &revision.field_reports {
        if !current(&root, &old.artifact)
            || !old.dependencies.iter().all(|item| current(&root, item))
        {
            eprintln!(
                "Historical field report {:?} is stale or missing",
                old.artifact.path
            );
        }
    }
    let session_name = path.file_name().context("Session path needs a filename")?;
    let session_relative = Path::new(session_name);
    if revision.plan.path == session_relative
        || revision.graph.path == session_relative
        || revision
            .resources
            .iter()
            .any(|item| item.path == session_relative)
        || revision
            .takes
            .iter()
            .flat_map(|take| &take.dependencies)
            .any(|item| item.path == session_relative)
    {
        bail!("Session cannot overwrite its evidence artifacts");
    }
    if inputs
        .manifest
        .is_some_and(|p| p.canonicalize().ok() == path.canonicalize().ok() && path.exists())
    {
        bail!("Session cannot overwrite its input manifest");
    }
    save(path, &session)?;
    let revision = &mut session.revisions[session.active_revision];
    let mut exit_code = 0;
    if let Some(report_path) = inputs.report {
        if !actions.is_empty() {
            bail!("Cannot compare incomplete session: {}", actions.join("; "));
        }
        let member = report_member(&root, report_path)?;
        if revision
            .deployments
            .last()
            .and_then(|deployment| deployment.readback.as_ref())
            .is_some_and(|readback| !current(&root, readback))
        {
            bail!("Deployment readback is missing or changed");
        }
        let prior = revision
            .reports
            .iter()
            .find(|old| old.artifact.path == member);
        if let Some(old) = prior {
            let selected_json = serde_json::to_value(&selected)?;
            let valid = old.deployment_index == revision.deployments.len().checked_sub(1)
                && old
                    .dependencies
                    .iter()
                    .all(|dependency| current(&root, dependency))
                && serde_json::to_value(&old.captures).is_ok_and(|value| value == selected_json);
            if !valid {
                bail!("Report destination already exists with different or stale evidence");
            }
        }
        if let Some(old) = prior.filter(|_| report_path.exists()) {
            let value: VerificationReport =
                serde_json::from_slice(&read_artifact(&root, &old.artifact)?)?;
            exit_code = value.exit_code;
            actions.push(format!(
                "Reused existing prediction comparison report (exit {exit_code})"
            ));
        } else {
            let combined = CaptureManifest {
                graph_id: bundle.candidate_graph.clone(),
                stimulus_hash: bundle.manifest.stimulus_hash.clone(),
                trial_level: Some(bundle.trial_level.as_label().into()),
                captures: selected,
            };
            let mut temp = tempfile::Builder::new()
                .prefix(".commissioning-manifest-")
                .tempfile_in(&root)?;
            temp.write_all(&serde_json::to_vec_pretty(&combined)?)?;
            temp.as_file().sync_all()?;
            let calculated = evaluate_operator_captures(&VerifyRequest {
                manifest: temp.path().to_owned(),
                report: report_path.to_owned(),
                expected_graph: Some(bundle.candidate_graph.clone()),
                expected_stimulus: Some(bundle.manifest.stimulus_hash.clone()),
                coverage_plan: Some(root.join(&revision.plan.path)),
            })?;
            let item = persist_session_report(
                &root,
                report_path,
                &serde_json::to_vec_pretty(&calculated)?,
                prior.map(|old| &old.artifact),
            )?;
            exit_code = calculated.exit_code;
            let mut dependencies = vec![revision.plan.clone(), revision.graph.clone()];
            dependencies.extend(revision.resources.clone());
            if let Some(calibration) = baseline
                .as_ref()
                .and_then(|value| value.setup.calibration.as_ref())
            {
                dependencies.push(calibration.clone());
            }
            if let Some(deployment) = revision.deployments.last()
                && let Some(readback) = &deployment.readback
            {
                dependencies.push(readback.clone());
            }
            for entry in &combined.captures {
                if let Some(take) = revision.takes.iter().rev().find(|take| {
                    entry.source == take.entry.source
                        && entry.seat == take.entry.seat
                        && entry.path == take.entry.path
                }) {
                    dependencies.extend(take.dependencies.clone());
                }
            }
            let baseline_repeats = combined
                .captures
                .iter()
                .filter_map(|entry| {
                    let take = revision.takes.iter().rev().find(|take| {
                        take.entry.source == entry.source
                            && take.entry.seat == entry.seat
                            && take.entry.path == entry.path
                    })?;
                    Some(SelectedBaseline {
                        source: entry.source.clone(),
                        seat: entry.seat.clone(),
                        repeat_id: take.baseline_repeat.clone()?,
                    })
                })
                .collect();
            if prior.is_none() {
                revision.reports.push(Report {
                    artifact: item,
                    dependencies,
                    captures: combined.captures,
                    deployment_index: revision.deployments.len().checked_sub(1),
                    baseline_repeats,
                });
            }
            actions.push(format!("Prediction comparison report written (exit {exit_code}); recorded field outcome remains a separate decision"));
        }
    }
    if inputs.field_evidence.is_some() && inputs.field_report.is_none() {
        bail!("--verification-field-evidence requires --verification-field-report");
    }
    if let Some(destination) = inputs.field_report {
        let member = report_member(&root, destination)?;
        let prior = revision
            .field_reports
            .iter()
            .find(|old| old.artifact.path == member);
        let protocol_index = match selected_protocol.or_else(|| prior.map(|old| old.protocol_index))
        {
            Some(index) => index,
            None => match revision.field_protocols.len() {
                0 => bail!("Freeze a field protocol before requesting a field report"),
                1 => 0,
                _ => bail!(
                    "Multiple field protocols are frozen. Select the source for this report with --verification-field-protocol"
                ),
            },
        };
        let deployment_index = revision.deployments.len().checked_sub(1);
        if prior.is_some_and(|old| {
            old.protocol_index != protocol_index
                || old.deployment_index != deployment_index
                || !old.dependencies.iter().all(|dep| current(&root, dep))
        }) {
            bail!("Field report destination already exists with different or stale evidence");
        }
        let (document, dependencies, code) = evaluate_field(
            &root,
            revision,
            protocol_index,
            baseline.as_ref(),
            inputs.field_evidence,
        )?;
        let bytes = serde_json::to_vec_pretty(&document)?;
        let item =
            persist_session_report(&root, destination, &bytes, prior.map(|old| &old.artifact))?;
        if prior.is_none() {
            revision.field_reports.push(FieldReport {
                artifact: item,
                dependencies,
                protocol_index,
                deployment_index,
            });
        }
        exit_code = exit_code.max(code);
        actions.push(format!("Measured field decision report written (exit {code}); inspect its evidence class and seat outcomes"));
    }
    save(path, &session)?;
    Ok((actions, exit_code))
}
