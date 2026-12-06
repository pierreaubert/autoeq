
use super::consts::MAX_ROOM_RECOVERY_JOURNAL_BYTES;
use super::helpers::only_channel_name;
use super::sha256::sha256_bytes;
use roomeq_engine::eq::exact_recovery::ExactDERecoveryState;
use roomeq_model::RoomConfig;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// Durable state of the supported room run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoomRecoveryStatus {
    /// A supported run was created but has not admitted optimizer work.
    Prepared,
    /// The exact DE pass or downstream RoomEQ stages are active.
    Running,
    /// A prior process ended while the journal still described active work.
    Interrupted,
    /// The exact DE solver has a finalized terminal checkpoint.
    OptimizerComplete,
    /// RoomPipeline finalization and durable candidate staging completed; the
    /// canonical native bundle is not published yet.
    StageComplete,
    /// An exact candidate bundle is identified and publication is in progress.
    Publishing,
    /// The intended native graph and manifest are present at the canonical path.
    Committed,
    /// The operator or observer requested terminal cancellation.
    Cancelled,
    /// A non-recoverable workflow failure was recorded.
    Failed,
}

/// Inputs needed to open a single-writer recovery session.
pub struct RoomRecoveryOpen<'a> {
    /// Private directory holding the journal and lock.
    pub directory: &'a Path,
    /// Canonical output root that will be published after finalization.
    pub output_path: &'a Path,
    /// Fully resolved RoomEQ configuration.
    pub room_config: &'a RoomConfig,
    /// Sample rate used for optimization and realization.
    pub sample_rate_hz: f64,
    /// Number of log-frequency samples used by the workflow.
    pub frequency_samples: usize,
    /// Whether to resume an existing interrupted or incomplete run.
    pub resume: bool,
}

pub(super) type OutputIdentity = crate::output_bundle::BundleContentIdentity;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OutputIntent {
    pub(super) previous: Option<OutputIdentity>,
    pub(super) intended: OutputIdentity,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StageCandidate {
    pub(super) path: PathBuf,
    pub(super) identity: OutputIdentity,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RoomRecoveryJournal {
    pub(super) schema_version: u32,
    pub(super) algorithm_version: String,
    /// SHA-256 of the executable file bytes read when this process opened the
    /// recovery session. This does not attest loaded code or dynamic libraries.
    pub(super) build_sha256: String,
    pub(super) run_identity: String,
    pub(super) channel_id: String,
    pub(super) config_sha256: String,
    pub(super) input_sha256_by_path: BTreeMap<String, String>,
    pub(super) measurement_curve_sha256: String,
    pub(super) sample_rate_bits: String,
    pub(super) frequency_samples: usize,
    pub(super) status: RoomRecoveryStatus,
    pub(super) attempt: u64,
    pub(super) recovery_count: u64,
    pub(super) last_resume_from: Option<RoomRecoveryStatus>,
    pub(super) logical_search_evaluations: usize,
    pub(super) checkpointed_search_evaluations_this_process: usize,
    pub(super) checkpoint: Option<ExactDERecoveryState>,
    pub(super) checkpoint_run_identity: Option<String>,
    pub(super) stage_candidate: Option<StageCandidate>,
    pub(super) previous_output: Option<OutputIdentity>,
    pub(super) output_intent: Option<OutputIntent>,
    pub(super) failure_reason: Option<String>,
}

pub(super) struct SessionState {
    pub(super) directory: PathBuf,
    pub(super) output_path: PathBuf,
    pub(super) journal: RoomRecoveryJournal,
    pub(super) process_start_evaluations: usize,
    pub(super) already_committed: bool,
}

pub(super) struct RecoveryRunIdentity<'a> {
    pub(super) config_sha256: &'a str,
    pub(super) input_sha256_by_path: &'a BTreeMap<String, String>,
    pub(super) measurement_curve_sha256: &'a str,
    pub(super) algorithm_version: &'a str,
    pub(super) build_sha256: &'a str,
}

pub(super) fn make_run_identity(
    config: &RoomConfig,
    sample_rate_hz: f64,
    frequency_samples: usize,
    output_path: &Path,
    recovery_identity: RecoveryRunIdentity<'_>,
) -> Result<String, String> {
    let RecoveryRunIdentity {
        config_sha256,
        input_sha256_by_path,
        measurement_curve_sha256,
        algorithm_version,
        build_sha256,
    } = recovery_identity;
    let identity = serde_json::json!({
        "schema": "roomeq-exact-de-run-v2",
        "algorithm_version": algorithm_version,
        "build_sha256": build_sha256,
        "channel_id": only_channel_name(config)?,
        "config_sha256": config_sha256,
        "input_sha256_by_path": input_sha256_by_path,
        "measurement_curve_sha256": measurement_curve_sha256,
        "sample_rate_bits": format!("{:016x}", sample_rate_hz.to_bits()),
        "frequency_samples": frequency_samples,
        "output_path": output_path.to_string_lossy(),
    });
    let bytes = serde_json::to_vec(&identity)
        .map_err(|error| format!("cannot encode exact RoomEQ run identity: {error}"))?;
    Ok(sha256_bytes(&bytes))
}

pub(super) fn preserves_failure_status(status: RoomRecoveryStatus) -> bool {
    matches!(
        status,
        RoomRecoveryStatus::StageComplete
            | RoomRecoveryStatus::Publishing
            | RoomRecoveryStatus::Committed
            | RoomRecoveryStatus::Cancelled
            | RoomRecoveryStatus::Failed
    )
}

pub(super) fn read_journal(path: &Path) -> Result<Option<RoomRecoveryJournal>, String> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("cannot inspect recovery journal: {error}")),
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err("RoomEQ recovery journal must be a regular file".into());
    }
    if metadata.len() > MAX_ROOM_RECOVERY_JOURNAL_BYTES as u64 {
        return Err("RoomEQ recovery journal exceeds the 32 MiB size limit".into());
    }
    let file =
        File::open(path).map_err(|error| format!("cannot read recovery journal: {error}"))?;
    let mut bytes = Vec::with_capacity((metadata.len() as usize).min(64 * 1024));
    file.take(MAX_ROOM_RECOVERY_JOURNAL_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("cannot read recovery journal: {error}"))?;
    if bytes.len() as u64 != metadata.len() || bytes.len() > MAX_ROOM_RECOVERY_JOURNAL_BYTES {
        return Err("RoomEQ recovery journal changed size while being read".into());
    }
    let journal: RoomRecoveryJournal = serde_json::from_slice(&bytes)
        .map_err(|error| format!("invalid RoomEQ recovery journal: {error}"))?;
    Ok(Some(journal))
}

pub(super) fn capture_output_identity(
    path: &Path,
    require_manifest: bool,
) -> Result<Option<OutputIdentity>, String> {
    crate::output_bundle::capture_bundle_content_identity(path, require_manifest)
        .map_err(|error| format!("cannot identify RoomEQ output bundle: {error}"))
}
