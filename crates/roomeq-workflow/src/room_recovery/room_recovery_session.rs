
use super::add::config_and_input_identity;
use super::allows::allows_mark_committed;
use super::allows::allows_mark_publishing;
use super::allows::allows_stage_complete;
use super::bounded_writer::write_journal;
use super::consts::CALLBACK_STOP_MESSAGE;
use super::consts::MAX_RECOVERY_ERROR_CHARS;
use super::consts::ROOM_RECOVERY_ALGORITHM_VERSION;
use super::consts::ROOM_RECOVERY_FILE_NAME;
use super::consts::ROOM_RECOVERY_LOCK_FILE_NAME;
use super::consts::ROOM_RECOVERY_SCHEMA_VERSION;
use super::is::is_callback_cancelled_checkpoint;
use super::helpers::curve_sha256;
use super::helpers::only_channel_name;
use super::helpers::stage_paths;
use super::sha256::current_executable_sha256;
use super::types::OutputIntent;
use super::types::RecoveryRunIdentity;
use super::types::RoomRecoveryJournal;
use super::types::RoomRecoveryOpen;
use super::types::RoomRecoveryStatus;
use super::types::SessionState;
use super::types::StageCandidate;
use super::types::capture_output_identity;
use super::types::make_run_identity;
use super::types::preserves_failure_status;
use super::types::read_journal;
use super::validate::validate_journal;
use super::validate::validate_stage_candidate;
use super::validate::validate_supported_config;
use autoeq_core::{MeasurementRef, MeasurementSource};
use roomeq_engine::eq::exact_recovery::{ExactDERecoveryOptions, ExactDERecoveryState};
use roomeq_model::RoomConfig;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// A locked, single-writer recovery session shared by RoomPipeline and the CLI.
#[derive(Clone)]
pub struct RoomRecoverySession {
    pub(super) state: Arc<Mutex<SessionState>>,
    // Holding this file keeps the OS lock for the entire optimization and
    // publication lifetime. The kernel releases it if the process is killed.
    pub(super) _lock: Arc<File>,
}

impl RoomRecoverySession {
    /// Open or create an exact RoomEQ recovery session.
    ///
    /// This lane accepts one generic single-measurement channel, LowLatency
    /// processing, seeded AutoEQ DE, and a positive PEQ count. It hashes the
    /// resolved config, all declared measurement/target/calibration/IR files,
    /// and the current executable file once before allowing the pipeline to
    /// start. The executable hash binds exact file bytes only; it does not
    /// attest loaded code, dynamic libraries, or runtime environment.
    ///
    /// # Errors
    /// Returns an error for unsupported configurations, changed input/output
    /// identity, malformed recovery state, concurrent writers, or failed
    /// filesystem operations.
    pub fn open(request: RoomRecoveryOpen<'_>) -> Result<Self, String> {
        let mut identity_config = request.room_config.clone();
        identity_config.resolve_room_dimensions();
        validate_supported_config(&identity_config, request.sample_rate_hz)?;
        if request.frequency_samples == 0 {
            return Err("RoomEQ recovery requires a positive frequency sample count".into());
        }
        let build_sha256 = current_executable_sha256()?;
        let (config_sha256, input_sha256_by_path, measurement_curve_sha256) =
            config_and_input_identity(&identity_config, true)?;
        let run_identity = make_run_identity(
            &identity_config,
            request.sample_rate_hz,
            request.frequency_samples,
            request.output_path,
            RecoveryRunIdentity {
                config_sha256: &config_sha256,
                input_sha256_by_path: &input_sha256_by_path,
                measurement_curve_sha256: &measurement_curve_sha256,
                algorithm_version: ROOM_RECOVERY_ALGORITHM_VERSION,
                build_sha256: &build_sha256,
            },
        )?;

        fs::create_dir_all(request.directory).map_err(|error| {
            format!(
                "cannot create RoomEQ recovery directory {}: {error}",
                request.directory.display()
            )
        })?;
        let directory_metadata = fs::symlink_metadata(request.directory).map_err(|error| {
            format!(
                "cannot inspect RoomEQ recovery directory {}: {error}",
                request.directory.display()
            )
        })?;
        if directory_metadata.file_type().is_symlink() || !directory_metadata.is_dir() {
            return Err("RoomEQ recovery path must be a regular directory, not a symlink".into());
        }
        let lock_path = request.directory.join(ROOM_RECOVERY_LOCK_FILE_NAME);
        if fs::symlink_metadata(&lock_path).is_ok_and(|metadata| metadata.file_type().is_symlink())
        {
            return Err("RoomEQ recovery lock path cannot be a symbolic link".into());
        }
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|error| {
                format!("cannot open recovery lock {}: {error}", lock_path.display())
            })?;
        lock.try_lock().map_err(|error| {
            format!(
                "RoomEQ recovery directory is already active ({}): {error}",
                request.directory.display()
            )
        })?;

        crate::output_bundle::recover_output_bundle_transactions(request.output_path)
            .map_err(|error| format!("cannot reconcile RoomEQ output transactions: {error}"))?;

        let journal_path = request.directory.join(ROOM_RECOVERY_FILE_NAME);
        let loaded = read_journal(&journal_path)?;
        let mut already_committed = false;
        let mut process_start_evaluations = 0;
        let journal = match loaded {
            None if request.resume => {
                return Err(format!(
                    "cannot resume missing RoomEQ recovery file {}",
                    journal_path.display()
                ));
            }
            None => {
                let previous_output = capture_output_identity(request.output_path, false)?;
                let journal = RoomRecoveryJournal {
                    schema_version: ROOM_RECOVERY_SCHEMA_VERSION,
                    algorithm_version: ROOM_RECOVERY_ALGORITHM_VERSION.to_owned(),
                    build_sha256,
                    run_identity: run_identity.clone(),
                    channel_id: only_channel_name(&identity_config)?.to_owned(),
                    config_sha256,
                    input_sha256_by_path,
                    measurement_curve_sha256,
                    sample_rate_bits: format!("{:016x}", request.sample_rate_hz.to_bits()),
                    frequency_samples: request.frequency_samples,
                    status: RoomRecoveryStatus::Prepared,
                    attempt: 1,
                    recovery_count: 0,
                    last_resume_from: None,
                    logical_search_evaluations: 0,
                    checkpointed_search_evaluations_this_process: 0,
                    checkpoint: None,
                    checkpoint_run_identity: None,
                    stage_candidate: None,
                    previous_output,
                    output_intent: None,
                    failure_reason: None,
                };
                validate_journal(&journal)?;
                write_journal(&journal_path, &journal).map_err(|error| error.to_string())?;
                journal
            }
            Some(mut journal) => {
                validate_journal(&journal)?;
                if journal.run_identity != run_identity
                    || journal.algorithm_version != ROOM_RECOVERY_ALGORITHM_VERSION
                    || journal.build_sha256 != build_sha256
                    || journal.config_sha256 != config_sha256
                    || journal.input_sha256_by_path != input_sha256_by_path
                    || journal.measurement_curve_sha256 != measurement_curve_sha256
                    || journal.sample_rate_bits
                        != format!("{:016x}", request.sample_rate_hz.to_bits())
                    || journal.frequency_samples != request.frequency_samples
                    || journal.channel_id != only_channel_name(&identity_config)?
                {
                    return Err("RoomEQ recovery input/config/output identity mismatch".into());
                }
                if !request.resume {
                    return Err(
                        "RoomEQ recovery state already exists; pass --resume-recovery".into(),
                    );
                }
                if matches!(
                    journal.status,
                    RoomRecoveryStatus::Cancelled | RoomRecoveryStatus::Failed
                ) {
                    return Err(format!(
                        "RoomEQ recovery is terminal ({:?}); cancelled or failed runs cannot be resumed",
                        journal.status
                    ));
                }

                let current_output = capture_output_identity(request.output_path, false)?;
                if matches!(
                    journal.status,
                    RoomRecoveryStatus::Publishing | RoomRecoveryStatus::Committed
                ) {
                    let intent = journal
                        .output_intent
                        .as_ref()
                        .ok_or("publishing recovery state is missing its output intent")?;
                    if current_output.as_ref() == Some(&intent.intended) {
                        let validated = capture_output_identity(request.output_path, true)?;
                        if validated.as_ref() != Some(&intent.intended) {
                            return Err(
                                "published RoomEQ bundle no longer matches its manifested resources"
                                    .into(),
                            );
                        }
                        journal.status = RoomRecoveryStatus::Committed;
                        journal.failure_reason = None;
                        already_committed = true;
                    } else if journal.status == RoomRecoveryStatus::Committed {
                        return Err(
                            "committed RoomEQ output no longer matches its recorded identity"
                                .into(),
                        );
                    } else if current_output == intent.previous {
                        journal.status = RoomRecoveryStatus::StageComplete;
                        journal.output_intent = None;
                    } else {
                        return Err("RoomEQ output matches neither the prior nor intended recovery identity".into());
                    }
                } else if current_output != journal.previous_output {
                    return Err(
                        "canonical RoomEQ output changed since this recovery run began".into(),
                    );
                }

                if journal.status == RoomRecoveryStatus::StageComplete {
                    validate_stage_candidate(&journal, request.output_path)?;
                }

                if already_committed {
                    write_journal(&journal_path, &journal).map_err(|error| error.to_string())?;
                } else {
                    let interrupted = journal.status == RoomRecoveryStatus::Running;
                    if interrupted {
                        journal.status = RoomRecoveryStatus::Interrupted;
                        write_journal(&journal_path, &journal)
                            .map_err(|error| error.to_string())?;
                    }
                    journal.last_resume_from = Some(journal.status);
                    if journal.status != RoomRecoveryStatus::StageComplete {
                        journal.status = RoomRecoveryStatus::Running;
                    }
                    journal.attempt = journal.attempt.saturating_add(1);
                    if interrupted
                        || journal.last_resume_from == Some(RoomRecoveryStatus::Interrupted)
                    {
                        journal.recovery_count = journal.recovery_count.saturating_add(1);
                    }
                    journal.checkpointed_search_evaluations_this_process = 0;
                    process_start_evaluations = journal
                        .checkpoint
                        .as_ref()
                        .map(|state| state.checkpoint().evaluations)
                        .unwrap_or_default();
                    write_journal(&journal_path, &journal).map_err(|error| error.to_string())?;
                }
                journal
            }
        };

        Ok(Self {
            state: Arc::new(Mutex::new(SessionState {
                directory: request.directory.to_path_buf(),
                output_path: request.output_path.to_path_buf(),
                journal,
                process_start_evaluations,
                already_committed,
            })),
            _lock: Arc::new(lock),
        })
    }

    /// Whether recovery found that the intended publication had already completed.
    #[must_use]
    pub fn already_committed(&self) -> bool {
        self.state
            .lock()
            .map(|state| state.already_committed)
            .unwrap_or(false)
    }

    /// Current persisted recovery status.
    ///
    /// # Errors
    /// Returns an error if the session mutex was poisoned.
    pub fn status(&self) -> Result<RoomRecoveryStatus, String> {
        self.state
            .lock()
            .map(|state| state.journal.status)
            .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())
    }

    /// Cumulative exact DE search evaluations, including those from prior processes.
    ///
    /// # Errors
    /// Returns an error if the session mutex was poisoned.
    pub fn logical_search_evaluations(&self) -> Result<usize, String> {
        self.state
            .lock()
            .map(|state| state.journal.logical_search_evaluations)
            .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())
    }

    /// Barrier-confirmed DE search evaluations completed in this process.
    ///
    /// A killed process may have admitted work after its last generation
    /// barrier; that uncheckpointed work is intentionally not guessed.
    ///
    /// # Errors
    /// Returns an error if the session mutex was poisoned.
    pub fn checkpointed_search_evaluations_this_process(&self) -> Result<usize, String> {
        self.state
            .lock()
            .map(|state| state.journal.checkpointed_search_evaluations_this_process)
            .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())
    }

    /// Verify that a loaded configuration still identifies this session.
    ///
    /// # Errors
    /// Returns an error when config values or any declared input bytes changed.
    pub fn verify_configuration(
        &self,
        room_config: &RoomConfig,
        sample_rate_hz: f64,
        frequency_samples: usize,
    ) -> Result<(), String> {
        let mut room_config = room_config.clone();
        room_config.resolve_room_dimensions();
        validate_supported_config(&room_config, sample_rate_hz)?;
        if frequency_samples == 0 {
            return Err("RoomEQ recovery requires a positive frequency sample count".into());
        }
        let (config_sha256, input_sha256_by_path, measurement_curve_sha256) =
            config_and_input_identity(&room_config, false)?;
        let state = self
            .state
            .lock()
            .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())?;
        let run_identity = make_run_identity(
            &room_config,
            sample_rate_hz,
            frequency_samples,
            &state.output_path,
            RecoveryRunIdentity {
                config_sha256: &config_sha256,
                input_sha256_by_path: &input_sha256_by_path,
                measurement_curve_sha256: &measurement_curve_sha256,
                algorithm_version: &state.journal.algorithm_version,
                build_sha256: &state.journal.build_sha256,
            },
        )?;
        if run_identity != state.journal.run_identity
            || config_sha256 != state.journal.config_sha256
            || input_sha256_by_path != state.journal.input_sha256_by_path
            || measurement_curve_sha256 != state.journal.measurement_curve_sha256
            || state.journal.sample_rate_bits != format!("{:016x}", sample_rate_hz.to_bits())
            || state.journal.frequency_samples != frequency_samples
            || state.journal.channel_id != only_channel_name(&room_config)?
        {
            return Err("RoomEQ recovery input/config/output identity changed".into());
        }
        Ok(())
    }

    /// Freeze and verify the one numerical measurement used by this recovery run.
    ///
    /// The returned snapshot is the exact object the caller must pass to channel
    /// preparation. This prevents a preloaded curve from changing between the
    /// identity check and optimizer dispatch.
    ///
    /// # Errors
    /// Returns an error if loading fails or the loaded numerical curve differs
    /// from the curve bound at session creation.
    pub fn freeze_and_verify_measurement_source(
        &self,
        source: &MeasurementSource,
    ) -> Result<MeasurementSource, String> {
        let snapshot = autoeq_measurements::read::snapshot_source(source)
            .map_err(|error| format!("cannot freeze exact-recovery measurement: {error}"))?;
        let MeasurementSource::Single(single) = &snapshot else {
            return Err("exact RoomEQ recovery requires one frozen measurement source".into());
        };
        let MeasurementRef::Loaded {
            loaded_response, ..
        } = &single.measurement
        else {
            return Err("exact RoomEQ recovery measurement was not frozen before scoring".into());
        };
        let actual = curve_sha256(loaded_response)?;
        let state = self
            .state
            .lock()
            .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())?;
        if actual != state.journal.measurement_curve_sha256 {
            return Err("prepared RoomEQ measurement curve identity changed".into());
        }
        Ok(snapshot)
    }

    /// Return whether a finalized candidate is waiting for publication-only recovery.
    #[must_use]
    pub fn has_completed_stage(&self) -> bool {
        self.state
            .lock()
            .is_ok_and(|state| state.journal.status == RoomRecoveryStatus::StageComplete)
    }

    /// Prepare this run's durable candidate path before pipeline execution.
    ///
    /// The candidate directory is beside canonical output so A11 can publish
    /// on the same filesystem. An incomplete candidate for this locked run is
    /// removed before recomputation; a completed candidate must be reused.
    ///
    /// # Errors
    /// Returns an error for terminal/completed states or unsafe filesystem paths.
    pub fn prepare_stage_output(&self) -> Result<PathBuf, String> {
        let state = self
            .state
            .lock()
            .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())?;
        if state.journal.status == RoomRecoveryStatus::StageComplete {
            return Err("completed RoomEQ stage must be reused, not recomputed".into());
        }
        if matches!(
            state.journal.status,
            RoomRecoveryStatus::Cancelled
                | RoomRecoveryStatus::Failed
                | RoomRecoveryStatus::Committed
                | RoomRecoveryStatus::Publishing
        ) {
            return Err(format!(
                "cannot prepare RoomEQ stage output from {:?}",
                state.journal.status
            ));
        }
        let (directory, output) = stage_paths(&state.output_path, &state.journal.run_identity)?;
        match fs::symlink_metadata(&directory) {
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_dir() => {
                return Err("RoomEQ recovery stage path is not a regular directory".into());
            }
            Ok(_) => fs::remove_dir_all(&directory)
                .map_err(|error| format!("cannot clear incomplete RoomEQ stage: {error}"))?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(format!("cannot inspect RoomEQ stage path: {error}")),
        }
        fs::create_dir_all(&directory)
            .map_err(|error| format!("cannot create RoomEQ recovery stage: {error}"))?;
        Ok(output)
    }

    /// Return the validated durable candidate recorded by a completed stage.
    ///
    /// # Errors
    /// Returns an error if no completed stage exists or its files changed.
    pub fn completed_stage_output(&self) -> Result<PathBuf, String> {
        let state = self
            .state
            .lock()
            .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())?;
        if state.journal.status != RoomRecoveryStatus::StageComplete {
            return Err("RoomEQ recovery has no completed candidate stage".into());
        }
        let candidate = state
            .journal
            .stage_candidate
            .as_ref()
            .ok_or("RoomEQ completed stage is missing its candidate identity")?;
        validate_stage_candidate(&state.journal, &state.output_path)?;
        Ok(candidate.path.clone())
    }

    /// Build the exact-DE options used by the supported single-channel pass.
    ///
    /// The callback atomically stores both the checkpoint and its typed
    /// workflow disposition. A successful callback return is the caller's
    /// durability acknowledgement.
    ///
    /// # Errors
    /// Returns an error for a terminal session, invalid checkpoint identity,
    /// or a poisoned recovery state.
    pub fn exact_de_options(&self) -> Result<ExactDERecoveryOptions, String> {
        let state = self
            .state
            .lock()
            .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())?;
        if matches!(
            state.journal.status,
            RoomRecoveryStatus::Cancelled
                | RoomRecoveryStatus::Failed
                | RoomRecoveryStatus::Committed
        ) {
            return Err(format!(
                "cannot start exact DE from terminal RoomEQ recovery state {:?}",
                state.journal.status
            ));
        }
        let checkpoint = state.journal.checkpoint.clone();
        if checkpoint
            .as_ref()
            .is_some_and(is_callback_cancelled_checkpoint)
        {
            return Err("RoomEQ exact checkpoint records terminal observer cancellation".into());
        }
        let run_identity = state.journal.run_identity.clone();
        drop(state);
        let session = self.clone();
        ExactDERecoveryOptions::new(
            run_identity,
            checkpoint,
            Box::new(move |checkpoint| session.record_checkpoint(checkpoint)),
        )
    }

    /// Mark the complete RoomPipeline result as ready for native-bundle staging.
    ///
    /// # Errors
    /// Returns an error if no finalized successful exact checkpoint exists,
    /// if cancellation was recorded, or if persisting the state fails.
    pub fn mark_stage_complete(&self, staged_output_path: &Path) -> Result<(), String> {
        let expected_path = {
            let state = self
                .state
                .lock()
                .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())?;
            stage_paths(&state.output_path, &state.journal.run_identity)?.1
        };
        if staged_output_path != expected_path {
            return Err("completed RoomEQ candidate is outside its run-owned stage path".into());
        }
        let identity = capture_output_identity(staged_output_path, true)?
            .ok_or("completed RoomEQ stage has no native output bundle")?;
        self.update_journal(|journal| {
            if !allows_stage_complete(journal.status) {
                return Err(format!(
                    "cannot mark RoomEQ stage complete from {:?}",
                    journal.status
                ));
            }
            if journal.checkpoint.as_ref().is_none_or(|state| {
                state.checkpoint().terminal.as_ref().is_none_or(|terminal| {
                    !terminal.finalized || terminal.message == CALLBACK_STOP_MESSAGE
                })
            }) {
                return Err(
                    "RoomEQ stage completion requires a finalized, non-cancelled DE checkpoint"
                        .into(),
                );
            }
            let candidate = StageCandidate {
                path: staged_output_path.to_path_buf(),
                identity,
            };
            if journal.status == RoomRecoveryStatus::StageComplete
                && journal.stage_candidate.as_ref() != Some(&candidate)
            {
                return Err("completed RoomEQ stage identity changed".into());
            }
            journal.stage_candidate = Some(candidate);
            journal.status = RoomRecoveryStatus::StageComplete;
            journal.failure_reason = None;
            Ok(())
        })
    }

    /// Publish the validated staged candidate only while the canonical output
    /// still matches the prior identity captured when this recovery run opened.
    ///
    /// A11 repeats that comparison while holding its canonical-path lock through
    /// the native-bundle transaction.
    ///
    /// # Errors
    /// Returns an error if the candidate, publication intent, or prior output
    /// identity changed, or if the atomic bundle transaction fails.
    pub fn publish_candidate_output(&self, staged_output_path: &Path) -> Result<(), String> {
        self.mark_publishing(staged_output_path)?;
        let (output_path, expected_previous, intended) = {
            let state = self
                .state
                .lock()
                .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())?;
            let intent = state
                .journal
                .output_intent
                .as_ref()
                .ok_or("RoomEQ recovery publication intent was not recorded")?;
            (
                state.output_path.clone(),
                intent.previous.clone(),
                intent.intended.clone(),
            )
        };
        if capture_output_identity(&output_path, false)?.as_ref() == Some(&intended) {
            return Ok(());
        }
        crate::output_bundle::publish_output_bundle_from_if_previous(
            staged_output_path,
            &output_path,
            expected_previous,
        )
        .map_err(|error| format!("cannot publish recovered RoomEQ bundle: {error:#}"))
    }

    /// Record an ordinary workflow failure while preserving terminal cancellation.
    ///
    /// # Errors
    /// Returns an error when the journal cannot be atomically updated.
    pub fn mark_failed(&self, reason: &str) -> Result<(), String> {
        let bounded_reason = reason
            .chars()
            .take(MAX_RECOVERY_ERROR_CHARS)
            .collect::<String>();
        self.update_journal(|journal| {
            if preserves_failure_status(journal.status) {
                // Preserve terminal or reconcilable publication state.
                journal.failure_reason = Some(bounded_reason);
            } else {
                journal.status = RoomRecoveryStatus::Failed;
                journal.failure_reason = Some(bounded_reason);
            }
            Ok(())
        })
    }

    /// Record a terminal CLI/user cancellation without publishing a candidate.
    ///
    /// # Errors
    /// Returns an error when the journal cannot be atomically updated.
    pub fn mark_cancelled(&self, reason: &str) -> Result<(), String> {
        let bounded_reason = reason
            .chars()
            .take(MAX_RECOVERY_ERROR_CHARS)
            .collect::<String>();
        self.update_journal(|journal| {
            match journal.status {
                RoomRecoveryStatus::Committed
                | RoomRecoveryStatus::Publishing
                | RoomRecoveryStatus::Cancelled
                | RoomRecoveryStatus::Failed => {
                    journal.failure_reason = Some(bounded_reason);
                }
                _ => {
                    journal.status = RoomRecoveryStatus::Cancelled;
                    journal.failure_reason = Some(bounded_reason);
                }
            }
            Ok(())
        })
    }

    /// Persist the exact graph and manifest identities before native publication.
    ///
    /// # Errors
    /// Returns an error unless RoomPipeline is complete and the staged A11 bundle
    /// has both a graph and integrity manifest.
    pub fn mark_publishing(&self, staged_output_path: &Path) -> Result<(), String> {
        let staged = capture_output_identity(staged_output_path, true)?
            .ok_or("staged RoomEQ bundle is missing its native graph")?;
        let (output_path, expected_previous, current_intent) = {
            let state = self
                .state
                .lock()
                .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())?;
            (
                state.output_path.clone(),
                state.journal.previous_output.clone(),
                state.journal.output_intent.clone(),
            )
        };
        let current = capture_output_identity(&output_path, false)?;
        if current != expected_previous
            && !current_intent
                .as_ref()
                .is_some_and(|intent| current.as_ref() == Some(&intent.intended))
        {
            return Err("canonical RoomEQ output changed since this recovery run began".into());
        }
        self.update_journal(|journal| {
            if !allows_mark_publishing(journal.status) {
                return Err(format!(
                    "cannot publish RoomEQ recovery state {:?}; expected StageComplete or Publishing",
                    journal.status
                ));
            }
            let candidate = journal
                .stage_candidate
                .as_ref()
                .ok_or("RoomEQ publication has no durable completed stage")?;
            if candidate.path != staged_output_path || candidate.identity != staged {
                return Err("RoomEQ staged candidate changed before publication".into());
            }
            let intent = OutputIntent {
                previous: journal.previous_output.clone(),
                intended: staged,
            };
            if journal.status == RoomRecoveryStatus::Publishing
                && journal.output_intent.as_ref() != Some(&intent)
            {
                return Err("RoomEQ publication intent changed during retry".into());
            }
            journal.output_intent = Some(intent);
            journal.status = RoomRecoveryStatus::Publishing;
            Ok(())
        })
    }

    /// Verify the canonical graph/manifest pair and mark publication committed.
    ///
    /// # Errors
    /// Returns an error if output bytes differ from the durably recorded intent.
    pub fn mark_committed(&self) -> Result<(), String> {
        let current = {
            let state = self
                .state
                .lock()
                .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())?;
            capture_output_identity(&state.output_path, true)?
        };
        let current = current.ok_or("canonical RoomEQ bundle is missing")?;
        self.update_journal(|journal| {
            if !allows_mark_committed(journal.status) {
                return Err(format!(
                    "cannot mark RoomEQ publication committed from {:?}",
                    journal.status
                ));
            }
            let intent = journal
                .output_intent
                .as_ref()
                .ok_or("RoomEQ publication has no recorded output intent")?;
            if intent.intended != current {
                return Err(
                    "published RoomEQ graph or manifest differs from the staged intent".into(),
                );
            }
            journal.status = RoomRecoveryStatus::Committed;
            journal.failure_reason = None;
            Ok(())
        })?;
        if let Ok(mut state) = self.state.lock() {
            state.already_committed = true;
        }
        Ok(())
    }

    pub(super) fn record_checkpoint(
        &self,
        saved_state: &ExactDERecoveryState,
    ) -> Result<(), String> {
        let checkpoint = saved_state.checkpoint();
        let mut session_state = self
            .state
            .lock()
            .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())?;
        if matches!(
            session_state.journal.status,
            RoomRecoveryStatus::Failed
                | RoomRecoveryStatus::Publishing
                | RoomRecoveryStatus::Committed
        ) {
            return Err(format!(
                "cannot write a DE checkpoint after RoomEQ recovery entered {:?}",
                session_state.journal.status
            ));
        }
        let incoming_cancelled = is_callback_cancelled_checkpoint(saved_state);
        if session_state.journal.status == RoomRecoveryStatus::Cancelled {
            let Some(previous) = session_state.journal.checkpoint.as_ref() else {
                return Err("RoomEQ recovery already recorded terminal cancellation".into());
            };
            if !is_callback_cancelled_checkpoint(previous) {
                return Err("RoomEQ recovery already recorded terminal cancellation".into());
            }
            let (Some(previous_terminal), Some(incoming_terminal)) =
                (&previous.checkpoint().terminal, &checkpoint.terminal)
            else {
                return Err("RoomEQ recovery already recorded terminal cancellation".into());
            };
            if !incoming_cancelled
                || checkpoint.evaluations != previous.checkpoint().evaluations
                || checkpoint.generation < previous.checkpoint().generation
                || (previous_terminal.finalized && !incoming_terminal.finalized)
                || incoming_terminal.polish_evaluations < previous_terminal.polish_evaluations
            {
                return Err("RoomEQ recovery already recorded terminal cancellation".into());
            }
        }
        let checkpoint_run_identity = saved_state.run_identity().to_owned();
        saved_state.check_compatible(&checkpoint_run_identity)?;
        let mut next = session_state.journal.clone();
        next.logical_search_evaluations = checkpoint.evaluations.saturating_add(
            checkpoint
                .terminal
                .as_ref()
                .map(|terminal| terminal.polish_evaluations)
                .unwrap_or_default(),
        );
        next.checkpointed_search_evaluations_this_process = checkpoint
            .evaluations
            .saturating_sub(session_state.process_start_evaluations);
        next.status = if checkpoint
            .terminal
            .as_ref()
            .is_some_and(|terminal| terminal.message == CALLBACK_STOP_MESSAGE)
        {
            RoomRecoveryStatus::Cancelled
        } else if checkpoint
            .terminal
            .as_ref()
            .is_some_and(|terminal| terminal.finalized)
        {
            RoomRecoveryStatus::OptimizerComplete
        } else {
            RoomRecoveryStatus::Running
        };
        next.failure_reason = None;
        next.checkpoint = Some(saved_state.clone());
        next.checkpoint_run_identity = Some(checkpoint_run_identity);
        validate_journal(&next)?;
        let journal_path = session_state.directory.join(ROOM_RECOVERY_FILE_NAME);
        write_journal(&journal_path, &next)
            .map_err(|error| format!("cannot durably store RoomEQ checkpoint/journal: {error}"))?;
        session_state.journal = next;
        Ok(())
    }

    pub(super) fn update_journal(
        &self,
        update: impl FnOnce(&mut RoomRecoveryJournal) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| "RoomEQ recovery session state was poisoned".to_owned())?;
        let mut next = state.journal.clone();
        update(&mut next)?;
        validate_journal(&next)?;
        let path = state.directory.join(ROOM_RECOVERY_FILE_NAME);
        write_journal(&path, &next)
            .map_err(|error| format!("cannot atomically update RoomEQ recovery state: {error}"))?;
        state.journal = next;
        Ok(())
    }
}
