
use super::consts::CALLBACK_STOP_MESSAGE;
use super::consts::ROOM_RECOVERY_ALGORITHM_VERSION;
use super::consts::ROOM_RECOVERY_SCHEMA_VERSION;
use super::is::is_callback_cancelled_checkpoint;
use super::is::is_sha256;
use super::helpers::stage_paths;
use super::types::RoomRecoveryJournal;
use super::types::RoomRecoveryStatus;
use super::types::capture_output_identity;
use autoeq_core::MeasurementSource;
use roomeq_model::{ProcessingMode, RoomConfig, SpeakerConfig};
use std::path::Path;

pub(super) fn validate_supported_config(
    config: &RoomConfig,
    sample_rate_hz: f64,
) -> Result<(), String> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err("RoomEQ recovery sample rate must be finite and positive".into());
    }
    if config.speakers.len() != 1 {
        return Err("RoomEQ exact recovery supports exactly one generic channel".into());
    }
    if config.system.is_some() {
        return Err("RoomEQ exact recovery does not support a system topology".into());
    }
    let speaker = config
        .speakers
        .values()
        .next()
        .ok_or("RoomEQ exact recovery requires one configured speaker")?;
    let SpeakerConfig::Single(source) = speaker else {
        return Err("RoomEQ exact recovery supports only a generic single-channel source".into());
    };
    if !matches!(source, MeasurementSource::Single(_)) {
        return Err("RoomEQ exact recovery supports exactly one measurement curve".into());
    }
    if config.optimizer.processing_mode != ProcessingMode::LowLatency {
        return Err("RoomEQ exact recovery requires LowLatency processing".into());
    }
    if !config.optimizer.algorithm.eq_ignore_ascii_case("autoeq:de") {
        return Err("RoomEQ exact recovery supports only the autoeq:de backend".into());
    }
    if config.optimizer.seed.is_none() {
        return Err("RoomEQ exact recovery requires an explicit optimizer seed".into());
    }
    if config.optimizer.num_filters == 0 {
        return Err("RoomEQ exact recovery requires at least one PEQ filter".into());
    }
    if config.optimizer.refine {
        return Err("RoomEQ exact recovery does not support local refinement".into());
    }
    if config.optimizer.min_filter_improvement > 0.0 && config.optimizer.num_filters > 1 {
        return Err("RoomEQ exact recovery does not support adaptive filter selection".into());
    }
    if config.optimizer.multi_measurement.is_some() {
        return Err("RoomEQ exact recovery does not support multi-measurement objectives".into());
    }
    if config
        .optimizer
        .schroeder_split
        .as_ref()
        .is_some_and(|split| split.enabled)
    {
        return Err("RoomEQ exact recovery does not support a Schroeder split".into());
    }
    Ok(())
}

pub(super) fn validate_stage_candidate(
    journal: &RoomRecoveryJournal,
    canonical_output_path: &Path,
) -> Result<(), String> {
    let candidate = journal
        .stage_candidate
        .as_ref()
        .ok_or("completed RoomEQ stage is missing its candidate identity")?;
    let expected = stage_paths(canonical_output_path, &journal.run_identity)?.1;
    if candidate.path != expected {
        return Err("RoomEQ staged candidate path does not match its run identity".into());
    }
    let actual = capture_output_identity(&candidate.path, true)?
        .ok_or("RoomEQ staged candidate bundle is missing")?;
    if actual != candidate.identity {
        return Err("RoomEQ staged candidate graph or manifested resources changed".into());
    }
    Ok(())
}

pub(super) fn validate_journal(journal: &RoomRecoveryJournal) -> Result<(), String> {
    if journal.schema_version != ROOM_RECOVERY_SCHEMA_VERSION {
        return Err(format!(
            "unsupported RoomEQ recovery schema {}; expected {ROOM_RECOVERY_SCHEMA_VERSION}",
            journal.schema_version
        ));
    }
    if journal.run_identity.trim().is_empty() || journal.channel_id.trim().is_empty() {
        return Err("RoomEQ recovery journal is missing run or channel identity".into());
    }
    if journal.algorithm_version != ROOM_RECOVERY_ALGORITHM_VERSION {
        return Err("unsupported RoomEQ recovery algorithm version".into());
    }
    if !is_sha256(&journal.build_sha256) {
        return Err("RoomEQ recovery journal has an invalid executable build identity".into());
    }
    if let Some(state) = &journal.checkpoint {
        let checkpoint_run_identity = journal
            .checkpoint_run_identity
            .as_deref()
            .ok_or("RoomEQ recovery checkpoint is missing its prepared-objective identity")?;
        state.check_compatible(checkpoint_run_identity)?;
        if state.checkpoint().build_identity != journal.build_sha256 {
            return Err("RoomEQ recovery build identity disagrees with the DE checkpoint".into());
        }
        let logical = state.checkpoint().evaluations.saturating_add(
            state
                .checkpoint()
                .terminal
                .as_ref()
                .map(|terminal| terminal.polish_evaluations)
                .unwrap_or_default(),
        );
        if journal.logical_search_evaluations != logical {
            return Err(
                "RoomEQ recovery logical evaluation count disagrees with DE checkpoint".into(),
            );
        }
        let callback_cancelled = is_callback_cancelled_checkpoint(state);
        if callback_cancelled && journal.status != RoomRecoveryStatus::Cancelled {
            return Err(
                "RoomEQ recovery status disagrees with checkpoint terminal disposition".into(),
            );
        }
    } else {
        if journal.logical_search_evaluations != 0 {
            return Err(
                "RoomEQ recovery journal reports evaluations without a DE checkpoint".into(),
            );
        }
        if journal.checkpoint_run_identity.is_some() {
            return Err(
                "RoomEQ recovery journal has checkpoint identity without a checkpoint".into(),
            );
        }
    }
    if matches!(
        journal.status,
        RoomRecoveryStatus::OptimizerComplete
            | RoomRecoveryStatus::StageComplete
            | RoomRecoveryStatus::Publishing
            | RoomRecoveryStatus::Committed
    ) && journal.checkpoint.as_ref().is_none_or(|state| {
        state
            .checkpoint()
            .terminal
            .as_ref()
            .is_none_or(|terminal| !terminal.finalized || terminal.message == CALLBACK_STOP_MESSAGE)
    }) {
        return Err(format!(
            "RoomEQ recovery status {:?} requires a finalized successful DE checkpoint",
            journal.status
        ));
    }
    let publication_state = matches!(
        journal.status,
        RoomRecoveryStatus::Publishing | RoomRecoveryStatus::Committed
    );
    if publication_state != journal.output_intent.is_some() {
        return Err(format!(
            "RoomEQ recovery status {:?} has inconsistent publication intent",
            journal.status
        ));
    }
    let completed_stage = matches!(
        journal.status,
        RoomRecoveryStatus::StageComplete
            | RoomRecoveryStatus::Publishing
            | RoomRecoveryStatus::Committed
    );
    if completed_stage != journal.stage_candidate.is_some()
        && !(journal.status == RoomRecoveryStatus::Cancelled && journal.stage_candidate.is_some())
    {
        return Err(format!(
            "RoomEQ recovery status {:?} has inconsistent staged-candidate identity",
            journal.status
        ));
    }
    if let (Some(candidate), Some(intent)) = (&journal.stage_candidate, &journal.output_intent)
        && candidate.identity != intent.intended
    {
        return Err("RoomEQ output intent disagrees with completed stage identity".into());
    }
    Ok(())
}
