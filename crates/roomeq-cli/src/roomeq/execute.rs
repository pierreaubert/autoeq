
use super::consts::RUN_MANIFEST_VERSION;
use super::consts::RUN_STATUS_COMPLETE;
use super::consts::RUN_STATUS_PARTIAL;
use super::consts::RUN_STATUS_REJECTED;
use super::consts::export_preflight_warnings;
use super::helpers::create_progress_observer;
use super::helpers::partial_export_diagnostic;
use super::helpers::publish_attempt_output_bundle;
use super::helpers::retain_attempt_diagnostics;
use super::read::read_saved_outcome;
use super::require::require_output_playback_approval;
use super::resolve::resolve_optimization_destinations;
use super::run::append_run_log;
use super::run::owned_assets;
use super::run_manifest::persist_run_manifest_best_effort;
use super::run_manifest::relocate_published_run_manifest;
use super::summarize::summarize_run;
use super::types::BundleOptions;
use super::types::FallbackAttemptOutcome;
use super::types::FallbackCandidateRequest;
use super::types::RunManifest;
use super::types::record_fallback_provenance;
use super::types::select_fallback_winner;
use anyhow::{Context, Result, anyhow};
use log::{info, warn};
use roomeq_workflow::export_formats::external_export_supported;
use roomeq_model::DspChainOutput;
use roomeq_workflow::final_ledger::finalize_native_output;
use roomeq_workflow::{
    ExportFormat, RoomPipeline, RoomPipelineRequest, load_config_with_frequency_samples,
    output_bundle::{self as bundle, FsArtifactStore},
};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) fn execute_fallback_candidate(request: FallbackCandidateRequest) -> Result<()> {
    execute_optimization_candidate(
        request.sample_rate,
        request.freq_samples,
        request.config_path,
        request.output_path,
        request.override_config,
        None,
        None,
        None,
        BundleOptions {
            prediction_manifest: None,
            dest_dir: None,
            baseline_graph: None,
            calibration_id: None,
            stimulus_hash: None,
            seats: None,
        },
        request.shutdown,
        None,
    )
}

/// Try the primary override plus fallbacks in order; ship the winner.
///
/// Stops at the first accepted outcome. A first-unchanged result stays in its
/// private attempt directory until all overrides finish. No attempt mutates
/// the canonical bundle before a winner is selected.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_with_fallback<F>(
    sample_rate: f64,
    freq_samples: usize,
    config_path: PathBuf,
    output_path: PathBuf,
    override_config: Option<PathBuf>,
    fallback_overrides: Vec<PathBuf>,
    shutdown: Arc<AtomicBool>,
    mut run_candidate: F,
) -> Result<()>
where
    F: FnMut(FallbackCandidateRequest) -> Result<()>,
{
    let mut attempts: Vec<Option<PathBuf>> = vec![override_config];
    attempts.extend(fallback_overrides.into_iter().map(Some));
    attempts.dedup();
    for attempt in attempts.iter().flatten() {
        if !attempt.is_file() {
            anyhow::bail!("Fallback override does not exist: {}", attempt.display());
        }
    }
    let outcome_of = |over: &Option<PathBuf>| match over {
        Some(path) => path.display().to_string(),
        None => "(no override)".to_string(),
    };
    let parent = output_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("Failed to create output directory {parent:?}"))?;
    let file_name = output_path
        .file_name()
        .ok_or_else(|| anyhow!("Output path must include a file name"))?;
    let mut cached_unchanged: Option<(tempfile::TempDir, PathBuf)> = None;
    let mut rejected_diagnostics: Vec<(tempfile::TempDir, PathBuf)> = Vec::new();
    let mut outcomes: Vec<FallbackAttemptOutcome> = Vec::with_capacity(attempts.len());
    for (index, attempt_override) in attempts.iter().enumerate() {
        if shutdown.load(Ordering::Acquire) {
            anyhow::bail!("RoomEQ optimization cancelled before fallback attempt");
        }
        info!(
            "Fallback attempt {}/{}: override {}",
            index + 1,
            attempts.len(),
            outcome_of(attempt_override)
        );
        let attempt_dir = tempfile::Builder::new()
            .prefix(".roomeq-fallback-")
            .tempdir_in(parent)
            .with_context(|| format!("Failed to stage fallback attempt beside {output_path:?}"))?;
        let attempt_path = attempt_dir.path().join(file_name);
        let attempt_result = run_candidate(FallbackCandidateRequest {
            sample_rate,
            freq_samples,
            config_path: config_path.clone(),
            output_path: attempt_path.clone(),
            override_config: attempt_override.clone(),
            shutdown: Arc::clone(&shutdown),
        });
        if !attempt_path.is_file() {
            let error = attempt_result.err().unwrap_or_else(|| {
                anyhow!("fallback attempt completed without publishing its candidate bundle")
            });
            let mut retained =
                retain_attempt_diagnostics(std::mem::take(&mut rejected_diagnostics));
            if let Some((unchanged_dir, unchanged_path)) = cached_unchanged.take() {
                let _ = unchanged_dir.keep();
                retained.push(unchanged_path);
            }
            return Err(error).with_context(|| {
                format!(
                    "Fallback attempt {}/{} left no candidate; canonical output is unchanged. Retained diagnostics: {retained:?}",
                    index + 1,
                    attempts.len()
                )
            });
        }
        let outcome = read_saved_outcome(&attempt_path);
        outcomes.push(outcome);
        append_run_log(
            &attempt_path,
            &[format!(
                "fallback: attempt {}/{} outcome {outcome:?}",
                index + 1,
                attempts.len()
            )],
        )?;
        match outcome {
            FallbackAttemptOutcome::Accepted => {
                info!(
                    "Fallback selected attempt {}/{} (accepted).",
                    index + 1,
                    attempts.len()
                );
                append_run_log(
                    &attempt_path,
                    &[format!(
                        "fallback: selected attempt {}/{} override {}",
                        index + 1,
                        attempts.len(),
                        outcome_of(attempt_override)
                    )],
                )?;
                if shutdown.load(Ordering::Acquire) {
                    anyhow::bail!("RoomEQ optimization cancelled before fallback publication");
                }
                if let Err(error) = bundle::publish_output_bundle_from(&attempt_path, &output_path)
                {
                    let retained = attempt_dir.keep();
                    let mut diagnostics =
                        retain_attempt_diagnostics(std::mem::take(&mut rejected_diagnostics));
                    diagnostics.push(retained.join(file_name));
                    return Err(anyhow::Error::msg(error.to_string()).context(format!(
                        "could not publish accepted fallback; canonical output was preserved. Retained diagnostics: {diagnostics:?}"
                    )));
                }
                relocate_published_run_manifest(&attempt_path, &output_path, None, None);
                record_fallback_provenance(
                    &output_path,
                    Some(index),
                    &attempts,
                    index + 1,
                    &outcome_of,
                );
                let retained_diagnostics = retain_attempt_diagnostics(rejected_diagnostics);
                if !retained_diagnostics.is_empty() {
                    append_run_log(
                        &output_path,
                        &retained_diagnostics
                            .iter()
                            .map(|path| {
                                format!("fallback: rejected attempt retained at {}", path.display())
                            })
                            .collect::<Vec<_>>(),
                    )?;
                }
                return Ok(());
            }
            FallbackAttemptOutcome::Unchanged if cached_unchanged.is_none() => {
                cached_unchanged = Some((attempt_dir, attempt_path));
            }
            FallbackAttemptOutcome::NotShippable => {
                rejected_diagnostics.push((attempt_dir, attempt_path));
            }
            FallbackAttemptOutcome::Unchanged => {}
        }
    }
    if let Some(winner) = select_fallback_winner(&outcomes)
        && outcomes[winner] == FallbackAttemptOutcome::Unchanged
        && let Some((unchanged_dir, unchanged_path)) = cached_unchanged
    {
        append_run_log(
            &unchanged_path,
            &[format!(
                "fallback: selected unchanged attempt {}/{} (no accepted outcome)",
                winner + 1,
                attempts.len()
            )],
        )?;
        info!(
            "Fallback selected unchanged attempt {}/{}.",
            winner + 1,
            attempts.len()
        );
        if shutdown.load(Ordering::Acquire) {
            anyhow::bail!("RoomEQ optimization cancelled before unchanged fallback publication");
        }
        if let Err(error) = bundle::publish_output_bundle_from(&unchanged_path, &output_path) {
            let retained = unchanged_dir.keep();
            let mut diagnostics =
                retain_attempt_diagnostics(std::mem::take(&mut rejected_diagnostics));
            diagnostics.push(retained.join(file_name));
            return Err(anyhow::Error::msg(error.to_string()).context(format!(
                "could not publish unchanged fallback; canonical output was preserved. Retained diagnostics: {diagnostics:?}"
            )));
        }
        relocate_published_run_manifest(&unchanged_path, &output_path, None, None);
        let ran = attempts.len();
        record_fallback_provenance(&output_path, Some(winner), &attempts, ran, &outcome_of);
        let retained_diagnostics = retain_attempt_diagnostics(rejected_diagnostics);
        if !retained_diagnostics.is_empty() {
            append_run_log(
                &output_path,
                &retained_diagnostics
                    .iter()
                    .map(|path| {
                        format!("fallback: rejected attempt retained at {}", path.display())
                    })
                    .collect::<Vec<_>>(),
            )?;
        }
        return Ok(());
    }
    let ran = attempts.len();
    record_fallback_provenance(&output_path, None, &attempts, ran, &outcome_of);
    let retained_diagnostics = retain_attempt_diagnostics(rejected_diagnostics);
    append_run_log(
        &output_path,
        &std::iter::once(
            "fallback: no attempt approved playback; canonical output was preserved.".to_string(),
        )
        .chain(
            retained_diagnostics
                .iter()
                .map(|path| format!("fallback: rejected attempt retained at {}", path.display())),
        )
        .collect::<Vec<_>>(),
    )?;
    Err(anyhow!(
        "Fallback exhausted ({} attempts, outcomes: {outcomes:?}); no approved playback result. Retained diagnostics: {retained_diagnostics:?}",
        attempts.len(),
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_optimization(
    sample_rate: f64,
    freq_samples: usize,
    config_path: PathBuf,
    output_path: PathBuf,
    override_config_path: Option<PathBuf>,
    export_format: Option<ExportFormat>,
    export_path: Option<PathBuf>,
    bundle_options: BundleOptions,
    shutdown: Arc<AtomicBool>,
    recovery_dir: Option<PathBuf>,
    resume_recovery: bool,
) -> Result<()> {
    let (output_path, final_export_path) =
        resolve_optimization_destinations(&output_path, export_format, export_path.as_deref())?;
    let recovery = if let Some(directory) = recovery_dir.as_deref() {
        anyhow::ensure!(
            final_export_path.is_none() && bundle_options.dest_dir.is_none(),
            "exact RoomEQ recovery does not support external exports or verification bundles"
        );
        let (room_config, _, _) = load_config_with_frequency_samples(
            &config_path,
            override_config_path.as_deref(),
            freq_samples,
        )?;
        let session = roomeq_workflow::room_recovery::RoomRecoverySession::open(
            roomeq_workflow::room_recovery::RoomRecoveryOpen {
                directory,
                output_path: &output_path,
                room_config: &room_config,
                sample_rate_hz: sample_rate,
                frequency_samples: freq_samples,
                resume: resume_recovery,
            },
        )
        .map_err(|message| anyhow!(message))?;
        if session.already_committed() {
            let bytes = std::fs::read(&output_path).with_context(|| {
                format!("Failed to read committed RoomEQ output {output_path:?}")
            })?;
            let output: DspChainOutput = serde_json::from_slice(&bytes).with_context(|| {
                format!("Committed RoomEQ output is invalid JSON: {output_path:?}")
            })?;
            require_output_playback_approval(&output)?;
            return Ok(());
        }
        Some(session)
    } else {
        anyhow::ensure!(
            !resume_recovery,
            "--resume-recovery requires --recovery-dir"
        );
        None
    };
    let file_name = output_path
        .file_name()
        .ok_or_else(|| anyhow!("Output path must include a file name"))?;
    let stage_complete = recovery
        .as_ref()
        .is_some_and(|session| session.has_completed_stage());
    let (attempt_output, attempt_dir) = match recovery.as_ref() {
        Some(session) if stage_complete => (
            session
                .completed_stage_output()
                .map_err(|message| anyhow!(message))?,
            None,
        ),
        Some(session) => (
            session
                .prepare_stage_output()
                .map_err(|message| anyhow!(message))?,
            None,
        ),
        None => {
            let parent = output_path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| std::path::Path::new("."));
            let attempt_dir = tempfile::Builder::new()
                .prefix(".roomeq-attempt-")
                .tempdir_in(parent)
                .with_context(|| {
                    format!("Failed to stage RoomEQ attempt beside {output_path:?}")
                })?;
            (attempt_dir.path().join(file_name), Some(attempt_dir))
        }
    };
    let staged_export_path = if let Some(destination) = &final_export_path {
        let export_name = destination
            .file_name()
            .ok_or_else(|| anyhow!("External export path must include a file name"))?;
        let attempt_parent = attempt_output
            .parent()
            .ok_or_else(|| anyhow!("candidate output has no parent directory"))?;
        let directory = attempt_parent.join("external-export");
        std::fs::create_dir_all(&directory)
            .with_context(|| format!("Failed to create export staging directory {directory:?}"))?;
        Some(directory.join(export_name))
    } else {
        None
    };
    let candidate_result = if stage_complete {
        Ok(())
    } else {
        execute_optimization_candidate(
            sample_rate,
            freq_samples,
            config_path,
            attempt_output.clone(),
            override_config_path,
            export_format,
            staged_export_path.clone(),
            final_export_path.clone(),
            bundle_options,
            Arc::clone(&shutdown),
            recovery.clone(),
        )
    };
    if let Err(error) = candidate_result {
        if let Some(session) = recovery.as_ref() {
            if shutdown.load(Ordering::Acquire) {
                let _ = session.mark_cancelled("shutdown observed during RoomEQ optimization");
            } else {
                let _ = session.mark_failed(&format!("{error:#}"));
            }
        }
        if attempt_output.is_file()
            && let Some(attempt_dir) = attempt_dir
        {
            let retained_dir = attempt_dir.keep();
            return Err(error.context(format!(
                "canonical output was preserved; diagnostic attempt retained at {:?}",
                retained_dir.join(file_name)
            )));
        }
        return Err(error);
    }
    if !stage_complete && let Some(session) = recovery.as_ref() {
        session
            .mark_stage_complete(&attempt_output)
            .map_err(|message| anyhow!(message))?;
    }
    if shutdown.load(Ordering::Acquire) {
        if let Some(session) = recovery.as_ref() {
            session
                .mark_cancelled("shutdown observed before RoomEQ bundle publication")
                .map_err(|message| anyhow!(message))?;
        }
        anyhow::bail!("RoomEQ optimization cancelled before candidate publication");
    }
    let publish_result = match recovery.as_ref() {
        Some(session) => session
            .publish_candidate_output(&attempt_output)
            .map_err(|message| anyhow!(message)),
        None => publish_attempt_output_bundle(
            &attempt_output,
            &output_path,
            staged_export_path.as_deref(),
            final_export_path.as_deref(),
        ),
    };
    if let Err(error) = publish_result {
        if let Some(attempt_dir) = attempt_dir {
            let retained_dir = attempt_dir.keep();
            return Err(error.context(format!(
                "canonical output was preserved; publish candidate retained at {:?}",
                retained_dir.join(file_name)
            )));
        }
        return Err(error.context(format!(
            "canonical output was preserved; durable recovery candidate remains at {:?}",
            attempt_output
        )));
    }
    relocate_published_run_manifest(
        &attempt_output,
        &output_path,
        final_export_path.as_deref(),
        staged_export_path.as_deref(),
    );
    if let Some(session) = recovery.as_ref() {
        session
            .mark_committed()
            .map_err(|message| anyhow!(message))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_optimization_candidate(
    sample_rate: f64,
    freq_samples: usize,
    config_path: PathBuf,
    output_path: PathBuf,
    override_config_path: Option<PathBuf>,
    export_format: Option<ExportFormat>,
    staged_export_path: Option<PathBuf>,
    export_destination_path: Option<PathBuf>,
    bundle_options: BundleOptions,
    shutdown: Arc<AtomicBool>,
    recovery: Option<roomeq_workflow::room_recovery::RoomRecoverySession>,
) -> Result<()> {
    let has_override = override_config_path.is_some();
    // Load room configuration
    info!("Loading room configuration from {:?}", config_path);

    let (room_config, config_dir, _validation) = load_config_with_frequency_samples(
        &config_path,
        override_config_path.as_deref(),
        freq_samples,
    )?;
    if let Some(format) = export_format {
        for message in export_preflight_warnings(&room_config, format) {
            eprintln!("Export preflight: {message}");
        }
    }
    if let Some(session) = recovery.as_ref() {
        session
            .verify_configuration(&room_config, sample_rate, freq_samples)
            .map_err(|message| anyhow!(message))?;
    }

    info!("Found {} speakers", room_config.speakers.len());

    // Optimization writes into a unique attempt directory. The canonical
    // bundle is only touched after the graph, its resources, and requested
    // validation/export steps succeed.
    let parent = output_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let artifact_attempt = tempfile::Builder::new()
        .prefix(".roomeq-artifacts-")
        .tempdir_in(parent)
        .with_context(|| format!("Failed to stage RoomEQ artifacts beside {output_path:?}"))?;
    let generated_assets = artifact_attempt.path().join("assets");
    std::fs::create_dir_all(&generated_assets).with_context(|| {
        format!("Failed to create attempt assets directory {generated_assets:?}")
    })?;
    let artifact_store = FsArtifactStore::new();

    // Run optimization using the library
    let observer = create_progress_observer(Arc::clone(&shutdown));
    let pipeline = RoomPipeline::new(RoomPipelineRequest {
        config: &room_config,
        sample_rate,
        output_dir: Some(&generated_assets),
        probe_arrival_overrides: None,
    })
    .with_frequency_samples(freq_samples);
    let pipeline = match recovery.as_ref() {
        Some(session) => pipeline.with_recovery_session(session.clone()),
        None => pipeline,
    };
    let result = pipeline
        .run_with_store(&artifact_store, Some(observer))
        .map_err(|e| anyhow!("{}", e))
        .with_context(|| "Room optimization failed")?;

    if shutdown.load(Ordering::Acquire) {
        anyhow::bail!("RoomEQ optimization cancelled before candidate finalization");
    }

    // Log summary: averages plus worst-channel, primary-seat and
    // objective/confidence evidence.
    let summary_lines = summarize_run(&result, &room_config, sample_rate);
    for line in &summary_lines {
        info!("{}", line);
    }

    // Extract measurements, rebind FIR resources, and finalize the ledger on
    // the exact candidate graph before the attempt bundle is published.
    info!(
        "Saving candidate DSP chain to {:?} (generated assets in {:?})",
        output_path, generated_assets
    );

    let mut dsp_output = result.to_dsp_chain_output();
    // Measured room IRs back the R1–R5 acoustic report: attach them before
    // measurement extraction and ledger finalization bind the saved bytes.
    if !room_config.measured_impulse_responses.is_empty() {
        match roomeq_workflow::measured_ir::attach_measured_acoustics(
            &mut dsp_output,
            &room_config.measured_impulse_responses,
            &config_dir,
        ) {
            Ok(warnings) => {
                for warning in warnings {
                    warn!("{warning}");
                }
            }
            Err(reason) => {
                anyhow::bail!("measured impulse responses refused delivered output: {reason}")
            }
        }
    } else {
        // No declared measured IRs: a sweep capture handoff already holds a
        // measured IR per speaker in its processed takes. Derive the same
        // acoustic evidence from the primary take instead of leaving the
        // report's acoustic cells pending.
        for warning in roomeq_workflow::measured_ir::attach_capture_measured_acoustics(
            &mut dsp_output,
            &room_config,
            &config_dir,
        ) {
            warn!("{warning}");
        }
    }
    // C08: reconcile provisional decision records against the exact bytes
    // being saved and attach the finalized, graph-bound ledger. The bundle
    // callback runs after measurement extraction and FIR path rebinding.
    let events = roomeq_workflow::final_ledger::ReconciliationEvents {
        final_acceptance: result.metadata.correction_acceptance.clone(),
        ..Default::default()
    };
    let extracted_files = bundle::save_output_bundle_with_resources_and_prepare(
        &mut dsp_output,
        &output_path,
        &generated_assets,
        &mut |candidate, _staged_assets| {
            finalize_native_output(
                candidate,
                &result.metadata.provisional_decisions,
                &events,
                has_override.then_some(&room_config),
            )
            .map_err(|error| -> Box<dyn std::error::Error> {
                Box::new(std::io::Error::other(error.to_string()))
            })
        },
    )
    .map_err(|error| anyhow::Error::msg(error.to_string()))
    .with_context(|| format!("Failed to publish candidate bundle to {:?}", output_path))?;
    info!(
        "Published candidate bundle with {} immutable asset entries",
        extracted_files.len()
    );
    let assets_dir = bundle::assets_dir_for(&output_path);

    // C09: verification bundle for the finalized candidate graph. Operator
    // identities were pre-validated before the optimization budget ran.
    if let Some(bundle_dir) = &bundle_options.dest_dir {
        let source_dir = assets_dir.clone();
        let seats: Vec<String> = bundle_options
            .seats
            .as_deref()
            .unwrap_or("")
            .split(',')
            .map(|seat| seat.trim().to_string())
            .collect();
        let bundle_path = crate::verification::generate_verification_bundle(
            &dsp_output,
            &crate::verification::BundleRequest {
                prediction_manifest: bundle_options.prediction_manifest.clone(),
                baseline_graph: bundle_options.baseline_graph.clone().unwrap_or_default(),
                calibration_id: bundle_options.calibration_id.clone().unwrap_or_default(),
                stimulus_hash: bundle_options.stimulus_hash.clone().unwrap_or_default(),
                seats,
                sample_rate_hz: sample_rate,
            },
            &source_dir,
            bundle_dir,
        )?;
        info!("Wrote verification bundle to {:?}", bundle_path);
    }

    append_run_log(
        &output_path,
        &summary_lines
            .iter()
            .map(|line| format!("summary: {line}"))
            .collect::<Vec<_>>(),
    )?;

    if let Err(error) = require_output_playback_approval(&dsp_output) {
        append_run_log(&output_path, &[format!("status: rejected: {error:#}")])?;
        persist_run_manifest_best_effort(
            &output_path,
            &RunManifest {
                version: RUN_MANIFEST_VERSION,
                status: RUN_STATUS_REJECTED.to_string(),
                sample_rate,
                native_graph: output_path.clone(),
                export_format: export_format.map(|format| format!("{format:?}")),
                export_path: export_destination_path.clone(),
                export_status: Some("not_attempted".to_string()),
                export_error: Some(error.to_string()),
                assets_owned: owned_assets(&output_path, None),
                fallback: None,
            },
        );
        return Err(error).with_context(|| {
            format!(
                "Diagnostic DSP saved to {}; not approved for playback; external export skipped",
                output_path.display()
            )
        });
    }

    // Export to external format if requested. The native graph above stays
    // valid whatever happens below: it is never deleted on export failure.
    if let Some(format) = export_format {
        let destination_path = export_destination_path
            .clone()
            .unwrap_or_else(|| format.default_export_path(&output_path));
        let staged_path = staged_export_path
            .as_deref()
            .context("external export staging path was not prepared")?;
        let source_dir = assets_dir.clone();
        info!(
            "Staging external DSP export for {:?} ({:?})",
            destination_path, format
        );
        // Pre-check support against the realized graph first: the exporter
        // cannot recover support already lost in measurement alignment, so a
        // limitation surfaces here instead of as a mid-write failure.
        let export_outcome = match external_export_supported(&dsp_output, format) {
            Ok(()) => roomeq_workflow::export_dsp_chain_with_convolution_sidecars_to_staging(
                &dsp_output,
                format,
                staged_path,
                sample_rate,
                &source_dir,
                &destination_path,
            ),
            Err(error) => Err(error.context(format!(
                "external export format {format:?} is not supported by the realized DSP graph"
            ))),
        };
        match export_outcome {
            Ok(()) => {
                info!("Staged export for {:?}", destination_path);
                append_run_log(
                    &output_path,
                    &[format!(
                        "export: {format:?} staged for {}",
                        destination_path.display()
                    )],
                )?;
                persist_run_manifest_best_effort(
                    &output_path,
                    &RunManifest {
                        version: RUN_MANIFEST_VERSION,
                        status: RUN_STATUS_COMPLETE.to_string(),
                        sample_rate,
                        native_graph: output_path.clone(),
                        export_format: Some(format!("{format:?}")),
                        export_path: Some(destination_path.clone()),
                        export_status: Some("staged".to_string()),
                        export_error: None,
                        assets_owned: owned_assets(&output_path, Some(&destination_path)),
                        fallback: None,
                    },
                );
            }
            Err(error) => {
                let diagnostic =
                    partial_export_diagnostic(&output_path, format, &destination_path, &error);
                append_run_log(
                    &output_path,
                    &[format!("export: {format:?} failed: {error:#}")],
                )?;
                // Record the partial run: the native graph is owned and valid,
                // the export path is deliberately absent from asset ownership.
                persist_run_manifest_best_effort(
                    &output_path,
                    &RunManifest {
                        version: RUN_MANIFEST_VERSION,
                        status: RUN_STATUS_PARTIAL.to_string(),
                        sample_rate,
                        native_graph: output_path.clone(),
                        export_format: Some(format!("{format:?}")),
                        export_path: Some(destination_path),
                        export_status: Some("failed".to_string()),
                        export_error: Some(format!("{error:#}")),
                        assets_owned: owned_assets(&output_path, None),
                        fallback: None,
                    },
                );
                warn!("{}", diagnostic);
                return Err(error).with_context(|| diagnostic);
            }
        }
    } else {
        append_run_log(&output_path, &["status: complete".to_string()])?;
        persist_run_manifest_best_effort(
            &output_path,
            &RunManifest {
                version: RUN_MANIFEST_VERSION,
                status: RUN_STATUS_COMPLETE.to_string(),
                sample_rate,
                native_graph: output_path.clone(),
                export_format: None,
                export_path: None,
                export_status: None,
                export_error: None,
                assets_owned: owned_assets(&output_path, None),
                fallback: None,
            },
        );
    }

    info!("Done!");

    Ok(())
}
