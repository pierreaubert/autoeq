
use super::super::*;
use super::configured::configured_baseline_below_improvement_floors;
use super::configured::configured_reference_changed;
use super::correction_safety_gate_context::rebuild;
use super::diagnostic::diagnostic_config_value;
use super::diagnostic::diagnostic_result_value;
use super::evaluate::evaluate_prepared_trial;
use super::evaluate::evaluate_trial_schedule;
use super::failed::failed;
use super::failed::initialize_pending_native_acceptance;
use super::finalization_diagnostic_capture::FinalizationDiagnosticCapture;
use super::helpers::canonicalize_common_driver_delays;
use super::helpers::dedup_trial_parameters;
use super::helpers::has_repeated_eq_sections;
use super::helpers::is_identity_correction;
use super::helpers::shift_main_route_delays;
use super::helpers::without_common_post_eq;
use super::output_mod::output_safety_attenuation_budget_checks;
use super::output_mod::output_safety_attenuation_failure;
use super::publish::publish_baseline;
use super::record::finish_ctc_without_room_seat_evidence;
use super::record::record_output_safety_attenuation_budget;
use super::types::EvaluatedTrial;
use super::types::TrialEvaluationContext;
use super::types::prepare_candidate;
use super::verify::verify_delivered_channel_alignment;

/// Select against the final graph, after all late processing and artifact binding.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn select(
    result: &mut RoomOptimizationResult,
    captures: &[seat_replay::Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    store: &dyn crate::artifacts::ArtifactStore,
) -> Result<()> {
    select_with_diagnostic_sink(result, captures, held_out, config, fs, dir, store, None)
}

#[expect(
    clippy::too_many_arguments,
    reason = "The diagnostic sink is an opt-in extension of the established selection inputs"
)]
pub(in super::super) fn select_with_diagnostic_sink(
    result: &mut RoomOptimizationResult,
    captures: &[seat_replay::Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    store: &dyn crate::artifacts::ArtifactStore,
    diagnostic: Option<(
        super::super::types::FinalizationDiagnosticTrial,
        &dyn super::super::types::FinalizationDiagnosticSink,
    )>,
) -> Result<()> {
    let snapshot = result.clone();
    let mut diagnostics = diagnostic.map(|(_, sink)| FinalizationDiagnosticCapture::new(sink));
    let selection = select_inner(
        result,
        captures,
        held_out,
        config,
        fs,
        dir,
        store,
        diagnostic.map(|(trial, _)| trial),
        diagnostics.as_mut().map(|capture| &mut *capture),
    )
    .and_then(|()| {
        if let Err(error) =
            seat_replay::validate_final_correlated_bass(result, captures, held_out, config, fs, dir)
        {
            publish_baseline(
                result,
                captures,
                held_out,
                config,
                fs,
                dir,
                store,
                "final_correlated_bass_refused",
                vec![StageCheck::fail(
                    "final_correlated_bass",
                    StageCheckKind::Quality,
                    error.to_string(),
                )],
            )?;
            seat_replay::validate_final_correlated_bass(
                result, captures, held_out, config, fs, dir,
            )?;
        }
        verify_delivered_channel_alignment(result, config, fs, dir)
    });
    match selection {
        Ok(()) => {
            // WP4a advisory: correlated (identical-drive) bass through the
            // final serialized matrix. Pruning may still trim inaudible EQ
            // afterwards; the advisory transfers within its JND bound.
            let mono_bass = seat_replay::correlated_bass_stage(result, captures, config, fs, dir);
            result.metadata.stage_outcomes.push(mono_bass);
            if let Some(report) = result.metadata.correction_acceptance.as_mut() {
                super::super::validation_scorecard::align_report_metrics_to_scorecard(report);
                report.refresh_outcome();
            }
            if let Some(capture) = diagnostics.as_mut()
                && let Err(error) = capture.complete(result)
            {
                *result = snapshot;
                Err(error)
            } else {
                Ok(())
            }
        }
        Err(error) => {
            *result = snapshot;
            Err(error)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn select_inner(
    result: &mut RoomOptimizationResult,
    captures: &[seat_replay::Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
    store: &dyn crate::artifacts::ArtifactStore,
    diagnostic_trial: Option<super::super::types::FinalizationDiagnosticTrial>,
    mut diagnostics: Option<&mut FinalizationDiagnosticCapture<'_>>,
) -> Result<()> {
    config.optimizer.finalization.validate().map_err(failed)?;
    // Resolve configured output IDs against the actual routed graph before
    // candidate search. A stale or misspelled key must never be ignored.
    let initial_safety_budget_checks = output_safety_attenuation_budget_checks(result, config)?;
    let initial_safety_budget_failure =
        output_safety_attenuation_failure(&initial_safety_budget_checks);

    // CTC measurements describe ear transfer functions, not room-seat
    // captures.  They cannot be replayed by the physical-seat validator that
    // proves a RoomEQ correction survived the final graph.  Keep generating
    // the CTC artifact, but do not turn the missing room-seat evidence into an
    // accepted acoustic claim (or fail the entire CTC artifact-producing run).
    // When the same run also captured room seats, that evidence is replayable:
    // fall through to the ordinary selection so the delivered RoomEQ graph is
    // validated (and electrically attenuated) like any other, with the CTC
    // artifact retained alongside it.
    if result.metadata.ctc.is_some() && captures.is_empty() && held_out.is_empty() {
        finish_ctc_without_room_seat_evidence(
            result,
            initial_safety_budget_checks,
            initial_safety_budget_failure.as_deref(),
        )?;
        return Ok(());
    }

    // A direct caller with no captures has no evidence that can be replayed;
    // preserve that explicit deferred outcome. Production routes attach the
    // scorecard immediately before this call, while callers with captures are
    // given the same evaluator here so the finalizer cannot bypass evidence.
    if result.metadata.correction_acceptance.is_none() && captures.is_empty() && held_out.is_empty()
    {
        if let Some(failure) = initial_safety_budget_failure {
            return Err(failed(format!(
                "max_output_safety_attenuation_exceeded: {failure}; selection has no acceptance evidence"
            )));
        }
        record_output_safety_attenuation_budget(result, initial_safety_budget_checks);
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "final_correction_selection".into(),
            status: StageStatus::Skipped,
            advisories: vec!["selection_without_acceptance_evidence_deferred".into()],
            checks: Vec::new(),
        });
        return Ok(());
    }
    if result.metadata.correction_acceptance.is_none() {
        if super::super::validation_scorecard::needs_native_routed_acceptance(result) {
            initialize_pending_native_acceptance(result, config, fs, dir)?;
        } else {
            super::super::validation_scorecard::attach_validation_scorecard(
                result,
                held_out,
                fs,
                roomeq_model::auto_tune::resolved_schroeder_hz(&config.optimizer),
                config.optimizer.processing_mode.clone(),
            )?;
        }
    }
    if result.metadata.correction_acceptance.is_none() {
        result.metadata.stage_outcomes.push(StageOutcome {
            stage: "final_correction_selection".into(),
            status: StageStatus::Degraded,
            advisories: vec!["final_acceptance_evidence=insufficient_evidence".into()],
            checks: Vec::new(),
        });
        return Err(failed("final correction acceptance evidence unavailable"));
    }

    // A multi-branch physical replay needs a measured phase for every
    // branch. Magnitude-only driver CSVs still support the magnitude EQ and
    // export path, but they cannot prove coherent crossover summation or
    // source timing. Publish the structural baseline and report that limitation
    // explicitly instead of turning an evidence gap into a failed run (or
    // inventing zero phase).
    if crate::evidence_intake::has_unmeasured_multi_branch_phase(captures) {
        return publish_baseline(
            result,
            captures,
            held_out,
            config,
            fs,
            dir,
            store,
            "final_seat_phase_evidence_insufficient",
            Vec::new(),
        );
    }
    let original = result.clone();
    if let Some(capture) = diagnostics.as_deref_mut() {
        capture.write(
            "optimized-pre-finalization",
            serde_json::json!({
                "schema_version": 1,
                "event": "optimized-pre-finalization",
                "sample_rate_hz": fs,
                "config": diagnostic_config_value(config),
                "result": diagnostic_result_value(&original)?,
            }),
        );
        capture.optimized_result = capture.failure.is_none();
    }
    // Strength changes cannot supply missing physical measurements, coherent
    // phase, or artifact identities. Fail those evidence errors before doing
    // expensive FIR trials; an ordinary acoustic rejection still gets refined.
    let mut preflight = original.clone();
    if original.metadata.correction_acceptance.is_some()
        && let Err(
            error @ (AutoeqError::InvalidMeasurement { .. }
            | AutoeqError::InvalidConfiguration { .. }),
        ) = seat_replay::validate_candidate_final_seats(
            &mut preflight,
            &original,
            captures,
            held_out,
            config,
            fs,
            dir,
        )
    {
        if error
            .to_string()
            .contains("insufficient summation evidence")
            // Routed main/sub branches are not represented as grouped drivers
            // in captures, so the earlier grouped-driver phase check cannot
            // detect this case. Publish the same unverified baseline without
            // inventing phase or treating malformed configuration as evidence.
            || matches!(&error, AutoeqError::InvalidMeasurement { message }
                if message == "final-seat coherent replay needs phase for every physical branch")
        {
            return publish_baseline(
                result,
                captures,
                held_out,
                config,
                fs,
                dir,
                store,
                &error.to_string(),
                Vec::new(),
            );
        }
        return Err(error);
    }
    let mut best: Option<(f64, RoomOptimizationResult)> = None;
    let mut trials = Vec::new();
    // The original and identity endpoints remain explicit. Intermediate trials
    // preserve structural routing, crossover, polarity and alignment controls.
    let strengths = [
        1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0625, 0.03125, 0.0,
    ];
    // Preserve the sampled strengths, and add the exact branchwise point at
    // the existing electrical backstop when the full correction exceeds it.
    // Acceptance still rechecks the emitted graph after topology recalibration.
    let electrical_boundary_strength = original
        .metadata
        .correction_acceptance
        .as_ref()
        .and_then(|report| report.runtime_policy.as_ref())
        .and_then(|policy| {
            let routes = original
                .metadata
                .bass_management
                .as_ref()
                .and_then(|bass| bass.routing_graph.as_ref())
                .map(|graph| graph.routes.as_slice());
            crate::delay_compile::correction_strength_for_electrical_ceiling(
                &original.channels,
                routes,
                policy.max_boost_db + 0.5,
                crate::delay_compile::applied_lfe_playback_gain_db(
                    original.metadata.bass_management.as_ref(),
                ),
            )
        })
        .filter(|strength| *strength > 0.0 && *strength < 1.0);
    let sub_roles: std::collections::BTreeSet<_> = original
        .channels
        .keys()
        .filter(|name| is_subwoofer_channel(config, name))
        .cloned()
        .collect();
    // Role-specific refinement is useful when a chain contains repeated
    // correction sections (the cumulative-overcorrection case). Expanding it
    // across every ordinary stereo/cinema run multiplies expensive final graph
    // replays without changing the already-valid full-strength result.
    let allow_role_refinement = !sub_roles.is_empty()
        && sub_roles.len() < original.channels.len()
        && original.channels.len() <= 3
        && has_repeated_eq_sections(&original)
        && !config
            .optimizer
            .excursion_protection
            .as_ref()
            .is_some_and(|protection| protection.enabled);
    let mut parameters: Vec<_> = strengths
        .into_iter()
        .flat_map(|strength| {
            [
                (strength, strength, "output", 0.0),
                (strength, strength, "common", 0.0),
                (strength, strength, "spectral", 0.0),
            ]
        })
        .collect();
    if let Some(boundary) = electrical_boundary_strength {
        parameters.extend([
            (boundary, boundary, "output", 0.0),
            (boundary, boundary, "common", 0.0),
            (boundary, boundary, "spectral", 0.0),
        ]);
    }
    // A main's correction and a shared sub array's correction affect different
    // acoustic branches. Reducing both together can destroy a useful bass
    // correction just to repair a main's target error or crossover rotation.
    if allow_role_refinement {
        for main_strength in strengths {
            for sub_strength in strengths {
                if main_strength != sub_strength {
                    for mode in ["output", "common", "spectral"] {
                        parameters.push((main_strength, sub_strength, mode, 0.0));
                    }
                }
            }
        }
    }
    let policy = &config.optimizer.finalization;
    if policy.physical_drive_weight > 0.0 && !policy.subwoofer_limiter {
        // Bounded search samples of the user's existing attenuation budget,
        // not new permission to lose acoustic output or audibility thresholds.
        // Include lower-drive alternatives even when every original is safe.
        for strength in strengths {
            for fraction in [1.0 / 64.0, 1.0 / 16.0, 0.25, 1.0] {
                parameters.push((
                    strength,
                    strength,
                    "common",
                    policy.max_attenuation_db * fraction,
                ));
            }
        }
    }
    // Array-stage diagnostics can outlive a safety reversion. Joint control
    // trials must start from the realized, safety-rebuilt graph rather than
    // proposing coordinates against historical controls that will be removed.
    let joint_base = if config.optimizer.finalization.physical_drive_weight > 0.0 {
        let mut baseline = original.clone();
        rebuild(&mut baseline, config, held_out, fs, dir)
            .ok()
            .map(|()| baseline)
    } else {
        None
    };
    let joint_trials = joint_base
        .as_ref()
        .map(|baseline| super::joint_drive::proposals(baseline, config))
        .transpose()?
        .unwrap_or_default();
    let without_post_eq = without_common_post_eq(&original);
    let parameters: Vec<_> = parameters
        .into_iter()
        .map(|(main, sub, mode, cut)| (main, sub, mode, cut, None))
        .chain(
            joint_trials
                .iter()
                .enumerate()
                .map(|(index, _)| (1.0, 1.0, "output", 0.0, Some(index))),
        )
        .collect();
    let parameters: Vec<_> = parameters
        .iter()
        .copied()
        .map(|parameters| (parameters, false))
        .chain(without_post_eq.iter().flat_map(|_| {
            parameters
                .iter()
                .copied()
                .filter(|parameters| parameters.4.is_none())
                .map(|parameters| (parameters, true))
        }))
        .collect();
    // Exact duplicate trial parameters (e.g. an electrical-boundary
    // strength equal to a sampled strength, or zero drive-cut entries)
    // deterministically realize the same chain; evaluate each once,
    // keeping the first index for tie-breaking.
    let enumerated_parameters = parameters.len();
    let parameters = dedup_trial_parameters(parameters);
    let duplicate_parameters_removed = enumerated_parameters - parameters.len();
    if duplicate_parameters_removed > 0 {
        log::info!(
            "  Finalization: {enumerated_parameters} trial parameters enumerated, {duplicate_parameters_removed} exact duplicates removed"
        );
    }
    let configured_comparison =
        seat_replay::ConfiguredComparison::new(&original, captures, held_out, config, fs, dir);
    if let Some(capture) = diagnostics.as_deref_mut() {
        let reference = configured_comparison
            .fallback_graph()
            .and_then(|graph| diagnostic_result_value(&graph));
        let mut event = serde_json::json!({"schema_version": 1, "event": "configured-reference"});
        match reference {
            Ok(value) => event["result"] = value,
            Err(error) => event["unavailable"] = serde_json::json!(error.to_string()),
        }
        capture.write("configured-reference", event);
    }
    let trial_fir_scope = crate::ctc::TrialFirScope::for_dir(dir);
    let baseline_replay_cache = seat_replay::BaselineReplayCache::new();
    let evaluation_context = TrialEvaluationContext {
        configured_comparison: &configured_comparison,
        original: &original,
        captures,
        held_out,
        config,
        fs,
        dir,
        store,
        diagnostic_trial,
        joint_trials: &joint_trials,
        allow_role_refinement,
        has_post_eq_alternative: without_post_eq.is_some(),
        baseline_replay_cache,
    };
    let mut realized_chain_hashes: std::collections::HashSet<u64> = Default::default();
    let mut realized_chain_duplicates = 0usize;
    let started = std::time::Instant::now();
    let mut last_progress = started;
    log::info!(
        "Finalization: evaluating up to {} candidates, including with/without Post-EQ={}",
        parameters.len(),
        without_post_eq.is_some()
    );
    let mut precomputed = evaluate_trial_schedule(
        &evaluation_context,
        &parameters,
        &sub_roles,
        joint_base.as_ref(),
        without_post_eq.as_ref(),
        diagnostics,
    )?;
    for (index, &((strength, sub_strength, attenuation_mode, _, _), omit_post_eq)) in
        parameters.iter().enumerate()
    {
        if config.optimizer.finalization.subwoofer_limiter && attenuation_mode != "output" {
            continue;
        }
        // Keep warning-only measured runs visibly alive during lengthy searches.
        // At info level, report more frequently without flooding each trial.
        let info_enabled = log::log_enabled!(log::Level::Info);
        let interval = if info_enabled { 5 } else { 30 };
        if last_progress.elapsed().as_secs() >= interval {
            log::log!(
                if info_enabled {
                    log::Level::Info
                } else {
                    log::Level::Warn
                },
                "Finalization running: candidate {}/{}, elapsed {:.1}s, main strength={strength:.5}, sub strength={sub_strength:.5}, attenuation={attenuation_mode}, without Post-EQ={omit_post_eq}",
                index + 1,
                parameters.len(),
                started.elapsed().as_secs_f64()
            );
            last_progress = std::time::Instant::now();
        }
        let evaluation = precomputed.remove(&index);
        let Some(EvaluatedTrial {
            candidate,
            attempt,
            check,
            stop_after_trial: _,
        }) = evaluation
        else {
            continue;
        };
        trials.push(check);
        // Gate evidence for realized-chain caching: count accepted
        // trials whose realized channel plugins are exact duplicates
        // of an earlier accepted trial. Measurement only — every
        // trial is still evaluated until duplicates are proven common.
        if attempt.is_ok()
            && let Some(candidate) = &candidate
        {
            use std::collections::hash_map::DefaultHasher;
            use std::hash::{Hash, Hasher};
            let mut hasher = DefaultHasher::new();
            for (channel, chain) in &candidate.channels {
                channel.hash(&mut hasher);
                format!("{:?}", chain.plugins).hash(&mut hasher);
            }
            if !realized_chain_hashes.insert(hasher.finish()) {
                realized_chain_duplicates += 1;
            }
        }
        if let Ok(score) = attempt
            && let Some(mut candidate) = candidate
            && best
                .as_ref()
                .is_none_or(|(previous, _)| score < *previous - 1e-9)
        {
            candidate.metadata.stage_outcomes.push(StageOutcome {
                stage: "final_correction_strength".into(),
                status: StageStatus::Applied,
                advisories: vec![
                    format!("selected_strength={strength}"),
                    format!("selected_sub_strength={sub_strength}"),
                    format!("selected_without_post_eq={omit_post_eq}"),
                    "attenuation_included_in_final_acoustic_acceptance".into(),
                ],
                checks: Vec::new(),
            });
            best = Some((score, candidate));
        }
    }
    log::info!(
        "Finalization: evaluated {} candidates in {:.1}s; passing candidate={}",
        trials.len(),
        started.elapsed().as_secs_f64(),
        best.is_some()
    );
    // Joint route-delay search inside the authoritative replay. EQ rotates
    // branch phase after topology selected its route delays, so when no
    // strength candidate passes, re-search the main route delay on the
    // full-strength graph and let the same configured replay, safety, and
    // EPA gates judge every offset. No gate is relaxed; offsets that fail
    // remain visible as rejected trials.
    if best.is_none() {
        for (strength, sub_strength) in
            [(1.0, 1.0), (1.0, 0.5), (1.0, 0.45), (1.0, 0.4), (0.5, 1.0)]
        {
            for offset_ms in [-2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0] {
                if let Ok(mut shifted) = prepare_candidate(
                    &original,
                    (strength, sub_strength),
                    &sub_roles,
                    config,
                    held_out,
                    fs,
                    dir,
                    store,
                ) {
                    if shift_main_route_delays(&mut shifted.result, offset_ms).is_empty() {
                        continue;
                    }
                    let evaluation = evaluate_prepared_trial(
                        &evaluation_context,
                        &Ok(shifted),
                        ((strength, sub_strength, "output", 0.0, None), false),
                        None,
                    )?;
                    if let Some(mut evaluation) = evaluation {
                        evaluation.check.id =
                            format!("{}_route_delay_{:+.2}ms", evaluation.check.id, offset_ms);
                        let attempt = evaluation.attempt;
                        trials.push(evaluation.check);
                        if let Ok(score) = attempt
                            && let Some(mut candidate) = evaluation.candidate
                            && best
                                .as_ref()
                                .is_none_or(|(previous, _)| score < *previous - 1e-9)
                        {
                            candidate.metadata.stage_outcomes.push(StageOutcome {
                                stage: "final_correction_strength".into(),
                                status: StageStatus::Applied,
                                advisories: vec![
                                    format!("selected_strength={strength}"),
                                    format!("selected_sub_strength={sub_strength}"),
                                    format!("selected_route_delay_offset_ms={offset_ms:+.2}"),
                                    "attenuation_included_in_final_acoustic_acceptance".into(),
                                ],
                                checks: Vec::new(),
                            });
                            best = Some((score, candidate));
                        }
                    }
                }
            }
        }
    }
    let Some((_, mut selected)) = best else {
        // A structural fallback can itself exceed the electrical limit. Keep
        // the original candidate failures visible even if no artifact is saved.
        for trial in trials.iter().filter(|trial| !trial.passed).take(3) {
            log::warn!(
                "Final correction candidate {} rejected: {}",
                trial.id,
                trial.diagnostic.as_deref().unwrap_or("no diagnostic")
            );
        }
        return publish_baseline(
            result,
            captures,
            held_out,
            config,
            fs,
            dir,
            store,
            "no_candidate_within_electrical_acoustic_limits",
            trials,
        );
    };
    // A joint-sub chain already carries an independently accepted array
    // optimization. Metric identity in finalization only means no further
    // correction was selected; it must not erase that array as if the
    // delivered graph were the correction-free structural baseline.
    let keeps_accepted_joint_array = selected
        .channels
        .values()
        .any(|chain| chain.joint_sub.is_some());
    if !keeps_accepted_joint_array
        && selected
            .metadata
            .correction_acceptance
            .as_ref()
            .is_some_and(|report| {
                report.decision == roomeq_model::CorrectionDecision::IdentityFallback
                    && is_identity_correction(&report.metrics)
                    && report.acoustic_quality.as_ref().is_some_and(|quality| {
                        !quality
                            .training
                            .configured_baseline
                            .as_ref()
                            .is_some_and(configured_reference_changed)
                            && !quality
                                .held_out
                                .as_ref()
                                .and_then(|partition| partition.configured_baseline.as_ref())
                                .is_some_and(configured_reference_changed)
                    })
            })
    {
        // A zero-strength trial can retain unity EQ/FIR kernels. Publish the
        // actual correction-free baseline, with freshly replayed safety,
        // instead of shipping those needless kernels as an identity result.
        // When the configured baseline already sits below every improvement
        // floor, no candidate could demonstrate meaningful improvement:
        // unchanged playback is then an approval, not a failed correction,
        // so the reason is kept as an advisory without the violation.
        // Approval also requires that the incoming graph proposed no
        // correction: discarding a proposed correction (for example one
        // reverted over electrical limits) must stay visible as a
        // violation instead of reading as an approved unchanged result.
        let discards_proposed_correction = result
            .channels
            .values()
            .any(|chain| !crate::chain_realization::correction_stages(chain).is_empty());
        let approved_unchanged = !discards_proposed_correction
            && selected
                .metadata
                .correction_acceptance
                .as_ref()
                .is_some_and(|report| configured_baseline_below_improvement_floors(report, policy));
        let published = publish_baseline(
            result,
            captures,
            held_out,
            config,
            fs,
            dir,
            store,
            "no_candidate_with_meaningful_improvement",
            trials,
        );
        if approved_unchanged
            && published.is_ok()
            && let Some(report) = result.metadata.correction_acceptance.as_mut()
        {
            report
                .violations
                .retain(|violation| violation != "no_candidate_with_meaningful_improvement");
            report.refresh_outcome();
        }
        return published;
    }
    // Persist only the winning candidate's scaled in-memory FIRs to disk & store.
    let selected_ir_files: Vec<String> = selected
        .channels
        .values()
        .flat_map(|chain| {
            chain.plugins.iter().chain(
                chain
                    .drivers
                    .iter()
                    .flatten()
                    .flat_map(|driver| driver.plugins.iter()),
            )
        })
        .filter(|plugin| plugin.plugin_type == "convolution")
        .filter_map(|plugin| {
            plugin
                .parameters
                .get("ir_file")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
        .collect();
    trial_fir_scope.persist_files(&selected_ir_files, fs, store)?;
    drop(trial_fir_scope);
    let mut selection_advisories = vec![
        format!(
            "finalization_candidates_enumerated={enumerated_parameters} duplicates_removed={duplicate_parameters_removed} realized_chain_duplicates={realized_chain_duplicates} evaluated={}",
            trials.len()
        ),
        "all_candidates_compared_against_fixed_structural_baseline".to_string(),
        "selection_score_basis=configured_routing_unprocessed_captures_v1".into(),
        format!(
            "benefit_floor_db={:.3}",
            policy.min_improvement_lower_bound_db
        ),
        format!(
            "primary_improvement_floor_db={:.3}",
            policy.min_primary_improvement_db
        ),
    ];
    if crate::topology::crossover_timing_refused(
        selected
            .metadata
            .bass_management
            .as_ref()
            .and_then(|bass| bass.optimization.as_ref()),
    ) {
        selection_advisories
            .push(crate::topology::CROSSOVER_CANCELLATION_UNASSESSED_ADVISORY.to_string());
    }
    selected.metadata.stage_outcomes.push(StageOutcome {
        stage: "final_correction_selection".into(),
        status: StageStatus::Applied,
        advisories: selection_advisories,
        checks: trials,
    });
    canonicalize_common_driver_delays(&mut selected);
    *result = selected;
    Ok(())
}
