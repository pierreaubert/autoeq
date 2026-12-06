
use super::super::apply::apply_final_channel_level_alignment_with_evidence;
use super::super::misc_mod::group_delay_budget_ms;
use super::super::misc_mod::retained_fir_coeffs_by_channel;
use super::super::*;
use super::apply::apply_trial_output_attenuation_and_safety_gate;
use super::configured::configured_reference_changed;
use super::diagnostic::diagnostic_graph_hashes;
use super::diagnostic::diagnostic_result_value;
use super::failed::failed;
use super::failed::failed_numeric_margin;
use super::failed::failed_stage_checks;
use super::failed::retain_failed_candidate_checks;
use super::finalization_diagnostic_capture::FinalizationDiagnosticCapture;
use super::helpers::is_identity_correction;
use super::helpers::physical_requirements_value;
use super::helpers::rejected_electrical_outputs;
use super::helpers::same_correction_kernels;
use super::helpers::training_seats_show_benefit;
use super::output_mod::output_safety_attenuation_budget_checks;
use super::output_mod::output_safety_attenuation_failure;
use super::record::record_final_electrical_stage;
use super::record::record_output_safety_attenuation_budget;
use super::record::record_rejected_crossover_checks;
use super::types::CorrectionSafetyGateContext;
use super::types::EvaluatedTrial;
use super::types::MarginBoundary;
use super::types::PreparedCandidate;
use super::types::TrialEvaluationContext;
use super::types::TrialParameters;
use super::types::prepare_candidate;
use super::types::trial_search_level;
use super::verify::verify_declared_physical_drive;

/// Prepare one strength graph once and validate its attenuation alternatives.
pub(super) fn evaluate_trial_group(
    context: &TrialEvaluationContext<'_>,
    group: &[(usize, TrialParameters)],
    sub_roles: &std::collections::BTreeSet<String>,
    joint_base: Option<&RoomOptimizationResult>,
    without_post_eq: Option<&RoomOptimizationResult>,
    mut diagnostics: Option<&mut FinalizationDiagnosticCapture<'_>>,
) -> Result<Vec<(usize, EvaluatedTrial)>> {
    let ((strength, sub_strength, _, _, joint_trial), omit_post_eq) = group[0].1;
    let joint_source = joint_trial
        .map(|index| context.joint_trials[index].apply(joint_base.expect("joint trial baseline")))
        .transpose()?;
    let source = joint_source.as_ref().unwrap_or_else(|| {
        if omit_post_eq {
            without_post_eq.expect("Post-EQ alternative")
        } else {
            context.original
        }
    });
    let prepared = prepare_candidate(
        source,
        (strength, sub_strength),
        sub_roles,
        context.config,
        context.held_out,
        context.fs,
        context.dir,
        context.store,
    )
    .map_err(|error| error.to_string());
    let mut evaluations = Vec::new();
    for &(index, parameters) in group {
        if let Some(evaluation) =
            evaluate_prepared_trial(context, &prepared, parameters, diagnostics.as_deref_mut())?
        {
            let stop = evaluation.attempt.is_ok() && evaluation.stop_after_trial;
            evaluations.push((index, evaluation));
            if stop {
                break;
            }
        }
    }
    Ok(evaluations)
}

/// Evaluate bounded parallel batches and reduce winners in original trial order.
pub(super) fn evaluate_trial_schedule(
    context: &TrialEvaluationContext<'_>,
    parameters: &[TrialParameters],
    sub_roles: &std::collections::BTreeSet<String>,
    joint_base: Option<&RoomOptimizationResult>,
    without_post_eq: Option<&RoomOptimizationResult>,
    mut diagnostics: Option<&mut FinalizationDiagnosticCapture<'_>>,
) -> Result<std::collections::BTreeMap<usize, EvaluatedTrial>> {
    use rayon::prelude::*;
    let mut groups: Vec<Vec<(usize, TrialParameters)>> = Vec::new();
    for (index, &parameters) in parameters.iter().enumerate() {
        let ((main, sub, mode, _, joint), omit) = parameters;
        if context.config.optimizer.finalization.subwoofer_limiter && mode != "output" {
            continue;
        }
        let key = (main, sub, joint, omit);
        if let Some(group) = groups.last_mut()
            && let ((old_main, old_sub, _, _, old_joint), old_omit) = group[0].1
            && key == (old_main, old_sub, old_joint, old_omit)
        {
            group.push((index, parameters));
        } else {
            groups.push(vec![(index, parameters)]);
        }
    }
    groups.sort_by_key(|group| (trial_search_level(group[0].1), group[0].0));
    // Four strength groups bound active FIR/metadata memory; one group preserves the
    // inexpensive full-strength early exit before launching any extra work.
    const MAX_PARALLEL_GRAPHS: usize = 4;
    let width = std::thread::available_parallelism()
        .map_or(1, |width| width.get())
        .min(MAX_PARALLEL_GRAPHS);
    let mut evaluations: std::collections::BTreeMap<usize, EvaluatedTrial> =
        std::collections::BTreeMap::new();
    let mut winner: Option<(f64, usize)> = None;
    let mut bisect_too_weak: [Option<f64>; 2] = [None, None];
    let mut bisect_lo_pass: [Option<f64>; 2] = [None, None];
    let mut next = 0;
    let mut last_progress = std::time::Instant::now();
    while next < groups.len() {
        // Safe bisection pruning on uniform-strength non-joint trials:
        // - Never evaluate strengths <= a strength that already failed for
        //   insufficient improvement ("too weak") or strictly below a passing strength
        //   once the coarse bracket is established.
        // - Never prune ABOVE a failing strength unless we know why it failed,
        //   because a mid strength like 0.5 can fail for being too weak while
        //   0.75 passes!
        if diagnostics.is_none() {
            let ((main, sub, _, _, joint), omit) = groups[next][0].1;
            let level = trial_search_level(groups[next][0].1).1;
            let omit_idx = usize::from(omit);
            if level >= 2 && joint.is_none() && (main - sub).abs() <= 1e-12 && main > 0.0 {
                let too_weak = bisect_too_weak[omit_idx].is_some_and(|w| main < w - 1e-9);
                let below_passing = bisect_lo_pass[omit_idx].is_some_and(|lo| main < lo - 1e-9);
                if too_weak || below_passing {
                    next += 1;
                    continue;
                }
            }
        }
        let mut end = (next + if next == 0 { 1 } else { width }).min(groups.len());
        // Finish the current coarse level before starting a finer level.
        // This preserves the validated negligible-residual early exit.
        while end > next + 1
            && trial_search_level(groups[end - 1][0].1) != trial_search_level(groups[next][0].1)
        {
            end -= 1;
        }
        // Filter out pruned uniform-strength groups inside the parallel batch too.
        let active_groups: Vec<&Vec<(usize, TrialParameters)>> = groups[next..end]
            .iter()
            .filter(|group| {
                if diagnostics.is_some() {
                    return true;
                }
                let ((main, sub, _, _, joint), omit) = group[0].1;
                let level = trial_search_level(group[0].1).1;
                let omit_idx = usize::from(omit);
                if level >= 2 && joint.is_none() && (main - sub).abs() <= 1e-12 && main > 0.0 {
                    let too_weak = bisect_too_weak[omit_idx].is_some_and(|w| main < w - 1e-9);
                    let below_passing =
                        bisect_lo_pass[omit_idx].is_some_and(|lo| main < lo - 1e-9);
                    return !(too_weak || below_passing);
                }
                true
            })
            .collect();
        if active_groups.is_empty() {
            next = end;
            continue;
        }
        let batch: Vec<_> = if diagnostics.is_some() {
            active_groups
                .iter()
                .map(|group| {
                    evaluate_trial_group(
                        context,
                        group,
                        sub_roles,
                        joint_base,
                        without_post_eq,
                        diagnostics.as_deref_mut(),
                    )
                })
                .collect()
        } else {
            active_groups
                .par_iter()
                .map(|group| {
                    evaluate_trial_group(
                        context,
                        group,
                        sub_roles,
                        joint_base,
                        without_post_eq,
                        None,
                    )
                })
                .collect()
        };
        let mut stop = false;
        for (group_ref, group_res) in active_groups.iter().zip(batch) {
            let group_evals = group_res?;
            let ((g_main, g_sub, _, _, g_joint), g_omit) = group_ref[0].1;
            let mut group_any_passed = false;
            let mut group_all_too_weak = !group_evals.is_empty();
            for (index, mut evaluation) in group_evals {
                if evaluation.attempt.is_ok() {
                    group_any_passed = true;
                    group_all_too_weak = false;
                } else {
                    let diag = evaluation.check.diagnostic.as_deref().unwrap_or("");
                    if !diag.contains("did not reach meaningful improvement")
                        && !diag.contains("shows no benefit beyond uncertainty")
                    {
                        group_all_too_weak = false;
                    }
                }
                stop |= evaluation.attempt.is_ok() && evaluation.stop_after_trial;
                let better = evaluation.attempt.as_ref().is_ok_and(|score| {
                    winner.is_none_or(|(previous, previous_index)| {
                        *score < previous - 1e-9
                            || ((*score - previous).abs() <= 1e-9 && index < previous_index)
                    })
                });
                if better {
                    if let Some((_, previous_index)) = winner {
                        evaluations
                            .get_mut(&previous_index)
                            .expect("previous winner")
                            .candidate = None;
                    }
                    winner = Some((
                        *evaluation.attempt.as_ref().expect("finite winning score"),
                        index,
                    ));
                } else {
                    // Keep every gate diagnostic, but only one complete winning
                    // graph between batches; retained IR metadata can be large.
                    evaluation.candidate = None;
                }
                evaluations.insert(index, evaluation);
            }
            if diagnostics.is_none()
                && g_joint.is_none()
                && (g_main - g_sub).abs() <= 1e-12
                && g_main > 0.0
            {
                let omit_idx = usize::from(g_omit);
                if group_any_passed {
                    bisect_lo_pass[omit_idx] =
                        Some(bisect_lo_pass[omit_idx].map_or(g_main, |lo| lo.max(g_main)));
                } else if group_all_too_weak {
                    bisect_too_weak[omit_idx] =
                        Some(bisect_too_weak[omit_idx].map_or(g_main, |w| w.max(g_main)));
                }
            }
        }
        next = end;
        if last_progress.elapsed().as_secs() >= 30 {
            log::warn!(
                "Finalization running: completed {next}/{} strength groups",
                groups.len()
            );
            last_progress = std::time::Instant::now();
        }
        if stop {
            break;
        }
    }
    Ok(evaluations)
}

/// Validate one delivered candidate without changing selection state.
pub(super) fn evaluate_prepared_trial(
    context: &TrialEvaluationContext<'_>,
    prepared: &std::result::Result<PreparedCandidate, String>,
    parameters: TrialParameters,
    mut diagnostics: Option<&mut FinalizationDiagnosticCapture<'_>>,
) -> Result<Option<EvaluatedTrial>> {
    let TrialEvaluationContext {
        configured_comparison,
        original,
        captures,
        held_out,
        config,
        fs,
        dir,
        store,
        diagnostic_trial,
        joint_trials,
        allow_role_refinement,
        has_post_eq_alternative,
        ref baseline_replay_cache,
    } = *context;
    let ((strength, sub_strength, attenuation_mode, drive_cut_db, joint_trial), omit_post_eq) =
        parameters;
    // With no required attenuation the three modes produce the same DSP.
    // Evaluate that candidate once, including its final level alignment.
    if attenuation_mode != "output"
        && drive_cut_db == 0.0
        && prepared.as_ref().is_ok_and(|value| {
            value
                .physical
                .values()
                .all(|value| value.attenuation_db == 0.0)
                && value.electrical.iter().all(|output| {
                    output.peak_dbfs.is_none_or(|peak| {
                        peak <= config.optimizer.finalization.output_ceiling_dbfs + 1e-6
                    })
                })
        })
    {
        return Ok(None);
    }
    let mut candidate = prepared
        .as_ref()
        .map(|value| value.result.clone())
        .unwrap_or_else(|_| original.clone());
    let diagnostic_strength = match diagnostic_trial {
        Some(super::super::types::FinalizationDiagnosticTrial::ZeroStrengthOutput) => Some(0.0),
        Some(super::super::types::FinalizationDiagnosticTrial::FullStrengthOutput) => Some(1.0),
        None => None,
    };
    let diagnostic_prefix = if diagnostic_strength == Some(1.0) {
        "full-strength-output"
    } else {
        "zero-strength-output"
    };
    let capture_target = diagnostics.is_some()
        && diagnostic_strength == Some(strength)
        && diagnostic_strength == Some(sub_strength)
        && attenuation_mode == "output"
        && drive_cut_db == 0.0
        && joint_trial.is_none()
        && !omit_post_eq;
    let trial_descriptor = capture_target.then(|| {
        serde_json::json!({
            "schema_version": 1,
            "trial": if diagnostic_strength == Some(1.0) { "full_strength_output" } else { "zero_strength_output" },
            "correction_strength": strength,
            "sub_correction_strength": sub_strength,
            "attenuation_mode": attenuation_mode,
            "drive_cut_db": drive_cut_db,
            "joint_trial_index": joint_trial,
            "omit_post_eq": omit_post_eq,
        })
    });
    if capture_target && let Some(capture) = diagnostics.as_deref_mut() {
        capture.target_trial_descriptor = trial_descriptor.clone();
    }
    if capture_target
        && let Some(capture) = diagnostics.as_deref_mut()
        && let Ok(prepared) = &prepared
    {
        let graph_hashes = diagnostic_graph_hashes(&prepared.result)?;
        capture.write(
            &format!("{diagnostic_prefix}-prepared"),
            serde_json::json!({
                "schema_version": 1,
                "event": &format!("{diagnostic_prefix}-prepared"),
                "trial_descriptor": trial_descriptor.as_ref(),
                "serialized_dsp_graph_projection_sha256":
                    graph_hashes.serialized_projection_sha256,
                "playback_graph_sha256": graph_hashes.playback_projection_sha256,
                "strength": strength,
                "sub_strength": sub_strength,
                "result": diagnostic_result_value(&prepared.result)?,
                "electrical": &prepared.electrical,
                    "physical_requirements": physical_requirements_value(&prepared.physical),
            }),
        );
        capture.prepared_candidate = capture.failure.is_none();
    }
    let mut stop_after_trial = false;
    let mut failure_checks = Vec::new();
    // Gate refresh may replace or remove stage entries, so a positional
    // boundary would skip new checks after the vector shrinks.
    let initial_stage_checks: Vec<_> = failed_stage_checks(&candidate).cloned().collect();
    let attempt = (|| -> Result<f64> {
        let policy = &config.optimizer.finalization;
        let before = &prepared
            .as_ref()
            .map_err(|error| failed(error.clone()))?
            .electrical;
        let protected = super::sub_output_limiter::protected_outputs(&candidate, policy)?;
        let before: Vec<_> = before
            .iter()
            .filter(|output| !protected.contains(&output.output))
            .cloned()
            .collect();
        let physical = &prepared
            .as_ref()
            .map_err(|error| failed(error.clone()))?
            .physical;
        let required = super::physical_drive::combined_attenuations(
            &before,
            physical,
            policy.output_ceiling_dbfs,
        );
        log::debug!(
            "trial strength={strength:.5} sub={sub_strength:.5} mode={attenuation_mode} required_attenuation={required:?}"
        );
        if capture_target && let Some(capture) = diagnostics.as_deref_mut() {
            let graph_hashes = diagnostic_graph_hashes(&candidate)?;
            capture.write(
                &format!("{diagnostic_prefix}-required-attenuation"),
                serde_json::json!({
                    "schema_version": 1,
                    "event": &format!("{diagnostic_prefix}-required-attenuation"),
                    "trial_descriptor": trial_descriptor.as_ref(),
                    "serialized_dsp_graph_projection_sha256":
                        graph_hashes.serialized_projection_sha256,
                    "playback_graph_sha256": graph_hashes.playback_projection_sha256,
                    "electrical_before_protection": &before,
                    "physical_requirements": physical_requirements_value(physical),
                    "protected_outputs": &protected,
                    "required_attenuation_db_by_output": &required,
                    "output_ceiling_dbfs": policy.output_ceiling_dbfs,
                }),
            );
            capture.required_attenuation = capture.failure.is_none();
        }
        let attenuation = required.values().copied().fold(0.0_f64, f64::max) + drive_cut_db;
        let safety_gate = CorrectionSafetyGateContext {
            config,
            sample_rate: fs,
            smoothing_n: config.optimizer.smooth_n,
            evaluation_band: (config.optimizer.min_freq, config.optimizer.max_freq),
            sidecar_dir: dir,
            processing_mode: config.optimizer.processing_mode.clone(),
            group_delay_budget_ms: group_delay_budget_ms(config),
        };
        apply_trial_output_attenuation_and_safety_gate(
            &mut candidate,
            &required,
            physical.values().any(|value| value.attenuation_db > 0.0),
            attenuation_mode,
            attenuation,
            &safety_gate,
        )?;
        if capture_target && let Some(capture) = diagnostics.as_deref_mut() {
            let graph_hashes = diagnostic_graph_hashes(&candidate)?;
            capture.write(
                &format!("{diagnostic_prefix}-post-safety-pre-alignment"),
                serde_json::json!({
                    "schema_version": 1,
                    "event": &format!("{diagnostic_prefix}-post-safety-pre-alignment"),
                    "trial_descriptor": trial_descriptor.as_ref(),
                    "serialized_dsp_graph_projection_sha256":
                        graph_hashes.serialized_projection_sha256,
                    "playback_graph_sha256": graph_hashes.playback_projection_sha256,
                    "result": diagnostic_result_value(&candidate)?,
                    "required_attenuation_db_by_output": &required,
                }),
            );
            capture.post_safety_candidate = capture.failure.is_none();
        }
        // Strength and output attenuation can change role-pair levels.
        // Reapply the configured alignment to this complete candidate,
        // then verify electrical limits again with those gains included.
        let mut alignment_splices = Vec::new();
        let alignment = apply_final_channel_level_alignment_with_evidence(
            &mut candidate,
            config,
            fs,
            dir,
            &mut alignment_splices,
        );
        record_rejected_crossover_checks(&mut failure_checks, &alignment_splices);
        let alignment = alignment?;
        if alignment.checks.iter().any(|check| !check.passed) {
            return Err(failed("final candidate channel-level alignment failed"));
        }
        let alignment_diagnostic = capture_target.then(|| alignment.clone());
        candidate.metadata.stage_outcomes.retain(|stage| {
            stage.stage != "final_channel_level_alignment"
                && stage.stage != "channel_level_candidate_requires_final_refinement"
        });
        candidate.metadata.stage_outcomes.push(alignment);
        let safety_budget_checks = output_safety_attenuation_budget_checks(&candidate, config)?;
        if let Some(failure) = output_safety_attenuation_failure(&safety_budget_checks) {
            return Err(failed(format!(
                "max_output_safety_attenuation_exceeded: {failure}"
            )));
        }
        record_output_safety_attenuation_budget(&mut candidate, safety_budget_checks);
        if let Some(bass) = &candidate.metadata.bass_management
            && let Some(graph) = &bass.routing_graph
        {
            // Without calibrated main/sub timing the coherent splice
            // verdict is arbitrary: reconstruct without enforcement and
            // record the skipped assessment on selection instead of
            // rejecting corrections on luck.
            let timing_refused =
                crate::topology::crossover_timing_refused(bass.optimization.as_ref());
            let (curves, cancellation) = if timing_refused {
                (
                    crate::topology::reconstruct_deployed_source_curves_unenforced(
                        &candidate.channels,
                        &retained_fir_coeffs_by_channel(&candidate),
                        graph,
                        bass.optimization.as_ref(),
                        fs,
                        dir,
                    ),
                    Vec::new(),
                )
            } else {
                crate::topology::reconstruct_deployed_source_curves_with_evidence(
                    &candidate.channels,
                    &retained_fir_coeffs_by_channel(&candidate),
                    graph,
                    bass.optimization.as_ref(),
                    fs,
                    dir,
                )
            };
            record_rejected_crossover_checks(&mut failure_checks, &cancellation);
            candidate.deployed_source_curves = curves?;
            candidate
                .metadata
                .bass_management
                .as_mut()
                .unwrap()
                .crossover_cancellation = cancellation;
        }
        let outputs = crate::electrical_headroom::assess_final_graph(
            &candidate.to_dsp_chain_output(),
            fs,
            dir,
            policy,
        )?;
        let protected = super::sub_output_limiter::protected_outputs(&candidate, policy)?;
        let electrical_failures =
            rejected_electrical_outputs(&outputs, &protected, policy.output_ceiling_dbfs);
        if !electrical_failures.is_empty() {
            failure_checks.extend(electrical_failures);
            return Err(failed(
                "final electrical replay exceeds configured output ceiling",
            ));
        }
        let drive_utilization = verify_declared_physical_drive(&mut candidate, config, fs, dir)?;
        let post_alignment_hashes = capture_target
            .then(|| diagnostic_graph_hashes(&candidate))
            .transpose()?;
        if capture_target && let Some(capture) = diagnostics.as_deref_mut() {
            capture.target_trial_post_alignment_hashes = post_alignment_hashes.clone();
            let alignment_gains = candidate
                .channels
                .iter()
                .filter_map(|(name, chain)| {
                    let gains: Vec<_> = chain
                        .plugins
                        .iter()
                        .filter(|plugin| {
                            plugin
                                .parameters
                                .get("label")
                                .and_then(serde_json::Value::as_str)
                                == Some("final_channel_level_alignment")
                        })
                        .cloned()
                        .collect();
                    (!gains.is_empty()).then_some((name.clone(), gains))
                })
                .collect::<std::collections::BTreeMap<_, _>>();
            capture.write(
                &format!("{diagnostic_prefix}-post-alignment"),
                serde_json::json!({
                    "schema_version": 1,
                    "event": &format!("{diagnostic_prefix}-post-alignment"),
                    "trial_descriptor": trial_descriptor.as_ref(),
                    "serialized_dsp_graph_projection_sha256": post_alignment_hashes
                        .as_ref()
                        .map(|hashes| &hashes.serialized_projection_sha256),
                    "playback_graph_sha256": post_alignment_hashes
                        .as_ref()
                        .map(|hashes| &hashes.playback_projection_sha256),
                    "result": diagnostic_result_value(&candidate)?,
                    "alignment_outcome": alignment_diagnostic,
                    "tagged_alignment_plugins_by_channel": alignment_gains,
                    "electrical_outputs": &outputs,
                    "physical_drive_utilization": &drive_utilization,
                }),
            );
            capture.post_alignment_candidate = capture.failure.is_none();
        }
        // Do not reuse a pre-attenuation or representative-seat verdict.
        let seat_validation = if capture_target {
            let mut replay_trace = Vec::new();
            let validation = seat_replay::validate_candidate_final_seats_with_diagnostic_trace(
                &mut candidate,
                original,
                captures,
                held_out,
                config,
                fs,
                dir,
                &mut replay_trace,
            );
            if let Some(graph_hashes) = &post_alignment_hashes {
                for record in &mut replay_trace {
                    record.replayed_serialized_dsp_graph_projection_sha256 =
                        Some(graph_hashes.serialized_projection_sha256.clone());
                    record.replayed_playback_graph_sha256 =
                        Some(graph_hashes.playback_projection_sha256.clone());
                }
            }
            if let Some(capture) = diagnostics.as_deref_mut() {
                capture.write(
                    &format!("{diagnostic_prefix}-useful-output-replay"),
                    serde_json::json!({
                        "schema_version": 1,
                        "event": &format!("{diagnostic_prefix}-useful-output-replay"),
                        "trial_descriptor": trial_descriptor.as_ref(),
                        "replayed_serialized_dsp_graph_projection_sha256": post_alignment_hashes
                            .as_ref()
                            .map(|hashes| &hashes.serialized_projection_sha256),
                        "replayed_playback_graph_sha256": post_alignment_hashes
                            .as_ref()
                            .map(|hashes| &hashes.playback_projection_sha256),
                        "replay_records": replay_trace,
                        "validation_error": validation.as_ref().err().map(ToString::to_string),
                    }),
                );
                capture.useful_output_replay =
                    capture.failure.is_none() && !replay_trace.is_empty();
            }
            validation
        } else {
            seat_replay::validate_candidate_final_seats_cached(
                &mut candidate,
                original,
                captures,
                held_out,
                config,
                fs,
                dir,
                baseline_replay_cache,
            )
        };
        if let Some(report) = candidate.metadata.correction_acceptance.as_ref() {
            failure_checks = roomeq_engine::quality::runtime_acceptance_failure_checks(report);
            if report
                .violations
                .iter()
                .any(|violation| violation == "unexplained_useful_output_loss")
                && let Some(quality) = report.acoustic_quality.as_ref()
            {
                for output in &quality.useful_output {
                    let subwoofer = output.logical_input.as_deref().is_some_and(|input| {
                        let key = config
                            .system
                            .as_ref()
                            .and_then(|system| system.speakers.get(input))
                            .map(String::as_str)
                            .unwrap_or(input);
                        is_subwoofer_channel(config, input)
                            || matches!(
                                config.speakers.get(key),
                                Some(
                                    SpeakerConfig::MultiSub(_)
                                        | SpeakerConfig::Dba(_)
                                        | SpeakerConfig::Cardioid(_)
                                )
                            )
                    });
                    let loss = output
                        .unexplained_loss_rms_db
                        .max(output.bass_unexplained_loss_rms_db.unwrap_or(0.0));
                    if !subwoofer && loss > policy.max_useful_output_loss_db {
                        failure_checks.push(failed_numeric_margin(
                            &format!(
                                "useful_output_{}_{}_seat_{}",
                                output.partition,
                                output.logical_input.as_deref().unwrap_or("unknown"),
                                output.seat_index
                            ),
                            loss,
                            policy.max_useful_output_loss_db,
                            MarginBoundary::Maximum,
                        ));
                    }
                }
            }
        }
        seat_validation?;
        configured_comparison.attach(&mut candidate);
        let configured_metrics = seat_replay::configured_selection_metrics(
            candidate
                .metadata
                .correction_acceptance
                .as_ref()
                .ok_or_else(|| failed("configured selection acceptance unavailable"))?,
        )
        .map_err(|error| failed(error.to_string()))?;
        let report = candidate
            .metadata
            .correction_acceptance
            .as_mut()
            .ok_or_else(|| failed("final correction acceptance unavailable"))?;
        super::super::validation_scorecard::align_report_metrics_to_scorecard(report);
        let accepted_via_safe_reversion = matches!(
            report.decision,
            roomeq_model::CorrectionDecision::RevertedStage
                | roomeq_model::CorrectionDecision::IdentityFallback
        );
        let only_reversion_history = report
            .violations
            .iter()
            .all(|violation| violation == "audibility_regression_reverted");
        if (!report.accepted && !accepted_via_safe_reversion)
            || (accepted_via_safe_reversion && !only_reversion_history)
        {
            return Err(failed(format!(
                "final correction policy rejected: {:?}",
                report.violations
            )));
        }
        // Passing vetoes is necessary but does not establish improvement.
        // A realized identity is unchanged; a nonidentity candidate must
        // improve the declared primary metric beyond the engineering
        // selection floor. This does not claim a listening threshold.
        // Joint array refinements are the exception: their purpose is the
        // physical-drive trade the candidate score already prices, and
        // their marginal acoustic effect can legitimately be small. They
        // are judged by the per-seat benefit floor below (every training
        // seat must still improve beyond uncertainty), never by the
        // identity loophole, and all regression budgets still apply.
        // A pure broadband level change (a drive-cut trial, safety
        // attenuation) reads as zero centered correction, but it is a
        // real playback change, not an identity: the configured
        // comparison's recorded post-reference gain proves it.
        let configured_unchanged = report.acoustic_quality.as_ref().is_some_and(|quality| {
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
        });
        let identity_candidate = joint_trial.is_none()
            && is_identity_correction(&report.metrics)
            && configured_unchanged;
        if !configured_metrics.training_improvement_db.is_finite()
            || configured_metrics.training_improvement_db
                <= policy.min_primary_improvement_db.max(1e-6)
        {
            if identity_candidate {
                report.accepted = false;
                report.decision = roomeq_model::CorrectionDecision::IdentityFallback;
                report.refresh_outcome();
            } else if joint_trial.is_some()
                && configured_metrics.training_improvement_db.is_finite()
            {
                // Defer to the per-seat benefit floor below.
            } else {
                failure_checks.push(failed_numeric_margin(
                    "primary_improvement_below_floor",
                    configured_metrics.training_improvement_db,
                    policy.min_primary_improvement_db.max(1e-6),
                    MarginBoundary::ExclusiveMinimum,
                ));
                return Err(failed(format!(
                    "configured whole-playback metric did not reach meaningful improvement: improvement_db={:.9}, minimum_improvement_db={:.9}, correction_rms_db={:.9}, max_abs_correction_db={:.9}",
                    configured_metrics.training_improvement_db,
                    policy.min_primary_improvement_db,
                    report.metrics.correction_rms_db,
                    report.metrics.max_abs_correction_db,
                )));
            }
        } else if accepted_via_safe_reversion {
            // The stage reversion is historical: this exact remaining DSP
            // has now passed electrical, crossover, alignment, every-seat,
            // output-preservation and primary-improvement checks. Keep the
            // reverted stages for diagnostics, not as a stale veto.
            report.accepted = true;
            report.decision = roomeq_model::CorrectionDecision::Accepted;
            report.violations.clear();
            report.refresh_outcome();
        }
        let quality = report
            .acoustic_quality
            .as_mut()
            .ok_or_else(|| failed("final acoustic evidence unavailable"))?;
        if quality.final_seats.is_empty() {
            return Err(failed("final physical-seat evidence unavailable"));
        }
        // WP5a benefit floor: every training seat of a non-identity
        // candidate must improve beyond measurement uncertainty, or the
        // candidate shows no demonstrated benefit and selection prefers
        // a simpler protected result. Identity candidates skip the
        // floor: with no correction applied there is nothing to
        // reject, and they flow through as the protected baseline.
        // Joint refinements never skip it: a centered metric can read a
        // level-changing array trim as zero correction, but the trim is
        // a real graph change that must demonstrate seat benefit.
        if joint_trial.is_some() || !is_identity_correction(&report.metrics) {
            let benefit = training_seats_show_benefit(
                &quality.final_seats,
                policy.min_improvement_lower_bound_db,
            );
            if benefit.is_err() {
                for seat in quality.final_seats.iter().filter(|seat| {
                    seat.partition == "training"
                        && seat
                            .improvement_lower_bound_db
                            .partial_cmp(&policy.min_improvement_lower_bound_db)
                            != Some(std::cmp::Ordering::Greater)
                }) {
                    failure_checks.push(failed_numeric_margin(
                        &format!(
                            "training_benefit_{}_seat_{}",
                            seat.logical_input, seat.seat_index
                        ),
                        seat.improvement_lower_bound_db,
                        policy.min_improvement_lower_bound_db,
                        MarginBoundary::ExclusiveMinimum,
                    ));
                }
            }
            benefit.map_err(failed)?;
        }
        let peak = outputs
            .iter()
            .filter_map(|output| output.peak_dbfs)
            .fold(f64::NEG_INFINITY, f64::max);
        quality.temporal.available_headroom_db = peak.is_finite().then_some(-peak);
        // Equal seat weighting, with actual delivered target errors; gain
        // preservation remains a hard constraint above, not a score offset.
        let score = configured_metrics.mean_post_db;
        if !score.is_finite() {
            return Err(failed("nonfinite final candidate score"));
        }
        let acoustic_score = score;
        let score = super::physical_drive::candidate_score(
            acoustic_score,
            drive_utilization,
            policy.physical_drive_weight,
        )
        .map_err(failed)?;
        candidate
            .metadata
            .stage_outcomes
            .retain(|stage| stage.stage != "final_candidate_objective");
        candidate.metadata.stage_outcomes.push(StageOutcome {
                stage: "final_candidate_objective".into(),
                status: StageStatus::Applied,
                checks: vec![StageCheck {
                    id: "delivered_candidate_score".into(),
                    kind: StageCheckKind::Quality,
                    passed: true,
                    observed: Some(score),
                    limit: None,
                    diagnostic: Some(serde_json::json!({
                        "mean_seat_target_error_db": acoustic_score,
                        "score_basis": "configured_routing_unprocessed_captures_v1",
                        "configured_training_improvement_db": configured_metrics.training_improvement_db,
                        "worst_declared_drive_utilization": drive_utilization,
                        "physical_drive_weight": policy.physical_drive_weight,
                        "scope": "historical selection-stage ranking; later pruning may change the graph; declared sampled steady-sine demand, not authenticated hardware capacity or perceptual benefit"
                    }).to_string()),
                }],
                advisories: vec!["all_electrical_physical_and_seat_constraints_remain_hard_gates".into()],
            });
        record_final_electrical_stage(
            &mut candidate,
            &outputs,
            policy,
            format!(
                "required_output_attenuation_db={attenuation:.9}; required_physical_attenuation_db={:.9}; mode={attenuation_mode}",
                physical
                    .values()
                    .map(|value| value.attenuation_db)
                    .fold(0.0_f64, f64::max)
            ),
        )?;
        crate::export::bind_final_convolution_artifacts(&mut candidate, dir, store, fs)?;
        refresh_final_reports(&mut candidate, config, fs, dir);
        let epa_checks = super::epa::assess(&mut candidate, config);
        if epa_checks.iter().any(|check| !check.passed) {
            failure_checks.extend(epa_checks.into_iter().filter(|check| !check.passed));
            return Err(failed(
                "delivered frozen EPA spectral error regressed or is unavailable",
            ));
        }
        sanity_check_result(&candidate)?;
        let intact_full_correction =
            strength == 1.0 && sub_strength == 1.0 && same_correction_kernels(original, &candidate);
        let all_seats_improved = candidate
            .metadata
            .correction_acceptance
            .as_ref()
            .and_then(|report| report.acoustic_quality.as_ref())
            .is_some_and(|quality| {
                quality
                    .final_seats
                    .iter()
                    .all(|seat| seat.improvement_lower_bound_db > 1e-6)
            });
        let residual_is_negligible = candidate
            .metadata
            .correction_acceptance
            .as_ref()
            .and_then(|report| report.acoustic_quality.as_ref())
            .is_some_and(|quality| {
                quality
                    .final_seats
                    .iter()
                    .map(|seat| seat.post_weighted_rms_db)
                    .sum::<f64>()
                    / quality.final_seats.len().max(1) as f64
                    <= 0.05
            });
        // An optional splice EQ must compete with its absence under the
        // same final electrical and native-seat checks, even if the first
        // complete candidate passes. Keep the existing shortcut otherwise.
        stop_after_trial = !has_post_eq_alternative
            && policy.physical_drive_weight == 0.0
            && ((intact_full_correction && (all_seats_improved || !allow_role_refinement))
                || residual_is_negligible);
        Ok(score)
    })();
    if attempt.is_err() {
        retain_failed_candidate_checks(&mut failure_checks, &candidate, &initial_stage_checks);
    }
    let trial_id = if let Some(index) = joint_trial {
        joint_trials[index].id()
    } else if drive_cut_db == 0.0 {
        format!("correction_strength_{strength:.5}_sub_{sub_strength:.5}_{attenuation_mode}")
    } else {
        format!(
            "correction_strength_{strength:.5}_sub_{sub_strength:.5}_{attenuation_mode}_drive_cut_{drive_cut_db:.5}"
        )
    };
    let check = StageCheck {
        id: if omit_post_eq {
            format!("{trial_id}_without_post_eq")
        } else {
            trial_id
        },
        // Rejected alternatives are diagnostic search outcomes. The
        // selected graph has separate enforced final safety evidence.
        kind: StageCheckKind::Quality,
        passed: attempt.is_ok(),
        observed: attempt.as_ref().ok().copied(),
        limit: None,
        diagnostic: attempt.as_ref().err().map(|error| {
            serde_json::json!({
                "reason": error.to_string(),
                "gate_checks": failure_checks,
            })
            .to_string()
        }),
    };
    Ok(Some(EvaluatedTrial {
        candidate: Some(candidate),
        attempt,
        check,
        stop_after_trial,
    }))
}
