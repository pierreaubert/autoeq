use super::captured_branch_latency::capture_branch_latency;
use super::captured_branch_latency::reinstall_orphaned_latency_alignment;
use super::helpers::excursion_aware_band;
use super::helpers::reconcile_group_delay_summary;
use super::helpers::supporting_source_output_names;
use super::helpers::sync_chain_reported_curve;
use super::is::is_runtime_quality_violation;
use super::is::release_masking_without_fir_bulk;
use super::refresh::limit_runtime_combined_boost;
use super::refresh::refresh_combined_scores;
use super::refresh::refresh_optimizer_evidence;
use super::revert::revert_all_correction_stages;
use super::revert::revert_regressed_correction_stages;
use super::runtime::runtime_acceptance_evidence;
use crate::chain_realization::*;
pub use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::RoomConfig;
use roomeq_model::{AutoeqError, Result};
use std::path::Path;

pub(in super::super) fn apply_final_correction_safety_gate(
    result: &mut RoomOptimizationResult,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
    processing_mode: roomeq_model::ProcessingMode,
    group_delay_budget_ms: Option<f64>,
) {
    use roomeq_engine::quality::CorrectionDecision;

    let captured_latency = capture_branch_latency(result);
    let optimizer_confidence = refresh_optimizer_evidence(result);
    let optimizer_rejected =
        optimizer_confidence == Some(roomeq_engine::OptimizerConfidence::Unusable);
    let mut reverted = if optimizer_rejected {
        let reverted = revert_all_correction_stages(
            result,
            sample_rate,
            smoothing_n,
            evaluation_band,
            sidecar_dir,
            true,
        );
        refresh_combined_scores(result);
        if !reverted.is_empty() {
            result
                .metadata
                .stage_outcomes
                .push(roomeq_model::StageOutcome {
                    checks: Vec::new(),
                    stage: "optimizer_confidence_correction_reversion".to_string(),
                    status: roomeq_model::StageStatus::Degraded,
                    advisories: reverted
                        .iter()
                        .map(|stage| format!("optimizer_confidence_unusable_reverted_{stage}"))
                        .collect(),
                });
        }
        reverted
    } else {
        Vec::new()
    };
    let mut accepted_report = None;
    let mut score_basis_changed = false;
    let supporting_source_outputs = supporting_source_output_names(result);
    // Canonical order: per-channel stage pushes, revert lists, and the
    // best-report tiebreak below must not depend on HashMap iteration.
    let mut gate_names: Vec<String> = result.channel_results.keys().cloned().collect();
    gate_names.sort();
    for name in &gate_names {
        let Some(channel) = result.channel_results.get_mut(name) else {
            continue;
        };
        if supporting_source_outputs.contains(name) {
            continue;
        }
        // Physical multi-sub driver stages cannot be reconstructed by the
        // logical-channel evaluator because that curve already represents the
        // combined sub output.  Keep their topology-score fallback.  A plain
        // route-owned low-pass, however, is reconstructible and must use the
        // route-removed acceptance path below; otherwise the intentional
        // low-pass rolloff is mistaken for correction regression.
        if result
            .channels
            .get(name)
            .is_some_and(|chain| chain.drivers.is_some() && !has_route_owned_bass_low_pass(chain))
        {
            // A group with limited-band EQ carries an absolute broadband
            // target. Do not erase its bass/treble error by re-centering each
            // curve, or compare normalized flatness with target-relative loss.
            if let Some(target) = result
                .channels
                .get(name)
                .and_then(|chain| chain.target_curve.clone())
            {
                let target: roomeq_model::Curve = target.into();
                let score = |curve: &roomeq_model::Curve| {
                    roomeq_engine::group::target_error_score(
                        curve,
                        &target,
                        evaluation_band.0,
                        evaluation_band.1,
                    )
                };
                channel.pre_score = score(&channel.initial_curve);
                channel.post_score = score(&channel.final_curve);
                score_basis_changed = true;
            }
            let topology_epsilon = (channel.pre_score.abs() * 1e-4).max(1e-6);
            let topology_regressed = !channel.post_score.is_finite()
                || channel.post_score > channel.pre_score + topology_epsilon;
            if topology_regressed {
                let existing_chain = result.channels.get(name).cloned();
                if let Some(mut chain) = existing_chain {
                    let stages = correction_stages(&chain);
                    for stage in &stages {
                        remove_correction_stage(&mut chain, *stage);
                    }
                    if !stages.is_empty()
                        && let Ok(final_curve) = apply_logical_channel_chain(
                            &chain,
                            &channel.initial_curve,
                            sample_rate,
                            sidecar_dir,
                        )
                    {
                        channel.final_curve = final_curve.clone();
                        channel.post_score = channel.pre_score;
                        channel.biquads.clear();
                        channel.fir_coeffs = None;
                        chain.final_curve = Some((&final_curve).into());
                        chain.eq_response = None;
                        result.channels.insert(name.clone(), chain);
                        let stage_names: Vec<_> = stages
                            .iter()
                            .map(|stage| format!("{name}:{}", stage.as_str()))
                            .collect();
                        reverted.extend(stage_names.iter().cloned());
                        result
                            .metadata
                            .stage_outcomes
                            .push(roomeq_model::StageOutcome {
                                checks: Vec::new(),
                                stage: format!("final_correction_safety_{name}"),
                                status: roomeq_model::StageStatus::Degraded,
                                advisories: stage_names
                                    .iter()
                                    .map(|stage| format!("topology_regression_reverted_{stage}"))
                                    .collect(),
                            });
                    }
                }
            }
            continue;
        }
        let physical_target = result
            .channels
            .get(name)
            .and_then(|chain| chain.physical_correction_target.as_ref());
        let target_metadata_valid = physical_target.is_none_or(|target| target.validate().is_ok());
        let mut target = result
            .channels
            .get(name)
            .and_then(|chain| {
                chain
                    .physical_correction_target
                    .as_ref()
                    .map(|target| target.curve.clone())
                    .or_else(|| chain.target_curve.clone())
            })
            .map(roomeq_model::Curve::from)
            .unwrap_or_else(|| {
                let mean = channel.initial_curve.spl.mean().unwrap_or(0.0);
                let mut target = channel.initial_curve.clone();
                target.spl.fill(mean);
                target.phase = None;
                target
            });
        if result.channels.get(name).is_none_or(|chain| {
            chain.target_curve.is_none() && chain.physical_correction_target.is_none()
        }) {
            align_target_level(&channel.initial_curve, &mut target);
        }
        let mut acceptance_initial = channel.initial_curve.clone();
        let mut acceptance_post = result
            .channels
            .get(name)
            .and_then(|chain| {
                correction_only_curve(
                    chain,
                    &channel.initial_curve,
                    &channel.final_curve,
                    sample_rate,
                    sidecar_dir,
                )
            })
            .unwrap_or_else(|| channel.final_curve.clone());
        if let Some(physical) = physical_target.filter(|_| target_metadata_valid) {
            // Restore exactly the initial calibrated measurement plane after
            // removing structural routing; correction trims remain correction.
            acceptance_initial
                .spl
                .mapv_inplace(|level| level + physical.measurement_alignment_gain_db);
            acceptance_post
                .spl
                .mapv_inplace(|level| level + physical.measurement_alignment_gain_db);
        }
        let mut report = result
            .channels
            .get(name)
            .filter(|_| target_metadata_valid)
            .and_then(|chain| {
                evaluate_passband_correction_acceptance(
                    chain,
                    &acceptance_initial,
                    &acceptance_post,
                    &target,
                    smoothing_n,
                    excursion_aware_band(chain, evaluation_band),
                )
            });
        // Routed published scores can include intentional crossover rolloff
        // only on the post side. Use the same correction-only basis and band
        // as the acceptance replay for this veto, not that asymmetric pair.
        let topology_band = result
            .channels
            .get(name)
            .and_then(|chain| {
                route_passband(
                    chain,
                    &acceptance_initial,
                    excursion_aware_band(chain, evaluation_band),
                )
            })
            .unwrap_or(evaluation_band);
        let (topology_pre, topology_post) = if result.channels.get(name).is_some_and(|chain| {
            chain
                .plugins
                .iter()
                .any(|plugin| plugin.plugin_type == "crossover")
                || is_graph_routed_bass_output(chain)
        }) {
            // Crop before resampling, just as the target gate does. Passing
            // bounds alone still lets interpolation pull stopband samples
            // into an in-band edge and change the supposedly same-band veto.
            result
                .channels
                .get(name)
                .and_then(|chain| {
                    passband_curves(
                        chain,
                        &[&acceptance_initial, &acceptance_post],
                        excursion_aware_band(chain, evaluation_band),
                    )
                })
                .map(|curves| {
                    // A common Post-EQ is designed for the routed sum around
                    // crossover. Above that region, protect the configured
                    // main target rather than penalizing its intended slope.
                    if let Some(target) = result
                        .channels
                        .get(name)
                        .filter(|chain| has_routed_post_eq(chain))
                        .and_then(|chain| {
                            chain
                                .physical_correction_target
                                .as_ref()
                                .map(|target| &target.curve)
                                .or(chain.target_curve.as_ref())
                        })
                    {
                        let target: roomeq_model::Curve = target.clone().into();
                        return (
                            roomeq_engine::group::target_error_score(
                                &curves[0],
                                &target,
                                topology_band.0,
                                topology_band.1,
                            ),
                            roomeq_engine::group::target_error_score(
                                &curves[1],
                                &target,
                                topology_band.0,
                                topology_band.1,
                            ),
                        );
                    }
                    if let Some(target) = result
                        .channels
                        .get(name)
                        .filter(|_| target_metadata_valid)
                        .and_then(|chain| {
                            chain
                                .physical_correction_target
                                .as_ref()
                                .map(|target| &target.curve)
                                .or(chain.target_curve.as_ref())
                        })
                    {
                        let target: roomeq_model::Curve = target.clone().into();
                        let target_relative_flat_loss = |curve: &roomeq_model::Curve| {
                            let aligned_target =
                                autoeq_core::interpolate_log_space(&curve.freq, &target);
                            let neutral = roomeq_model::Curve {
                                freq: curve.freq.clone(),
                                spl: &curve.spl - &aligned_target.spl,
                                phase: curve.phase.clone(),
                                ..Default::default()
                            };
                            roomeq_engine::topology::compute_flat_loss(
                                &neutral,
                                topology_band.0,
                                topology_band.1,
                            )
                        };
                        return (
                            target_relative_flat_loss(&curves[0]),
                            target_relative_flat_loss(&curves[1]),
                        );
                    }
                    (
                        roomeq_engine::topology::compute_flat_loss(
                            &curves[0],
                            topology_band.0,
                            topology_band.1,
                        ),
                        roomeq_engine::topology::compute_flat_loss(
                            &curves[1],
                            topology_band.0,
                            topology_band.1,
                        ),
                    )
                })
                .unwrap_or((f64::NAN, f64::NAN))
        } else {
            (channel.pre_score, channel.post_score)
        };
        // Publish the same correction-only comparison used by this gate.
        // Otherwise downstream seed reliability compares raw pre-EQ shape
        // with post-EQ crossover rolloff, a different physical quantity.
        if topology_pre.is_finite()
            && topology_post.is_finite()
            && (channel.pre_score != topology_pre || channel.post_score != topology_post)
        {
            channel.pre_score = topology_pre;
            channel.post_score = topology_post;
            score_basis_changed = true;
        }
        let topology_epsilon = (topology_pre.abs() * 1e-4).max(1e-6);
        let topology_improved =
            topology_pre.is_finite() && topology_post < topology_pre - topology_epsilon;
        let topology_regressed = topology_pre.is_finite()
            && (!topology_post.is_finite() || topology_post > topology_pre + topology_epsilon);
        let regressed = report.as_ref().is_none_or(|report| {
            // FIR windowing and response evaluation can leave sub-millidecibel
            // residuals on an otherwise exactly flat fixture. Do not classify
            // that numerical floor as an audible target-RMS regression.
            let epsilon = (report.metrics.pre_target_weighted_rms_db.abs() * 1e-4).max(1e-4);
            let target_weighted_regressed = !report.metrics.post_target_weighted_rms_db.is_finite()
                || report.metrics.post_target_weighted_rms_db
                    > report.metrics.pre_target_weighted_rms_db + epsilon;
            let regression_ratio = if report.metrics.pre_target_weighted_rms_db > 1e-9 {
                (report.metrics.post_target_weighted_rms_db
                    - report.metrics.pre_target_weighted_rms_db)
                    / report.metrics.pre_target_weighted_rms_db
            } else {
                f64::INFINITY
            };
            // Asymmetric and multi-measurement objectives can trade a small
            // increase in symmetric target RMS for a meaningful improvement in
            // their configured topology score. Preserve that bounded tradeoff;
            // larger or objective-wide regressions still fall back safely.
            // The topology score is the optimizer's calibrated acceptance
            // objective.  Its target-level convention can differ from the
            // report's weighted-RMS presentation for a fitted PEQ, so retain
            // an objectively improving correction unless that discrepancy is
            // itself gross (more than a factor of two).
            // The configured topology score remains authoritative when a
            // deployed correction actually changed the response.  Ignore an
            // inconsistent legacy score only for an acoustically identity
            // realization; older callers can carry stale pre/post scores.
            let meaningful_topology_regression =
                topology_regressed && report.metrics.max_abs_correction_db > topology_epsilon;

            meaningful_topology_regression
                || (target_weighted_regressed && (!topology_improved || regression_ratio > 1.0))
        });
        // Bounded tradeoff kept: target-weighted RMS regressed slightly but
        // the configured topology objective improved within the allowed band,
        // so the correction stays deployed. Reconcile the published report
        // with that decision instead of reporting a rejection with no
        // reverted stage; the underlying metrics remain visible.
        if !regressed
            && let Some(report) = report.as_mut()
            && report
                .violations
                .iter()
                .any(|violation| violation == "target_weighted_rms_regressed")
        {
            report
                .violations
                .retain(|violation| violation != "target_weighted_rms_regressed");
            if report.violations.is_empty() {
                report.accepted = true;
                report.decision = CorrectionDecision::Accepted;
            }
        }
        if let Some(report) = &report {
            log::debug!(
                "Final correction safety '{}': topology {:.4} -> {:.4}, target-weighted RMS {:.4} -> {:.4}, regressed={}",
                name,
                topology_pre,
                topology_post,
                report.metrics.pre_target_weighted_rms_db,
                report.metrics.post_target_weighted_rms_db,
                regressed,
            );
        }
        // Keep the rejected candidate's actual comparisons before rollback
        // replaces the published curves and scores with the fallback result.
        // Quality checks are diagnostics: the bounded topology/target tradeoff
        // above remains the decision, not an AND of these individual checks.
        let mut candidate_checks = vec![roomeq_model::StageCheck {
            id: "candidate_topology_score_regression".into(),
            kind: roomeq_model::StageCheckKind::Quality,
            passed: !topology_regressed,
            observed: topology_post.is_finite().then_some(topology_post),
            limit: topology_pre
                .is_finite()
                .then_some(topology_pre + topology_epsilon),
            diagnostic: Some(format!(
                "pre_score={topology_pre}; band_hz={topology_band:?}; basis=safety_gate_topology_comparison"
            )),
        }];
        if let Some(candidate) = &report {
            let before = candidate.metrics.pre_target_weighted_rms_db;
            let after = candidate.metrics.post_target_weighted_rms_db;
            let limit = before + (before.abs() * 1e-4).max(1e-4);
            candidate_checks.push(roomeq_model::StageCheck {
                id: "candidate_target_weighted_rms_regression".into(),
                kind: roomeq_model::StageCheckKind::Quality,
                passed: after.is_finite() && after <= limit,
                observed: after.is_finite().then_some(after),
                limit: limit.is_finite().then_some(limit),
                diagnostic: Some(format!(
                    "pre_target_weighted_rms_db={before}; max_abs_correction_db={}",
                    candidate.metrics.max_abs_correction_db
                )),
            });
        }
        result
            .metadata
            .stage_outcomes
            .push(roomeq_model::StageOutcome {
                stage: format!("final_correction_candidate_assessment_{name}"),
                status: if regressed {
                    roomeq_model::StageStatus::Degraded
                } else {
                    roomeq_model::StageStatus::Applied
                },
                checks: candidate_checks,
                advisories: vec![format!(
                    "candidate_regressed={regressed}; evidence_captured_before_reversion"
                )],
            });
        let has_revertible_correction_stage = result
            .channels
            .get(name)
            .is_some_and(|chain| !correction_stages(chain).is_empty());
        if (!regressed || has_revertible_correction_stage)
            && report.as_ref().is_some_and(|report| {
                accepted_report.as_ref().is_none_or(
                    |current: &roomeq_engine::quality::CorrectionAcceptanceReport| {
                        report.metrics.improvement_db < current.metrics.improvement_db
                    },
                )
            })
        {
            accepted_report = report;
        }

        let can_identity_fallback = result.channels.get(name).is_some_and(|chain| {
            chain
                .plugins
                .iter()
                .all(|plugin| matches!(plugin.plugin_type.as_str(), "eq" | "convolution"))
        });
        if regressed && can_identity_fallback {
            channel.final_curve = channel.initial_curve.clone();
            channel.post_score = channel.pre_score;
            channel.biquads.clear();
            channel.fir_coeffs = None;
            if let Some(chain) = result.channels.get_mut(name) {
                chain
                    .plugins
                    .retain(|plugin| !matches!(plugin.plugin_type.as_str(), "eq" | "convolution"));
                chain.final_curve = Some((&channel.final_curve).into());
                chain.eq_response = None;
            }
            reverted.push(name.clone());
            result
                .metadata
                .stage_outcomes
                .push(roomeq_model::StageOutcome {
                    checks: Vec::new(),
                    stage: format!("final_correction_safety_{name}"),
                    status: roomeq_model::StageStatus::Degraded,
                    advisories: vec!["audibility_regression_reverted".to_string()],
                });
        } else if regressed {
            let stage_revert = result.channels.get(name).and_then(|chain| {
                revert_regressed_correction_stages(
                    chain,
                    &channel.initial_curve,
                    &target,
                    sample_rate,
                    smoothing_n,
                    excursion_aware_band(chain, evaluation_band),
                    sidecar_dir,
                )
            });
            if let Some((mut chain, curve, stages, report)) = stage_revert {
                channel.final_curve = curve;
                // `pre_score`/`post_score` are topology-specific flat-loss
                // values. Do not replace one side with the safety gate's
                // psychoacoustic weighted-RMS metric after a revert; those
                // units are not comparable. A revert is conservatively
                // reported as no topology-score improvement.
                channel.post_score = channel.pre_score;
                if stages.contains(&CorrectionStage::Peq) {
                    channel.biquads.clear();
                }
                // The hybrid crossover stage carries the channel FIR, so it
                // must release the coefficients like a plain FIR revert:
                // orphaned coefficients with no convolution read as FIR
                // evidence that can never resolve, failing Hybrid
                // temporal-evidence policy downstream.
                if stages.contains(&CorrectionStage::Fir)
                    || stages.contains(&CorrectionStage::Hybrid)
                {
                    channel.fir_coeffs = None;
                }
                release_masking_without_fir_bulk(&mut chain);
                sync_chain_reported_curve(&mut chain, &channel.final_curve);
                result.channels.insert(name.clone(), chain);
                let stage_names: Vec<_> = stages
                    .iter()
                    .map(|stage| format!("{name}:{}", stage.as_str()))
                    .collect();
                reverted.extend(stage_names.iter().cloned());
                accepted_report = Some(report);
                result
                    .metadata
                    .stage_outcomes
                    .push(roomeq_model::StageOutcome {
                        checks: Vec::new(),
                        stage: format!("final_correction_safety_{name}"),
                        status: roomeq_model::StageStatus::Degraded,
                        advisories: stage_names
                            .iter()
                            .map(|stage| format!("audibility_regression_reverted_{stage}"))
                            .collect(),
                    });
            } else {
                let mut fallback = result.channels.get(name).cloned();
                let stages = fallback.as_ref().map(correction_stages).unwrap_or_default();
                if let Some(chain) = fallback.as_mut() {
                    for stage in &stages {
                        remove_correction_stage(chain, *stage);
                    }
                }
                let fallback_curve = fallback.as_ref().and_then(|chain| {
                    apply_logical_channel_chain(
                        chain,
                        &channel.initial_curve,
                        sample_rate,
                        sidecar_dir,
                    )
                    .ok()
                });
                if let (Some(mut chain), Some(curve)) = (fallback, fallback_curve)
                    && !stages.is_empty()
                {
                    channel.final_curve = curve.clone();
                    channel.post_score = channel.pre_score;
                    channel.biquads.clear();
                    channel.fir_coeffs = None;
                    release_masking_without_fir_bulk(&mut chain);
                    chain.final_curve = Some((&curve).into());
                    chain.eq_response = None;
                    result.channels.insert(name.clone(), chain);
                    let stage_names: Vec<_> = stages
                        .iter()
                        .map(|stage| format!("{name}:{}", stage.as_str()))
                        .collect();
                    reverted.extend(stage_names.iter().cloned());
                    result
                        .metadata
                        .stage_outcomes
                        .push(roomeq_model::StageOutcome {
                            checks: Vec::new(),
                            stage: format!("final_correction_safety_{name}"),
                            status: roomeq_model::StageStatus::Degraded,
                            advisories: stage_names
                                .iter()
                                .map(|stage| format!("audibility_regression_reverted_{stage}"))
                                .collect(),
                        });
                } else {
                    result
                        .metadata
                        .stage_outcomes
                        .push(roomeq_model::StageOutcome {
                            checks: Vec::new(),
                            stage: format!("final_correction_safety_{name}"),
                            status: roomeq_model::StageStatus::Degraded,
                            advisories: vec![
                                "audibility_regression_has_no_revertible_correction_stage"
                                    .to_string(),
                            ],
                        });
                }
            }
        }
    }

    if !reverted.is_empty() || score_basis_changed {
        let (pre, post) = mean_channel_scores(&result.channel_results);
        if score_basis_changed {
            result.combined_pre_score = pre;
            result.metadata.pre_score = pre;
        }
        result.combined_post_score = post;
        result.metadata.post_score = post;
    }
    let had_acceptance_report = accepted_report.is_some();
    if let Some(mut report) = accepted_report {
        if optimizer_rejected || !reverted.is_empty() {
            report.accepted = false;
            report.decision = if reverted.len() == result.channel_results.len()
                && reverted.iter().all(|stage| !stage.contains(':'))
            {
                CorrectionDecision::IdentityFallback
            } else {
                CorrectionDecision::RevertedStage
            };
            report.violations.push(if optimizer_rejected {
                "optimizer_confidence_unusable".to_string()
            } else {
                "audibility_regression_reverted".to_string()
            });
            report.reverted_stages = reverted.clone();
        }
        if let Some((mut quality, mut realization, policy)) = runtime_acceptance_evidence(
            result,
            sample_rate,
            smoothing_n,
            evaluation_band,
            sidecar_dir,
            processing_mode.clone(),
            group_delay_budget_ms,
        ) {
            if limit_runtime_combined_boost(
                result,
                quality.max_boost_db,
                policy.max_boost_db,
                sample_rate,
                smoothing_n,
                evaluation_band,
                sidecar_dir,
            ) {
                refresh_combined_scores(result);
                if let Some((recomputed_quality, recomputed_realization, _)) =
                    runtime_acceptance_evidence(
                        result,
                        sample_rate,
                        smoothing_n,
                        evaluation_band,
                        sidecar_dir,
                        processing_mode.clone(),
                        group_delay_budget_ms,
                    )
                {
                    quality = recomputed_quality;
                    realization = recomputed_realization;
                }
            }
            log::debug!(
                "Runtime acceptance: pre/post RMS {:.4}/{:.4} dB, pre p95 {:.4} dB, p95 {:.4} dB, worst {:.4} dB, worst-position improvement {:.4} dB, max boost {:.4} dB, induced GD {:?} ms, pre-ringing {:?} dB, latency {:?} ms, realization max {:?} dB, failed {:?}",
                quality.training.pre_weighted_rms_median_db,
                quality.training.post_weighted_rms_median_db,
                quality.training.pre_p95_abs_residual_db,
                quality.training.post_p95_abs_residual_db,
                quality.training.post_worst_abs_residual_db,
                quality.training.worst_position_improvement_db,
                quality.max_boost_db,
                quality.induced_group_delay_rms_ms,
                quality.temporal.pre_ringing_audible_db,
                quality.temporal.latency_ms,
                realization.max_abs_error_db,
                realization.failed_channels,
            );
            let _ = roomeq_engine::quality::enforce_runtime_acceptance_evidence(
                &mut report,
                quality,
                realization,
                policy,
            );
            log::debug!("Runtime acceptance violations: {:?}", report.violations);
            if report.violations.iter().any(|violation| {
                is_runtime_quality_violation(violation)
                    && violation != "audibility_regression_reverted"
            }) {
                // The report below is refreshed to describe reverted playback.
                // Preserve the refusal's original measurements before rollback.
                let refusal_checks =
                    roomeq_engine::quality::runtime_acceptance_failure_checks(&report);
                let runtime_reverted = revert_all_correction_stages(
                    result,
                    sample_rate,
                    smoothing_n,
                    evaluation_band,
                    sidecar_dir,
                    false,
                );
                if !runtime_reverted.is_empty() {
                    report.accepted = false;
                    report.decision = CorrectionDecision::RevertedStage;
                    report
                        .reverted_stages
                        .extend(runtime_reverted.iter().cloned());
                    report.reverted_stages.sort();
                    report.reverted_stages.dedup();
                    report
                        .violations
                        .push("runtime_policy_violation_reverted".to_string());
                    report.violations.sort();
                    report.violations.dedup();
                    result
                        .metadata
                        .stage_outcomes
                        .push(roomeq_model::StageOutcome {
                            checks: refusal_checks,
                            stage: "final_runtime_acceptance".to_string(),
                            status: roomeq_model::StageStatus::Degraded,
                            advisories: runtime_reverted
                                .iter()
                                .map(|stage| format!("runtime_policy_reverted_{stage}"))
                                .chain(report.violations.iter().map(|violation| {
                                    format!("runtime_policy_violation:{violation}")
                                }))
                                .collect(),
                        });
                    refresh_combined_scores(result);
                    if let Some((quality, realization, _)) = runtime_acceptance_evidence(
                        result,
                        sample_rate,
                        smoothing_n,
                        evaluation_band,
                        sidecar_dir,
                        processing_mode,
                        group_delay_budget_ms,
                    ) {
                        report.acoustic_quality = Some(quality);
                        report.realization_quality = Some(realization);
                    }
                }
            }
        }
        result.metadata.correction_acceptance = Some(report);
    }
    if !had_acceptance_report && (optimizer_rejected || !reverted.is_empty()) {
        // The scorecard may already have been attached by the outer workflow,
        // while the per-channel passband evaluator had no report to promote.
        // Preserve the safety decision instead of leaving an `Accepted`
        // report next to a reverted chain.
        if let Some(report) = result.metadata.correction_acceptance.as_mut() {
            report.accepted = false;
            report.decision = if reverted.len() == result.channel_results.len()
                && reverted.iter().all(|stage| !stage.contains(':'))
            {
                CorrectionDecision::IdentityFallback
            } else {
                CorrectionDecision::RevertedStage
            };
            report.violations.push(if optimizer_rejected {
                "optimizer_confidence_unusable".to_string()
            } else {
                "audibility_regression_reverted".to_string()
            });
            report.reverted_stages.extend(reverted);
            report.violations.sort();
            report.violations.dedup();
            report.reverted_stages.sort();
            report.reverted_stages.dedup();
        }
    }
    reinstall_orphaned_latency_alignment(result, &captured_latency);
    reconcile_group_delay_summary(result);
    if let Some(report) = result.metadata.correction_acceptance.as_mut() {
        report.refresh_outcome();
    }
}

pub(in super::super) fn apply_ctc_if_enabled(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
) -> Result<()> {
    let Some(ctc_config) = config.ctc.as_ref().filter(|ctc| ctc.enabled) else {
        result.metadata.ctc = None;
        return Ok(());
    };
    let sys = config
        .system
        .as_ref()
        .ok_or_else(|| AutoeqError::InvalidConfiguration {
            message: "ctc.enabled requires system.speakers to define logical speaker roles"
                .to_string(),
        })?;
    let output_dir = output_dir.unwrap_or(Path::new("."));
    result.metadata.ctc = crate::ctc::maybe_generate_recommended_xtc(
        ctc_config,
        sys,
        sample_rate,
        output_dir,
        Some(&result.channels),
    )?;
    Ok(())
}
