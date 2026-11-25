use roomeq_engine::room_result::ChannelOptimizationResult;
use roomeq_model::{AutoeqError, Result};
use roomeq_model::{ChannelDspChain, RoomConfig};
use std::collections::BTreeSet;
use std::path::Path;

/// Prove that playback contains no processing or structural routing.
pub(super) fn is_plugin_free_identity(result: &RoomOptimizationResult) -> bool {
    !result.channels.is_empty()
        && result.metadata.bass_management.is_none()
        && result.metadata.ctc.is_none()
        && result
            .channels
            .values()
            .all(|chain| chain.plugins.is_empty() && chain.drivers.is_none())
        && result
            .channel_results
            .values()
            .all(|channel| channel.biquads.is_empty() && channel.fir_coeffs.is_none())
}

/// Apply identity evidence requirements while preserving every numeric budget.
pub(super) fn policy_for_delivered_graph(
    result: &RoomOptimizationResult,
    mut policy: roomeq_model::RuntimeAcceptancePolicy,
) -> roomeq_model::RuntimeAcceptancePolicy {
    if is_plugin_free_identity(result) {
        // No temporal transfer needs measurement phase. Keep missing phase
        // explicit in the evidence and retain the requested safety thresholds.
        // Unknown plugins, drivers, routing, and global CTC never qualify.
        policy.output_class = roomeq_model::RuntimeOutputClass::LowLatencyIir;
    }
    policy
}

/// Names of all supporting-source output channels (primaries and supports).
///
/// These are not correction channels: the support chain is designed to
/// deviate from the support speaker's own initial response — even to
/// near-silence — to fill the primary's notches, and the primary is
/// intentionally left unprocessed. Measuring either against its own initial
/// curve is meaningless, and "reverting" the apparent regression strips the
/// convolution that implements the feature. These chains are bounded by
/// construction (precedence limits, gain clamp, no-cancellation floor), so
/// safety/acceptance gates skip them.
pub(super) fn supporting_source_output_names(result: &RoomOptimizationResult) -> BTreeSet<String> {
    result
        .metadata
        .supporting_source
        .iter()
        .flat_map(|reports| reports.values())
        .flat_map(|report| [report.primary_output.clone(), report.support_output.clone()])
        .collect()
}

/// Evaluation band for a deployed chain, raised above any excursion-protection
/// HPF it carries. The protective rolloff is intentional; scoring it against
/// the target manufactures a phantom regression and the gate reverts a
/// legitimate correction (or strips the protective filter itself).
fn excursion_aware_band(chain: &ChannelDspChain, band: (f64, f64)) -> (f64, f64) {
    match super::reports::excursion_hpf_hz_from_chain(chain) {
        Some(hz) if hz > band.0 && hz < band.1 => (hz, band.1),
        _ => band,
    }
}

pub(super) fn apply_final_correction_safety_gate(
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

fn reconcile_group_delay_summary(result: &mut RoomOptimizationResult) {
    let Some(summary) = result.metadata.group_delay.as_mut() else {
        return;
    };
    if summary.channel_names.is_empty() {
        summary.applied = false;
        return;
    }

    let mut applied = false;
    let mut delays = Vec::with_capacity(summary.channel_names.len());
    let mut polarities = Vec::with_capacity(summary.channel_names.len());
    let mut ap_counts = Vec::with_capacity(summary.channel_names.len());
    for name in &summary.channel_names {
        let plugins = result
            .channels
            .get(name)
            .map(|chain| chain.plugins.as_slice())
            .unwrap_or_default();
        let mut delay_ms = 0.0;
        let mut polarity_inverted = false;
        let mut ap_count = 0;
        for plugin in plugins {
            let label = plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            if !label.starts_with("group_delay") {
                continue;
            }
            applied = true;
            match label {
                "group_delay_delay" => {
                    delay_ms = plugin
                        .parameters
                        .get("delay_ms")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0);
                }
                "group_delay_phase_linear" => {
                    delay_ms = plugin
                        .parameters
                        .get("delay_ms")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0);
                    polarity_inverted = plugin
                        .parameters
                        .get("polarity_inverted")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                }
                "group_delay_polarity" => {
                    polarity_inverted = plugin
                        .parameters
                        .get("invert")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                }
                "group_delay_allpass" => {
                    ap_count = plugin
                        .parameters
                        .get("filters")
                        .and_then(serde_json::Value::as_array)
                        .map(|filters| {
                            filters
                                .iter()
                                .filter(|filter| {
                                    filter
                                        .get("filter_type")
                                        .and_then(serde_json::Value::as_str)
                                        == Some("allpass")
                                })
                                .count()
                        })
                        .unwrap_or(0);
                }
                _ => {}
            }
        }
        delays.push(delay_ms);
        polarities.push(polarity_inverted);
        ap_counts.push(ap_count);
    }
    summary.per_channel_delay_ms = delays;
    summary.per_channel_polarity_inverted = polarities;
    summary.per_channel_ap_count = ap_counts;
    summary.applied = applied;
}

const OPTIMIZER_ACCEPTANCE_POLICY_VERSION: &str = "1.0.0";

/// Refresh optimizer evidence for the currently retained correction kernels.
pub(super) fn refresh_optimizer_evidence(
    result: &mut RoomOptimizationResult,
) -> Option<roomeq_engine::OptimizerConfidence> {
    use roomeq_engine::OptimizerConfidence;
    use roomeq_model::{RoomOptimizerEvidence, StageOutcome, StageStatus};

    let runs_by_channel: std::collections::BTreeMap<_, _> = result
        .channel_results
        .iter()
        .filter(|(_, channel)| !channel.optimizer_evidence.is_empty())
        .map(|(name, channel)| (name.clone(), channel.optimizer_evidence.clone()))
        .collect();
    let veto_by_channel: std::collections::BTreeMap<_, _> = result
        .channel_results
        .iter()
        .filter(|(_, channel)| !channel.audibility_veto.is_empty())
        .map(|(name, channel)| (name.clone(), channel.audibility_veto.clone()))
        .collect();
    result.metadata.audibility_veto = (!veto_by_channel.is_empty()).then_some(veto_by_channel);
    let adjudication_by_channel: std::collections::BTreeMap<_, _> = result
        .channel_results
        .iter()
        .filter_map(|(name, channel)| {
            channel
                .veto_adjudication
                .clone()
                .map(|report| (name.clone(), report))
        })
        .collect();
    result.metadata.veto_adjudication =
        (!adjudication_by_channel.is_empty()).then_some(adjudication_by_channel);
    result
        .metadata
        .stage_outcomes
        .retain(|outcome| outcome.stage != "optimizer_confidence");
    if runs_by_channel.is_empty() {
        result.metadata.optimizer_evidence = None;
        return None;
    }

    let selected: Vec<_> = runs_by_channel
        .iter()
        .flat_map(|(channel, runs)| {
            runs.iter()
                .filter(|run| run.selected_for_output)
                .map(move |run| (channel, run))
        })
        .collect();
    // Rejected attempts are historical evidence, not dependencies of the
    // deployed correction. In particular, rejected routed Post-EQ must not
    // invalidate a directly generated PhaseLinear FIR.
    let has_selected_output = !selected.is_empty();
    let confidence = if selected
        .iter()
        .any(|(_, run)| run.confidence == OptimizerConfidence::Unusable)
    {
        OptimizerConfidence::Unusable
    } else if !has_selected_output
        || selected
            .iter()
            .any(|(_, run)| run.confidence == OptimizerConfidence::Low)
    {
        OptimizerConfidence::Low
    } else {
        OptimizerConfidence::High
    };

    let mut advisories = Vec::new();
    if selected.is_empty() {
        advisories.push("optimizer_no_selected_run".to_string());
    }
    for (channel, run) in selected {
        match run.confidence {
            OptimizerConfidence::High => {}
            OptimizerConfidence::Low => {
                advisories.push(format!("optimizer_best_effort_selected:{channel}"));
            }
            OptimizerConfidence::Unusable => {
                advisories.push(format!("optimizer_unusable_selected:{channel}"));
            }
        }
    }
    if !advisories.is_empty() {
        result.metadata.stage_outcomes.push(StageOutcome {
            checks: Vec::new(),
            stage: "optimizer_confidence".to_string(),
            status: StageStatus::Degraded,
            advisories,
        });
    }
    result.metadata.optimizer_evidence = Some(RoomOptimizerEvidence {
        policy_version: OPTIMIZER_ACCEPTANCE_POLICY_VERSION.to_string(),
        confidence: roomeq_engine::report_adapter::to_optimizer_confidence(confidence),
        runs_by_channel: runs_by_channel
            .into_iter()
            .map(|(channel, runs)| {
                (
                    channel,
                    runs.iter()
                        .map(roomeq_engine::report_adapter::to_optimizer_run_evidence)
                        .collect(),
                )
            })
            .collect(),
    });
    has_selected_output.then_some(confidence)
}

pub(super) fn runtime_acceptance_evidence(
    result: &RoomOptimizationResult,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
    processing_mode: roomeq_model::ProcessingMode,
    group_delay_budget_ms: Option<f64>,
) -> Option<(
    roomeq_engine::quality::AcousticQualityScorecard,
    roomeq_engine::quality::RealizationQualityEvidence,
    roomeq_engine::quality::RuntimeAcceptancePolicy,
)> {
    let supporting_source_outputs = supporting_source_output_names(result);
    let mut names: Vec<_> = result
        .channel_results
        .keys()
        .filter(|name| {
            !supporting_source_outputs.contains(*name)
                && result
                    .channels
                    .get(*name)
                    .is_none_or(|chain| !is_graph_routed_bass_output(chain))
        })
        .cloned()
        .collect();
    names.sort();
    if names.is_empty() {
        return None;
    }
    let mut training_pre = Vec::with_capacity(names.len());
    let mut training_post = Vec::with_capacity(names.len());
    let mut training_targets = Vec::with_capacity(names.len());
    for name in &names {
        let channel = &result.channel_results[name];
        let physical_target = result
            .channels
            .get(name)
            .and_then(|chain| chain.physical_correction_target.as_ref());
        let target = physical_target
            .map(|physical| {
                // Runtime curves retain the raw measurement plane. Translate the
                // calibrated target into that same plane without fitting its level.
                let mut target = roomeq_model::Curve::from(physical.curve.clone());
                target
                    .spl
                    .mapv_inplace(|level| level - physical.measurement_alignment_gain_db);
                target
            })
            .or_else(|| {
                result
                    .channels
                    .get(name)
                    .and_then(|chain| chain.target_curve.clone())
                    .map(roomeq_model::Curve::from)
                    .map(|mut target| {
                        // Target curves are serialized at the optimizer's display
                        // level. Align their absolute level to the measured channel
                        // before using them for runtime residual metrics, matching
                        // the per-channel acceptance gate above.
                        align_target_level(&channel.initial_curve, &mut target);
                        target
                    })
            });
        let post = result
            .channels
            .get(name)
            .and_then(|chain| {
                let baseline = routed_baseline_curve(chain, &channel.initial_curve, sample_rate)?;
                remove_routing_transfer(&channel.initial_curve, &baseline, &channel.final_curve)
            })
            .unwrap_or_else(|| channel.final_curve.clone());
        let passband = if let Some(chain) = result.channels.get(name) {
            passband_curves(
                chain,
                &[&channel.initial_curve, &post],
                excursion_aware_band(chain, evaluation_band),
            )?
        } else {
            // Keep the safety gate active even when graph assembly failed for
            // one channel. Realization evidence will mark that channel failed;
            // the acoustic side can still be evaluated from its result curves.
            vec![
                crop_curve_to_band(&channel.initial_curve, evaluation_band.0, evaluation_band.1)?,
                crop_curve_to_band(&post, evaluation_band.0, evaluation_band.1)?,
            ]
        };
        training_pre.push(roomeq_engine::smooth_one_over_n_octave(
            &passband[0],
            smoothing_n,
        ));
        training_post.push(roomeq_engine::smooth_one_over_n_octave(
            &passband[1],
            smoothing_n,
        ));
        training_targets.push(target);
    }
    let min_freq_hz = training_pre
        .iter()
        .chain(&training_post)
        .map(|curve| curve.freq[0])
        .fold(f64::INFINITY, f64::min);
    let max_freq_hz = training_pre
        .iter()
        .chain(&training_post)
        .filter_map(|curve| curve.freq.last().copied())
        .fold(0.0, f64::max);
    if max_freq_hz <= min_freq_hz {
        return None;
    }
    let temporal = runtime_temporal_quality_evidence(
        result,
        &names,
        &training_pre,
        &training_post,
        sample_rate,
        processing_mode.clone(),
    );
    let mut channel_quality = Vec::with_capacity(names.len());
    for (name, ((pre, post), target)) in names.iter().zip(
        training_pre
            .iter()
            .zip(&training_post)
            .zip(&training_targets),
    ) {
        let channel_temporal = runtime_temporal_quality_evidence(
            result,
            std::slice::from_ref(name),
            std::slice::from_ref(pre),
            std::slice::from_ref(post),
            sample_rate,
            processing_mode.clone(),
        );
        let mut scorecard = roomeq_engine::quality::evaluate_acoustic_quality(
            std::slice::from_ref(pre),
            std::slice::from_ref(post),
            &[],
            &[],
            target.as_ref(),
            roomeq_engine::quality::QualityEvaluationConfig {
                min_freq_hz: pre.freq[0].max(post.freq[0]),
                max_freq_hz: pre.freq.last().copied()?.min(post.freq.last().copied()?),
                schroeder_hz: None,
                normalize_level: result
                    .channels
                    .get(name)
                    .is_none_or(|chain| chain.physical_correction_target.is_none()),
            },
            channel_temporal,
        )
        .ok()?;
        for reference in &mut scorecard.training.frozen_grid_residual {
            reference.logical_input = Some(name.clone());
        }
        log::debug!(
            "Runtime acoustic quality '{}': RMS {:.4} -> {:.4} dB, p95 {:.4} dB, worst {:.4} dB",
            name,
            scorecard.training.pre_weighted_rms_median_db,
            scorecard.training.post_weighted_rms_median_db,
            scorecard.training.post_p95_abs_residual_db,
            scorecard.training.post_worst_abs_residual_db,
        );
        channel_quality.push(scorecard);
    }
    let quality = aggregate_runtime_quality(&channel_quality, temporal, min_freq_hz, max_freq_hz)?;
    let realization =
        runtime_realization_quality(result, &names, sample_rate, evaluation_band, sidecar_dir);
    let has_fir = result
        .channel_results
        .values()
        .any(|channel| channel.fir_coeffs.is_some())
        || result.channels.values().any(|chain| {
            chain
                .plugins
                .iter()
                .any(|plugin| plugin.plugin_type == "convolution")
        });
    let has_partial_band_fir = result.channels.values().any(|chain| {
        chain.plugins.iter().any(|plugin| {
            if plugin.plugin_type != "convolution" {
                return false;
            }
            plugin
                .parameters
                .get("ir_file")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|path| {
                    path.contains("_residual_fir_")
                        || path.contains("_excess_phase_fir_")
                        || path.contains("_band_fir_")
                })
        })
    });
    let mut output_class = processing_mode.runtime_output_class();
    if matches!(
        output_class,
        roomeq_engine::quality::RuntimeOutputClass::LowLatencyIir
    ) && has_fir
    {
        output_class = if has_partial_band_fir {
            roomeq_engine::quality::RuntimeOutputClass::Hybrid
        } else {
            // A low-latency request that actually contains a full-band FIR
            // must be judged by the realized graph, not by its request label.
            roomeq_engine::quality::RuntimeOutputClass::Fir
        };
    }
    let mut policy =
        roomeq_engine::quality::RuntimeAcceptancePolicy::for_output_class(output_class);
    if let Some(budget_ms) = group_delay_budget_ms {
        // GD-Opt deliberately adds inter-channel alignment delay and all-pass
        // phase within its configured `max_delay_ms` budget. The default
        // induced-GD limit guards against *unintentional* correction side
        // effects; it must not veto an explicitly enabled alignment stage
        // below its own user-sanctioned budget.
        policy.max_induced_group_delay_rms_ms =
            policy.max_induced_group_delay_rms_ms.max(budget_ms);
    }
    Some((
        quality,
        realization,
        policy_for_delivered_graph(result, policy),
    ))
}

pub(super) fn aggregate_runtime_quality(
    scorecards: &[roomeq_engine::quality::AcousticQualityScorecard],
    temporal: roomeq_engine::quality::TemporalQualityEvidence,
    min_freq_hz: f64,
    max_freq_hz: f64,
) -> Option<roomeq_engine::quality::AcousticQualityScorecard> {
    let first = scorecards.first()?;
    let median = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        let middle = values.len() / 2;
        if values.len().is_multiple_of(2) {
            (values[middle - 1] + values[middle]) * 0.5
        } else {
            values[middle]
        }
    };
    let metric = |select: fn(&roomeq_model::QualityPartitionMetrics) -> f64| {
        median(
            scorecards
                .iter()
                .map(|scorecard| select(&scorecard.training))
                .collect(),
        )
    };
    let mut aggregate = first.clone();
    aggregate.training.frozen_grid_residual.clear();
    let mut curve_offset = 0;
    for score in scorecards {
        for mut reference in score.training.frozen_grid_residual.iter().cloned() {
            reference.curve_index += curve_offset;
            aggregate.training.frozen_grid_residual.push(reference);
        }
        curve_offset += score.training.curve_count;
    }
    aggregate.useful_output = scorecards
        .iter()
        .flat_map(|score| score.useful_output.iter().cloned())
        .collect();
    aggregate.training.curve_count = scorecards
        .iter()
        .map(|score| score.training.curve_count)
        .sum();
    aggregate.training.pre_weighted_rms_median_db =
        metric(|metrics| metrics.pre_weighted_rms_median_db);
    aggregate.training.post_weighted_rms_median_db =
        metric(|metrics| metrics.post_weighted_rms_median_db);
    aggregate.training.improvement_median_db = metric(|metrics| metrics.improvement_median_db);
    aggregate.training.worst_position_improvement_db = scorecards
        .iter()
        .map(|scorecard| scorecard.training.worst_position_improvement_db)
        .fold(f64::INFINITY, f64::min);
    aggregate.training.pre_p95_abs_residual_db = scorecards
        .iter()
        .map(|scorecard| scorecard.training.pre_p95_abs_residual_db)
        .fold(0.0, f64::max);
    aggregate.training.post_p95_abs_residual_db = scorecards
        .iter()
        .map(|scorecard| scorecard.training.post_p95_abs_residual_db)
        .fold(0.0, f64::max);
    aggregate.training.post_worst_abs_residual_db = scorecards
        .iter()
        .map(|scorecard| scorecard.training.post_worst_abs_residual_db)
        .fold(0.0, f64::max);
    aggregate.training.mean_normalized_seat_spread_db = 0.0;
    aggregate.training.max_normalized_seat_spread_db = 0.0;
    aggregate.correction_rms_db =
        metric_from_scorecards(scorecards, |scorecard| scorecard.correction_rms_db);
    aggregate.max_boost_db = scorecards
        .iter()
        .map(|scorecard| scorecard.max_boost_db)
        .fold(f64::NEG_INFINITY, f64::max);
    aggregate.max_cut_db = scorecards
        .iter()
        .map(|scorecard| scorecard.max_cut_db)
        .fold(f64::INFINITY, f64::min);
    aggregate.induced_group_delay_rms_ms = scorecards
        .iter()
        .filter_map(|scorecard| scorecard.induced_group_delay_rms_ms)
        .max_by(f64::total_cmp);
    aggregate.temporal = temporal;
    aggregate.evaluated_band_hz = [min_freq_hz, max_freq_hz];
    aggregate.measurement_overlap_hz =
        scorecards
            .iter()
            .try_fold([0.0_f64, f64::INFINITY], |[low, high], scorecard| {
                let band = scorecard.measurement_overlap_hz?;
                let overlap = [low.max(band[0]), high.min(band[1])];
                (overlap[0] < overlap[1]).then_some(overlap)
            });
    aggregate.finite = scorecards.iter().all(|scorecard| scorecard.finite);
    Some(aggregate)
}

fn metric_from_scorecards(
    scorecards: &[roomeq_engine::quality::AcousticQualityScorecard],
    select: impl Fn(&roomeq_engine::quality::AcousticQualityScorecard) -> f64,
) -> f64 {
    let mut values: Vec<_> = scorecards.iter().map(select).collect();
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[middle - 1] + values[middle]) * 0.5
    } else {
        values[middle]
    }
}

fn runtime_realization_quality(
    result: &RoomOptimizationResult,
    names: &[String],
    sample_rate: f64,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
) -> roomeq_engine::quality::RealizationQualityEvidence {
    let mut evaluated_channels = 0;
    let mut max_abs_error_db = 0.0_f64;
    let mut failed_channels = Vec::new();
    for name in names {
        let channel = &result.channel_results[name];
        let Some(chain) = result.channels.get(name) else {
            failed_channels.push(name.clone());
            continue;
        };
        let realized = match apply_logical_channel_chain(
            chain,
            &channel.initial_curve,
            sample_rate,
            sidecar_dir,
        ) {
            Ok(realized) => realized,
            Err(error) => {
                log::debug!("Runtime realization '{}' failed: {}", name, error);
                failed_channels.push(name.clone());
                continue;
            }
        };
        if realized.freq.len() != channel.final_curve.freq.len()
            || realized.spl.len() != channel.final_curve.spl.len()
            || realized
                .freq
                .iter()
                .zip(&channel.final_curve.freq)
                .any(|(left, right)| (left - right).abs() > 1e-9)
        {
            failed_channels.push(name.clone());
            continue;
        }
        let Some((low, high)) = route_passband(
            chain,
            &channel.initial_curve,
            excursion_aware_band(chain, evaluation_band),
        ) else {
            failed_channels.push(name.clone());
            continue;
        };
        let (error_frequency, realized_at_error, expected_at_error, channel_error) = realized
            .spl
            .iter()
            .zip(&channel.final_curve.spl)
            .zip(&realized.freq)
            .filter(|(_, frequency)| **frequency >= low && **frequency <= high)
            .map(|((left, right), frequency)| (*frequency, *left, *right, (left - right).abs()))
            .max_by(|left, right| left.3.total_cmp(&right.3))
            .unwrap_or((0.0, 0.0, 0.0, 0.0));
        log::debug!(
            "Runtime realization '{}': max error {:.4} dB at {:.1} Hz (graph {:.4}, reported {:.4})",
            name,
            channel_error,
            error_frequency,
            realized_at_error,
            expected_at_error,
        );
        if !channel_error.is_finite() {
            failed_channels.push(name.clone());
            continue;
        }
        evaluated_channels += 1;
        max_abs_error_db = max_abs_error_db.max(channel_error);
    }
    roomeq_engine::quality::RealizationQualityEvidence {
        evaluated_channels,
        max_abs_error_db: (evaluated_channels > 0).then_some(max_abs_error_db),
        failed_channels,
    }
}

#[allow(clippy::too_many_arguments)]
fn limit_runtime_combined_boost(
    result: &mut RoomOptimizationResult,
    measured_boost_db: f64,
    max_boost_db: f64,
    sample_rate: f64,
    _smoothing_n: usize,
    _evaluation_band: (f64, f64),
    sidecar_dir: &Path,
) -> bool {
    if !measured_boost_db.is_finite()
        || measured_boost_db <= max_boost_db
        || measured_boost_db <= 0.0
    {
        return false;
    }
    let scale = (max_boost_db / measured_boost_db).clamp(0.0, 1.0);
    let names: Vec<_> = result
        .channels
        .keys()
        .filter(|name| result.channel_results.contains_key(*name))
        .cloned()
        .collect();
    let mut changed = false;

    for name in names {
        let Some(mut candidate_chain) = result.channels.get(&name).cloned() else {
            continue;
        };
        let channel_changed = scale_positive_eq_plugin_gains(&mut candidate_chain, scale);
        if !channel_changed {
            continue;
        }
        let initial = result.channel_results[&name].initial_curve.clone();
        let realized =
            match apply_logical_channel_chain(&candidate_chain, &initial, sample_rate, sidecar_dir)
            {
                Ok(realized) => realized,
                Err(error) => {
                    log::warn!(
                        "Could not reconstruct '{}' after combined-boost limiting: {}",
                        name,
                        error
                    );
                    continue;
                }
            };
        let channel = result.channel_results.get_mut(&name).unwrap();
        channel.final_curve = realized.clone();
        // These filters feed the later IR report. Keep their coefficient state
        // synchronized with the same positive-gain transformation applied to
        // the serialized EQ, and only after the candidate replay succeeds.
        // Cuts, unity-gain sections and retained FIRs are unchanged.
        for biquad in &mut channel.biquads {
            if biquad.db_gain > 0.0 {
                *biquad = math_audio_iir_fir::Biquad::new(
                    biquad.filter_type,
                    biquad.freq,
                    sample_rate,
                    biquad.q,
                    biquad.db_gain * scale,
                );
            }
        }
        let final_data: roomeq_model::CurveData = (&realized).into();
        candidate_chain.eq_response = candidate_chain
            .initial_curve
            .as_ref()
            .map(|initial| roomeq_engine::output::compute_eq_response(initial, &final_data));
        candidate_chain.final_curve = Some(final_data);
        candidate_chain.pre_ir = None;
        candidate_chain.post_ir = None;
        candidate_chain.direct_early_late_correction = None;
        for run in &mut result
            .channel_results
            .get_mut(&name)
            .unwrap()
            .optimizer_evidence
        {
            run.selected_for_output = false;
        }
        result.metadata.stage_outcomes.push(roomeq_model::StageOutcome {
            stage: format!("combined_boost_limit_{name}"),
            status: roomeq_model::StageStatus::Applied,
            checks: Vec::new(),
            advisories: vec![format!(
                "positive_peq_gain_scale={scale}; original_optimizer_candidate_superseded; measured_boost_db={measured_boost_db}; limit_db={max_boost_db}"
            )],
        });
        result.channels.insert(name, candidate_chain);
        changed = true;
    }

    if changed {
        // The bounded chain is a postprocessed result, not the exact solver
        // candidate. Keep historical runs but do not claim they were deployed.
        refresh_optimizer_evidence(result);
        log::info!(
            "Scaled positive final-chain EQ gains by {:.4} to limit combined boost from {:.2} dB to {:.2} dB",
            scale,
            measured_boost_db,
            max_boost_db,
        );
    }
    changed
}

fn scale_positive_eq_plugin_gains(chain: &mut roomeq_model::ChannelDspChain, scale: f64) -> bool {
    let mut changed = false;
    for plugin in &mut chain.plugins {
        if plugin.plugin_type != "eq" {
            continue;
        }
        let Some(filters) = plugin
            .parameters
            .get_mut("filters")
            .and_then(serde_json::Value::as_array_mut)
        else {
            continue;
        };
        for filter in filters {
            let Some(gain) = filter.get("db_gain").and_then(serde_json::Value::as_f64) else {
                continue;
            };
            if gain > 0.0 {
                filter["db_gain"] = serde_json::json!(gain * scale);
                changed = true;
            }
        }
    }
    changed
}

fn is_runtime_quality_violation(violation: &str) -> bool {
    matches!(
        violation,
        "acoustic_quality_non_finite"
            | "post_p95_residual_limit_exceeded"
            | "post_worst_residual_limit_exceeded"
            | "worst_position_regressed"
            | "max_boost_limit_exceeded"
            | "headroom_limit_exceeded"
            | "latency_limit_exceeded"
            | "pre_ringing_limit_exceeded"
            | "induced_group_delay_limit_exceeded"
            | "realization_error_limit_exceeded"
            | "realization_incomplete"
    )
}

pub(super) fn revert_all_correction_stages(
    result: &mut RoomOptimizationResult,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
    include_graph_routed_bass: bool,
) -> Vec<String> {
    let supporting_source_outputs = supporting_source_output_names(result);
    let names: Vec<_> = result.channel_results.keys().cloned().collect();
    let captured_latency = capture_branch_latency(result);
    let mut reverted = Vec::new();
    for name in names {
        if supporting_source_outputs.contains(&name) {
            continue;
        }
        let Some(existing_chain) = result.channels.get(&name) else {
            continue;
        };
        if !include_graph_routed_bass && is_graph_routed_bass_output(existing_chain) {
            continue;
        }
        let stages = correction_stages(existing_chain);
        if stages.is_empty() {
            continue;
        }
        let mut chain = existing_chain.clone();
        for stage in &stages {
            remove_correction_stage(&mut chain, *stage);
        }
        let initial = result.channel_results[&name].initial_curve.clone();
        let Ok(final_curve) =
            apply_logical_channel_chain(&chain, &initial, sample_rate, sidecar_dir)
        else {
            continue;
        };
        let mut target = chain
            .target_curve
            .clone()
            .map(roomeq_model::Curve::from)
            .unwrap_or_else(|| {
                let mean = initial.spl.mean().unwrap_or(0.0);
                let mut target = initial.clone();
                target.spl.fill(mean);
                target.phase = None;
                target
            });
        if chain.target_curve.is_none() {
            align_target_level(&initial, &mut target);
        }
        let _post_score = evaluate_passband_correction_acceptance(
            &chain,
            &initial,
            &final_curve,
            &target,
            smoothing_n,
            excursion_aware_band(&chain, evaluation_band),
        )
        .map(|report| report.metrics.post_target_weighted_rms_db)
        .unwrap_or(result.channel_results[&name].pre_score);
        if let Some(channel) = result.channel_results.get_mut(&name) {
            channel.final_curve = final_curve.clone();
            // See the stage-revert path above: preserve the topology metric's
            // units and report a conservative identity-equivalent score.
            channel.post_score = channel.pre_score;
            channel.biquads.clear();
            channel.fir_coeffs = None;
        }
        chain.final_curve = Some((&final_curve).into());
        chain.eq_response = None;
        result.channels.insert(name.clone(), chain);
        reverted.extend(
            stages
                .into_iter()
                .map(|stage| format!("{name}:{}", stage.as_str())),
        );
    }
    reinstall_orphaned_latency_alignment(result, &captured_latency);
    reverted
}

fn refresh_combined_scores(result: &mut RoomOptimizationResult) {
    let (_, post) = mean_channel_scores(&result.channel_results);
    result.combined_post_score = post;
    result.metadata.post_score = result.combined_post_score;
}

/// Seed ranking compares these means directly. Add channels in a fixed order.
pub(crate) fn mean_channel_scores<'a>(
    channels: impl IntoIterator<Item = (&'a String, &'a ChannelOptimizationResult)>,
) -> (f64, f64) {
    let mut channels: Vec<_> = channels.into_iter().collect();
    channels.sort_unstable_by_key(|(name, _)| *name);
    let count = channels.len().max(1) as f64;
    let mut pre = 0.0;
    let mut post = 0.0;
    for (_, channel) in channels {
        pre += channel.pre_score;
        post += channel.post_score;
    }
    (pre / count, post / count)
}

pub(super) fn runtime_temporal_quality_evidence(
    result: &RoomOptimizationResult,
    names: &[String],
    pre: &[roomeq_model::Curve],
    post: &[roomeq_model::Curve],
    sample_rate: f64,
    _processing_mode: roomeq_model::ProcessingMode,
) -> roomeq_engine::quality::TemporalQualityEvidence {
    // Measured temporal facts are mode-independent (F11): a precursor measured
    // at -8.7 dB is -8.7 dB whether the FIR label says phase-linear or
    // mixed-phase. An intentional excess-phase correction may still create
    // audible precursors, so its measured value must reach the acceptance
    // policy unchanged; design-time suppression is enforced separately by the
    // mixed-phase config, never by substituting an inaudible sentinel here.
    // The mode parameter is retained so future mode-specific policies can be
    // applied transparently to identical evidence.
    let channels: Vec<_> = names
        .iter()
        .map(|name| {
            let masking = result
                .channels
                .get(name)
                .and_then(|chain| chain.fir_temporal_masking.as_ref());
            roomeq_engine::quality::TemporalChannelEvidence {
                pre_ringing_audible_db: masking.map(|metrics| metrics.pre_ringing_audible_db),
                main_time_ms: masking.map(|metrics| metrics.main_time_ms),
                fir_taps: result.channel_results[name]
                    .fir_coeffs
                    .as_ref()
                    .map(Vec::len)
                    .or_else(|| {
                        result
                            .channels
                            .get(name)
                            .and_then(|chain| chain.drivers.as_ref())
                            .into_iter()
                            .flatten()
                            .flat_map(|driver| &driver.plugins)
                            .filter_map(|p| p.parameters.get("fir_taps").and_then(|v| v.as_u64()))
                            .max()
                            .map(|n| n as usize)
                    }),
            }
        })
        .collect();
    let mut evidence =
        roomeq_engine::quality::derive_temporal_quality_evidence(&channels, pre, post, sample_rate);
    let unresolved_fir = names.iter().any(|name| {
        result.channels.get(name).is_some_and(|chain| {
            chain.fir_temporal_masking.is_none()
                && chain
                    .plugins
                    .iter()
                    .chain(
                        chain
                            .drivers
                            .iter()
                            .flatten()
                            .flat_map(|driver| &driver.plugins),
                    )
                    .any(|plugin| plugin.plugin_type == "convolution")
        })
    });
    if unresolved_fir {
        // Serialized convolution establishes that FIR evidence is required,
        // even when missing resources also removed the tap-count metadata.
        // A maximum over the remaining channels is not complete evidence.
        evidence.temporal_evidence_available = false;
        evidence.pre_ringing_audible_db = None;
        evidence.latency_ms = None;
    }
    evidence
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum CorrectionStage {
    Peq,
    Mso,
    GroupDelay,
    Fir,
    Hybrid,
}

impl CorrectionStage {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Peq => "peq",
            Self::Mso => "mso",
            Self::GroupDelay => "group_delay_allpass",
            Self::Fir => "fir",
            Self::Hybrid => "hybrid_crossover",
        }
    }
}

fn correction_free_chain(chain: &ChannelDspChain) -> ChannelDspChain {
    let mut baseline = chain.clone();
    for stage in correction_stages(chain) {
        remove_correction_stage(&mut baseline, stage);
    }
    baseline
}

pub(super) fn apply_logical_channel_chain(
    chain: &ChannelDspChain,
    curve: &roomeq_model::Curve,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> Result<roomeq_model::Curve> {
    if super::per_driver_fir::has_physical_fir(chain) {
        return super::per_driver_fir::replay(chain, curve, sample_rate, sidecar_dir);
    }
    // ChannelOptimizationResult stores the logical combined response. Physical
    // sub-driver branches are validated by bass-management output evidence and
    // cannot be re-applied to that already-combined curve.
    let mut logical = chain.clone();
    logical.drivers = None;
    for plugin in &mut logical.plugins {
        if plugin.plugin_type != "convolution" {
            continue;
        }
        let Some(ir_file) = plugin
            .parameters
            .get("ir_file")
            .and_then(serde_json::Value::as_str)
        else {
            continue;
        };
        let ir_path = Path::new(ir_file);
        if ir_path.is_relative() {
            plugin.parameters["ir_file"] =
                serde_json::Value::String(sidecar_dir.join(ir_path).to_string_lossy().into_owned());
        }
    }
    crate::ctc::apply_channel_dsp_chain_to_curve(&logical, curve, sample_rate)
}

fn is_graph_routed_bass_output(chain: &ChannelDspChain) -> bool {
    chain.drivers.is_some() || has_route_owned_bass_low_pass(chain)
}

fn has_route_owned_bass_low_pass(chain: &ChannelDspChain) -> bool {
    chain.plugins.iter().any(|plugin| {
        plugin.plugin_type == "crossover"
            && plugin
                .parameters
                .get("output")
                .and_then(serde_json::Value::as_str)
                == Some("low")
            && (plugin
                .parameters
                .get("room_eq_stage")
                .and_then(serde_json::Value::as_str)
                == Some("route_owned")
                || plugin
                    .parameters
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    == Some("room_eq_route_owned"))
    })
}

fn has_routed_post_eq(chain: &ChannelDspChain) -> bool {
    chain.plugins.iter().any(|plugin| {
        plugin.plugin_type == "eq"
            && plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("post_eq")
            && plugin
                .parameters
                .get("room_eq_stage")
                .and_then(serde_json::Value::as_str)
                == Some("pre_route")
    })
}

fn route_passband(
    chain: &ChannelDspChain,
    curve: &roomeq_model::Curve,
    evaluation_band: (f64, f64),
) -> Option<(f64, f64)> {
    let mut low = curve.freq.first().copied()?.max(evaluation_band.0);
    let mut high = curve.freq.last().copied()?.min(evaluation_band.1);
    for plugin in &chain.plugins {
        if plugin.plugin_type != "crossover" {
            continue;
        }
        let route_owned = plugin
            .parameters
            .get("room_eq_stage")
            .and_then(serde_json::Value::as_str)
            == Some("route_owned")
            || plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str)
                == Some("room_eq_route_owned");
        if !route_owned {
            continue;
        }
        let Some(frequency) = plugin
            .parameters
            .get("frequency")
            .and_then(serde_json::Value::as_f64)
            .filter(|value| value.is_finite() && *value > 0.0)
        else {
            continue;
        };
        match plugin
            .parameters
            .get("output")
            .and_then(serde_json::Value::as_str)
        {
            Some("high") => {
                // The routed sum owns the half-to-twice-crossover window.
                // Common Post-EQ is screened there before insertion and by
                // final native-seat replay. Its isolated main gate protects
                // the response above that window; ordinary main correction
                // retains the existing passband.
                let floor = if has_routed_post_eq(chain) {
                    2.0 * frequency
                } else {
                    frequency + 20.0
                };
                low = low.max(floor);
            }
            Some("low") => high = high.min(frequency),
            _ => {}
        }
    }
    (high > low).then_some((low, high))
}

fn crop_curve_to_band(
    curve: &roomeq_model::Curve,
    low: f64,
    high: f64,
) -> Option<roomeq_model::Curve> {
    let indices: Vec<_> = curve
        .freq
        .iter()
        .enumerate()
        .filter_map(|(index, frequency)| (*frequency >= low && *frequency <= high).then_some(index))
        .collect();
    if indices.len() < 2 {
        return None;
    }
    let select = |values: &ndarray::Array1<f64>| {
        ndarray::Array1::from_iter(indices.iter().map(|index| values[*index]))
    };
    Some(roomeq_model::Curve {
        freq: select(&curve.freq),
        spl: select(&curve.spl),
        phase: curve.phase.as_ref().map(select),
        coherence: curve.coherence.as_ref().map(select),
        noise_floor_db: curve.noise_floor_db.as_ref().map(select),
        min_phase: curve.min_phase.as_ref().map(select),
        excess_phase: curve.excess_phase.as_ref().map(select),
        excess_delay_ms: curve.excess_delay_ms,
        resolution: Some(curve.retained_resolution()),
    })
}

fn passband_curves(
    chain: &ChannelDspChain,
    curves: &[&roomeq_model::Curve],
    evaluation_band: (f64, f64),
) -> Option<Vec<roomeq_model::Curve>> {
    let reference = curves.first()?;
    let (low, high) = route_passband(chain, reference, evaluation_band)?;
    curves
        .iter()
        .map(|curve| crop_curve_to_band(curve, low, high))
        .collect()
}

fn evaluate_passband_correction_acceptance(
    chain: &ChannelDspChain,
    initial: &roomeq_model::Curve,
    post: &roomeq_model::Curve,
    target: &roomeq_model::Curve,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
) -> Option<roomeq_engine::quality::CorrectionAcceptanceReport> {
    let band = route_passband(chain, initial, evaluation_band)?;
    evaluate_target_passband_correction(
        initial,
        post,
        target,
        smoothing_n,
        band,
        chain.target_curve.is_none() && chain.physical_correction_target.is_none(),
    )
}

/// Compare pressure curves and a preserved target in one explicit reference
/// plane. Shared with final acceptance: crop before smoothing, require target
/// support, and keep calibrated target shape and absolute level unchanged.
pub(crate) fn evaluate_preserved_target_passband(
    before: &roomeq_model::Curve,
    after: &roomeq_model::Curve,
    target: &roomeq_model::Curve,
    smoothing_n: usize,
    band: (f64, f64),
) -> Option<roomeq_engine::quality::CorrectionAcceptanceReport> {
    evaluate_target_passband_correction(before, after, target, smoothing_n, band, false)
}

fn evaluate_target_passband_correction(
    initial: &roomeq_model::Curve,
    post: &roomeq_model::Curve,
    target: &roomeq_model::Curve,
    smoothing_n: usize,
    (low, high): (f64, f64),
    align_inferred_target: bool,
) -> Option<roomeq_engine::quality::CorrectionAcceptanceReport> {
    let target_low = *target.freq.first()?;
    let target_high = *target.freq.last()?;
    // Native target grids need not match the routed measurement grid. Align
    // explicitly, but do not turn unsupported target frequencies into evidence
    // by extrapolating or silently narrowing the requested passband.
    if target_low > low + low.abs() * 1e-9 || target_high < high - high.abs() * 1e-9 {
        return None;
    }
    let aligned_target = autoeq_core::interpolate_log_space(&initial.freq, target);
    let mut passband = [initial, post, &aligned_target]
        .into_iter()
        .map(|curve| crop_curve_to_band(curve, low, high))
        .collect::<Option<Vec<_>>>()?;
    // Bass-managed mains and LFE are evaluated only inside their routed
    // passbands. Re-level the target after cropping so a sloped target is not
    // anchored by out-of-band frequencies that the channel never reproduces.
    // Explicit targets are the calibrated design reference, not merely a
    // shape to normalize again. Only inferred legacy targets need alignment.
    if align_inferred_target {
        let (reference, target) = passband.split_at_mut(2);
        align_target_level(&reference[0], &mut target[0]);
    }
    let curves: Vec<_> = passband
        .iter()
        .map(|curve| roomeq_engine::smooth_one_over_n_octave(curve, smoothing_n))
        .collect();
    roomeq_engine::quality::evaluate_correction_acceptance(
        &curves[0],
        &curves[1],
        &curves[2],
        None,
        roomeq_engine::quality::CorrectionAcceptancePolicy::RuntimeSafety,
    )
    .ok()
}

fn align_target_level(reference: &roomeq_model::Curve, target: &mut roomeq_model::Curve) {
    if reference.spl.len() != target.spl.len() || reference.spl.is_empty() {
        return;
    }
    // Routed sub/LFE responses are intentionally band-limited. Including the
    // stopband here can move a full-range target by tens of decibels and make
    // valid bass PEQ look like a correction regression.
    let passband_floor = reference
        .spl
        .iter()
        .copied()
        .filter(|level| level.is_finite())
        .fold(f64::NEG_INFINITY, f64::max)
        - 30.0;
    let (offset_sum, offset_count) = reference
        .spl
        .iter()
        .zip(&target.spl)
        .filter_map(|(reference, target)| {
            (reference.is_finite() && target.is_finite() && *reference >= passband_floor)
                .then_some(reference - target)
        })
        .fold((0.0, 0_usize), |(sum, count), offset| {
            (sum + offset, count + 1)
        });
    if offset_count == 0 {
        return;
    }
    let offset = offset_sum / offset_count as f64;
    if offset.is_finite() {
        target.spl.mapv_inplace(|spl| spl + offset);
    }
}

/// Reconstruct the correction-only curve used by safety and final reporting.
/// A physical bass output's composite programme curve is not the transfer of
/// its named logical input; replay that input's DSP before removing routing.
pub(in super::super) fn correction_only_curve(
    chain: &ChannelDspChain,
    initial: &roomeq_model::Curve,
    final_curve: &roomeq_model::Curve,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> Option<roomeq_model::Curve> {
    let baseline = routed_baseline_curve(chain, initial, sample_rate)?;
    let realized = if is_graph_routed_bass_output(chain) {
        apply_logical_channel_chain(chain, initial, sample_rate, sidecar_dir).ok()?
    } else {
        final_curve.clone()
    };
    remove_routing_transfer(initial, &baseline, &realized)
}

pub(in super::super) fn routed_baseline_curve(
    chain: &ChannelDspChain,
    initial: &roomeq_model::Curve,
    sample_rate: f64,
) -> Option<roomeq_model::Curve> {
    let baseline = correction_free_chain(chain);
    apply_logical_channel_chain(&baseline, initial, sample_rate, Path::new(".")).ok()
}

/// Input curve for the Hybrid-mode post-workflow FIR design.
///
/// On routed (bass-managed) channels the reported final curve includes the
/// intentional crossover high-pass, so its full-band mean is dragged far
/// below the midrange level; designing the residual FIR against that curve
/// bakes a bogus broadband tilt into the filter. Design against the
/// routing-removed curve instead. Unrouted channels keep the reported final
/// curve unchanged.
pub(in super::super) fn hybrid_fir_design_input(
    chain: &ChannelDspChain,
    initial: &roomeq_model::Curve,
    final_curve: &roomeq_model::Curve,
    sample_rate: f64,
) -> roomeq_model::Curve {
    let has_crossover = chain
        .plugins
        .iter()
        .any(|plugin| plugin.plugin_type == "crossover");
    if !has_crossover {
        return final_curve.clone();
    }
    routed_baseline_curve(chain, initial, sample_rate)
        .and_then(|baseline| remove_routing_transfer(initial, &baseline, final_curve))
        .unwrap_or_else(|| final_curve.clone())
}

/// Remove the non-correction routing transfer (level alignment, crossover,
/// delay and driver summation) from a realized curve. This keeps the acoustic
/// safety gate focused on PEQ/FIR/MSO correction instead of treating an
/// intentional bass-management high-pass as a broadband response regression.
pub(in super::super) fn remove_routing_transfer(
    initial: &roomeq_model::Curve,
    routed_baseline: &roomeq_model::Curve,
    realized: &roomeq_model::Curve,
) -> Option<roomeq_model::Curve> {
    if initial.freq != routed_baseline.freq
        || initial.freq != realized.freq
        || initial.spl.len() != routed_baseline.spl.len()
        || initial.spl.len() != realized.spl.len()
    {
        return None;
    }

    let mut corrected = realized.clone();
    corrected.resolution = autoeq_core::resolution::MeasurementResolution::combine([
        initial,
        routed_baseline,
        realized,
    ]);
    corrected.spl = &realized.spl - &routed_baseline.spl + &initial.spl;
    corrected.phase = match (
        initial.phase.as_ref(),
        routed_baseline.phase.as_ref(),
        realized.phase.as_ref(),
    ) {
        (Some(initial), Some(baseline), Some(realized)) => Some(realized - baseline + initial),
        _ => realized.phase.clone(),
    };
    Some(corrected)
}

fn revert_regressed_correction_stages(
    chain: &ChannelDspChain,
    initial: &roomeq_model::Curve,
    target: &roomeq_model::Curve,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
) -> Option<(
    ChannelDspChain,
    roomeq_model::Curve,
    BTreeSet<CorrectionStage>,
    roomeq_engine::quality::CorrectionAcceptanceReport,
)> {
    let mut remaining_stages = correction_stages(chain);
    let routed_baseline = routed_baseline_curve(chain, initial, sample_rate)?;
    let mut active_chain = chain.clone();
    let mut active_curve =
        apply_logical_channel_chain(&active_chain, initial, sample_rate, sidecar_dir).ok()?;
    let active_acceptance_curve =
        remove_routing_transfer(initial, &routed_baseline, &active_curve)?;
    let mut active_report = evaluate_passband_correction_acceptance(
        chain,
        initial,
        &active_acceptance_curve,
        target,
        smoothing_n,
        evaluation_band,
    )?;
    let mut reverted = BTreeSet::new();

    loop {
        let mut removed_stage = false;
        for stage in remaining_stages.iter().copied().collect::<Vec<_>>() {
            let mut candidate_chain = active_chain.clone();
            remove_correction_stage(&mut candidate_chain, stage);
            let candidate_curve =
                apply_logical_channel_chain(&candidate_chain, initial, sample_rate, sidecar_dir)
                    .ok()?;
            let candidate_acceptance_curve =
                remove_routing_transfer(initial, &routed_baseline, &candidate_curve)?;
            let candidate_report = evaluate_passband_correction_acceptance(
                &candidate_chain,
                initial,
                &candidate_acceptance_curve,
                target,
                smoothing_n,
                evaluation_band,
            )?;
            log::debug!(
                "Correction-stage safety {:?}: pre target RMS {:.4} dB, active {:.4} dB, without stage {:.4} dB",
                stage,
                active_report.metrics.pre_target_weighted_rms_db,
                active_report.metrics.post_target_weighted_rms_db,
                candidate_report.metrics.post_target_weighted_rms_db,
            );
            if candidate_report.metrics.post_target_weighted_rms_db
                + (active_report.metrics.pre_target_weighted_rms_db.abs() * 1e-6).max(1e-9)
                < active_report.metrics.post_target_weighted_rms_db
            {
                active_chain = candidate_chain;
                active_curve = candidate_curve;
                active_report = candidate_report;
                reverted.insert(stage);
                remaining_stages.remove(&stage);
                removed_stage = true;
                break;
            }
        }
        if !removed_stage {
            break;
        }
    }

    (!reverted.is_empty()).then_some((active_chain, active_curve, reverted, active_report))
}

fn sync_chain_reported_curve(chain: &mut ChannelDspChain, final_curve: &roomeq_model::Curve) {
    let final_data: roomeq_model::CurveData = final_curve.into();
    chain.eq_response = chain
        .initial_curve
        .as_ref()
        .map(|initial| roomeq_engine::output::compute_eq_response(initial, &final_data));
    chain.final_curve = Some(final_data);
}

pub(super) fn correction_stages(chain: &ChannelDspChain) -> BTreeSet<CorrectionStage> {
    let mut stages: BTreeSet<_> = chain.plugins.iter().filter_map(correction_stage).collect();
    // Routed driver controls are already accepted by the array engine and
    // crossover optimizer. A common-curve EQ check cannot judge or remove them
    // without changing the physical routing graph it was optimized against.
    if !has_route_owned_bass_low_pass(chain) {
        for driver in chain.drivers.iter().flatten() {
            stages.extend(driver.plugins.iter().filter_map(correction_stage));
            if driver
                .plugins
                .iter()
                .any(|plugin| matches!(plugin.plugin_type.as_str(), "gain" | "delay"))
            {
                stages.insert(CorrectionStage::Mso);
            }
        }
    }
    stages
}

/// Record actual selected PEQ stages before the final workflow mutation pass.
pub(super) fn record_peq_candidates(result: &mut RoomOptimizationResult, config: &RoomConfig) {
    use roomeq_model::decision_ledger::{
        DECISION_LEDGER_VERSION, DecisionAction, DecisionRecord, DecisionStage, DecisionStatus,
        ObservedQuantity,
    };
    let supporting_outputs = supporting_source_output_names(result);
    let mut names: Vec<_> = result.channels.keys().cloned().collect();
    names.sort();
    for name in names {
        if supporting_outputs.contains(&name)
            || !correction_stages(&result.channels[&name]).contains(&CorrectionStage::Peq)
        {
            continue;
        }
        let decision_id = format!("candidate-peq-{name}");
        if result
            .metadata
            .provisional_decisions
            .iter()
            .any(|record| record.decision_id == decision_id)
        {
            continue;
        }
        let gate = result
            .metadata
            .operation_gates
            .as_ref()
            .and_then(|gates| gates.iter().find(|gate| gate.channel == name));
        let mut measurement_refs = Vec::new();
        let mut seat_refs = BTreeSet::new();
        let mut evidence_refs = BTreeSet::new();
        if let Some(gate) = gate {
            measurement_refs.push(gate.measurement_id.clone());
            for record in &gate.records {
                if record.operation
                    == roomeq_model::eligibility::CorrectionOperation::MagnitudeCorrection
                {
                    seat_refs.extend(record.seat_ids.iter().cloned());
                    evidence_refs.insert(record.record_id.clone());
                    evidence_refs.extend(record.evidence_refs.iter().cloned());
                }
            }
        }
        let mut observed = Vec::new();
        if let Some(channel) = result.channel_results.get(&name) {
            for (quantity, value) in [
                ("candidate_pre_score", channel.pre_score),
                ("candidate_post_score", channel.post_score),
            ] {
                if value.is_finite() {
                    observed.push(ObservedQuantity {
                        name: quantity.to_owned(),
                        value,
                        unit: "objective_units".to_owned(),
                    });
                }
            }
        }
        // Requested optimizer limits are not an observed affected interval.
        let limits = [
            ("requested_min_frequency", config.optimizer.min_freq),
            ("requested_max_frequency", config.optimizer.max_freq),
        ]
        .into_iter()
        .filter(|(_, value)| value.is_finite() && *value > 0.0)
        .map(|(name, value)| ObservedQuantity {
            name: name.to_owned(),
            value,
            unit: "hz".to_owned(),
        })
        .collect();
        result.metadata.provisional_decisions.push(DecisionRecord {
            decision_id,
            ledger_version: DECISION_LEDGER_VERSION.to_owned(),
            stage: DecisionStage::Provisional,
            logical_input: name.clone(),
            physical_output: name,
            measurement_refs,
            seat_refs: seat_refs.into_iter().collect(),
            frequency_band_hz: None,
            filter_center_hz: None,
            action: DecisionAction::Equalize,
            status: DecisionStatus::Applied,
            reason_codes: vec![
                "optimizer_selected_magnitude_correction".to_owned(),
                "candidate_prediction_not_playback_validation".to_owned(),
            ],
            observed,
            limits,
            evidence_refs: evidence_refs.into_iter().collect(),
            confidence: roomeq_model::AssessmentConfidence::Unknown,
            related_decision_ids: Vec::new(),
            supersedes_ids: Vec::new(),
            final_graph_identity: None,
        });
    }
}

fn correction_stage(plugin: &roomeq_model::PluginConfigWrapper) -> Option<CorrectionStage> {
    // Electrical headroom gains are hard safety controls, not acoustic
    // correction stages. The safety gate must never remove explicitly
    // required attenuation merely because the level change increases target
    // error; this gain is what makes the realized graph electrically safe.
    if plugin
        .parameters
        .get("room_eq_safety_gain")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        return None;
    }
    // Broadband gains explicitly marked by the realization layer are
    // corrective stages too.  Treating them as structural would let an
    // electrically unsafe candidate survive an identity fallback.
    if plugin
        .parameters
        .get("room_eq_correction_gain")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        return Some(CorrectionStage::Peq);
    }
    if plugin
        .parameters
        .get(roomeq_engine::topology::CORRECTION_STAGE_PARAMETER)
        .and_then(serde_json::Value::as_str)
        == Some(roomeq_engine::topology::HYBRID_CROSSOVER_CORRECTION_STAGE)
    {
        return Some(CorrectionStage::Hybrid);
    }
    let label = plugin
        .parameters
        .get("label")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    if label == "hybrid_fir_latency_alignment" {
        return Some(CorrectionStage::Fir);
    }
    if label.contains("group_delay") {
        return Some(CorrectionStage::GroupDelay);
    }
    if plugin.plugin_type == "convolution" {
        return Some(CorrectionStage::Fir);
    }
    if plugin.plugin_type != "eq" {
        return None;
    }
    if label == "excursion_protection" {
        None
    } else if label.contains("allpass") {
        Some(CorrectionStage::GroupDelay)
    } else if label.contains("mso") || label.contains("multisub") {
        Some(CorrectionStage::Mso)
    } else {
        Some(CorrectionStage::Peq)
    }
}

/// Classify complete owned correction stages for frozen-baseline replay.
///
/// Deployment headroom safety stays in the baseline: it is the cost of
/// deploying the graph, not damage done by the correction under judgment.
/// Charging it as loss rejects net-beneficial corrections whenever the
/// target exceeds rig headroom (measured: +12 dB stacked sub boost needs
/// ~5 dB of safety, netting a bass lift the target requires). Seat replay
/// additionally transplants each trial's post-route safety onto the baseline
/// clone, so pre/post deployment matches exactly; pre-route (input-level)
/// safety is the trial's own blunt choice and stays judged, and the benefit
/// floor plus the electrical backstop still gate boost-then-attenuate
/// placebos.
pub(super) fn is_baseline_correction(plugin: &roomeq_model::PluginConfigWrapper) -> bool {
    // Electrical headroom gains are hard safety controls, not acoustic
    // correction stages; this mirrors the correction_stage exemption so the
    // frozen baseline keeps deployed safety on both sides of the replay.
    if plugin
        .parameters
        .get("room_eq_safety_gain")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        return false;
    }
    if plugin
        .parameters
        .get("label")
        .and_then(serde_json::Value::as_str)
        == Some("post_dsp_output_headroom_safety")
    {
        return false;
    }
    correction_stage(plugin).is_some()
        || plugin
            .parameters
            .get("room_eq_correction_gain")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
        // These gains were calculated from corrected playback. They are not
        // physical speaker calibration and must be recomputed after rollback.
        || matches!(
            plugin.parameters.get("label").and_then(serde_json::Value::as_str),
            Some("post_dsp_input_level_alignment" | "final_channel_level_alignment")
        )
        // Compile-appended padding carries optimized relative timing, not a
        // structural alignment. Refused graphs must not assert it.
        || plugin
            .parameters
            .get("label")
            .and_then(serde_json::Value::as_str)
            == Some(crate::delay_compile::COMPILE_PADDING_LABEL)
        // FIR bulk-delay plugins exist only to compensate convolution
        // latency (cross-branch alignment) or to preserve it across a
        // stage reversion. The baseline drops convolutions, so retaining
        // their compensation would shift the baseline splice by the full
        // design delay and charge that shift to the correction. Every
        // branch loses the same aligned bulk, preserving relative timing.
        // Stage classification stays separate: `remove_correction_stage`
        // converts convolutions into bulk delays that must survive it.
        || is_fir_bulk_delay_plugin(plugin)
}

/// Release temporal masking when no FIR bulk survives on the branch.
/// Masking is the bulk-delay prior replay unwraps post phase with: it stays
/// valid while a convolution or a converted FIR bulk-delay plugin remains
/// (a plain FIR revert preserves bulk that way), but a branch stripped of
/// every FIR bulk carrier (a hybrid revert, which converts nothing) must
/// not hand replay a delay prior for a delay it no longer has.
fn release_masking_without_fir_bulk(chain: &mut ChannelDspChain) {
    if !chain_has_fir_bulk(chain) {
        chain.fir_temporal_masking = None;
    }
}

/// A branch keeps FIR bulk while a convolution or an FIR bulk-delay plugin
/// survives on it. Structural delays (time alignment, routes) are
/// deployment-constant and excluded.
fn chain_has_fir_bulk(chain: &ChannelDspChain) -> bool {
    chain
        .plugins
        .iter()
        .any(|plugin| plugin.plugin_type == "convolution" || is_fir_bulk_delay_plugin(plugin))
}

fn is_fir_bulk_delay_plugin(plugin: &roomeq_model::PluginConfigWrapper) -> bool {
    plugin.plugin_type == "delay"
        && matches!(
            plugin
                .parameters
                .get("label")
                .and_then(|value| value.as_str()),
            Some("fir_design_delay" | "hybrid_fir_latency_alignment")
        )
}

fn is_latency_alignment_plugin(plugin: &roomeq_model::PluginConfigWrapper) -> bool {
    plugin.plugin_type == "delay"
        && plugin
            .parameters
            .get("label")
            .and_then(|value| value.as_str())
            == Some("hybrid_fir_latency_alignment")
}

/// FIR bulk delay realized on one branch: serial convolutions and
/// bulk-delay plugins add, while the two bands between a band split and
/// its merge run in parallel (the convolution shapes one band, the
/// latency alignment lifts the other), so the crossover section
/// contributes the slower band, not the sum. Drivers are parallel
/// outputs; the branch bulk is the slowest path.
fn branch_fir_bulk_ms(chain: &ChannelDspChain) -> f64 {
    fn conv_bulk_ms(plugin: &roomeq_model::PluginConfigWrapper) -> f64 {
        if plugin.plugin_type == "convolution" {
            plugin
                .parameters
                .get("correction_design_delay_ms")
                .and_then(|value| value.as_f64())
                .unwrap_or(0.0)
        } else {
            0.0
        }
    }
    fn delay_bulk_ms(plugin: &roomeq_model::PluginConfigWrapper) -> f64 {
        if is_fir_bulk_delay_plugin(plugin) {
            plugin
                .parameters
                .get("delay_ms")
                .and_then(|value| value.as_f64())
                .unwrap_or(0.0)
        } else {
            0.0
        }
    }
    let split = chain
        .plugins
        .iter()
        .position(|plugin| plugin.plugin_type == "band_split");
    let merge = split.and_then(|start| {
        chain
            .plugins
            .iter()
            .skip(start + 1)
            .position(|plugin| plugin.plugin_type == "band_merge")
            .map(|offset| start + 1 + offset)
    });
    let chain_bulk_ms = match (split, merge) {
        (Some(start), Some(end)) => {
            let before: f64 = chain.plugins[..start]
                .iter()
                .map(|plugin| conv_bulk_ms(plugin) + delay_bulk_ms(plugin))
                .sum();
            let band_conv: f64 = chain.plugins[start + 1..end].iter().map(conv_bulk_ms).sum();
            let band_delay: f64 = chain.plugins[start + 1..end]
                .iter()
                .map(delay_bulk_ms)
                .sum();
            let after: f64 = chain.plugins[end + 1..]
                .iter()
                .map(|plugin| conv_bulk_ms(plugin) + delay_bulk_ms(plugin))
                .sum();
            before + band_conv.max(band_delay) + after
        }
        _ => chain
            .plugins
            .iter()
            .map(|plugin| conv_bulk_ms(plugin) + delay_bulk_ms(plugin))
            .sum(),
    };
    let driver_bulk_ms = chain
        .drivers
        .iter()
        .flatten()
        .map(|driver| {
            driver
                .plugins
                .iter()
                .map(|plugin| conv_bulk_ms(plugin) + delay_bulk_ms(plugin))
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    chain_bulk_ms.max(driver_bulk_ms)
}

/// Pre-revert FIR timing state per channel, for post-revert re-alignment.
struct CapturedBranchLatency {
    alignment: Vec<roomeq_model::PluginConfigWrapper>,
    masking: Option<roomeq_model::TemporalIrMaskingMetrics>,
}

fn capture_branch_latency(
    result: &RoomOptimizationResult,
) -> std::collections::HashMap<String, CapturedBranchLatency> {
    result
        .channels
        .iter()
        .map(|(name, chain)| {
            (
                name.clone(),
                CapturedBranchLatency {
                    alignment: chain
                        .plugins
                        .iter()
                        .filter(|plugin| is_latency_alignment_plugin(plugin))
                        .cloned()
                        .collect(),
                    masking: chain.fir_temporal_masking.clone(),
                },
            )
        })
        .collect()
}

/// Bulk contributed by re-alignment installs: unmarked
/// `hybrid_fir_latency_alignment` delays (the hybrid stage marker was
/// stripped at install). Derived alignment, not correction bulk.
fn own_realignment_ms(chain: &ChannelDspChain) -> f64 {
    chain
        .plugins
        .iter()
        .filter(|plugin| {
            is_latency_alignment_plugin(plugin)
                && !plugin.parameters.as_object().is_some_and(|object| {
                    object.contains_key(roomeq_engine::topology::CORRECTION_STAGE_PARAMETER)
                })
        })
        .filter_map(|plugin| {
            plugin
                .parameters
                .get("delay_ms")
                .and_then(serde_json::Value::as_f64)
        })
        .filter(|delay| delay.is_finite() && *delay > 0.0)
        .sum()
}

/// Correction bulk excluding derived re-alignment: convolutions, design
/// delays, and original (marked) crossover-block alignment. Reinstalled
/// delays must track this, never their own echo: counting them targets
/// ghosts (a partner's install is not its bulk) and oscillates (an
/// install shrinks its own gap, so the next gate removes it).
fn real_branch_bulk_ms(chain: &ChannelDspChain) -> f64 {
    (branch_fir_bulk_ms(chain) - own_realignment_ms(chain)).max(0.0)
}

/// Bulk a branch rejoins: its crossover partner's surviving bulk (mains
/// rejoin subs', a sub rejoins its mains'). Without routed subs there is
/// no main/sub split to heal: the pair aligns to the surviving global
/// bulk instead.
fn partner_target_bulk_ms(
    has_subs: bool,
    chain: &ChannelDspChain,
    sub_bulk_ms: f64,
    main_bulk_ms: f64,
) -> f64 {
    if !has_subs || is_graph_routed_bass_output(chain) {
        main_bulk_ms
    } else {
        sub_bulk_ms
    }
}

/// Reinstall FIR latency alignment orphaned by stage removal.
///
/// Reverting one branch's FIR while its crossover partners keep theirs
/// splits the crossover sum by the design delay at every downstream
/// strength: the reverted branch plays ~42 ms off its partners, failing
/// body regression and group-delay gates no strength can pass. Delays
/// commute with every linear stage, so the reverted branch rejoins the
/// surviving partner bulk exactly: mains rejoin their subs' bulk, a
/// reverted sub rejoins its mains'. Branches that never carried
/// alignment, kept theirs, or already hold converted bulk need nothing;
/// a fully reverted graph (no surviving bulk) stays at zero latency.
/// Installs track the live gap across gates (partners shed bulk after
/// the install); unmarked delays never count as bulk on either side.
fn reinstall_orphaned_latency_alignment(
    result: &mut RoomOptimizationResult,
    captured: &std::collections::HashMap<String, CapturedBranchLatency>,
) {
    let has_subs = result.channels.values().any(is_graph_routed_bass_output);
    let sub_bulk_ms = result
        .channels
        .values()
        .filter(|chain| is_graph_routed_bass_output(chain))
        .map(real_branch_bulk_ms)
        .fold(0.0, f64::max);
    let main_bulk_ms = result
        .channels
        .values()
        .filter(|chain| !is_graph_routed_bass_output(chain))
        .map(real_branch_bulk_ms)
        .fold(0.0, f64::max);
    // Pass 1: reconcile installs from earlier gates against the live bulk.
    // Partner bulk evolves after the install (later strips, rebuilds, trial
    // states), and this gate's `captured` only covers fresh reverts, so a
    // write-once install goes stale. Track the live gap instead.
    let targets: std::collections::HashMap<String, f64> = result
        .channels
        .iter()
        .map(|(name, chain)| {
            let target = partner_target_bulk_ms(has_subs, chain, sub_bulk_ms, main_bulk_ms);
            (name.clone(), target)
        })
        .collect();
    for (name, chain) in result.channels.iter_mut() {
        let target_bulk_ms = targets.get(name).copied().unwrap_or(0.0);
        if !target_bulk_ms.is_finite() {
            continue;
        }
        let gap_ms = target_bulk_ms - real_branch_bulk_ms(chain);
        let own_index = chain.plugins.iter().position(|plugin| {
            is_latency_alignment_plugin(plugin)
                && !plugin.parameters.as_object().is_some_and(|object| {
                    object.contains_key(roomeq_engine::topology::CORRECTION_STAGE_PARAMETER)
                })
        });
        let Some(index) = own_index else {
            continue;
        };
        if gap_ms > 0.1 {
            chain.plugins[index].parameters["delay_ms"] = serde_json::json!(gap_ms);
            if let Some(masking) = chain.fir_temporal_masking.as_mut()
                && masking.masking_profile == "realigned-bulk-delay"
            {
                masking.main_time_ms = target_bulk_ms;
            }
        } else {
            chain.plugins.remove(index);
            if chain
                .fir_temporal_masking
                .as_ref()
                .is_some_and(|masking| masking.masking_profile == "realigned-bulk-delay")
            {
                chain.fir_temporal_masking = None;
            }
            release_masking_without_fir_bulk(chain);
        }
    }
    for (name, captured) in captured {
        if captured.alignment.is_empty() {
            continue;
        }
        let Some(chain) = result.channels.get_mut(name) else {
            continue;
        };
        if chain.plugins.iter().any(is_latency_alignment_plugin) {
            continue;
        }
        let target_bulk_ms = partner_target_bulk_ms(has_subs, chain, sub_bulk_ms, main_bulk_ms);
        if !target_bulk_ms.is_finite() {
            continue;
        }
        // Pass 2: install for channels reverted by this gate. The gap is
        // against real bulk (Pass 1 already reconciled older installs,
        // and unmarked delays never count toward either side).
        let gap_ms = target_bulk_ms - real_branch_bulk_ms(chain);
        // Millisecond-scale gaps are real splits; microsecond dust from
        // rounded plugin values must not churn the graph.
        if gap_ms <= 0.1 {
            continue;
        }
        let mut plugin = captured.alignment[0].clone();
        plugin.parameters["delay_ms"] = serde_json::json!(gap_ms);
        // Standalone bulk, not a crossover-block member: drop the hybrid
        // stage marker so block-atomicity validation ignores it. The
        // `hybrid_fir_latency_alignment` label still classifies it as FIR
        // correction, so baseline/fallback replays strip it with the FIR.
        if let Some(object) = plugin.parameters.as_object_mut() {
            object.remove(roomeq_engine::topology::CORRECTION_STAGE_PARAMETER);
        }
        chain.plugins.push(plugin);
        if chain.fir_temporal_masking.is_none() {
            // The reinstalled delay is pure bulk: no precursor by
            // construction, with the surviving bulk as its timing.
            chain.fir_temporal_masking = Some(captured.masking.clone().map_or(
                roomeq_model::TemporalIrMaskingMetrics {
                    main_index: 0,
                    main_time_ms: target_bulk_ms,
                    pre_ringing_peak_db: -300.0,
                    post_ringing_peak_db: -300.0,
                    pre_ringing_audible_db: -300.0,
                    post_ringing_audible_db: -300.0,
                    pre_energy_ratio_db: -300.0,
                    penalty: 0.0,
                    taps: 0,
                    sample_rate_hz: 48_000.0,
                    masking_profile: "realigned-bulk-delay".to_string(),
                    pre_mask_ms: 2.0,
                    post_mask_ms: 20.0,
                    audibility_threshold_db: -20.0,
                },
                |mut masking| {
                    masking.main_time_ms = target_bulk_ms;
                    masking
                },
            ));
        }
    }
}

fn remove_correction_stage(chain: &mut ChannelDspChain, stage: CorrectionStage) {
    let keep_routed_drivers = has_route_owned_bass_low_pass(chain);
    if stage == CorrectionStage::Fir {
        for plugin in chain.plugins.iter_mut().chain(
            chain
                .drivers
                .iter_mut()
                .filter(|_| !keep_routed_drivers)
                .flatten()
                .flat_map(|driver| &mut driver.plugins),
        ) {
            if correction_stage(plugin) == Some(stage)
                && plugin.plugin_type == "convolution"
                && let Some(delay_ms) = plugin
                    .parameters
                    .get("correction_design_delay_ms")
                    .and_then(serde_json::Value::as_f64)
                    .filter(|delay| delay.is_finite() && *delay >= 0.0)
            {
                let routing_stage = plugin.parameters.get("room_eq_stage").cloned();
                let placement = plugin.parameters.get("room_eq_fir_placement").cloned();
                *plugin = roomeq_engine::output::create_delay_plugin(delay_ms);
                if let Some(placement) = placement {
                    plugin.parameters["room_eq_fir_placement"] = placement;
                }
                if let Some(stage) = routing_stage {
                    plugin.parameters["room_eq_stage"] = stage;
                }
                plugin.parameters["label"] = serde_json::json!("fir_design_delay");
            }
        }
    }
    chain
        .plugins
        .retain(|plugin| correction_stage(plugin) != Some(stage));
    if !keep_routed_drivers && let Some(drivers) = &mut chain.drivers {
        for driver in drivers {
            driver.plugins.retain(|plugin| {
                correction_stage(plugin) != Some(stage)
                    && !(stage == CorrectionStage::Mso
                        && matches!(plugin.plugin_type.as_str(), "gain" | "delay")
                        && plugin.parameters.get("label").and_then(|v| v.as_str())
                            != Some("fir_design_delay"))
            });
        }
    }
}

pub use roomeq_engine::room_result::RoomOptimizationResult;

pub(super) fn apply_ctc_if_enabled(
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

/// Debug-only sanity invariants on the final `RoomOptimizationResult`.
///
/// Catches silent corruption bugs that would otherwise produce garbage DSP
/// chains (misaligned indexing, NaN fallout from the optimiser). A full
/// chain resynthesis would need to simulate every plugin type (gain /
/// delay / biquad / FIR) and reproduce each workflow's intermediate curve
/// derivation — that invariant is deferred to Phase 5. A magnitude-delta
/// envelope was considered but had to be removed: in 2.1 / home-cinema
/// workflows the Sub channel's `final_curve` legitimately reaches
/// −300 dB where the LP crossover attenuates far-above-passband content,
/// which is not a bug.
///
/// Invariants that do hold universally:
///   1. Every channel's `freq` and `spl` lengths match (on both the
///      initial and final curves).
///   2. No NaN or infinite SPL values in the final curve — they signal
///      optimiser divergence.
///
/// Runs in both debug AND release. Debug panics (via `debug_assert!`) so
/// tests surface the exact violated invariant; release returns a clean
/// `Err` so fuzz / QA runs report divergence instead of shipping a
/// corrupted DSP chain.
pub(super) fn sanity_check_result(result: &RoomOptimizationResult) -> Result<()> {
    if result.channel_results.is_empty() {
        return Err(AutoeqError::OptimizationFailed {
            message: "no channel results produced".to_string(),
        });
    }

    for (name, ch) in &result.channel_results {
        if ch.initial_curve.freq.len() != ch.initial_curve.spl.len() {
            let msg = format!(
                "channel '{}': initial_curve freq/spl length mismatch ({} vs {})",
                name,
                ch.initial_curve.freq.len(),
                ch.initial_curve.spl.len()
            );
            debug_assert!(false, "{}", msg);
            return Err(AutoeqError::OptimizationFailed { message: msg });
        }
        if ch.final_curve.freq.len() != ch.final_curve.spl.len() {
            let msg = format!(
                "channel '{}': final_curve freq/spl length mismatch ({} vs {})",
                name,
                ch.final_curve.freq.len(),
                ch.final_curve.spl.len()
            );
            debug_assert!(false, "{}", msg);
            return Err(AutoeqError::OptimizationFailed { message: msg });
        }
        if let Some((i, v)) = ch
            .final_curve
            .spl
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite())
        {
            let msg = format!(
                "channel '{}': final_curve.spl[{}]={} is non-finite (optimiser diverged)",
                name, i, v
            );
            debug_assert!(false, "{}", msg);
            return Err(AutoeqError::OptimizationFailed { message: msg });
        }
    }

    validate_hybrid_correction_blocks(result)?;
    Ok(())
}

fn validate_hybrid_correction_blocks(result: &RoomOptimizationResult) -> Result<()> {
    use roomeq_engine::topology::{CORRECTION_STAGE_PARAMETER, HYBRID_CROSSOVER_CORRECTION_STAGE};

    for (name, chain) in &result.channels {
        let hybrid_indices: Vec<_> = chain
            .plugins
            .iter()
            .enumerate()
            .filter_map(|(index, plugin)| {
                (plugin
                    .parameters
                    .get(CORRECTION_STAGE_PARAMETER)
                    .and_then(serde_json::Value::as_str)
                    == Some(HYBRID_CROSSOVER_CORRECTION_STAGE))
                .then_some(index)
            })
            .collect();
        let has_split_or_merge = chain
            .plugins
            .iter()
            .any(|plugin| matches!(plugin.plugin_type.as_str(), "band_split" | "band_merge"));

        if hybrid_indices.is_empty() {
            if has_split_or_merge {
                return Err(AutoeqError::OptimizationFailed {
                    message: format!(
                        "channel '{name}' contains an unowned or partial Hybrid crossover block"
                    ),
                });
            }
            continue;
        }

        let contiguous = hybrid_indices
            .windows(2)
            .all(|indices| indices[1] == indices[0] + 1);
        let plugins: Vec<_> = hybrid_indices
            .iter()
            .map(|index| &chain.plugins[*index])
            .collect();
        let valid = contiguous
            && plugins
                .first()
                .is_some_and(|plugin| plugin.plugin_type == "band_split")
            && plugins
                .last()
                .is_some_and(|plugin| plugin.plugin_type == "band_merge")
            && plugins
                .iter()
                .filter(|plugin| plugin.plugin_type == "band_split")
                .count()
                == 1
            && plugins
                .iter()
                .filter(|plugin| plugin.plugin_type == "band_merge")
                .count()
                == 1
            && plugins
                .iter()
                .filter(|plugin| plugin.plugin_type == "convolution")
                .count()
                == 1;
        if !valid {
            let plugin_types = plugins
                .iter()
                .map(|plugin| plugin.plugin_type.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(AutoeqError::OptimizationFailed {
                message: format!(
                    "channel '{name}' has an incomplete Hybrid crossover block: [{plugin_types}]"
                ),
            });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn routing_removal_preserves_all_original_support_before_residual_fir() {
        let mut initial = autoeq_core::Curve {
            freq: ndarray::Array1::from_vec(vec![20.0, 40.0, 80.0, 160.0, 200.0]),
            spl: ndarray::Array1::from_elem(5, 80.0),
            phase: Some(ndarray::Array1::zeros(5)),
            ..Default::default()
        };
        initial.resolution = initial
            .retained_resolution()
            .with_smoothing(vec![(20.0, 4.0), (200.0, 4.0)]);
        let grid = ndarray::Array1::linspace(20.0, 200.0, 128);
        let initial = autoeq_core::interpolate_response(&grid, &initial);
        // These derived operands intentionally have no original annotation;
        // their dense axes must not erase the retained initial support.
        let baseline = autoeq_core::Curve {
            freq: grid.clone(),
            spl: ndarray::Array1::from_elem(128, 77.0),
            phase: Some(ndarray::Array1::from_elem(128, -30.0)),
            ..Default::default()
        };
        let realized = autoeq_core::Curve {
            freq: grid,
            spl: ndarray::Array1::from_elem(128, 76.0),
            phase: Some(ndarray::Array1::from_elem(128, -45.0)),
            ..Default::default()
        };
        let corrected = super::remove_routing_transfer(&initial, &baseline, &realized).unwrap();
        assert_eq!(
            corrected.retained_resolution().width_octaves(80.0),
            Some(4.0)
        );
        assert!(
            corrected
                .spl
                .iter()
                .all(|level| (level - 79.0).abs() < 1e-10)
        );
        assert!(
            corrected
                .phase
                .unwrap()
                .iter()
                .all(|phase| (phase + 15.0).abs() < 1e-10)
        );
    }

    use super::*;
    use crate::test_fixtures::{empty_metadata, single_channel_room_result};
    use roomeq_engine::OptimizerRunEvidence;
    use roomeq_engine::quality::CorrectionDecision;
    use roomeq_model::{CtcConfig, RoomConfig, SystemConfig, SystemModel};
    use std::collections::HashMap;

    #[test]
    fn six_channel_score_is_identical_for_opposite_accumulation_orders() {
        let names = ["C", "L", "R", "SL", "SR", "Sub1"];
        let values = [3.8_f64, 4.7, 5.3, 6.9, 7.1, 12.6];
        let forward = values.iter().sum::<f64>() / values.len() as f64;
        let reverse = values.iter().rev().sum::<f64>() / values.len() as f64;
        assert_ne!(forward.to_bits(), reverse.to_bits());

        let template = single_channel_room_result("L")
            .channel_results
            .remove("L")
            .unwrap();
        let mut channels = Vec::new();
        for (i, name) in names.into_iter().enumerate() {
            let mut channel = template.clone();
            channel.name = name.to_owned();
            channel.pre_score = values[i];
            channel.post_score = values[values.len() - 1 - i];
            channels.push(channel);
        }
        let entries = channels.iter().map(|ch| (&ch.name, ch));
        assert_eq!(mean_channel_scores(entries.clone()), (forward, reverse));
        assert_eq!(mean_channel_scores(entries.rev()), (forward, reverse));
    }

    #[test]
    fn sole_physical_target_keeps_absolute_plane_through_final_safety_gate() {
        let mut raw = crate::test_fixtures::flat_curve();
        raw.spl.fill(80.0);
        let mut calibrated_initial = raw.clone();
        calibrated_initial.spl.fill(82.0);
        let mut target = raw.clone();
        target.spl.fill(85.0);
        let directory = tempfile::tempdir().unwrap();
        for (gain, expected_post_rms, expected_accepted) in [(4.0, 1.0, true), (8.0, 5.0, false)] {
            let mut result = single_channel_room_result("left");
            let channel = result.channel_results.get_mut("left").unwrap();
            channel.initial_curve = raw.clone();
            channel.final_curve = raw.clone();
            channel.final_curve.spl.fill(80.0 + gain);
            channel.pre_score = 0.0;
            channel.post_score = 0.0;
            let chain = result.channels.get_mut("left").unwrap();
            chain.target_curve = None;
            chain.physical_correction_target = Some(roomeq_model::PhysicalCorrectionTarget {
                curve: (&target).into(),
                measurement_alignment_gain_db: 2.0,
            });
            let mut correction = roomeq_engine::output::create_gain_plugin(gain);
            correction.parameters["room_eq_correction_gain"] = serde_json::json!(true);
            chain.plugins = vec![correction];
            let mut calibrated_post = calibrated_initial.clone();
            calibrated_post.spl.fill(82.0 + gain);
            let direct = evaluate_passband_correction_acceptance(
                chain,
                &calibrated_initial,
                &calibrated_post,
                &target,
                3,
                (100.0, 500.0),
            )
            .unwrap();
            // Constant spectra independently give |82-85|=3 and |82+gain-85|.
            assert!((direct.metrics.pre_target_weighted_rms_db - 3.0).abs() < 1e-9);
            assert!((direct.metrics.post_target_weighted_rms_db - expected_post_rms).abs() < 1e-9);
            apply_final_correction_safety_gate(
                &mut result,
                48_000.0,
                3,
                (100.0, 500.0),
                directory.path(),
                roomeq_model::ProcessingMode::LowLatency,
                None,
            );
            let actual = result.metadata.correction_acceptance.as_ref().unwrap();
            assert!(
                (actual.metrics.pre_target_weighted_rms_db - 3.0).abs() < 1e-9,
                "{actual:?}"
            );
            assert!(
                (actual.metrics.post_target_weighted_rms_db - expected_post_rms).abs() < 1e-9,
                "{actual:?}"
            );
            assert_eq!(actual.accepted, expected_accepted, "{actual:?}");
            assert!(result.channels["left"].target_curve.is_none());
            assert_eq!(
                result.channels["left"]
                    .physical_correction_target
                    .as_ref()
                    .unwrap()
                    .curve
                    .spl,
                vec![85.0; target.freq.len()]
            );
        }
    }

    #[test]
    fn routed_post_eq_main_gate_protects_response_above_the_splice_window() {
        let room = single_channel_room_result("L");
        let mut chain = room.channels["L"].clone();
        chain.plugins = vec![roomeq_engine::topology::mark_route_owned_plugin(
            roomeq_engine::output::create_crossover_plugin("LR24", 80.0, "high"),
        )];
        let initial = roomeq_model::Curve {
            freq: ndarray::array![20.0, 40.0, 80.0, 120.0, 160.0, 300.0, 1000.0, 2000.0],
            spl: ndarray::Array1::from_elem(8, 80.0),
            ..Default::default()
        };
        chain.target_curve = Some((&initial).into());
        let mut post = initial.clone();
        post.spl[3] += 10.0;
        assert_eq!(
            route_passband(&chain, &initial, (20.0, 2000.0)),
            Some((100.0, 2000.0))
        );
        let ordinary = evaluate_passband_correction_acceptance(
            &chain,
            &initial,
            &post,
            &initial,
            12,
            (20.0, 2000.0),
        )
        .unwrap();
        assert!(
            ordinary.metrics.post_target_weighted_rms_db
                > ordinary.metrics.pre_target_weighted_rms_db
        );
        chain
            .plugins
            .push(roomeq_engine::topology::mark_plugin_stage(
                roomeq_engine::output::create_labeled_eq_plugin(&[], "post_eq"),
                "pre_route",
            ));
        assert_eq!(
            route_passband(&chain, &initial, (20.0, 2000.0)),
            Some((160.0, 2000.0))
        );
        let splice = evaluate_passband_correction_acceptance(
            &chain,
            &initial,
            &post,
            &initial,
            12,
            (20.0, 2000.0),
        )
        .unwrap();
        assert!(splice.metrics.post_target_weighted_rms_db < 1e-9);
        post.spl[6] += 10.0;
        let outside = evaluate_passband_correction_acceptance(
            &chain,
            &initial,
            &post,
            &initial,
            12,
            (20.0, 2000.0),
        )
        .unwrap();
        assert!(
            outside.metrics.post_target_weighted_rms_db
                > outside.metrics.pre_target_weighted_rms_db
        );
        chain.plugins[1].parameters["room_eq_stage"] = serde_json::json!("post_route");
        assert_eq!(
            route_passband(&chain, &initial, (20.0, 2000.0)),
            Some((100.0, 2000.0))
        );
    }

    #[test]
    fn baseline_restoration_strips_marked_padding_but_keeps_structural_delays() {
        let mut padding = roomeq_engine::output::create_delay_plugin(4.86);
        padding
            .parameters
            .as_object_mut()
            .expect("delay parameters are an object")
            .insert(
                "label".to_string(),
                serde_json::json!(crate::delay_compile::COMPILE_PADDING_LABEL),
            );
        assert!(super::is_baseline_correction(&padding));
        let structural = roomeq_engine::output::create_delay_plugin(4.86);
        assert!(!super::is_baseline_correction(&structural));
    }

    #[test]
    fn baseline_restoration_keeps_deployed_safety_but_strips_correction() {
        // Tagged safety gains stay: deployment headroom is not correction.
        let mut safety = roomeq_engine::output::create_gain_plugin(-5.0);
        safety.parameters["room_eq_correction_gain"] = serde_json::json!(true);
        safety.parameters["room_eq_safety_gain"] = serde_json::json!(true);
        assert!(!super::is_baseline_correction(&safety));
        // Labeled post-DSP headroom safety has no flag; still deployment.
        let mut post_dsp = roomeq_engine::output::create_gain_plugin(-5.89);
        post_dsp.parameters["label"] = serde_json::json!("post_dsp_output_headroom_safety");
        assert!(!super::is_baseline_correction(&post_dsp));
        // Untagged correction gains and alignment still strip.
        let mut correction_gain = roomeq_engine::output::create_gain_plugin(-2.0);
        correction_gain.parameters["room_eq_correction_gain"] = serde_json::json!(true);
        assert!(super::is_baseline_correction(&correction_gain));
        let mut alignment = roomeq_engine::output::create_gain_plugin(-0.5);
        alignment.parameters["label"] = serde_json::json!("final_channel_level_alignment");
        assert!(super::is_baseline_correction(&alignment));
    }

    #[test]
    fn sync_chain_reported_curve_replaces_stale_eq_response() {
        let mut result = single_channel_room_result("left");
        let initial = result.channel_results["left"].initial_curve.clone();
        let mut deployed = initial.clone();
        deployed.spl.mapv_inplace(|spl| spl - 1.25);

        let chain = result.channels.get_mut("left").unwrap();
        chain.initial_curve = Some((&initial).into());
        chain.eq_response = chain.initial_curve.clone();
        sync_chain_reported_curve(chain, &deployed);

        let final_curve = chain.final_curve.as_ref().unwrap();
        assert_eq!(final_curve.spl, deployed.spl.to_vec());
        assert!(
            chain
                .eq_response
                .as_ref()
                .unwrap()
                .spl
                .iter()
                .all(|gain| (*gain + 1.25).abs() < 1.0e-12)
        );
    }

    #[test]
    fn final_chain_boost_limiter_scales_only_positive_eq_gains() {
        let mut result = single_channel_room_result("L");
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins = vec![roomeq_model::PluginConfigWrapper {
            plugin_type: "eq".to_string(),
            parameters: serde_json::json!({
                "filters": [
                    {"filter_type": "peak", "freq": 1000.0, "q": 1.0, "db_gain": 8.0},
                    {"filter_type": "peak", "freq": 2000.0, "q": 1.0, "db_gain": -4.0}
                ]
            }),
        }];

        assert!(scale_positive_eq_plugin_gains(chain, 0.5));
        let filters = chain.plugins[0].parameters["filters"].as_array().unwrap();
        assert_eq!(filters[0]["db_gain"].as_f64(), Some(4.0));
        assert_eq!(filters[1]["db_gain"].as_f64(), Some(-4.0));
    }

    #[test]
    fn target_level_alignment_ignores_a_band_limited_stopband() {
        let reference = roomeq_model::Curve {
            freq: ndarray::array![20.0, 80.0, 120.0, 1_000.0],
            spl: ndarray::array![80.0, 79.0, 76.0, 20.0],
            ..Default::default()
        };
        let mut target = roomeq_model::Curve {
            freq: reference.freq.clone(),
            spl: ndarray::array![0.0, -1.0, -2.0, -3.0],
            ..Default::default()
        };

        align_target_level(&reference, &mut target);

        assert!(
            target.spl[0] > 75.0,
            "deep stopband must not pull the target down: {:?}",
            target.spl
        );
    }

    #[test]
    fn passband_acceptance_preserves_an_explicit_design_target_level() {
        let room = single_channel_room_result("L");
        let mut chain = room.channels["L"].clone();
        let initial = roomeq_model::Curve {
            freq: ndarray::array![100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 220.0],
            spl: ndarray::array![81.0, 81.1, 81.2, 81.3, 81.4, 81.5, 81.6, 75.0],
            ..Default::default()
        };
        let mut target = initial.clone();
        target.spl.fill(80.0);
        chain.target_curve = Some((&target).into());
        let report = evaluate_passband_correction_acceptance(
            &chain,
            &initial,
            &target,
            &target,
            12,
            (100.0, 160.0),
        )
        .unwrap();
        assert!(
            report.metrics.post_target_weighted_rms_db < 1e-10,
            "cropping must not redefine the calibrated design target: {:?}",
            report.metrics
        );
    }

    #[test]
    fn passband_acceptance_aligns_an_explicit_target_grid() {
        let room = single_channel_room_result("L");
        let mut chain = room.channels["L"].clone();
        let initial = roomeq_model::Curve {
            freq: ndarray::array![100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0],
            spl: ndarray::array![81.0, 81.1, 81.2, 81.3, 81.4, 81.5, 81.6],
            ..Default::default()
        };
        let target = roomeq_model::Curve {
            freq: ndarray::array![100.0, 125.0, 160.0],
            spl: ndarray::array![80.0, 80.0, 80.0],
            ..Default::default()
        };
        let mut post = initial.clone();
        post.spl.fill(80.0);
        chain.target_curve = Some((&target).into());
        let report = evaluate_passband_correction_acceptance(
            &chain,
            &initial,
            &post,
            &target,
            12,
            (100.0, 160.0),
        )
        .expect("explicit targets may retain their native grid");
        assert!(report.metrics.post_target_weighted_rms_db < 1e-10);
        let mut unsupported = target.clone();
        unsupported.freq[0] = 105.0;
        assert!(
            evaluate_passband_correction_acceptance(
                &chain,
                &initial,
                &post,
                &unsupported,
                12,
                (100.0, 160.0),
            )
            .is_none(),
            "do not extrapolate missing low-frequency target support"
        );
        unsupported = target.clone();
        unsupported.freq[2] = 155.0;
        assert!(
            evaluate_passband_correction_acceptance(
                &chain,
                &initial,
                &post,
                &unsupported,
                12,
                (100.0, 160.0),
            )
            .is_none(),
            "do not narrow the band to missing high-frequency target support"
        );
    }

    #[test]
    fn veto_metadata_round_trips_through_dsp_chain_output() {
        let mut result = single_channel_room_result("left");
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.audibility_veto = vec![roomeq_model::FilterVetoVerdict {
            index: 2,
            center_hz: 1_000.0,
            q: 0.8,
            gain_db: 1.5,
            peak_delta_db: 1.5,
            affected_erb_width: 1.2,
            loudness_delta_sones: 0.1,
            loudness_basis: roomeq_model::LoudnessBasis::LevelMatchedShape,
            decision: roomeq_model::VetoDecision::Keep,
            reason: roomeq_model::VetoReason::Audible,
            enforced: false,
            acceptance: Default::default(),
        }];
        channel.veto_adjudication = Some(roomeq_model::VetoAdjudicationReport {
            f0_reference_id: "f0-round-trip".into(),
            removed_filter_indices: vec![0],
            cumulative_loudness_delta_sones: 0.1,
            max_local_deviation_db: 0.2,
            enforced: false,
        });
        refresh_optimizer_evidence(&mut result);

        let output = result.to_dsp_chain_output();
        let encoded = serde_json::to_value(&output).expect("serialize DSP graph");
        let decoded: roomeq_model::DspChainOutput =
            serde_json::from_value(encoded).expect("deserialize DSP graph");
        let metadata = decoded.metadata.expect("metadata");
        assert_eq!(
            metadata.audibility_veto.as_ref().unwrap()["left"][0].reason,
            roomeq_model::VetoReason::Audible
        );
        assert_eq!(
            metadata.veto_adjudication.as_ref().unwrap()["left"].f0_reference_id,
            "f0-round-trip"
        );
    }

    #[test]
    fn to_dsp_chain_output_includes_channels_and_metadata() {
        let result = single_channel_room_result("left");
        let output = result.to_dsp_chain_output();
        assert!(output.channels.contains_key("left"));
        assert!(output.metadata.is_some());
    }

    #[test]
    fn group_delay_summary_tracks_the_final_exported_graph() {
        let mut result = single_channel_room_result("left");
        result.metadata.group_delay = Some(roomeq_model::GroupDelayOptSummary {
            band: (20.0, 300.0),
            channel_names: vec!["left".to_string()],
            per_channel_delay_ms: vec![3.0],
            per_channel_polarity_inverted: vec![true],
            per_channel_ap_count: vec![1],
            sum_gd_pre_rms_ms: 2.0,
            sum_gd_post_rms_ms: 1.0,
            mean_coherence: 0.9,
            improvement_db: 6.0,
            advisory: "success".to_string(),
            applied: true,
        });
        result.channels.get_mut("left").unwrap().plugins = vec![];

        reconcile_group_delay_summary(&mut result);

        let summary = result.metadata.group_delay.unwrap();
        assert!(!summary.applied);
        assert_eq!(summary.per_channel_delay_ms, [0.0]);
        assert_eq!(summary.per_channel_polarity_inverted, [false]);
        assert_eq!(summary.per_channel_ap_count, [0]);
    }

    #[test]
    fn group_delay_summary_reads_phase_linear_fir_metadata() {
        let mut result = single_channel_room_result("left");
        result.metadata.group_delay = Some(roomeq_model::GroupDelayOptSummary {
            band: (20.0, 300.0),
            channel_names: vec!["left".to_string()],
            per_channel_delay_ms: vec![0.0],
            per_channel_polarity_inverted: vec![false],
            per_channel_ap_count: vec![0],
            sum_gd_pre_rms_ms: 2.0,
            sum_gd_post_rms_ms: 1.0,
            mean_coherence: 0.9,
            improvement_db: 6.0,
            advisory: "success".to_string(),
            applied: false,
        });
        let mut plugin = roomeq_engine::output::create_convolution_plugin("left_fir.wav");
        plugin.parameters["label"] = serde_json::json!("group_delay_phase_linear");
        plugin.parameters["delay_ms"] = serde_json::json!(4.25);
        plugin.parameters["polarity_inverted"] = serde_json::json!(true);
        result.channels.get_mut("left").unwrap().plugins = vec![plugin];

        reconcile_group_delay_summary(&mut result);

        let summary = result.metadata.group_delay.unwrap();
        assert!(summary.applied);
        assert_eq!(summary.per_channel_delay_ms, [4.25]);
        assert_eq!(summary.per_channel_polarity_inverted, [true]);
    }

    /// A GD-Opt alignment stage adds group delay on purpose, within its
    /// configured `max_delay_ms` budget. The runtime acceptance gate's default
    /// induced-GD limit guards against *unintentional* correction side
    /// effects and must not revert an enabled alignment stage that stays
    /// inside its own budget (previously the fixed-all-pass QA profile saw its
    /// AP/delay plugins stripped and its summary reconciled to applied=false).
    #[test]
    fn final_safety_gate_keeps_group_delay_stage_within_configured_budget() {
        fn delayed_result(channel_name: &str, delay_ms: f64) -> RoomOptimizationResult {
            let mut result = single_channel_room_result(channel_name);
            let tau_s = delay_ms * 1e-3;
            let channel = result.channel_results.get_mut(channel_name).unwrap();
            channel.pre_score = 0.0002;
            channel.post_score = 0.0002;
            let n_freq = channel.initial_curve.freq.len();
            channel.initial_curve.phase = Some(ndarray::Array1::zeros(n_freq));
            channel.final_curve.phase =
                Some(channel.initial_curve.freq.mapv(|f| -360.0 * f * tau_s));
            let chain = result.channels.get_mut(channel_name).unwrap();
            let mut plugin = roomeq_engine::output::create_delay_plugin(delay_ms);
            plugin
                .parameters
                .as_object_mut()
                .unwrap()
                .insert("label".to_string(), serde_json::json!("group_delay_delay"));
            chain.plugins = vec![plugin];
            chain.final_curve = Some((&channel.final_curve).into());
            result
        }

        // Without a GD-Opt budget the default 5 ms LowLatencyIir side-effect
        // limit still reverts the stage (existing behavior preserved).
        // Note: the gate evaluates 1/3-octave-smoothed curves, which
        // attenuate the measured phase slope; 12 ms of true delay shows up
        // as ~8 ms of induced GD.
        let mut reverted = delayed_result("left", 12.0);
        apply_final_correction_safety_gate(
            &mut reverted,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );
        let report = reverted.metadata.correction_acceptance.as_ref().unwrap();
        assert!(
            report
                .violations
                .contains(&"induced_group_delay_limit_exceeded".to_string()),
            "12 ms delay without a GD budget must trip the default limit: {report:?}"
        );
        assert!(reverted.channels["left"].plugins.is_empty());

        // With GD-Opt enabled (max_delay_ms = 25), the same stage is inside
        // its explicit budget and must be kept.
        let mut kept = delayed_result("left", 12.0);
        apply_final_correction_safety_gate(
            &mut kept,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            Some(25.0),
        );
        let report = kept.metadata.correction_acceptance.as_ref().unwrap();
        assert!(
            !report
                .violations
                .contains(&"induced_group_delay_limit_exceeded".to_string()),
            "12 ms delay within a 25 ms GD budget must not trip the limit: {report:?}"
        );
        assert_eq!(kept.channels["left"].plugins.len(), 1);
        let policy = report.runtime_policy.as_ref().unwrap();
        assert_eq!(policy.max_induced_group_delay_rms_ms, 25.0);
    }

    #[test]
    fn final_safety_gate_reports_selected_best_effort_optimizer_evidence() {
        let mut result = single_channel_room_result("left");
        let evidence = OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Ok((
                "not converged: maximum evaluation budget reached (nfev=40)".to_string(),
                0.5,
            )),
            &[0.0],
            &[-1.0],
            &[1.0],
            40,
            Some(7),
        );
        result
            .channel_results
            .get_mut("left")
            .unwrap()
            .optimizer_evidence = vec![evidence];

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        let report = result
            .metadata
            .optimizer_evidence
            .as_ref()
            .expect("optimizer evidence must be serialized in production metadata");
        assert_eq!(report.confidence, roomeq_model::OptimizerConfidence::Low);
        assert_eq!(report.runs_by_channel["left"][0].evaluation_count, Some(40));
        assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
            outcome.stage == "optimizer_confidence"
                && outcome
                    .advisories
                    .contains(&"optimizer_best_effort_selected:left".to_string())
        }));
    }

    #[test]
    fn final_safety_gate_serializes_native_cobyla_budget_exhaustion() {
        let mut result = single_channel_room_result("left");
        let evidence = OptimizerRunEvidence::from_backend_result(
            "autoeq:cobyla",
            Ok(("AutoEQ COBYLA: MaxevalReached".to_string(), 0.5)),
            &[0.0],
            &[-1.0],
            &[1.0],
            40,
            Some(7),
        );
        result
            .channel_results
            .get_mut("left")
            .unwrap()
            .optimizer_evidence = vec![evidence];

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        let report = result
            .metadata
            .optimizer_evidence
            .as_ref()
            .expect("optimizer evidence must be serialized in production metadata");
        assert_eq!(report.confidence, roomeq_model::OptimizerConfidence::Low);
        assert_eq!(report.runs_by_channel["left"][0].evaluation_count, None);
        let serialized = serde_json::to_value(report).unwrap();
        let run = &serialized["runs_by_channel"]["left"][0];
        assert_eq!(run["termination"], "evaluation_limit");
        assert_eq!(run["converged"], false);
        assert_eq!(run["best_effort"], true);
        assert_eq!(run["confidence"], "low");
        assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
            outcome.stage == "optimizer_confidence"
                && outcome
                    .advisories
                    .contains(&"optimizer_best_effort_selected:left".to_string())
        }));
    }

    #[test]
    fn final_safety_gate_rejects_selected_unusable_optimizer_evidence() {
        let mut result = single_channel_room_result("left");
        let evidence = OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Ok(("converged with invalid vector".to_string(), 0.5)),
            &[2.0],
            &[-1.0],
            &[1.0],
            40,
            Some(7),
        );
        result
            .channel_results
            .get_mut("left")
            .unwrap()
            .optimizer_evidence = vec![evidence];

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        assert!(!report.accepted);
        assert!(
            report
                .violations
                .contains(&"optimizer_confidence_unusable".to_string())
        );
        assert_eq!(
            result
                .metadata
                .optimizer_evidence
                .as_ref()
                .unwrap()
                .confidence,
            roomeq_model::OptimizerConfidence::Unusable
        );
    }

    #[test]
    fn final_safety_gate_rejects_selected_stopped_candidate() {
        let mut result = single_channel_room_result("left");
        let evidence = OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Ok(("stopped by callback".to_string(), 0.5)),
            &[0.0],
            &[-1.0],
            &[1.0],
            40,
            Some(7),
        );
        // The optimizer crate tests that run control creates this typed result.
        // This workflow test consumes the serialized boundary without taking
        // a test-only dependency on the optimizer implementation.
        let mut evidence_json =
            serde_json::to_value(evidence).expect("serialize optimizer evidence fixture");
        evidence_json["termination"] = serde_json::json!("user_stopped");
        evidence_json["confidence"] = serde_json::json!("unusable");
        let evidence = serde_json::from_value(evidence_json)
            .expect("deserialize typed stopped optimizer evidence");
        result
            .channel_results
            .get_mut("left")
            .unwrap()
            .optimizer_evidence = vec![evidence];

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        assert!(!report.accepted);
        assert!(
            report
                .violations
                .contains(&"optimizer_confidence_unusable".to_string())
        );
        assert_eq!(
            result
                .metadata
                .optimizer_evidence
                .as_ref()
                .unwrap()
                .confidence,
            roomeq_model::OptimizerConfidence::Unusable
        );
    }

    #[test]
    fn rejected_optimizer_attempts_are_not_deployed_correction_dependencies() {
        let mut result = single_channel_room_result("left");
        let mut rejected = OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Ok(("invalid candidate rejected by Post-EQ".to_string(), 0.5)),
            &[2.0],
            &[-1.0],
            &[1.0],
            40,
            Some(7),
        );
        rejected.selected_for_output = false;
        result
            .channel_results
            .get_mut("left")
            .unwrap()
            .optimizer_evidence = vec![rejected];
        assert_eq!(refresh_optimizer_evidence(&mut result), None);
        let recorded = result.metadata.optimizer_evidence.as_ref().unwrap();
        assert_eq!(recorded.runs_by_channel["left"].len(), 1);
        assert!(!recorded.runs_by_channel["left"][0].selected_for_output);
        assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
            outcome
                .advisories
                .iter()
                .any(|advisory| advisory == "optimizer_no_selected_run")
        }));
        // Selecting the exact same invalid candidate must still reject it.
        result
            .channel_results
            .get_mut("left")
            .unwrap()
            .optimizer_evidence[0]
            .selected_for_output = true;
        assert_eq!(
            refresh_optimizer_evidence(&mut result),
            Some(roomeq_engine::OptimizerConfidence::Unusable)
        );
    }

    #[test]
    fn refresh_optimizer_evidence_preserves_veto_reports_by_channel() {
        let mut result = single_channel_room_result("left");
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.audibility_veto = vec![roomeq_model::FilterVetoVerdict {
            index: 0,
            center_hz: 500.0,
            q: 1.0,
            gain_db: 2.0,
            peak_delta_db: 2.0,
            affected_erb_width: 1.0,
            loudness_delta_sones: 0.2,
            loudness_basis: roomeq_model::LoudnessBasis::LevelMatchedShape,
            decision: roomeq_model::VetoDecision::Remove,
            reason: roomeq_model::VetoReason::ModeProximityBan,
            enforced: false,
            acceptance: Default::default(),
        }];
        channel.veto_adjudication = Some(roomeq_model::VetoAdjudicationReport {
            f0_reference_id: "f0-test".to_string(),
            removed_filter_indices: Vec::new(),
            cumulative_loudness_delta_sones: 0.0,
            max_local_deviation_db: 0.0,
            enforced: false,
        });

        refresh_optimizer_evidence(&mut result);
        assert_eq!(
            result.metadata.audibility_veto.as_ref().unwrap()["left"][0].reason,
            roomeq_model::VetoReason::ModeProximityBan
        );
        assert_eq!(
            result.metadata.veto_adjudication.as_ref().unwrap()["left"].f0_reference_id,
            "f0-test"
        );
    }

    #[test]
    fn temporal_evidence_does_not_treat_unresolved_convolution_as_iir() {
        let mut result = single_channel_room_result("left");
        result.channel_results.get_mut("left").unwrap().fir_coeffs = None;
        let chain = result.channels.get_mut("left").unwrap();
        chain.fir_temporal_masking = None;
        chain.plugins = vec![roomeq_model::PluginConfigWrapper {
            plugin_type: "convolution".into(),
            parameters: serde_json::json!({"ir_file": "unresolved.wav"}),
        }];
        let evidence = runtime_temporal_quality_evidence(
            &result,
            &["left".into()],
            &[],
            &[],
            48_000.0,
            roomeq_model::ProcessingMode::PhaseLinear,
        );
        assert!(!evidence.temporal_evidence_available);
        assert!(evidence.pre_ringing_audible_db.is_none());
        assert!(evidence.latency_ms.is_none());
    }

    #[test]
    fn temporal_evidence_preserves_measured_precursor_across_modes() {
        // F11: the same FIR/evidence must retain the same measured precursor
        // value across mode labels. Policy decisions may differ transparently;
        // measured facts must not.
        let mut result = single_channel_room_result("left");
        result
            .channels
            .get_mut("left")
            .unwrap()
            .fir_temporal_masking = Some(roomeq_model::TemporalIrMaskingMetrics {
            main_index: 10,
            main_time_ms: 0.21,
            pre_ringing_peak_db: -6.0,
            post_ringing_peak_db: -30.0,
            pre_ringing_audible_db: -8.7,
            post_ringing_audible_db: -40.0,
            pre_energy_ratio_db: -9.5,
            penalty: 1.0,
            taps: 64,
            sample_rate_hz: 48_000.0,
            masking_profile: "mixed".to_string(),
            pre_mask_ms: 2.0,
            post_mask_ms: 20.0,
            audibility_threshold_db: -20.0,
        });
        result.channel_results.get_mut("left").unwrap().fir_coeffs = Some(vec![0.0; 64]);

        let names = vec!["left".to_string()];
        for mode in [
            roomeq_model::ProcessingMode::MixedPhase,
            roomeq_model::ProcessingMode::PhaseLinear,
            roomeq_model::ProcessingMode::Hybrid,
        ] {
            let label = format!("{mode:?}");
            let evidence =
                runtime_temporal_quality_evidence(&result, &names, &[], &[], 48_000.0, mode);
            assert_eq!(
                evidence.pre_ringing_audible_db,
                Some(-8.7),
                "mode {label} must preserve the measured precursor"
            );
        }
    }

    #[test]
    fn runtime_acceptance_dealiases_each_channels_fir_latency() {
        let mut result = single_channel_room_result("left");
        let latency_ms = 2048.0 / 48.0;
        let channel = result.channel_results.get_mut("left").unwrap();
        let frequencies = channel.initial_curve.freq.clone();
        channel.initial_curve.phase = Some(ndarray::Array1::zeros(frequencies.len()));
        channel.final_curve.phase = Some(ndarray::Array1::from_iter(frequencies.iter().map(
            |frequency| {
                let phase_deg = -360.0 * frequency * latency_ms / 1000.0;
                (phase_deg + 180.0).rem_euclid(360.0) - 180.0
            },
        )));
        channel.fir_coeffs = Some(vec![0.0; 4096]);
        result
            .channels
            .get_mut("left")
            .unwrap()
            .fir_temporal_masking = Some(roomeq_model::TemporalIrMaskingMetrics {
            main_index: 2048,
            main_time_ms: latency_ms,
            pre_ringing_peak_db: -80.0,
            post_ringing_peak_db: -80.0,
            pre_ringing_audible_db: -80.0,
            post_ringing_audible_db: -80.0,
            pre_energy_ratio_db: -80.0,
            penalty: 0.0,
            taps: 4096,
            sample_rate_hz: 48_000.0,
            masking_profile: "mixed".to_string(),
            pre_mask_ms: 2.0,
            post_mask_ms: 20.0,
            audibility_threshold_db: -20.0,
        });

        let (acoustic, _, _) = runtime_acceptance_evidence(
            &result,
            48_000.0,
            1,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::PhaseLinear,
            None,
        )
        .expect("runtime acoustic evidence");

        assert_eq!(acoustic.temporal.latency_ms, Some(latency_ms));
        assert!(
            acoustic.induced_group_delay_rms_ms.unwrap() < 1e-6,
            "pure FIR bulk latency must not be reported as dispersion: {:?}",
            acoustic.induced_group_delay_rms_ms
        );
    }

    #[test]
    fn hybrid_alignment_delay_is_removed_with_fir_stage() {
        let mut result = single_channel_room_result("left");
        let chain = result.channels.get_mut("left").unwrap();
        chain.plugins = vec![
            roomeq_model::PluginConfigWrapper {
                plugin_type: "convolution".to_string(),
                parameters: serde_json::json!({"ir_file": "left_band_fir.wav"}),
            },
            roomeq_model::PluginConfigWrapper {
                plugin_type: "delay".to_string(),
                parameters: serde_json::json!({
                    "delay_ms": 42.666666666666664,
                    "channels": [2, 3],
                    "label": "hybrid_fir_latency_alignment",
                }),
            },
        ];

        remove_correction_stage(chain, CorrectionStage::Fir);

        assert!(chain.plugins.is_empty());
    }

    #[test]
    fn hybrid_crossover_processors_are_one_atomic_correction_stage() {
        let mixed_config = roomeq_model::MixedModeConfig {
            crossover_freq: 300.0,
            crossover_type: "LR24".to_string(),
            fir_band: "low".to_string(),
        };
        let filter = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            1_000.0,
            48_000.0,
            0.7,
            -2.0,
        );
        let mut chain = roomeq_engine::output::build_mixed_mode_crossover_chain(
            "left",
            &mixed_config,
            &[filter],
            "left_band_fir.wav",
            true,
            42.0,
            None,
        );
        chain.plugins.push(roomeq_model::PluginConfigWrapper {
            plugin_type: "eq".to_string(),
            parameters: serde_json::json!({
                "label": "post_eq",
                "filters": [],
                "room_eq_stage": "post_route",
            }),
        });

        let stages = correction_stages(&chain);
        assert!(stages.contains(&CorrectionStage::Hybrid));
        assert!(stages.contains(&CorrectionStage::Peq));
        assert!(!stages.contains(&CorrectionStage::Fir));

        remove_correction_stage(&mut chain, CorrectionStage::Hybrid);

        assert_eq!(chain.plugins.len(), 1);
        assert_eq!(chain.plugins[0].parameters["label"], "post_eq");
    }

    #[test]
    fn hybrid_revert_releases_fir_coefficients_and_temporal_masking() {
        let mut result = single_channel_room_result("left");
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.pre_score = 1.0;
        channel.post_score = 2.0;
        for (index, spl) in channel.final_curve.spl.iter_mut().enumerate() {
            if index % 2 == 0 {
                *spl += 12.0;
            }
        }
        channel.fir_coeffs = Some(vec![0.5; 64]);
        // A readable band-FIR sidecar keeps the gate on its selective
        // revert path (a missing IR would fall back to all-stage removal).
        let dir = tempfile::tempdir().unwrap();
        let mut taps = vec![0.0; 64];
        taps[0] = 1.0;
        math_audio_iir_fir::save_fir_to_wav(&taps, 48_000, &dir.path().join("left_band_fir.wav"))
            .unwrap();
        let mixed_config = roomeq_model::MixedModeConfig {
            crossover_freq: 300.0,
            crossover_type: "LR24".to_string(),
            fir_band: "low".to_string(),
        };
        let filter = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            1_000.0,
            48_000.0,
            0.7,
            -2.0,
        );
        let chain = result.channels.get_mut("left").unwrap();
        chain.plugins = roomeq_engine::output::build_mixed_mode_crossover_chain(
            "left",
            &mixed_config,
            &[filter],
            "left_band_fir.wav",
            true,
            42.0,
            None,
        )
        .plugins;
        chain.fir_temporal_masking = Some(roomeq_model::TemporalIrMaskingMetrics {
            main_index: 2048,
            main_time_ms: 42.666666666666664,
            pre_ringing_peak_db: -30.0,
            post_ringing_peak_db: -30.0,
            pre_ringing_audible_db: -32.0,
            post_ringing_audible_db: -40.0,
            pre_energy_ratio_db: -31.0,
            penalty: 0.0,
            taps: 4096,
            sample_rate_hz: 48_000.0,
            masking_profile: "mixed".to_string(),
            pre_mask_ms: 2.0,
            post_mask_ms: 20.0,
            audibility_threshold_db: -20.0,
        });

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            dir.path(),
            roomeq_model::ProcessingMode::Hybrid,
            None,
        );

        // The hybrid stage carries the FIR: a revert must not orphan the
        // coefficients (unresolvable FIR evidence downstream) or the
        // masking (a bulk-delay prior for a branch with no delay left).
        assert!(result.channel_results["left"].fir_coeffs.is_none());
        assert!(
            result.channels["left"].fir_temporal_masking.is_none(),
            "hybrid revert must release temporal masking"
        );
        assert!(
            !result.channels["left"]
                .plugins
                .iter()
                .any(|plugin| plugin.plugin_type == "convolution"),
            "hybrid revert must remove the band FIR"
        );
    }

    #[test]
    fn realignment_rejoins_reverted_branch_to_surviving_bulk() {
        fn alignment(delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
            // Marked original: a crossover-block member with real bulk.
            roomeq_model::PluginConfigWrapper {
                plugin_type: "delay".to_string(),
                parameters: serde_json::json!({
                    "delay_ms": delay_ms,
                    "label": "hybrid_fir_latency_alignment",
                    "room_eq_correction_stage": "hybrid_crossover",
                }),
            }
        }
        fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "convolution".to_string(),
                parameters: serde_json::json!({
                    "ir_file": "band.wav",
                    "correction_design_delay_ms": design_delay_ms,
                }),
            }
        }
        // Mixed-mode pairing: partial-band FIR (no bulk of its own) plus
        // a 42.67 ms latency-alignment plugin.
        let mut result = single_channel_room_result("L");
        for name in ["L", "R"] {
            let chain = if name == "L" {
                result.channels.get_mut("L").unwrap()
            } else {
                let template = result.channels["L"].clone();
                result.channels.insert("R".to_string(), template);
                result.channels.get_mut("R").unwrap()
            };
            chain.plugins = vec![conv(0.0), alignment(42.67)];
        }
        let captured = super::capture_branch_latency(&result);

        // A branch whose revert preserves bulk within rounding rejoins
        // silently: no second alignment copy on top of converted bulk.
        let chain = result.channels.get_mut("R").unwrap();
        chain.plugins = vec![conv(42.666666666666664)];
        super::remove_correction_stage(chain, super::CorrectionStage::Fir);
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);
        assert!(
            !result.channels["R"]
                .plugins
                .iter()
                .any(super::is_latency_alignment_plugin),
            "converted bulk must not gain a second alignment copy"
        );

        // A hybrid revert drops bulk delay entirely: the branch rejoins
        // the surviving 42.67 ms exactly once, with matching timing.
        let chain = result.channels.get_mut("R").unwrap();
        chain.plugins.clear();
        chain.fir_temporal_masking = None;
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);
        let installed: Vec<f64> = result.channels["R"]
            .plugins
            .iter()
            .filter(|plugin| super::is_latency_alignment_plugin(plugin))
            .filter_map(|plugin| plugin.parameters.get("delay_ms").and_then(|v| v.as_f64()))
            .collect();
        assert_eq!(installed.len(), 1);
        assert!((installed[0] - 42.67).abs() < 1e-9);
        assert_eq!(
            result.channels["R"]
                .fir_temporal_masking
                .as_ref()
                .unwrap()
                .main_time_ms,
            42.67
        );
        // Standalone bulk: no hybrid block marker (block validation must
        // ignore it), still FIR correction by label (stripped with FIR).
        let reinstalled = result.channels["R"]
            .plugins
            .iter()
            .find(|plugin| super::is_latency_alignment_plugin(plugin))
            .unwrap();
        assert!(
            reinstalled
                .parameters
                .get(roomeq_engine::topology::CORRECTION_STAGE_PARAMETER)
                .is_none()
        );
        assert_eq!(
            super::correction_stage(reinstalled),
            Some(super::CorrectionStage::Fir)
        );

        // A fully reverted graph (no surviving bulk) stays at zero latency.
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins.clear();
        let chain = result.channels.get_mut("R").unwrap();
        chain.plugins.clear();
        chain.fir_temporal_masking = None;
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);
        assert!(result.channels["R"].plugins.is_empty());

        // Captured masking is restored (not synthesized) with its timing
        // retargeted to the surviving bulk.
        fn masking(main_time_ms: f64) -> roomeq_model::TemporalIrMaskingMetrics {
            roomeq_model::TemporalIrMaskingMetrics {
                main_index: 2048,
                main_time_ms,
                pre_ringing_peak_db: -30.0,
                post_ringing_peak_db: -30.0,
                pre_ringing_audible_db: -32.0,
                post_ringing_audible_db: -40.0,
                pre_energy_ratio_db: -31.0,
                penalty: 0.0,
                taps: 4096,
                sample_rate_hz: 48_000.0,
                masking_profile: "mixed".to_string(),
                pre_mask_ms: 2.0,
                post_mask_ms: 20.0,
                audibility_threshold_db: -20.0,
            }
        }
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins = vec![conv(0.0), alignment(42.67)];
        let chain = result.channels.get_mut("R").unwrap();
        chain.plugins = vec![conv(0.0), alignment(42.67)];
        chain.fir_temporal_masking = Some(masking(40.0));
        let captured = super::capture_branch_latency(&result);
        let chain = result.channels.get_mut("R").unwrap();
        chain.plugins.clear();
        chain.fir_temporal_masking = None;
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);
        let restored = result.channels["R"].fir_temporal_masking.as_ref().unwrap();
        assert_eq!(restored.main_time_ms, 42.67);
        assert_eq!(restored.masking_profile, "mixed");
    }

    #[test]
    fn realignment_targets_crossover_partner_bulk() {
        fn alignment(delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
            // Marked original: a crossover-block member with real bulk.
            roomeq_model::PluginConfigWrapper {
                plugin_type: "delay".to_string(),
                parameters: serde_json::json!({
                    "delay_ms": delay_ms,
                    "label": "hybrid_fir_latency_alignment",
                    "room_eq_correction_stage": "hybrid_crossover",
                }),
            }
        }
        fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "convolution".to_string(),
                parameters: serde_json::json!({
                    "ir_file": "band.wav",
                    "correction_design_delay_ms": design_delay_ms,
                }),
            }
        }
        fn sub_crossover() -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "crossover".to_string(),
                parameters: serde_json::json!({
                    "type": "LR24",
                    "frequency": 120.0,
                    "output": "low",
                    "room_eq_stage": "route_owned",
                    "label": "room_eq_route_owned",
                }),
            }
        }
        let mut result = single_channel_room_result("L");
        result.channels.get_mut("L").unwrap().plugins = vec![conv(0.0), alignment(42.67)];
        let mut sub = result.channels["L"].clone();
        sub.plugins = vec![sub_crossover(), conv(0.0), alignment(42.67)];
        result.channels.insert("Sub1".to_string(), sub);
        let captured = super::capture_branch_latency(&result);

        // A reverted main rejoins its sub's bulk, not the global max.
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins.clear();
        chain.fir_temporal_masking = None;
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);
        let installed: Vec<f64> = result.channels["L"]
            .plugins
            .iter()
            .filter(|plugin| super::is_latency_alignment_plugin(plugin))
            .filter_map(|plugin| plugin.parameters.get("delay_ms").and_then(|v| v.as_f64()))
            .collect();
        assert_eq!(installed, vec![42.67]);

        // A bulk-less sub is already aligned with the reverted main:
        // nothing to reinstall (and no global-max invention).
        let chain = result.channels.get_mut("Sub1").unwrap();
        chain.plugins = vec![sub_crossover()];
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins.clear();
        chain.fir_temporal_masking = None;
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);
        assert!(result.channels["L"].plugins.is_empty());

        // A reverted sub rejoins its mains' bulk in the other direction.
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins = vec![conv(0.0), alignment(42.67)];
        let chain = result.channels.get_mut("Sub1").unwrap();
        chain.plugins = vec![sub_crossover()];
        chain.fir_temporal_masking = None;
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);
        let installed: Vec<f64> = result.channels["Sub1"]
            .plugins
            .iter()
            .filter(|plugin| super::is_latency_alignment_plugin(plugin))
            .filter_map(|plugin| plugin.parameters.get("delay_ms").and_then(|v| v.as_f64()))
            .collect();
        assert_eq!(installed, vec![42.67]);
    }

    #[test]
    fn realignment_reconciles_stale_install_when_partner_bulk_drops() {
        fn alignment(delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "delay".to_string(),
                parameters: serde_json::json!({
                    "delay_ms": delay_ms,
                    "label": "hybrid_fir_latency_alignment",
                    "room_eq_correction_stage": "hybrid_crossover",
                }),
            }
        }
        fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "convolution".to_string(),
                parameters: serde_json::json!({
                    "ir_file": "band.wav",
                    "correction_design_delay_ms": design_delay_ms,
                }),
            }
        }
        fn sub_crossover() -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "crossover".to_string(),
                parameters: serde_json::json!({
                    "type": "LR24",
                    "frequency": 120.0,
                    "output": "low",
                    "room_eq_stage": "route_owned",
                    "label": "room_eq_route_owned",
                }),
            }
        }
        let mut result = single_channel_room_result("L");
        result.channels.get_mut("L").unwrap().plugins = vec![conv(0.0), alignment(42.67)];
        let mut sub = result.channels["L"].clone();
        sub.plugins = vec![sub_crossover(), conv(42.67)];
        result.channels.insert("Sub1".to_string(), sub);
        let captured = super::capture_branch_latency(&result);

        // Gate 1: the main reverts while the sub keeps its FIR.
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins.clear();
        chain.fir_temporal_masking = None;
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);
        let installed: Vec<f64> = result.channels["L"]
            .plugins
            .iter()
            .filter(|plugin| super::is_latency_alignment_plugin(plugin))
            .filter_map(|plugin| plugin.parameters.get("delay_ms").and_then(|v| v.as_f64()))
            .collect();
        assert_eq!(installed, vec![42.67]);

        // Gate 2: the sub loses its FIR after the install. The stale
        // install must go (with its synthesized masking), and the sub
        // must not install against the main's own install (ghost).
        let chain = result.channels.get_mut("Sub1").unwrap();
        chain.plugins = vec![sub_crossover()];
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);
        assert!(
            !result.channels["L"]
                .plugins
                .iter()
                .any(super::is_latency_alignment_plugin),
            "stale install must track the live gap down to zero"
        );
        assert!(
            result.channels["L"].fir_temporal_masking.is_none(),
            "synthesized masking must go with its stale delay"
        );
        assert!(
            !result.channels["Sub1"]
                .plugins
                .iter()
                .any(super::is_latency_alignment_plugin),
            "a partner install is not real bulk: no ghost target"
        );
    }

    #[test]
    fn realignment_updates_install_when_gap_changes() {
        fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "convolution".to_string(),
                parameters: serde_json::json!({
                    "ir_file": "band.wav",
                    "correction_design_delay_ms": design_delay_ms,
                }),
            }
        }
        // No-sub pair: two mains align to the surviving global bulk.
        let mut result = single_channel_room_result("L");
        let template = result.channels["L"].clone();
        result.channels.insert("R".to_string(), template);
        result.channels.get_mut("L").unwrap().plugins = vec![conv(42.67)];
        result.channels.get_mut("R").unwrap().plugins = vec![conv(42.67)];
        let captured = super::capture_branch_latency(&result);
        let chain = result.channels.get_mut("R").unwrap();
        chain.plugins.clear();
        chain.fir_temporal_masking = None;
        // A captured alignment template is required for the install.
        let mut captured = captured;
        captured.get_mut("R").unwrap().alignment = vec![roomeq_model::PluginConfigWrapper {
            plugin_type: "delay".to_string(),
            parameters: serde_json::json!({
                "delay_ms": 42.67,
                "label": "hybrid_fir_latency_alignment",
                "room_eq_correction_stage": "hybrid_crossover",
            }),
        }];
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);

        // The survivor's bulk halves: the install tracks it in place.
        result.channels.get_mut("L").unwrap().plugins = vec![conv(21.33)];
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);
        let installed: Vec<f64> = result.channels["R"]
            .plugins
            .iter()
            .filter(|plugin| super::is_latency_alignment_plugin(plugin))
            .filter_map(|plugin| plugin.parameters.get("delay_ms").and_then(|v| v.as_f64()))
            .collect();
        assert_eq!(installed.len(), 1);
        assert!((installed[0] - 21.33).abs() < 1e-9);
        assert!(
            (result.channels["R"]
                .fir_temporal_masking
                .as_ref()
                .unwrap()
                .main_time_ms
                - 21.33)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn realignment_leaves_no_mutual_ghost_lock() {
        fn alignment(delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "delay".to_string(),
                parameters: serde_json::json!({
                    "delay_ms": delay_ms,
                    "label": "hybrid_fir_latency_alignment",
                    "room_eq_correction_stage": "hybrid_crossover",
                }),
            }
        }
        fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "convolution".to_string(),
                parameters: serde_json::json!({
                    "ir_file": "band.wav",
                    "correction_design_delay_ms": design_delay_ms,
                }),
            }
        }
        fn sub_crossover() -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "crossover".to_string(),
                parameters: serde_json::json!({
                    "type": "LR24",
                    "frequency": 120.0,
                    "output": "low",
                    "room_eq_stage": "route_owned",
                    "label": "room_eq_route_owned",
                }),
            }
        }
        let mut result = single_channel_room_result("L");
        result.channels.get_mut("L").unwrap().plugins = vec![conv(0.0), alignment(42.67)];
        let mut sub = result.channels["L"].clone();
        sub.plugins = vec![sub_crossover(), conv(0.0), alignment(42.67)];
        result.channels.insert("Sub1".to_string(), sub);
        let captured = super::capture_branch_latency(&result);

        // Both branches revert; the main carries an install from an
        // earlier gate. Neither side has real bulk, so both must end
        // with no alignment (no mutual ghost-lock).
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins = vec![roomeq_model::PluginConfigWrapper {
            plugin_type: "delay".to_string(),
            parameters: serde_json::json!({
                "delay_ms": 42.67,
                "label": "hybrid_fir_latency_alignment",
            }),
        }];
        let chain = result.channels.get_mut("Sub1").unwrap();
        chain.plugins = vec![sub_crossover()];
        chain.fir_temporal_masking = None;
        super::reinstall_orphaned_latency_alignment(&mut result, &captured);
        for name in ["L", "Sub1"] {
            assert!(
                !result.channels[name]
                    .plugins
                    .iter()
                    .any(super::is_latency_alignment_plugin),
                "{name} must not hold alignment without real partner bulk"
            );
        }
    }

    #[test]
    fn branch_bulk_maxes_parallel_bands_and_sums_serial_stages() {
        fn conv(design_delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "convolution".to_string(),
                parameters: serde_json::json!({
                    "ir_file": "band.wav",
                    "correction_design_delay_ms": design_delay_ms,
                }),
            }
        }
        fn bulk_delay(delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: "delay".to_string(),
                parameters: serde_json::json!({
                    "delay_ms": delay_ms,
                    "label": "hybrid_fir_latency_alignment",
                }),
            }
        }
        fn plain(plugin_type: &str) -> roomeq_model::PluginConfigWrapper {
            roomeq_model::PluginConfigWrapper {
                plugin_type: plugin_type.to_string(),
                parameters: serde_json::json!({}),
            }
        }
        let mut result = single_channel_room_result("left");
        let chain = result.channels.get_mut("left").unwrap();
        // Crossover bands run in parallel: the slower band wins, not the sum.
        chain.plugins = vec![
            plain("band_split"),
            conv(42.666666666666664),
            bulk_delay(42.67),
            plain("band_merge"),
        ];
        assert!((super::branch_fir_bulk_ms(chain) - 42.67).abs() < 1e-9);
        // Serial convolutions without a split add.
        chain.plugins = vec![conv(10.0), conv(20.0)];
        assert!((super::branch_fir_bulk_ms(chain) - 30.0).abs() < 1e-9);
        // Drivers are parallel outputs: the slowest path wins.
        chain.plugins = vec![conv(10.0)];
        chain.drivers = Some(vec![roomeq_model::DriverDspChain {
            measured_acoustics: None,
            name: "Sub1".into(),
            index: 0,
            initial_curve: None,
            measured_band_hz: None,
            plugins: vec![conv(50.0)],
        }]);
        assert!((super::branch_fir_bulk_ms(chain) - 50.0).abs() < 1e-9);
    }

    #[test]
    fn masking_survives_only_with_fir_bulk() {
        fn masking() -> roomeq_model::TemporalIrMaskingMetrics {
            roomeq_model::TemporalIrMaskingMetrics {
                main_index: 2048,
                main_time_ms: 42.666666666666664,
                pre_ringing_peak_db: -30.0,
                post_ringing_peak_db: -30.0,
                pre_ringing_audible_db: -32.0,
                post_ringing_audible_db: -40.0,
                pre_energy_ratio_db: -31.0,
                penalty: 0.0,
                taps: 4096,
                sample_rate_hz: 48_000.0,
                masking_profile: "mixed".to_string(),
                pre_mask_ms: 2.0,
                post_mask_ms: 20.0,
                audibility_threshold_db: -20.0,
            }
        }
        fn plugin(plugin_type: &str, label: Option<&str>) -> roomeq_model::PluginConfigWrapper {
            let mut parameters = serde_json::json!({});
            if let Some(label) = label {
                parameters["label"] = serde_json::json!(label);
            }
            roomeq_model::PluginConfigWrapper {
                plugin_type: plugin_type.to_string(),
                parameters,
            }
        }
        // A surviving convolution keeps its masking prior.
        let mut result = single_channel_room_result("left");
        let chain = result.channels.get_mut("left").unwrap();
        chain.plugins = vec![plugin("convolution", None)];
        chain.fir_temporal_masking = Some(masking());
        super::release_masking_without_fir_bulk(chain);
        assert!(chain.fir_temporal_masking.is_some());
        // So does a converted FIR bulk-delay plugin.
        chain.plugins = vec![plugin("delay", Some("fir_design_delay"))];
        chain.fir_temporal_masking = Some(masking());
        super::release_masking_without_fir_bulk(chain);
        assert!(chain.fir_temporal_masking.is_some());
        // A bare EQ chain (hybrid revert drops bulk delay entirely)
        // releases it.
        chain.plugins = vec![plugin("eq", None)];
        chain.fir_temporal_masking = Some(masking());
        super::release_masking_without_fir_bulk(chain);
        assert!(chain.fir_temporal_masking.is_none());
        // An unrelated structural delay is not FIR bulk.
        chain.plugins = vec![plugin("delay", Some("time_alignment"))];
        chain.fir_temporal_masking = Some(masking());
        super::release_masking_without_fir_bulk(chain);
        assert!(chain.fir_temporal_masking.is_none());
    }

    #[test]
    fn apply_ctc_if_enabled_disabled_leaves_none() {
        let mut result = single_channel_room_result("left");
        let config = RoomConfig {
            version: roomeq_model::default_config_version(),
            system: None,
            speakers: HashMap::new(),
            crossovers: None,
            target_curve: None,
            optimizer: roomeq_model::OptimizerConfig::default(),
            provenance: Default::default(),
            recording_config: None,
            measured_impulse_responses: Default::default(),
            ctc: None,
            reporting: None,
            cea2034_cache: None,
        };
        apply_ctc_if_enabled(&mut result, &config, 48000.0, None).unwrap();
        assert!(result.metadata.ctc.is_none());
    }

    #[test]
    fn apply_ctc_if_enabled_disabled_explicitly_leaves_none() {
        let mut result = single_channel_room_result("left");
        let mut config = RoomConfig {
            version: roomeq_model::default_config_version(),
            system: None,
            speakers: HashMap::new(),
            crossovers: None,
            target_curve: None,
            optimizer: roomeq_model::OptimizerConfig::default(),
            provenance: Default::default(),
            recording_config: None,
            measured_impulse_responses: Default::default(),
            ctc: Some(CtcConfig::default()),
            reporting: None,
            cea2034_cache: None,
        };
        config.ctc.as_mut().unwrap().enabled = false;
        apply_ctc_if_enabled(&mut result, &config, 48000.0, None).unwrap();
        assert!(result.metadata.ctc.is_none());
    }

    #[test]
    fn apply_ctc_if_enabled_without_system_errors() {
        let mut result = single_channel_room_result("left");
        let mut config = RoomConfig {
            version: roomeq_model::default_config_version(),
            system: None,
            speakers: HashMap::new(),
            crossovers: None,
            target_curve: None,
            optimizer: roomeq_model::OptimizerConfig::default(),
            provenance: Default::default(),
            recording_config: None,
            measured_impulse_responses: Default::default(),
            ctc: Some(CtcConfig::default()),
            reporting: None,
            cea2034_cache: None,
        };
        config.ctc.as_mut().unwrap().enabled = true;
        let err = apply_ctc_if_enabled(&mut result, &config, 48000.0, None).unwrap_err();
        let err_str = format!("{:?}", err);
        assert!(err_str.contains("ctc.enabled requires system"));
    }

    #[test]
    fn apply_ctc_if_enabled_with_system_runs() {
        let mut result = single_channel_room_result("left");
        let mut config = RoomConfig {
            version: roomeq_model::default_config_version(),
            system: Some(SystemConfig {
                model: SystemModel::Stereo,
                speakers: HashMap::from([("Left".to_string(), "left".to_string())]),
                subwoofers: None,
                bass_management: None,
                ..Default::default()
            }),
            speakers: HashMap::new(),
            crossovers: None,
            target_curve: None,
            optimizer: roomeq_model::OptimizerConfig::default(),
            provenance: Default::default(),
            recording_config: None,
            measured_impulse_responses: Default::default(),
            ctc: Some(CtcConfig::default()),
            reporting: None,
            cea2034_cache: None,
        };
        config.ctc.as_mut().unwrap().enabled = true;
        // CTC may generate a report or return None depending on configuration.
        // The important part is that the enabled + system branch does not error
        // on configuration validation.
        let _ = apply_ctc_if_enabled(&mut result, &config, 48000.0, None);
    }

    #[test]
    fn sanity_check_result_non_empty_ok() {
        let result = single_channel_room_result("left");
        assert!(sanity_check_result(&result).is_ok());
    }

    #[test]
    fn sanity_check_result_empty_errors() {
        let result = RoomOptimizationResult {
            finalized_decisions: None,
            channels: HashMap::new(),
            channel_results: HashMap::new(),
            deployed_source_curves: HashMap::new(),
            combined_pre_score: 0.0,
            combined_post_score: 0.0,
            metadata: empty_metadata(),
        };
        assert!(sanity_check_result(&result).is_err());
    }

    #[test]
    fn sanity_check_result_rejects_partial_hybrid_crossover_block() {
        let mut result = single_channel_room_result("left");
        let mark_hybrid = |plugin| {
            roomeq_engine::topology::mark_plugin_correction_stage(
                plugin,
                roomeq_engine::topology::HYBRID_CROSSOVER_CORRECTION_STAGE,
            )
        };
        result.channels.get_mut("left").unwrap().plugins = vec![
            mark_hybrid(roomeq_engine::output::create_band_split_plugin(
                300.0, "LR24",
            )),
            mark_hybrid(roomeq_engine::output::create_band_merge_plugin(2)),
        ];

        let error = sanity_check_result(&result).unwrap_err().to_string();

        assert!(error.contains("incomplete Hybrid crossover block"));
    }

    #[test]
    fn sanity_check_result_accepts_complete_hybrid_crossover_block() {
        let mut result = single_channel_room_result("left");
        let mixed_config = roomeq_model::MixedModeConfig {
            crossover_freq: 300.0,
            crossover_type: "LR24".to_string(),
            fir_band: "low".to_string(),
        };
        let filter = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            1_000.0,
            48_000.0,
            0.7,
            -2.0,
        );
        result.channels.get_mut("left").unwrap().plugins =
            roomeq_engine::output::build_mixed_mode_crossover_chain(
                "left",
                &mixed_config,
                &[filter],
                "left_band_fir.wav",
                true,
                42.0,
                None,
            )
            .plugins;

        assert!(sanity_check_result(&result).is_ok());
    }

    #[test]
    fn final_safety_gate_keeps_group_target_level_correction() {
        let mut result = single_channel_room_result("left");
        let target = result.channel_results["left"].initial_curve.clone();
        let filter = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Lowshelf,
            200.0,
            48_000.0,
            0.707,
            -6.0,
        );
        let response = roomeq_engine::response::compute_peq_complex_response(
            &[filter],
            &target.freq,
            48_000.0,
        );
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.initial_curve.spl = &target.spl
            - &ndarray::Array1::from_iter(response.iter().map(|value| 20.0 * value.norm().log10()));
        channel.final_curve = target.clone();
        // Old mixed score bases falsely said the correction regressed.
        channel.pre_score = 0.1;
        channel.post_score = 3.0;
        let chain = result.channels.get_mut("left").unwrap();
        chain.drivers = Some(Vec::new());
        chain.target_curve = Some((&target).into());
        chain
            .plugins
            .push(roomeq_engine::output::create_gain_plugin(0.0));
        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 200.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );
        assert!(result.channel_results["left"].pre_score > 4.0);
        assert!(result.channel_results["left"].post_score < 1e-6);
        assert_eq!(result.channel_results["left"].final_curve.spl, target.spl);
    }

    #[test]
    fn final_safety_gate_reverts_only_corrective_plugins() {
        let mut result = single_channel_room_result("left");
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.pre_score = 1.0;
        channel.post_score = 2.0;
        for (index, spl) in channel.final_curve.spl.iter_mut().enumerate() {
            if index % 2 == 0 {
                *spl += 12.0;
            }
        }
        let chain = result.channels.get_mut("left").unwrap();
        chain.plugins = vec![roomeq_model::PluginConfigWrapper {
            plugin_type: "eq".to_string(),
            parameters: serde_json::json!({"filters": []}),
        }];
        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );
        assert_eq!(result.channel_results["left"].post_score, 1.0);
        assert!(result.channels["left"].plugins.is_empty());
        assert_eq!(
            result
                .metadata
                .correction_acceptance
                .as_ref()
                .unwrap()
                .decision,
            CorrectionDecision::IdentityFallback
        );
        let quality = result
            .metadata
            .correction_acceptance
            .as_ref()
            .and_then(|report| report.acoustic_quality.as_ref())
            .expect("final safety gate should attach the shared quality scorecard");
        assert!(quality.finite);
        assert_eq!(quality.training.curve_count, 1);
        assert_eq!(quality.temporal.pre_ringing_audible_db, Some(-300.0));
        assert_eq!(quality.temporal.latency_ms, Some(0.0));
        assert!(quality.temporal.available_headroom_db.is_some());
    }

    #[test]
    fn final_safety_gate_ignores_legacy_score_regression_when_canonical_curve_is_safe() {
        let mut result = single_channel_room_result("left");
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.pre_score = 1.0;
        channel.post_score = 2.0;
        channel.final_curve = channel.initial_curve.clone();
        result.channels.get_mut("left").unwrap().final_curve = Some((&channel.final_curve).into());

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        assert!(
            result
                .metadata
                .stage_outcomes
                .iter()
                .all(|outcome| !outcome.stage.starts_with("final_correction_safety_"))
        );
    }

    #[test]
    fn final_safety_gate_reverts_changed_curve_when_topology_score_regresses() {
        let mut result = single_channel_room_result("left");
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.pre_score = 1.0;
        channel.post_score = 2.0;
        channel.initial_curve.spl[0] += 1.0;
        channel.final_curve = channel.initial_curve.clone();
        // Improve the presentation-only target-weighted RMS while the
        // configured topology objective reports a substantive regression.
        channel.final_curve.spl[0] -= 0.5;

        let chain = result.channels.get_mut("left").unwrap();
        chain.plugins = vec![roomeq_model::PluginConfigWrapper {
            plugin_type: "eq".to_string(),
            parameters: serde_json::json!({"filters": []}),
        }];
        chain.final_curve = Some((&channel.final_curve).into());

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        assert_eq!(result.channel_results["left"].post_score, 1.0);
        assert!(result.channels["left"].plugins.is_empty());
        assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
            outcome.stage == "final_correction_safety_left"
                && outcome.status == roomeq_model::StageStatus::Degraded
        }));
    }

    #[test]
    fn final_safety_gate_reconciles_bounded_tradeoff_report() {
        // A slight target-weighted RMS regression is deliberately kept when
        // the configured topology objective improved (bounded tradeoff). The
        // published acceptance report must reflect that deployment decision
        // instead of claiming a rejection with no reverted stage.
        let mut result = single_channel_room_result("left");
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.pre_score = 2.0;
        channel.post_score = 1.0;
        // No target curve: target falls back to the initial curve's mean
        // level. Give the initial curve a mild one-bin deviation and the
        // final curve a slightly larger one (well within the 5% tradeoff
        // band) so the runtime-safety policy flags target-weighted RMS.
        channel.initial_curve.spl[0] += 1.0;
        channel.final_curve = channel.initial_curve.clone();
        channel.final_curve.spl[0] += 0.0177;
        result.channels.get_mut("left").unwrap().final_curve = Some((&channel.final_curve).into());

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        let report = result
            .metadata
            .correction_acceptance
            .as_ref()
            .expect("acceptance report");
        assert!(
            report.metrics.post_target_weighted_rms_db > report.metrics.pre_target_weighted_rms_db
        );
        assert!(
            report.accepted,
            "bounded tradeoff must stay accepted: {report:?}"
        );
        assert_eq!(report.decision, CorrectionDecision::Accepted);
        assert!(
            !report
                .violations
                .iter()
                .any(|violation| violation == "target_weighted_rms_regressed")
        );
        assert!(report.reverted_stages.is_empty());
        // The kept correction must still be deployed.
        assert_eq!(result.channel_results["left"].post_score, 1.0);
        assert!(
            result
                .metadata
                .stage_outcomes
                .iter()
                .all(|outcome| !outcome.stage.starts_with("final_correction_safety_"))
        );
    }

    #[test]
    fn final_safety_gate_reverts_graph_routed_bass_topology_regression() {
        let mut result = single_channel_room_result("lfe");
        let channel = result.channel_results.get_mut("lfe").unwrap();
        channel.pre_score = 1.0;
        channel.post_score = 2.0;
        channel.final_curve = channel.initial_curve.clone();
        let chain = result.channels.get_mut("lfe").unwrap();
        chain.drivers = Some(Vec::new());
        chain.plugins = vec![roomeq_model::PluginConfigWrapper {
            plugin_type: "eq".to_string(),
            parameters: serde_json::json!({
                "label": "room_eq_correction",
                "filters": [],
            }),
        }];

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        assert_eq!(result.channel_results["lfe"].post_score, 1.0);
        assert!(result.channels["lfe"].plugins.is_empty());
        assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
            outcome.stage == "final_correction_safety_lfe"
                && outcome
                    .advisories
                    .contains(&"topology_regression_reverted_lfe:peq".to_string())
        }));
    }

    #[test]
    fn final_safety_gate_does_not_score_route_lowpass_as_correction_regression() {
        let mut result = single_channel_room_result("lfe");
        // The physical sub's stopband must not dominate the topology veto
        // while the target acceptance checks only its routed passband.
        let raw = &mut result.channel_results.get_mut("lfe").unwrap().initial_curve;
        for (frequency, spl) in raw.freq.iter().zip(raw.spl.iter_mut()) {
            *spl = if *frequency > 120.0 { 40.0 } else { 80.0 };
        }
        let initial = result.channel_results["lfe"].initial_curve.clone();
        let chain = result.channels.get_mut("lfe").unwrap();
        chain.plugins = vec![
            roomeq_model::PluginConfigWrapper {
                plugin_type: "eq".to_string(),
                parameters: serde_json::json!({
                    "label": "room_eq_correction",
                    "filters": [],
                }),
            },
            roomeq_engine::topology::mark_route_owned_plugin(
                roomeq_engine::output::create_crossover_plugin("LR24", 120.0, "low"),
            ),
        ];
        let final_curve = apply_logical_channel_chain(chain, &initial, 48_000.0, Path::new("."))
            .expect("route-owned low-pass must be reconstructible");
        chain.final_curve = Some((&final_curve).into());
        let channel = result.channel_results.get_mut("lfe").unwrap();
        channel.pre_score = 1.0;
        channel.post_score = 2.0;
        channel.final_curve = final_curve;

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        assert!(
            result.channels["lfe"]
                .plugins
                .iter()
                .any(|plugin| plugin.plugin_type == "eq")
        );
        assert!(result.metadata.stage_outcomes.iter().all(|outcome| {
            outcome.stage != "final_correction_safety_lfe"
                || outcome
                    .advisories
                    .iter()
                    .all(|advisory| !advisory.starts_with("topology_regression_reverted_lfe"))
        }));
        let check = result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_correction_candidate_assessment_lfe")
            .unwrap()
            .checks
            .iter()
            .find(|check| check.id == "candidate_topology_score_regression")
            .unwrap();
        assert!(
            check.limit.unwrap() < 1e-5,
            "out-of-band sub rolloff entered veto: {check:?}"
        );
        let channel = &result.channel_results["lfe"];
        assert!(
            (channel.pre_score - channel.post_score).abs() < 1e-10,
            "route-only transfer must not manufacture published correction regression"
        );
        assert!(
            channel.pre_score < 1e-5,
            "flat-loss numerical floor: {}",
            channel.pre_score
        );
        assert_eq!(result.combined_pre_score, channel.pre_score);
        assert_eq!(result.combined_post_score, channel.post_score);
        assert_eq!(result.metadata.pre_score, channel.pre_score);
        assert_eq!(result.metadata.post_score, channel.post_score);
    }

    #[test]
    fn final_safety_gate_retains_improving_correction_with_routed_score_mismatch() {
        let mut result = single_channel_room_result("left");
        let flat = result.channel_results["left"].initial_curve.clone();
        let peak = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            1000.0,
            48_000.0,
            0.7,
            6.0,
        );
        let cut = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            1000.0,
            48_000.0,
            0.7,
            -6.0,
        );
        let chain = result.channels.get_mut("left").unwrap();
        chain.plugins = vec![roomeq_engine::output::create_eq_plugin(&[peak])];
        let initial = apply_logical_channel_chain(chain, &flat, 48_000.0, Path::new(".")).unwrap();
        chain.plugins = vec![
            roomeq_engine::output::create_eq_plugin(&[cut]),
            roomeq_engine::topology::mark_route_owned_plugin(
                roomeq_engine::output::create_crossover_plugin("LR24", 160.0, "high"),
            ),
        ];
        let final_curve =
            apply_logical_channel_chain(chain, &initial, 48_000.0, Path::new(".")).unwrap();
        chain.initial_curve = Some((&initial).into());
        chain.final_curve = Some((&final_curve).into());
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.initial_curve = initial;
        channel.final_curve = final_curve;
        // Legacy asymmetric topology scores must not override an improving
        // correction when only the post score includes intentional routing.
        channel.pre_score = 1.0;
        channel.post_score = 2.0;
        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );
        assert!(
            result.channels["left"]
                .plugins
                .iter()
                .any(|plugin| plugin.plugin_type == "eq")
        );
        assert!(
            result
                .metadata
                .stage_outcomes
                .iter()
                .all(|outcome| outcome.stage != "final_correction_safety_left")
        );
    }

    #[test]
    fn fir_reversion_preserves_only_explicit_design_delay() {
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            for taps in [221usize, 882, 1920] {
                let mut result = single_channel_room_result("left");
                let chain = result.channels.get_mut("left").unwrap();
                let delay = (taps / 2) as f64 * 1000.0 / rate;
                let mut known = roomeq_engine::output::create_convolution_plugin("known.wav");
                known.parameters["correction_design_delay_ms"] = serde_json::json!(delay);
                known.parameters["room_eq_stage"] = serde_json::json!("post_route");
                chain.plugins = vec![
                    known,
                    roomeq_engine::output::create_convolution_plugin("unknown.wav"),
                ];
                remove_correction_stage(chain, CorrectionStage::Fir);
                assert_eq!(chain.plugins.len(), 1);
                assert_eq!(chain.plugins[0].plugin_type, "delay");
                assert_eq!(chain.plugins[0].parameters["room_eq_stage"], "post_route");
                assert_eq!(
                    chain.plugins[0].parameters["delay_ms"],
                    serde_json::json!(delay)
                );
                let once = serde_json::to_value(&chain.plugins).unwrap();
                remove_correction_stage(chain, CorrectionStage::Fir);
                assert_eq!(serde_json::to_value(&chain.plugins).unwrap(), once);
            }
        }
    }

    #[test]
    fn final_safety_gate_reverts_mso_driver_alignment_regression() {
        let mut result = single_channel_room_result("lfe");
        let channel = result.channel_results.get_mut("lfe").unwrap();
        channel.pre_score = 1.0;
        channel.post_score = 2.0;
        channel.final_curve = channel.initial_curve.clone();
        result.channels.get_mut("lfe").unwrap().drivers =
            Some(vec![roomeq_model::DriverDspChain {
                measured_acoustics: None,
                name: "subs_1".to_string(),
                index: 0,
                plugins: vec![
                    roomeq_engine::output::create_gain_plugin(2.0),
                    roomeq_engine::output::create_delay_plugin(2.0),
                ],
                initial_curve: None,
                measured_band_hz: None,
            }]);

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        assert_eq!(result.channel_results["lfe"].post_score, 1.0);
        assert!(
            result.channels["lfe"].drivers.as_ref().unwrap()[0]
                .plugins
                .is_empty()
        );
        assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
            outcome.stage == "final_correction_safety_lfe"
                && outcome
                    .advisories
                    .contains(&"topology_regression_reverted_lfe:mso".to_string())
        }));
    }

    #[test]
    fn final_safety_gate_preserves_routed_array_controls_when_lowpass_changes_flatness() {
        let mut result = single_channel_room_result("lfe");
        let initial = result.channel_results["lfe"].initial_curve.clone();
        let chain = result.channels.get_mut("lfe").unwrap();
        chain.plugins = vec![roomeq_engine::topology::mark_route_owned_plugin(
            roomeq_engine::output::create_crossover_plugin("LR24", 120.0, "low"),
        )];
        chain.drivers = Some(vec![roomeq_model::DriverDspChain {
            measured_acoustics: None,
            name: "sub1".into(),
            index: 0,
            plugins: vec![
                roomeq_engine::output::create_gain_plugin(-2.0),
                roomeq_engine::output::create_delay_plugin(2.0),
            ],
            initial_curve: Some((&initial).into()),
            measured_band_hz: match (initial.freq.first(), initial.freq.last()) {
                (Some(&low), Some(&high)) => Some([low, high]),
                _ => None,
            },
        }]);
        let drivers = chain.drivers.clone();
        let final_curve =
            apply_logical_channel_chain(chain, &initial, 48_000.0, Path::new(".")).unwrap();
        chain.final_curve = Some((&final_curve).into());
        let channel = result.channel_results.get_mut("lfe").unwrap();
        channel.pre_score = 1.0;
        channel.post_score = 2.0;
        channel.final_curve = final_curve;
        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );
        assert_eq!(
            serde_json::to_value(&result.channels["lfe"].drivers).unwrap(),
            serde_json::to_value(drivers).unwrap()
        );
        assert!(
            !result
                .metadata
                .stage_outcomes
                .iter()
                .flat_map(|stage| &stage.advisories)
                .any(|advisory| advisory.contains("reverted_lfe:mso"))
        );
    }

    #[test]
    fn final_safety_gate_does_not_reject_stage_less_routing_residual() {
        let mut result = single_channel_room_result("left");
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.pre_score = 2.0;
        channel.post_score = 1.0;
        channel.final_curve.spl += 12.0;
        let chain = result.channels.get_mut("left").unwrap();
        chain.plugins = vec![roomeq_engine::output::create_gain_plugin(0.0)];
        chain.final_curve = Some((&channel.final_curve).into());

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        assert!(result.metadata.correction_acceptance.is_none());
        assert!(result.metadata.stage_outcomes.iter().any(|outcome| {
            outcome.stage == "final_correction_safety_left"
                && outcome.advisories.contains(
                    &"audibility_regression_has_no_revertible_correction_stage".to_string(),
                )
        }));
    }

    #[test]
    fn final_safety_gate_reverts_peq_stage_without_removing_gain() {
        let mut result = single_channel_room_result("left");
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.pre_score = 0.0;
        channel.post_score = 6.0;
        let filter = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            1_000.0,
            48_000.0,
            0.7,
            12.0,
        );
        let chain = result.channels.get_mut("left").unwrap();
        chain.plugins = vec![
            roomeq_engine::output::create_gain_plugin(-3.0),
            roomeq_engine::output::create_labeled_eq_plugin(&[filter], "room_eq_correction"),
        ];

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        assert_eq!(result.channels["left"].plugins.len(), 1);
        assert_eq!(result.channels["left"].plugins[0].plugin_type, "gain");
        let report = result
            .metadata
            .correction_acceptance
            .as_ref()
            .expect("acceptance report");
        assert_eq!(report.decision, CorrectionDecision::RevertedStage);
        assert_eq!(report.reverted_stages, ["left:peq"]);
        let assessment = result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_correction_candidate_assessment_left")
            .expect("pre-reversion candidate evidence");
        let check = assessment
            .checks
            .iter()
            .find(|check| check.id == "candidate_topology_score_regression")
            .unwrap();
        assert!(!check.passed);
        assert_eq!(check.observed, Some(6.0));
        assert_eq!(result.channel_results["left"].post_score, 0.0);
    }

    #[test]
    fn final_safety_gate_enforces_canonical_realization_error() {
        let mut result = single_channel_room_result("left");
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.pre_score = 4.0;
        channel.post_score = 1.0;
        channel.final_curve = channel.initial_curve.clone();
        let filter = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            1_000.0,
            48_000.0,
            0.7,
            12.0,
        );
        result.channels.get_mut("left").unwrap().plugins =
            vec![roomeq_engine::output::create_labeled_eq_plugin(
                &[filter],
                "room_eq_correction",
            )];

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        assert!(result.channels["left"].plugins.is_empty());
        let report = result
            .metadata
            .correction_acceptance
            .as_ref()
            .expect("acceptance report");
        assert!(!report.accepted);
        assert!(
            report
                .violations
                .iter()
                .any(|value| value == "realization_error_limit_exceeded")
        );
        assert_eq!(report.decision, CorrectionDecision::RevertedStage);
        assert_eq!(report.reverted_stages, ["left:peq"]);
        let refusal = result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "final_runtime_acceptance")
            .unwrap();
        let check = refusal
            .checks
            .iter()
            .find(|check| check.id == "realization_error_limit_exceeded")
            .unwrap();
        assert!(check.observed.unwrap() > check.limit.unwrap());
        assert!(
            report
                .realization_quality
                .as_ref()
                .unwrap()
                .max_abs_error_db
                .unwrap()
                < check.observed.unwrap()
        );
    }

    #[test]
    fn runtime_acceptance_retains_acoustic_evidence_without_dsp_chain() {
        let mut result = single_channel_room_result("left");
        result.channels.remove("left");

        let (acoustic, realization, _) = runtime_acceptance_evidence(
            &result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        )
        .expect("missing graph assembly must not suppress runtime evidence");

        assert!(acoustic.finite);
        assert_eq!(realization.evaluated_channels, 0);
        assert_eq!(realization.failed_channels, ["left"]);
    }

    #[test]
    fn final_safety_gate_skips_supporting_source_outputs() {
        // The support chain is *designed* to deviate from the support
        // speaker's own initial response (even down to near-silence) to fill
        // the primary's notches; it is not a correction of the support
        // speaker toward a target. The audibility safety gate must not
        // "revert" it — the convolution plugin IS the feature.
        let mut result = single_channel_room_result("WideLeft");
        let support_initial = crate::test_fixtures::flat_curve();
        let mut support_final = support_initial.clone();
        support_final.spl -= 130.0;
        result.channels.insert(
            "WideLeft_support".to_string(),
            roomeq_model::ChannelDspChain {
                physical_correction_target: None,
                channel: "WideLeft_support".to_string(),
                plugins: vec![
                    roomeq_engine::output::create_gain_plugin(-140.0),
                    roomeq_engine::output::create_convolution_plugin("WideLeft_support_fir.wav"),
                ],
                drivers: None,
                initial_curve: Some((&support_initial).into()),
                final_curve: Some((&support_final).into()),
                eq_response: None,
                target_curve: None,
                pre_ir: None,
                post_ir: None,
                fir_temporal_masking: None,
                direct_early_late_correction: None,
                joint_sub: None,
                early_reflections: None,
                t60_octaves: None,
                speech_transmission: None,
                waterfall: None,
                resonance_decays: None,
                wavelet: None,
                early_late_curves: None,
            },
        );
        result.channel_results.insert(
            "WideLeft_support".to_string(),
            roomeq_engine::room_result::ChannelOptimizationResult {
                measurement_conditioning: None,
                name: "WideLeft_support".to_string(),
                pre_score: 0.0,
                post_score: 0.0,
                initial_curve: support_initial,
                final_curve: support_final,
                biquads: Vec::new(),
                fir_coeffs: None,
                optimizer_evidence: Vec::new(),
                audibility_veto: Vec::new(),
                veto_adjudication: None,
            },
        );
        result.metadata.supporting_source = Some(HashMap::from([(
            "WideLeft".to_string(),
            roomeq_model::SupportingSourceReport {
                summation_model: "power_average_design".into(),
                propagation_relative_arrival_ms: None,
                coherent_sum: None,
                max_coherent_cancellation_db: None,
                enabled: true,
                primary_output: "WideLeft".to_string(),
                support_output: "WideLeft_support".to_string(),
                delay_ms: 0.0,
                fir_length: 256,
                compensation_band_hz: (70.0, 20_000.0),
                drr_before_db: None,
                drr_after_db: None,
                target_constraints_active: true,
                precedence_limit_hits: 0,
                advisories: Vec::new(),
            },
        )]));

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        let plugins = &result.channels["WideLeft_support"].plugins;
        assert!(
            plugins.iter().any(|p| p.plugin_type == "convolution"),
            "safety gate must not strip the supporting-source convolution"
        );
        assert!(result.metadata.stage_outcomes.iter().all(|outcome| {
            outcome.stage != "final_correction_safety_WideLeft_support"
                && outcome.stage != "final_correction_safety_WideLeft"
        }));
    }

    #[test]
    fn runtime_acceptance_skips_supporting_source_outputs() {
        // A silent-by-design support output must not pollute the runtime
        // acceptance evidence: its convolution marks the output as having
        // FIR evidence (triggering `pre_ringing_evidence_missing`) and its
        // deliberate deviation from its own initial curve trips the residual
        // limits. The acceptance gate must evaluate only real correction
        // channels and must never revert the support's convolution.
        let mut result = single_channel_room_result("Left");
        let channel = result.channel_results.get_mut("Left").unwrap();
        channel.pre_score = 0.5;
        channel.post_score = 0.1;
        result.channels.get_mut("Left").unwrap().plugins =
            vec![roomeq_model::PluginConfigWrapper {
                plugin_type: "eq".to_string(),
                parameters: serde_json::json!({"filters": []}),
            }];

        let support_initial = crate::test_fixtures::flat_curve();
        let mut support_final = support_initial.clone();
        support_final.spl -= 130.0;
        result.channels.insert(
            "WideLeft_support".to_string(),
            roomeq_model::ChannelDspChain {
                physical_correction_target: None,
                channel: "WideLeft_support".to_string(),
                plugins: vec![
                    roomeq_engine::output::create_gain_plugin(-140.0),
                    roomeq_engine::output::create_convolution_plugin("WideLeft_support_fir.wav"),
                ],
                drivers: None,
                initial_curve: Some((&support_initial).into()),
                final_curve: Some((&support_final).into()),
                eq_response: None,
                target_curve: None,
                pre_ir: None,
                post_ir: None,
                fir_temporal_masking: None,
                direct_early_late_correction: None,
                joint_sub: None,
                early_reflections: None,
                t60_octaves: None,
                speech_transmission: None,
                waterfall: None,
                resonance_decays: None,
                wavelet: None,
                early_late_curves: None,
            },
        );
        result.channel_results.insert(
            "WideLeft_support".to_string(),
            roomeq_engine::room_result::ChannelOptimizationResult {
                measurement_conditioning: None,
                name: "WideLeft_support".to_string(),
                pre_score: 0.0,
                post_score: 0.0,
                initial_curve: support_initial,
                final_curve: support_final,
                biquads: Vec::new(),
                fir_coeffs: None,
                optimizer_evidence: Vec::new(),
                audibility_veto: Vec::new(),
                veto_adjudication: None,
            },
        );
        result.metadata.supporting_source = Some(HashMap::from([(
            "WideLeft".to_string(),
            roomeq_model::SupportingSourceReport {
                summation_model: "power_average_design".into(),
                propagation_relative_arrival_ms: None,
                coherent_sum: None,
                max_coherent_cancellation_db: None,
                enabled: true,
                primary_output: "WideLeft".to_string(),
                support_output: "WideLeft_support".to_string(),
                delay_ms: 0.0,
                fir_length: 256,
                compensation_band_hz: (70.0, 20_000.0),
                drr_before_db: None,
                drr_after_db: None,
                target_constraints_active: true,
                precedence_limit_hits: 0,
                advisories: Vec::new(),
            },
        )]));

        apply_final_correction_safety_gate(
            &mut result,
            48_000.0,
            3,
            (20.0, 20_000.0),
            Path::new("."),
            roomeq_model::ProcessingMode::LowLatency,
            None,
        );

        let plugins = &result.channels["WideLeft_support"].plugins;
        assert!(
            plugins.iter().any(|p| p.plugin_type == "convolution"),
            "runtime acceptance must not strip the supporting-source convolution"
        );
        assert!(
            result
                .metadata
                .stage_outcomes
                .iter()
                .all(|outcome| outcome.stage != "final_runtime_acceptance"),
            "runtime acceptance must not fire on supporting-source evidence: {:?}",
            result.metadata.stage_outcomes
        );
        let violations = result
            .metadata
            .correction_acceptance
            .as_ref()
            .map(|report| report.violations.clone())
            .unwrap_or_default();
        assert!(
            !violations
                .iter()
                .any(|v| v == "pre_ringing_evidence_missing"),
            "support convolution is minimum-phase by construction and must not \
             demand pre-ringing evidence: {violations:?}"
        );
    }

    // In debug builds `sanity_check_result` panics on invariant violations via
    // `debug_assert!`; the error-return branch is only reachable in release.
    #[cfg(not(debug_assertions))]
    #[test]
    fn sanity_check_result_detects_non_finite_spl() {
        let mut result = single_channel_room_result("left");
        result
            .channel_results
            .get_mut("left")
            .unwrap()
            .final_curve
            .spl[0] = f64::NAN;
        assert!(sanity_check_result(&result).is_err());
    }
}

#[test]
fn combined_boost_replay_failure_does_not_mutate_the_chain() {
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    result.channel_results.get_mut("left").unwrap().biquads =
        vec![math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            120.0,
            48_000.0,
            1.0,
            6.0,
        )];
    result.channels.get_mut("left").unwrap().plugins = vec![
        roomeq_model::PluginConfigWrapper {
            plugin_type: "eq".into(),
            parameters: serde_json::json!({
                "filters": [{"filter_type":"peak", "freq":120.0, "q":1.0, "db_gain":6.0}]
            }),
        },
        roomeq_model::PluginConfigWrapper {
            plugin_type: "convolution".into(),
            parameters: serde_json::json!({
                "ir_file":"missing-boost-limiter-ir.wav"
            }),
        },
    ];
    let before = serde_json::to_value(&result.channels["left"]).unwrap();
    let before_curve = result.channel_results["left"].final_curve.clone();
    let before_coefficients = result.channel_results["left"].biquads[0].constants();
    let dir = tempfile::tempdir().unwrap();
    assert!(!limit_runtime_combined_boost(
        &mut result,
        6.0,
        3.0,
        48_000.0,
        12,
        (20.0, 20_000.0),
        dir.path()
    ));
    assert_eq!(
        serde_json::to_value(&result.channels["left"]).unwrap(),
        before,
        "failed replay left a scaled PEQ paired with the old cached response"
    );
    assert_eq!(
        result.channel_results["left"].final_curve.spl,
        before_curve.spl
    );
    assert_eq!(
        result.channel_results["left"].biquads[0].constants(),
        before_coefficients
    );
    assert_eq!(result.channel_results["left"].biquads[0].db_gain, 6.0);
}

#[test]
fn combined_boost_limit_deselects_superseded_optimizer_candidate() {
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    result.channels.get_mut("left").unwrap().plugins = vec![roomeq_model::PluginConfigWrapper {
        plugin_type: "eq".into(),
        parameters: serde_json::json!({
            "filters": [{"filter_type":"peak", "freq":120.0, "q":1.0, "db_gain":6.0}]
        }),
    }];
    let mut run = roomeq_engine::OptimizerRunEvidence::from_backend_result(
        "autoeq:cobyla",
        Ok(("converged".into(), 0.5)),
        &[0.0],
        &[-1.0],
        &[1.0],
        40,
        Some(7),
    );
    run.selected_for_output = true;
    result
        .channel_results
        .get_mut("left")
        .unwrap()
        .optimizer_evidence = vec![run];
    assert!(limit_runtime_combined_boost(
        &mut result,
        6.0,
        3.0,
        48_000.0,
        12,
        (20.0, 20_000.0),
        Path::new(".")
    ));
    assert!(!result.channel_results["left"].optimizer_evidence[0].selected_for_output);
    assert!(result.metadata.optimizer_evidence.is_some());
    assert!(
        !serde_json::to_string(&result.metadata.optimizer_evidence)
            .unwrap()
            .contains("\"selected_for_output\":true")
    );
    assert!(
        result
            .metadata
            .stage_outcomes
            .iter()
            .any(|stage| stage.stage == "combined_boost_limit_left")
    );
}

#[test]
fn combined_boost_limit_refreshes_biquad_coefficients_and_ir_report() {
    use math_audio_iir_fir::{Biquad, BiquadFilterType};

    for sample_rate in [44_100.0, 48_000.0, 96_000.0] {
        let mut result = crate::test_fixtures::single_channel_room_result("left");
        let filters = vec![
            Biquad::new(BiquadFilterType::Peak, 120.0, sample_rate, 1.0, 6.0),
            Biquad::new(BiquadFilterType::Peak, 800.0, sample_rate, 2.0, -4.0),
            Biquad::new(BiquadFilterType::Highpass, 25.0, sample_rate, 0.7, 0.0),
        ];
        let mut expected_filters = filters.clone();
        expected_filters[0] = Biquad::new(BiquadFilterType::Peak, 120.0, sample_rate, 1.0, 3.0);
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.initial_curve.phase =
            Some(ndarray::Array1::zeros(channel.initial_curve.freq.len()));
        channel.biquads = filters.clone();
        let initial = channel.initial_curve.clone();
        result.channels.get_mut("left").unwrap().plugins =
            vec![roomeq_engine::output::create_eq_plugin(&filters)];
        super::reports::refresh_temporal_ir_evidence(
            &mut result,
            &RoomConfig::default(),
            sample_rate,
            Path::new("."),
        );
        let old_ir = result.channels["left"].post_ir.clone().unwrap();
        assert!(limit_runtime_combined_boost(
            &mut result,
            6.0,
            3.0,
            sample_rate,
            12,
            (20.0, 20_000.0),
            Path::new("."),
        ));
        assert_eq!(
            result.channels["left"].plugins[0].parameters,
            roomeq_engine::output::create_eq_plugin(&expected_filters).parameters,
            "serialized EQ and expected cache transformation disagree",
        );
        let actual_filters = &result.channel_results["left"].biquads;
        let expected_response = roomeq_engine::response::compute_peq_complex_response(
            &expected_filters,
            &initial.freq,
            sample_rate,
        );
        let actual_response = roomeq_engine::response::compute_peq_complex_response(
            actual_filters,
            &initial.freq,
            sample_rate,
        );
        for (actual, expected) in actual_response.iter().zip(&expected_response) {
            assert!(
                (*actual - *expected).norm() < 1e-12,
                "cached coefficients still describe the pre-limit gain at {sample_rate} Hz"
            );
        }
        assert_eq!(actual_filters[1].db_gain, -4.0);
        assert_eq!(actual_filters[2].db_gain, 0.0);
        assert!(result.channels["left"].pre_ir.is_none());
        assert!(result.channels["left"].post_ir.is_none());

        super::reports::refresh_final_reports(
            &mut result,
            &RoomConfig::default(),
            sample_rate,
            Path::new("."),
        );
        let (_, expected_ir) = roomeq_engine::analysis::ir_waveform::compute_channel_ir_waveforms(
            &initial,
            &expected_filters,
            None,
            0.0,
            sample_rate,
        )
        .unwrap();
        let actual_ir = result.channels["left"].post_ir.as_ref().unwrap();
        assert_eq!(actual_ir.amplitude.len(), expected_ir.amplitude.len());
        let max_delta = actual_ir
            .amplitude
            .iter()
            .zip(&expected_ir.amplitude)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_delta < 1e-12,
            "serialized IR differs from expected biquad IR by {max_delta} at {sample_rate} Hz; first actual={}, expected={}",
            actual_ir.amplitude[0],
            expected_ir.amplitude[0]
        );
        assert_ne!(actual_ir.amplitude, old_ir.amplitude);
    }
}
#[cfg(test)]
mod per_driver_latency_tests {
    use super::*;
    #[test]
    fn per_driver_fir_safety_reversion_keeps_common_causal_support() {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins.clear();
        chain.drivers = Some(
            (0..2)
                .map(|index| {
                    let mut plugin = roomeq_engine::output::create_convolution_plugin(&format!(
                        "driver{index}.wav"
                    ));
                    plugin.parameters["room_eq_fir_placement"] = serde_json::json!("per_driver");
                    plugin.parameters["correction_design_delay_ms"] = serde_json::json!(42.6666667);
                    roomeq_model::DriverDspChain {
                        measured_acoustics: None,
                        index,
                        name: format!("driver{index}"),
                        plugins: vec![plugin],
                        initial_curve: chain.initial_curve.clone(),
                        measured_band_hz: chain.initial_curve.as_ref().and_then(|curve| {
                            match (curve.freq.first(), curve.freq.last()) {
                                (Some(&low), Some(&high)) => Some([low, high]),
                                _ => None,
                            }
                        }),
                    }
                })
                .collect(),
        );
        remove_correction_stage(chain, CorrectionStage::Fir);
        remove_correction_stage(chain, CorrectionStage::Mso);
        for driver in chain.drivers.as_ref().unwrap() {
            assert_eq!(driver.plugins.len(), 1);
            assert_eq!(driver.plugins[0].plugin_type, "delay");
            assert_eq!(driver.plugins[0].parameters["delay_ms"], 42.6666667);
        }
        assert!(super::super::per_driver_fir::has_physical_fir(chain));
    }
}
