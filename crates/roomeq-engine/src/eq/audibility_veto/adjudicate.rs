
use super::conditions::{ConditionEvaluator, VetoCondition, VetoConditionSet};
use super::helpers::acceptance_record;
use super::helpers::filter_db_response;
use super::helpers::fingerprint_f0;
use super::types::AdjudicationConfig;
use super::types::RemovedFilter;
use super::veto_adjudication::VetoAdjudication;
use math_audio_iir_fir::Biquad;
use ndarray::Array1;
use roomeq_model::{EnforcementState, FilterVetoVerdict, ReportOutcome, VetoDecision};

/// Adjudicate heuristic nominations one removal at a time against the
/// frozen full chain (Stage 1).
///
/// Nominations (`VetoDecision::Remove`) are candidates only. Starting from
/// the full set F0, each step removes the candidate with the smallest
/// loudness impact, recomputes interactions against the current chain,
/// and accepts the removal only if all three hold: the incremental impact
/// stays below the per-step quantum, the cumulative loudness distance from
/// F0 stays within cap, and no single bin moves further than the local
/// cap. The first failure stops the walk; unevaluated candidates keep
/// `Keep` with `NotEvaluated` enforcement.
///
/// Kept filters preserve original relative order; verdict `index` values
/// are pre-removal positions and never shift, so they are stable
/// identifiers for reports and rollback. In report-only mode the same
/// greedy order is walked hypothetically: accepted candidates become
/// `CandidateRemoval` (advisory) and everything is kept.
pub fn adjudicate_veto_removals(
    filters: Vec<Biquad>,
    verdicts: &mut [FilterVetoVerdict],
    freqs: &Array1<f64>,
    config: &AdjudicationConfig,
) -> VetoAdjudication {
    adjudicate_veto_removals_for_budget(filters, verdicts, freqs, config, None)
}

/// Evaluates the legacy flat background without pretending to cover unresolved conditions.
///
/// A declared budget can bind `flat-background`. Other condition identifiers
/// require explicit evidence through [`adjudicate_veto_removals_for_conditions`];
/// this adapter retains all filters when that evidence is unavailable.
pub fn adjudicate_veto_removals_for_budget(
    filters: Vec<Biquad>,
    verdicts: &mut [FilterVetoVerdict],
    freqs: &Array1<f64>,
    config: &AdjudicationConfig,
    budget: Option<&roomeq_model::PruningBudget>,
) -> VetoAdjudication {
    let ids = vec![String::from("flat-background")];
    let conditions = vec![VetoCondition {
        id: ids[0].clone(),
        background_db: Array1::zeros(freqs.len()),
        listening_phon: config.listening_phon,
    }];
    adjudicate_veto_removals_for_conditions(
        filters,
        verdicts,
        freqs,
        config,
        &VetoConditionSet {
            declared_ids: budget
                .filter(|budget| !budget.conditions.is_empty())
                .map_or(&ids, |budget| &budget.conditions),
            conditions: &conditions,
            aggregation: budget.map_or(roomeq_model::BudgetAggregation::Max, |budget| {
                budget.aggregation
            }),
        },
    )
}

/// Adjudicates cumulative removals against every declared condition and frozen F0.
///
/// Missing, duplicate, invalid, or unsupported condition evidence retains all
/// filters with an insufficient-evidence record. Each accepted removal is
/// recomputed across the complete set; report-only mode walks the same sequence
/// without applying it. This experimental magnitude proxy remains low-confidence.
pub fn adjudicate_veto_removals_for_conditions(
    filters: Vec<Biquad>,
    verdicts: &mut [FilterVetoVerdict],
    freqs: &Array1<f64>,
    config: &AdjudicationConfig,
    conditions: &VetoConditionSet<'_>,
) -> VetoAdjudication {
    let responses: Vec<Array1<f64>> = filters
        .iter()
        .map(|filter| filter_db_response(filter, freqs))
        .collect();
    let f0_composite: Array1<f64> =
        responses
            .iter()
            .fold(Array1::zeros(freqs.len()), |mut sum, response| {
                sum += response;
                sum
            });
    let f0_reference_id = super::conditions::reference_id(
        &fingerprint_f0(&f0_composite, filters.len()),
        freqs,
        &responses,
        conditions,
    );
    let no_adjudication = || VetoAdjudication {
        kept: filters.clone(),
        removed: Vec::new(),
        f0_reference_id: f0_reference_id.clone(),
        cumulative_loudness_delta_sones: 0.0,
        max_local_deviation_db: 0.0,
        enforced: false,
    };

    // Tracks which nominations received an acceptance record, so a second
    // adjudication pass over annotated verdicts cannot mistake old records
    // for unevaluated candidates.
    let mut evaluated = vec![false; filters.len()];
    // A second pass must not inherit an earlier pass's applied-removal flags.
    for verdict in verdicts.iter_mut() {
        verdict.enforced = false;
    }
    let evaluator = ConditionEvaluator::new(conditions, freqs, &f0_composite);
    let limits_valid = config.per_step_quantum_sones.is_finite()
        && config.per_step_quantum_sones >= 0.0
        && config.local_deviation_cap_db.is_finite()
        && config.local_deviation_cap_db >= 0.0
        && config
            .cumulative_cap_sones
            .is_none_or(|cap| cap.is_finite() && cap >= 0.0);
    let evaluator = match evaluator {
        Ok(evaluator) if limits_valid => evaluator,
        result => {
            let reason = result
                .err()
                .unwrap_or_else(|| String::from("invalid adjudication limits"));
            for verdict in verdicts.iter_mut() {
                verdict.acceptance = acceptance_record(
                    ReportOutcome::InsufficientEvidence,
                    EnforcementState::NotEvaluated,
                    &f0_reference_id,
                    config.listening_phon,
                    &config.model_version,
                    config.per_step_quantum_sones,
                    config.local_deviation_cap_db,
                    config.cumulative_cap_sones,
                    format!("no adjudication: {reason}"),
                );
            }
            return no_adjudication();
        }
    };

    if verdicts.len() != filters.len()
        || verdicts
            .iter()
            .enumerate()
            .any(|(index, verdict)| verdict.index != index)
    {
        // Caller contract broken: never remove on ambiguous alignment.
        for verdict in verdicts.iter_mut() {
            verdict.acceptance = acceptance_record(
                ReportOutcome::Keep,
                EnforcementState::NotEvaluated,
                &f0_reference_id,
                config.listening_phon,
                &config.model_version,
                config.per_step_quantum_sones,
                config.local_deviation_cap_db,
                config.cumulative_cap_sones,
                String::from("verdict/filter count mismatch; no adjudication"),
            );
        }
        return no_adjudication();
    }

    // Heuristic passes need no adjudication: kept, advisory.
    for (index, verdict) in verdicts.iter_mut().enumerate() {
        if verdict.decision != VetoDecision::Remove {
            verdict.acceptance = acceptance_record(
                ReportOutcome::Keep,
                EnforcementState::Advisory,
                &f0_reference_id,
                config.listening_phon,
                &config.model_version,
                config.per_step_quantum_sones,
                config.local_deviation_cap_db,
                config.cumulative_cap_sones,
                String::from("heuristic pass; nothing to adjudicate"),
            );
            evaluated[index] = true;
        }
    }

    // Working set of remaining response indices, in original order.
    let mut remaining: Vec<usize> = (0..filters.len()).collect();
    let mut removed: Vec<RemovedFilter> = Vec::new();
    let cumulative_cap = config
        .cumulative_cap_sones
        .unwrap_or(config.per_step_quantum_sones);
    let mut cumulative_loudness = 0.0;
    let mut max_local = 0.0;
    let mut stopped = false;

    while !stopped {
        // Least-impact candidate among those still present.
        let current: Vec<Array1<f64>> = remaining.iter().map(|&i| responses[i].clone()).collect();
        let current_total: Array1<f64> =
            current
                .iter()
                .fold(Array1::zeros(freqs.len()), |mut sum, response| {
                    sum += response;
                    sum
                });
        // Rank nominations by the worst incremental condition. The cumulative
        // value is always recomputed against each condition's original F0.
        let mut best: Option<(usize, f64, f64)> = None;
        for &original in &remaining {
            if verdicts[original].decision != VetoDecision::Remove {
                continue;
            }
            let candidate_response = &current_total - &responses[original];
            let Some((impact, cumulative)) =
                evaluator.differences(&current_total, &candidate_response)
            else {
                // Unknown impact cannot authorize a removal.
                evaluated[original] = true;
                verdicts[original].acceptance = acceptance_record(
                    ReportOutcome::InsufficientEvidence,
                    EnforcementState::NotEvaluated,
                    &f0_reference_id,
                    config.listening_phon,
                    &config.model_version,
                    config.per_step_quantum_sones,
                    config.local_deviation_cap_db,
                    config.cumulative_cap_sones,
                    format!(
                        "non-finite condition comparison; {}",
                        evaluator.description()
                    ),
                );
                continue;
            };
            if best.is_none_or(|(_, best_impact, _)| impact < best_impact) {
                best = Some((original, impact, cumulative));
            }
        }
        let Some((candidate, impact, candidate_cumulative_loudness)) = best else {
            break;
        };
        let removal_composite = &current_total - &responses[candidate];
        let candidate_max_local = f0_composite
            .iter()
            .zip(removal_composite.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        let rejection = if impact >= config.per_step_quantum_sones {
            Some(format!(
                "incremental impact {impact:.4} sones at/above per-step quantum {:.4}",
                config.per_step_quantum_sones
            ))
        } else if candidate_cumulative_loudness > cumulative_cap {
            Some(format!(
                "cumulative loudness {candidate_cumulative_loudness:.4} sones would exceed cap {cumulative_cap:.4}"
            ))
        } else if candidate_max_local > config.local_deviation_cap_db {
            Some(format!(
                "local deviation {candidate_max_local:.2} dB would exceed cap {:.2}",
                config.local_deviation_cap_db
            ))
        } else {
            None
        };

        evaluated[candidate] = true;
        if let Some(reason) = rejection {
            // Evaluated and rejected: keep, advisory. The walk stops here;
            // later candidates are unevaluated, never assumed safe.
            verdicts[candidate].acceptance = acceptance_record(
                ReportOutcome::Keep,
                EnforcementState::Advisory,
                &f0_reference_id,
                config.listening_phon,
                &config.model_version,
                config.per_step_quantum_sones,
                config.local_deviation_cap_db,
                config.cumulative_cap_sones,
                format!("removal rejected: {reason}; {}", evaluator.description()),
            );
            stopped = true;
            continue;
        }

        cumulative_loudness = candidate_cumulative_loudness;
        max_local = candidate_max_local;
        remaining.retain(|&i| i != candidate);
        let (outcome, enforcement, verb) = if config.enforce {
            verdicts[candidate].enforced = true;
            (
                ReportOutcome::AcceptedRemoval,
                EnforcementState::Enforced,
                "removal accepted and applied",
            )
        } else {
            (
                ReportOutcome::CandidateRemoval,
                EnforcementState::Advisory,
                "removal accepted hypothetically; report-only keeps the filter",
            )
        };
        verdicts[candidate].acceptance = acceptance_record(
            outcome,
            enforcement,
            &f0_reference_id,
            config.listening_phon,
            &config.model_version,
            config.per_step_quantum_sones,
            config.local_deviation_cap_db,
            config.cumulative_cap_sones,
            format!(
                "{verb}: incremental impact {impact:.4} sones, cumulative {cumulative_loudness:.4}, local {max_local:.2} dB; {}",
                evaluator.description()
            ),
        );
        if config.enforce {
            removed.push(RemovedFilter {
                index: candidate,
                filter: filters[candidate].clone(),
            });
        }
        log::info!(
            "  Veto adjudication: filter #{candidate} ({center:.0} Hz, {gain:+.1} dB): {verb} \
             (incremental={impact:.4} sones, cumulative={cumulative_loudness:.4}, local={max_local:.2} dB)",
            center = verdicts[candidate].center_hz,
            gain = verdicts[candidate].gain_db,
        );
    }

    // Candidates never reached keep their nomination with NotEvaluated.
    for (index, verdict) in verdicts.iter_mut().enumerate() {
        if verdict.decision == VetoDecision::Remove && !evaluated[index] {
            verdict.acceptance = acceptance_record(
                ReportOutcome::Keep,
                EnforcementState::NotEvaluated,
                &f0_reference_id,
                config.listening_phon,
                &config.model_version,
                config.per_step_quantum_sones,
                config.local_deviation_cap_db,
                config.cumulative_cap_sones,
                String::from("not evaluated: adjudication stopped"),
            );
        }
    }

    for verdict in verdicts.iter_mut() {
        verdict.acceptance.provenance.calibration = evaluator.calibration();
    }
    let kept: Vec<Biquad> = if config.enforce {
        remaining.iter().map(|&i| filters[i].clone()).collect()
    } else {
        filters.clone()
    };
    // In report-only mode nothing was removed: hypothetical stats stay,
    // but the chain is unchanged, so report zero drift.
    let (cumulative_loudness, max_local) = if config.enforce {
        (cumulative_loudness, max_local)
    } else {
        (0.0, 0.0)
    };
    log::info!(
        "  Veto adjudication: {} kept, {} removed (enforce={}); F0={f0_reference_id} cumulative={cumulative_loudness:.4} sones local={max_local:.2} dB",
        kept.len(),
        removed.len(),
        config.enforce,
    );
    VetoAdjudication {
        kept,
        removed,
        f0_reference_id,
        cumulative_loudness_delta_sones: cumulative_loudness,
        max_local_deviation_db: max_local,
        enforced: config.enforce,
    }
}
