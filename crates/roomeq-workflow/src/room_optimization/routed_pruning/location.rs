
use super::super::{RoomOptimizationResult, room_optimization_result, seat_replay};
use super::evidence::evidence;
use super::evidence::reference;
use super::helpers::REPORT_KEY;
use super::helpers::validate_trial;
use super::types::Candidate;
use super::types::Location;
use ndarray::Array1;
use roomeq_engine::eq::audibility_veto::conditions::{ConditionEvaluator, VetoConditionSet};
use roomeq_model::{
    AppliedThreshold, AssessmentConfidence, AssessmentProvenance, AssessmentRecord, Curve,
    EnforcementState, FilterVetoVerdict, PluginConfigWrapper, ReportOutcome, RoomConfig,
    StageCheck, StageCheckKind, StageOutcome, StageStatus, VetoAdjudicationReport, VetoDecision,
    VetoReason,
};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

pub(super) fn inventory(result: &RoomOptimizationResult) -> Vec<Location> {
    let mut names: Vec<_> = result.channels.keys().collect();
    names.sort();
    let mut locations = Vec::new();
    for name in names {
        let chain = &result.channels[name];
        let lists = std::iter::once((None, &chain.plugins)).chain(
            chain
                .drivers
                .iter()
                .flatten()
                .enumerate()
                .map(|(index, driver)| (Some(index), &driver.plugins)),
        );
        for (driver, plugins) in lists {
            for (plugin, value) in plugins.iter().enumerate() {
                if value.plugin_type != "eq"
                    || !room_optimization_result::is_baseline_correction(value)
                {
                    continue;
                }
                for (filter, original) in value
                    .parameters
                    .get("filters")
                    .and_then(|v| v.as_array())
                    .into_iter()
                    .flatten()
                    .enumerate()
                {
                    // Phase-only sections and structural crossovers are not
                    // priced by this experimental magnitude-difference model.
                    let kind = original
                        .get("filter_type")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default();
                    if !matches!(
                        kind,
                        "peak" | "lowshelf" | "highshelf" | "low_shelf" | "high_shelf"
                    ) || original.get("topology").is_some()
                    {
                        continue;
                    }
                    locations.push(Location {
                        channel: name.clone(),
                        driver,
                        plugin,
                        filter,
                        original: original.clone(),
                    });
                }
            }
        }
    }
    locations
}

pub(super) fn plugin_mut<'a>(
    result: &'a mut RoomOptimizationResult,
    location: &Location,
) -> &'a mut PluginConfigWrapper {
    let chain = result
        .channels
        .get_mut(&location.channel)
        .expect("inventory belongs to frozen graph");
    match location.driver {
        Some(driver) => {
            &mut chain.drivers.as_mut().expect("frozen driver list")[driver].plugins
                [location.plugin]
        }
        None => &mut chain.plugins[location.plugin],
    }
}

pub(super) fn without(
    f0: &RoomOptimizationResult,
    locations: &[Location],
    removed: &BTreeSet<usize>,
) -> RoomOptimizationResult {
    let mut result = f0.clone();
    // Reverse inventory order preserves every original array index.
    for &index in removed.iter().rev() {
        let location = &locations[index];
        plugin_mut(&mut result, location).parameters["filters"]
            .as_array_mut()
            .expect("frozen filter list")
            .remove(location.filter);
        // This list describes the common serial correction only. Parallel
        // driver filters must never be folded into its report/IR metadata.
        if location.driver.is_none()
            && let Some(channel) = result.channel_results.get_mut(&location.channel)
            && let Some(index) = channel.biquads.iter().rposition(|filter| {
                roomeq_engine::output::biquad_to_json(filter) == location.original
            })
        {
            channel.biquads.remove(index);
        }
    }
    result
}

pub(in super::super) fn apply(
    result: &mut RoomOptimizationResult,
    captures: &[seat_replay::Capture],
    held: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) {
    let f0 = result.clone();
    let comparison = seat_replay::ConfiguredComparison::new(&f0, captures, held, config, fs, dir);
    let locations = inventory(&f0);
    let veto = config.optimizer.filter_audibility.expect("requested veto");
    let default_budget = roomeq_model::PruningBudget::default();
    let budget = config
        .optimizer
        .pruning_budget
        .as_ref()
        .unwrap_or(&default_budget);
    let mut records = vec![
        (
            ReportOutcome::InsufficientEvidence,
            0.0,
            0.0,
            String::from("not evaluated")
        );
        locations.len()
    ];
    let mut removed = BTreeSet::new();
    let mut cumulative = 0.0;
    let mut local = 0.0;
    let mut frozen_id = reference(&f0, config, None);
    let evaluation = (|| -> std::result::Result<(), String> {
        let physical = seat_replay::training_physical_captures(captures, &f0)
            .map_err(|error| error.to_string())?;
        let held_physical = held
            .iter()
            .map(|(name, curves)| (name.clone(), curves.clone()))
            .collect();
        let baseline = evidence(&f0, &physical, &held_physical, config, fs, dir, None)?;
        frozen_id = reference(&f0, config, Some(&baseline));
        let set = VetoConditionSet {
            declared_ids: &baseline.ids,
            conditions: &baseline.conditions,
            aggregation: budget.aggregation,
        };
        let evaluator = ConditionEvaluator::new(
            &set,
            &baseline.frequencies,
            &Array1::zeros(baseline.frequencies.len()),
        )?;
        let cap = budget
            .max_cumulative_delta
            .unwrap_or(veto.elimination_loudness_delta_sones);
        if [cap, veto.elimination_loudness_delta_sones, veto.jnd_db]
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(String::from("invalid pruning limits"));
        }
        let condition_context = format!(
            "complete delivered conditions={:?}; aggregation={:?}",
            baseline.ids, budget.aggregation
        );
        let mut current =
            vec![Array1::zeros(baseline.frequencies.len()); baseline.conditions.len()];
        let mut retained_trial = f0.clone();
        while removed.len() < locations.len() {
            let mut best: Option<Candidate> = None;
            for index in 0..locations.len() {
                if removed.contains(&index) {
                    continue;
                }
                let mut proposed = removed.clone();
                proposed.insert(index);
                let trial = without(&f0, &locations, &proposed);
                let delivered = evidence(
                    &trial,
                    &physical,
                    &held_physical,
                    config,
                    fs,
                    dir,
                    Some(&baseline.frequencies),
                )?;
                if delivered.ids != baseline.ids {
                    return Err(String::from("candidate changed condition identities"));
                }
                let responses: Vec<_> = delivered
                    .conditions
                    .iter()
                    .zip(&baseline.conditions)
                    .map(|(after, before)| &after.background_db - &before.background_db)
                    .collect();
                let (step, total) = evaluator
                    .differences_for_responses(&current, &responses)
                    .ok_or("nonfinite delivered response difference")?;
                let maximum = responses
                    .iter()
                    .flatten()
                    .map(|value| value.abs())
                    .fold(0.0_f64, f64::max);
                if best.as_ref().is_none_or(|candidate| step < candidate.step) {
                    best = Some(Candidate {
                        step,
                        cumulative: total,
                        local: maximum,
                        index,
                        trial,
                        responses,
                    });
                }
            }
            let Some(Candidate {
                step,
                cumulative: total,
                local: maximum,
                index,
                mut trial,
                responses,
            }) = best
            else {
                break;
            };
            if step > veto.elimination_loudness_delta_sones || total > cap || maximum > veto.jnd_db
            {
                records[index] = (
                    ReportOutcome::Keep,
                    step,
                    maximum,
                    format!(
                        "{condition_context}; frozen graph limit exceeded: step={step}, cumulative={total}, local={maximum}"
                    ),
                );
                break;
            }
            if let Err(reason) = validate_trial(
                &mut trial,
                &f0,
                captures,
                held,
                config,
                fs,
                dir,
                &comparison,
            ) {
                records[index] = (
                    ReportOutcome::Keep,
                    step,
                    maximum,
                    format!("{condition_context}; candidate validation rejected removal: {reason}"),
                );
                break;
            }
            records[index] = (
                if veto.enforcement_authorized() {
                    ReportOutcome::AcceptedRemoval
                } else {
                    ReportOutcome::CandidateRemoval
                },
                step,
                maximum,
                condition_context.clone(),
            );
            removed.insert(index);
            current = responses;
            cumulative = total;
            local = maximum;
            retained_trial = trial;
        }
        if veto.enforcement_authorized() {
            *result = retained_trial;
        }
        Ok(())
    })();
    if let Err(reason) = &evaluation {
        // Uncertain evidence invalidates the whole proposed walk. Publish F0.
        *result = f0.clone();
        removed.clear();
        cumulative = 0.0;
        local = 0.0;
        for record in &mut records {
            *record = (
                ReportOutcome::InsufficientEvidence,
                0.0,
                0.0,
                reason.clone(),
            );
        }
    }
    let enforced = veto.enforcement_authorized() && evaluation.is_ok();
    let reports: Vec<_> = locations
        .iter()
        .zip(records)
        .enumerate()
        .map(|(index, (location, (outcome, step, maximum, reason)))| {
            let applied = enforced && removed.contains(&index);
            FilterVetoVerdict {
                index,
                center_hz: location.original["freq"].as_f64().unwrap_or(0.0),
                q: location.original["q"].as_f64().unwrap_or(0.0),
                gain_db: location.original["db_gain"].as_f64().unwrap_or(0.0),
                peak_delta_db: maximum,
                affected_erb_width: 0.0,
                loudness_delta_sones: step,
                loudness_basis: roomeq_model::LoudnessBasis::LevelMatchedShape,
                decision: if removed.contains(&index) {
                    VetoDecision::Remove
                } else {
                    VetoDecision::Keep
                },
                reason: VetoReason::SubJnd,
                enforced: applied,
                acceptance: AssessmentRecord {
                    outcome,
                    confidence: AssessmentConfidence::Low,
                    enforcement: if applied {
                        EnforcementState::Enforced
                    } else {
                        EnforcementState::Advisory
                    },
                    provenance: AssessmentProvenance {
                        model: String::from("heuristic-erb-proxy"),
                        model_version: env!("CARGO_PKG_VERSION").into(),
                        calibration: String::from("declared-nominal-levels;unknown-spl"),
                        reference: frozen_id.clone(),
                    },
                    thresholds: vec![
                        AppliedThreshold {
                            name: String::from("incremental_loudness"),
                            value: veto.elimination_loudness_delta_sones,
                            unit: String::from("sones-experimental-proxy"),
                        },
                        AppliedThreshold {
                            name: String::from("cumulative_loudness"),
                            value: budget
                                .max_cumulative_delta
                                .unwrap_or(veto.elimination_loudness_delta_sones),
                            unit: String::from("sones-experimental-proxy"),
                        },
                        AppliedThreshold {
                            name: String::from("local_deviation"),
                            value: veto.jnd_db,
                            unit: String::from("db"),
                        },
                    ],
                    reason: format!(
                        "{reason}; original_location={}",
                        serde_json::to_string(location).expect("serializable location")
                    ),
                },
            }
        })
        .collect();
    result
        .metadata
        .audibility_veto
        .get_or_insert_with(Default::default)
        .insert(REPORT_KEY.into(), reports);
    result
        .metadata
        .veto_adjudication
        .get_or_insert_with(Default::default)
        .insert(
            REPORT_KEY.into(),
            VetoAdjudicationReport {
                f0_reference_id: frozen_id,
                removed_filter_indices: if enforced {
                    removed.iter().copied().collect()
                } else {
                    Vec::new()
                },
                cumulative_loudness_delta_sones: cumulative,
                max_local_deviation_db: local,
                enforced,
            },
        );
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: String::from("final_routed_pruning"),
        status: if evaluation.is_err() {
            StageStatus::Skipped
        } else if enforced && !removed.is_empty() {
            StageStatus::Applied
        } else {
            StageStatus::Skipped
        },
        advisories: vec![
            String::from("experimental_proxy_low_confidence"),
            format!(
                "eligible_filters={}; hypothetical_removals={}",
                locations.len(),
                removed.len()
            ),
        ],
        checks: vec![StageCheck {
            id: String::from("complete_delivered_condition_evidence"),
            kind: StageCheckKind::Safety,
            passed: evaluation.is_ok(),
            observed: None,
            limit: None,
            diagnostic: evaluation.err(),
        }],
    });
}
