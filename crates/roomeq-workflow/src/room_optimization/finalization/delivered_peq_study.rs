//! Training-only gain search on the complete FEM stereo playback graph.

// Rust guideline compliant 2026-10-09

use super::*;
use anyhow::{Context, ensure};
use serde_json::{Value, json};
use std::path::PathBuf;

const SAMPLE_RATE: f64 = 48_000.0;
const CUT_CENTERS_HZ: [f64; 6] = [15.625, 31.25, 62.5, 125.0, 250.0, 500.0];

#[derive(Clone, Copy, serde::Serialize)]
struct GainTrial {
    arm: &'static str,
    boost: f64,
    cuts: [f64; 6],
}

impl GainTrial {
    fn strength(self) -> f64 {
        self.cuts.into_iter().fold(self.boost, f64::max)
    }

    fn gain_at(self, filter: &Biquad) -> f64 {
        if filter.db_gain > 0.0 {
            return self.boost;
        }
        let octave = (filter.freq / CUT_CENTERS_HZ[0])
            .log2()
            .round()
            .clamp(0.0, 5.0) as usize;
        self.cuts[octave]
    }
}

fn training_schedule() -> Vec<GainTrial> {
    let mut trials = vec![GainTrial {
        arm: "control",
        boost: 0.0,
        cuts: [0.0; 6],
    }];
    for boost in [0.0, 0.125, 0.25, 0.5, 0.75, 1.0] {
        for cut in [0.125, 0.25, 0.5, 0.75, 1.0] {
            trials.push(GainTrial {
                arm: "grid",
                boost,
                cuts: [cut; 6],
            });
        }
    }
    let coordinates = math_audio_optimisation::init_sobol::init_halton(7, 256, &[(0.0, 1.0); 7]);
    for arm in ["common_cut", "octave_cuts"] {
        for point in &coordinates {
            let cuts = if arm == "common_cut" {
                [point[1].powi(2); 6]
            } else {
                std::array::from_fn(|octave| point[octave + 1].powi(2))
            };
            trials.push(GainTrial {
                arm,
                boost: 0.5 * point[0],
                cuts,
            });
        }
    }
    trials
}

fn stage_training_inputs(fixture: &Path, directory: &Path) -> anyhow::Result<Value> {
    std::fs::create_dir(directory)?;
    let copy = |path: PathBuf| -> anyhow::Result<(String, String)> {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .context("missing input filename")?;
        let bytes = std::fs::read(&path)?;
        std::fs::write(directory.join(name), &bytes)?;
        Ok((name.to_owned(), autoeq_artifacts::sha256_hex(&bytes)))
    };
    let room = fixture.join("generate/fem/medium_multi_seat");
    let mut digests = std::collections::BTreeMap::new();
    for path in [
        room.join("config.json"),
        fixture.join("acoustic_corpus/qa_optimizer_de_multiseat.json"),
    ] {
        let (name, digest) = copy(path)?;
        digests.insert(name, digest);
    }
    // A changed config must be inspected for new response paths before repeating this blind study.
    ensure!(
        digests["config.json"]
            == "26c14344b9e3e5e0937012aa3a99182f1a4ce778a16106e812c53bc56373ab62"
            && digests["qa_optimizer_de_multiseat.json"]
                == "427743d5aabee7a969aca217182614858af7c9e82fe643e42ddd90049ac97330",
        "the preregistered study configurations have changed"
    );
    for channel in ["left", "right"] {
        for seat in 0..3 {
            let (name, digest) = copy(room.join(format!("{channel}_lp{seat}.csv")))?;
            digests.insert(name, digest);
        }
    }
    Ok(json!(digests))
}

/// Graph preparation applies the largest factor. Encode the remaining ratios in the PEQs.
fn peak_proposal(
    original: &RoomOptimizationResult,
    trial: GainTrial,
) -> anyhow::Result<RoomOptimizationResult> {
    let mut proposed = original.clone();
    if trial.cuts.iter().all(|&cut| cut == trial.boost) {
        return Ok(proposed);
    }
    let common = trial.strength();
    for (name, chain) in &mut proposed.channels {
        ensure!(chain.drivers.is_none(), "study expects direct channels");
        let channel = proposed
            .channel_results
            .get_mut(name)
            .context("missing channel result")?;
        ensure!(
            channel.fir_coeffs.is_none(),
            "study expects serial peak filters"
        );
        let mut eqs = chain
            .plugins
            .iter_mut()
            .filter(|plugin| plugin.plugin_type == "eq");
        let eq = eqs.next().context("missing serial EQ")?;
        ensure!(eqs.next().is_none(), "multiple serial EQ stages");
        ensure!(
            eq.parameters["label"] == "room_eq_correction",
            "unexpected EQ owner"
        );
        let encoded: Vec<_> = channel.biquads.iter().map(output::biquad_to_json).collect();
        ensure!(
            eq.parameters["filters"] == json!(encoded),
            "retained and delivered PEQs differ for {name}"
        );
        for filter in &mut channel.biquads {
            ensure!(
                filter.filter_type.long_name().eq_ignore_ascii_case("peak"),
                "non-peak filter in study"
            );
            let gain = filter.db_gain * trial.gain_at(filter) / common;
            *filter = Biquad::new(filter.filter_type, filter.freq, SAMPLE_RATE, filter.q, gain);
        }
        channel
            .biquads
            .retain(|filter| !negligible_correction_gain("peak", filter.db_gain * common));
        let encoded: Vec<_> = channel.biquads.iter().map(output::biquad_to_json).collect();
        eq.parameters["filters"] = json!(encoded);
    }
    Ok(proposed)
}

/// An admissible research preset must survive the checks following native selection as well.
pub(super) fn finish_candidate(
    candidate: &mut RoomOptimizationResult,
    context: &TrialEvaluationContext<'_>,
) -> anyhow::Result<()> {
    seat_replay::validate_final_correlated_bass(
        candidate,
        context.captures,
        context.held_out,
        context.config,
        context.fs,
        context.dir,
    )?;
    verify_delivered_channel_alignment(candidate, context.config, context.fs, context.dir)?;
    verify_declared_physical_drive(candidate, context.config, context.fs, context.dir)?;
    let bass = seat_replay::correlated_bass_stage(
        candidate,
        context.captures,
        context.config,
        context.fs,
        context.dir,
    );
    candidate.metadata.stage_outcomes.push(bass);
    let report = candidate
        .metadata
        .correction_acceptance
        .as_mut()
        .context("missing final acceptance")?;
    validation_scorecard::align_report_metrics_to_scorecard(report);
    Ok(())
}

pub(super) fn save_study_graph(
    mut result: RoomOptimizationResult,
    context: &TrialEvaluationContext<'_>,
    path: &Path,
) -> anyhow::Result<String> {
    let processing =
        crate::final_ledger::processing_snapshot(context.original).map_err(anyhow::Error::msg)?;
    crate::final_ledger::finalize_result_ledger(&mut result, &processing, context.fs)
        .map_err(anyhow::Error::msg)?;
    let mut graph = result.to_dsp_chain_output();
    let events = crate::final_ledger::ReconciliationEvents {
        final_acceptance: result.metadata.correction_acceptance.clone(),
        ..Default::default()
    };
    crate::save_output_bundle_with_resources_and_prepare(
        &mut graph,
        path,
        context.dir,
        &mut |graph, _| {
            crate::final_ledger::finalize_native_output(
                graph,
                &result.metadata.provisional_decisions,
                &events,
                Some(context.config),
            )
            .map_err(Into::into)
        },
    )
    .map_err(|error| anyhow::anyhow!("publish {}: {error}", path.display()))?;
    let frozen = crate::load_output_bundle_frozen(path)
        .map_err(|error| anyhow::anyhow!("reopen {}: {error}", path.display()))?;
    frozen.dsp_sha256(context.fs)
}

/// Read both sides of the switch back through the published direct-stereo DSP.
fn frozen_training_responses(
    result: &RoomOptimizationResult,
    path: &Path,
    physical: &std::collections::BTreeMap<String, Vec<Curve>>,
    context: &TrialEvaluationContext<'_>,
) -> anyhow::Result<Vec<Curve>> {
    let bundle =
        crate::load_output_bundle_frozen(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    let graph = bundle.output();
    ensure!(
        graph.global_plugins.is_empty()
            && bundle.resources().next().is_none()
            && graph.channels.len() == 2
            && graph.channels.values().all(|c| c.drivers.is_none()
                && c.plugins
                    .iter()
                    .all(|p| matches!(p.plugin_type.as_str(), "eq" | "gain"))),
        "fixed-level training study requires two serial PEQ/gain channels"
    );
    let mut result = result.clone();
    result.channels.clone_from(&graph.channels);
    result.metadata = graph
        .metadata
        .clone()
        .context("published preset has no metadata")?;
    let mut delivered = Vec::new();
    for source in ["L", "R"] {
        ensure!(
            physical.get(source).is_some_and(|curves| curves.len() == 3),
            "missing {source} training sweeps"
        );
        for (index, label) in ["lp0", "lp1", "lp2"].into_iter().enumerate() {
            ensure!(
                crate::evidence_intake::training_seat_label(context.captures, source, index)
                    .as_deref()
                    == Some(label),
                "unexpected {source} fitting position {index}"
            );
            let seat = seat_replay::replay_final_physical_seat(
                &result,
                physical,
                source,
                index,
                context.config,
                context.fs,
                context.dir,
                "training",
            )?;
            ensure!(
                seat.physical_outputs == [source],
                "unexpected physical route for {source}"
            );
            delivered.push(seat.delivered);
        }
    }
    Ok(delivered)
}

/// Competition ranks (1 = best, ties share a rank) for ascending scores.
fn competition_ranks(scores: &[f64]) -> Vec<usize> {
    scores
        .iter()
        .map(|score| 1 + scores.iter().filter(|other| *other < score).count())
        .collect()
}

/// Join every switch row to its old (configured-reference) score and rank the
/// frozen proposals under both scorers. Lower is better for both scores.
fn assign_switch_ranks(switches: &mut [Value], trials: &[Value]) -> anyhow::Result<()> {
    let mut old_scores = Vec::with_capacity(switches.len());
    let mut new_scores = Vec::with_capacity(switches.len());
    for row in switches.iter() {
        let index = row["trial_index"]
            .as_u64()
            .context("switch row without trial index")? as usize;
        let old = trials
            .get(index)
            .and_then(|trial| trial["score_db"].as_f64())
            .with_context(|| format!("trial {index} has no old score"))?;
        let new = row["training"]["post_weighted_rms_median_db"]
            .as_f64()
            .with_context(|| format!("trial {index} has no new score"))?;
        old_scores.push(old);
        new_scores.push(new);
    }
    let old_ranks = competition_ranks(&old_scores);
    let new_ranks = competition_ranks(&new_scores);
    for (row, ((old, old_rank), new_rank)) in switches
        .iter_mut()
        .zip(old_scores.iter().zip(old_ranks).zip(new_ranks))
    {
        row["old_score_db"] = json!(old);
        row["old_rank"] = json!(old_rank);
        row["new_rank"] = json!(new_rank);
        row["rejection_reason"] = row["gate"]["violations"]
            .as_array()
            .and_then(|violations| violations.first().cloned())
            .unwrap_or(Value::Null);
    }
    Ok(())
}

/// Remove every tagged static safety cut from a cloned candidate.
///
/// Returns the total cut removed in dB (a positive number), or `None` when
/// the candidate carries no tagged safety gain below -0.01 dB.
fn remove_tagged_safety_cuts(candidate: &mut RoomOptimizationResult) -> Option<f64> {
    let mut removed_db = 0.0;
    for chain in candidate.channels.values_mut() {
        chain.plugins.retain(|plugin| {
            let tagged = plugin.plugin_type == "gain"
                && plugin.parameters["room_eq_safety_gain"] == json!(true);
            let gain_db = plugin.parameters["gain_db"].as_f64().unwrap_or(0.0);
            if tagged && gain_db < -0.01 {
                removed_db += -gain_db;
                false
            } else {
                true
            }
        });
    }
    (removed_db > 0.0).then_some(removed_db)
}

fn max_level_difference_db(left: &[Curve], right: &[Curve]) -> anyhow::Result<f64> {
    ensure!(
        left.len() == right.len() && !left.is_empty(),
        "curve sets differ in size"
    );
    let mut largest = 0.0_f64;
    for (a, b) in left.iter().zip(right) {
        ensure!(a.spl.len() == b.spl.len(), "curve grids differ");
        for (x, y) in a.spl.iter().zip(b.spl.iter()) {
            largest = largest.max((x - y).abs());
        }
    }
    Ok(largest)
}

#[test]
fn switch_ranks_join_old_and_new_scorers() -> anyhow::Result<()> {
    let trials = vec![
        json!({"score_db": 3.0}),
        json!({"score_db": 1.0}),
        json!({"score_db": 2.0}),
    ];
    let mut switches = vec![
        json!({"trial_index": 2, "training": {"post_weighted_rms_median_db": 5.0},
               "gate": {"violations": ["p95_regressed"]}}),
        json!({"trial_index": 0, "training": {"post_weighted_rms_median_db": 4.0},
               "gate": {"violations": []}}),
        json!({"trial_index": 1, "training": {"post_weighted_rms_median_db": 4.0},
               "gate": {"violations": []}}),
    ];
    assign_switch_ranks(&mut switches, &trials)?;
    assert_eq!(switches[0]["old_score_db"], 2.0);
    assert_eq!(switches[0]["old_rank"], 2);
    assert_eq!(switches[0]["new_rank"], 3);
    assert_eq!(switches[0]["rejection_reason"], "p95_regressed");
    assert_eq!(switches[1]["old_rank"], 3);
    assert_eq!(switches[1]["new_rank"], 1);
    assert_eq!(switches[2]["new_rank"], 1, "tied new scores share rank 1");
    assert!(switches[1]["rejection_reason"].is_null());
    Ok(())
}

#[test]
#[ignore = "opt-in acoustic research; set ROOMEQ_PEQ_STUDY_DIR to a fresh output path"]
fn fem_delivered_peak_gain_fit() -> anyhow::Result<()> {
    let directory = PathBuf::from(
        std::env::var_os("ROOMEQ_PEQ_STUDY_DIR").context("missing study output path")?,
    );
    std::fs::create_dir(&directory)
        .with_context(|| format!("create fresh {}", directory.display()))?;
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data_tests/roomeq");
    let input_dir = directory.join("inputs");
    let input_hashes = stage_training_inputs(&fixture, &input_dir)?;
    let solver_assets = directory.join("solver-assets");
    std::fs::create_dir(&solver_assets)?;
    let (config, _, _) = crate::config_loader::load_config(
        &input_dir.join("config.json"),
        Some(&input_dir.join("qa_optimizer_de_multiseat.json")),
    )?;
    let (config, _) = input_snapshot::normalize_seat_identity(&config);
    let config = input_snapshot::freeze(&config)?;
    let captures = seat_replay::capture_training(&config)?;
    let held_out = HashMap::new();
    let store = autoeq_artifacts::FsArtifactStore::new();
    let mut original = optimize_room_impl_with_frequency_samples(
        &config,
        SAMPLE_RATE,
        Some(&solver_assets),
        None,
        None,
        &store,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )?;
    room_optimization_result::record_peq_candidates(&mut original, &config);
    validation_scorecard::attach_validation_scorecard(
        &mut original,
        &held_out,
        SAMPLE_RATE,
        roomeq_model::auto_tune::resolved_schroeder_hz(&config.optimizer),
        config.optimizer.processing_mode.clone(),
    )?;
    let graph = original.to_dsp_chain_output();
    ensure!(
        graph.global_plugins.is_empty()
            && original.metadata.bass_management.is_none()
            && graph.channels.len() == 2
            && ["L", "R"]
                .iter()
                .all(|name| graph.channels.contains_key(*name))
            && graph
                .channels
                .values()
                .all(|channel| channel.drivers.is_none()
                    && channel.plugins.iter().all(|p| matches!(
                        (p.plugin_type.as_str(), p.parameters["label"].as_str()),
                        ("eq", Some("room_eq_correction"))
                            | (
                                "gain",
                                Some(
                                    "automatic_input_level_alignment"
                                        | "final_channel_level_alignment"
                                )
                            )
                    ))),
        "study requires a direct stereo graph with only the registered correction and alignment stages"
    );
    let comparison = seat_replay::ConfiguredComparison::new(
        &original,
        &captures,
        &held_out,
        &config,
        SAMPLE_RATE,
        &solver_assets,
    );
    let context = TrialEvaluationContext {
        configured_comparison: &comparison,
        original: &original,
        captures: &captures,
        held_out: &held_out,
        config: &config,
        fs: SAMPLE_RATE,
        dir: &solver_assets,
        store: &store,
        diagnostic_trial: None,
        joint_trials: &[],
        allow_role_refinement: false,
        has_post_eq_alternative: false,
    };
    let mut trials = Vec::new();
    let reference =
        crate::pipeline::optimize_room(&config, SAMPLE_RATE, None, Some(&solver_assets))?;
    let stock_checks = reference
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "final_correction_selection")
        .context("stock preset has no selection checks")?
        .checks
        .clone();
    let reference_path = directory.join("structural.json");
    let reference_hash = save_study_graph(reference.clone(), &context, &reference_path)?;
    let reference_json_hash = autoeq_artifacts::sha256_hex(&std::fs::read(&reference_path)?);
    let physical = seat_replay::training_physical_captures(&captures, &reference)?;
    let reference_curves =
        frozen_training_responses(&reference, &reference_path, &physical, &context)?;
    let mut switches = Vec::new();
    let mut cut_removed_control = Value::Null;
    let switch_bundles = directory.join("switch-candidates");
    std::fs::create_dir(&switch_bundles)?;
    let mut best_switch: Option<(f64, usize, RoomOptimizationResult)> = None;
    let evaluation = roomeq_quality::QualityEvaluationConfig {
        min_freq_hz: config.optimizer.min_freq,
        max_freq_hz: config.optimizer.max_freq,
        schroeder_hz: Some(200.0),
        normalize_level: true,
    };
    let switch_policy = roomeq_quality::QualityGatePolicy {
        max_unexplained_output_loss_db: config.optimizer.finalization.max_useful_output_loss_db,
        ..Default::default()
    };
    let switch_floor = config.optimizer.finalization.min_primary_improvement_db;
    let mut zero_control_passed = false;
    let mut shared_controls = 0;
    let mut best: Option<(f64, GainTrial, RoomOptimizationResult)> = None;
    for setting in training_schedule() {
        let proposal = peak_proposal(&original, setting)?;
        let strength = setting.strength();
        let prepared = prepare_candidate(
            &proposal,
            (strength, strength),
            &Default::default(),
            &config,
            &held_out,
            SAMPLE_RATE,
            &solver_assets,
            &store,
        )
        .map_err(|error| error.to_string());
        let trial = evaluate_prepared_trial(
            &context,
            &prepared,
            ((strength, strength, "output", 0.0, None), false),
            None,
        )?
        .context("output trial was skipped")?;
        let diagnostic = trial
            .check
            .diagnostic
            .as_deref()
            .map(serde_json::from_str::<Value>)
            .transpose()?;
        if matches!(setting.arm, "grid" | "control") && setting.cuts == [setting.boost; 6] {
            let id = format!("correction_strength_{strength:.5}_sub_{strength:.5}_output");
            let stock = stock_checks
                .iter()
                .find(|check| check.id == id)
                .context("missing stock control")?;
            let stock_diagnostic = stock
                .diagnostic
                .as_deref()
                .map(serde_json::from_str::<Value>)
                .transpose()?;
            ensure!(
                trial.check.passed == stock.passed
                    && trial.check.observed == stock.observed
                    && diagnostic == stock_diagnostic,
                "aligned study disagrees with stock control {id}"
            );
            shared_controls += 1;
        }
        let mut row = json!({"settings": setting, "passed_trial": trial.check.passed,
            "eligible_correction": false, "score_db": trial.check.observed, "diagnostic": diagnostic});
        if let Ok(score) = trial.attempt {
            let mut candidate = trial.candidate.context("passing trial missing graph")?;
            if let Err(error) = finish_candidate(&mut candidate, &context) {
                ensure!(
                    strength != 0.0,
                    "structural control failed final checks: {error}"
                );
                row["final_refusal"] = json!(error.to_string());
                trials.push(row);
                continue;
            }
            let report = candidate
                .metadata
                .correction_acceptance
                .as_ref()
                .context("missing acceptance")?;
            let metrics = seat_replay::configured_selection_metrics(report)?;
            let quality = report
                .acoustic_quality
                .as_ref()
                .context("missing acoustic evidence")?;
            ensure!(
                quality.held_out.is_none()
                    && quality.final_seats.len() == 6
                    && ["L", "R"].iter().all(|channel| ["lp0", "lp1", "lp2"]
                        .iter()
                        .enumerate()
                        .all(|(index, label)| quality.final_seats.iter().any(|seat| seat
                            .partition
                            == "training"
                            && seat.logical_input == *channel
                            && seat.seat_index == index
                            && seat.seat_label.as_deref() == Some(*label)))),
                "unexpected partition"
            );
            row["training_improvement_db"] = json!(metrics.training_improvement_db);
            row["training_seats"] = json!(quality.final_seats);
            let eligible = report.accepted
                && !is_identity_correction(&report.metrics)
                && metrics.training_improvement_db
                    >= config.optimizer.finalization.min_primary_improvement_db;
            row["eligible_correction"] = json!(eligible);
            if eligible {
                let bundle = format!("switch-candidates/trial-{:03}.json", trials.len());
                let path = directory.join(&bundle);
                let hash = save_study_graph(candidate.clone(), &context, &path)?;
                let bundle_hash = autoeq_artifacts::sha256_hex(&std::fs::read(&path)?);
                let delivered = frozen_training_responses(&candidate, &path, &physical, &context)?;
                let (scorecard, gate) = roomeq_quality::evaluate_training_preset_switch(
                    &reference_curves,
                    &delivered,
                    evaluation,
                    switch_policy,
                    switch_floor,
                )
                .map_err(anyhow::Error::msg)?;
                let rms = scorecard.training.post_weighted_rms_median_db;
                if gate.passed && best_switch.as_ref().is_none_or(|best| rms < best.0 - 1e-9) {
                    best_switch = Some((rms, trials.len(), candidate.clone()));
                }
                let ranking = roomeq_quality::preset_switch_ranking(&scorecard)
                    .map_err(anyhow::Error::msg)?;
                switches.push(
                    json!({"trial_index": trials.len(), "settings": setting, "bundle": bundle,
                    "bundle_json_sha256": bundle_hash,
                    "playback_sha256": hash, "training": scorecard.training,
                    "useful_output": scorecard.useful_output, "gate": gate, "ranking": ranking}),
                );
                if cut_removed_control.is_null() {
                    let mut mutant = candidate.clone();
                    if let Some(removed_db) = remove_tagged_safety_cuts(&mut mutant) {
                        let mutant_bundle = "switch-candidates/cut-removed.json".to_string();
                        let mutant_path = directory.join(&mutant_bundle);
                        let mutant_hash = save_study_graph(mutant.clone(), &context, &mutant_path)?;
                        let mutant_bundle_hash =
                            autoeq_artifacts::sha256_hex(&std::fs::read(&mutant_path)?);
                        let mutant_delivered =
                            frozen_training_responses(&mutant, &mutant_path, &physical, &context)?;
                        let difference = max_level_difference_db(&delivered, &mutant_delivered)?;
                        ensure!(
                            difference > 0.05,
                            "removing the required safety cut changed delivered level by only {difference:.4} dB"
                        );
                        let (mutant_scorecard, mutant_gate) =
                            roomeq_quality::evaluate_training_preset_switch(
                                &reference_curves,
                                &mutant_delivered,
                                evaluation,
                                switch_policy,
                                switch_floor,
                            )
                            .map_err(anyhow::Error::msg)?;
                        cut_removed_control = json!({"trial_index": trials.len(),
                            "removed_safety_cut_db": removed_db,
                            "bundle": mutant_bundle, "bundle_json_sha256": mutant_bundle_hash,
                            "playback_sha256": mutant_hash,
                            "max_level_difference_db": difference, "detected": true,
                            "training": mutant_scorecard.training,
                            "useful_output": mutant_scorecard.useful_output, "gate": mutant_gate});
                    }
                }
            }
            if strength == 0.0 {
                ensure!(
                    !eligible,
                    "structural control reported as a fitted correction"
                );
                zero_control_passed = true;
            } else if eligible
                && best
                    .as_ref()
                    .is_none_or(|previous| score < previous.0 - 1e-9)
            {
                best = Some((score, setting, candidate));
            }
        }
        trials.push(row);
    }
    ensure!(
        zero_control_passed,
        "zero-strength control was never admitted"
    );
    ensure!(
        shared_controls == 6 && trials.len() == 543,
        "incomplete gain study"
    );
    let winner = if let Some((score, setting, result)) = best {
        let hash = save_study_graph(result, &context, &directory.join("selected.json"))?;
        json!({"settings": setting, "score_db": score,
            "playback_sha256": hash, "bundle": "selected.json"})
    } else {
        Value::Null
    };
    let receipt = json!({"study": "aligned_peak_gain_grid_v2", "seed": config.optimizer.seed, "sample_rate_hz": SAMPLE_RATE,
        "dsp_identity_version": roomeq_model::DspIdentityVersion::CURRENT,
        "cut_centers_hz": CUT_CENTERS_HZ, "inputs_sha256": input_hashes,
        "validation_input_count": held_out.len(), "structural_playback_sha256": reference_hash,
        "trials": trials, "winner": winner});
    let training_bytes = serde_json::to_vec_pretty(&receipt)?;
    std::fs::write(directory.join("training.json"), &training_bytes)?;
    let replacement = if let Some((rms, index, result)) = best_switch {
        let hash = save_study_graph(
            result,
            &context,
            &directory.join("training-switch-selected.json"),
        )?;
        ensure!(
            switches
                .iter()
                .any(|row| row["trial_index"] == index && row["playback_sha256"] == hash),
            "reopened training winner differs from the evaluated graph"
        );
        json!({"trial_index": index, "playback_sha256": hash, "post_rms_db": rms})
    } else {
        Value::Null
    };
    ensure!(
        !cut_removed_control.is_null(),
        "no eligible candidate carried a tagged safety cut for the cut-removed control"
    );
    let (identity_scorecard, identity_gate) = roomeq_quality::evaluate_training_preset_switch(
        &reference_curves,
        &reference_curves,
        evaluation,
        switch_policy,
        switch_floor,
    )
    .map_err(anyhow::Error::msg)?;
    let identity_ranking =
        roomeq_quality::preset_switch_ranking(&identity_scorecard).map_err(anyhow::Error::msg)?;
    ensure!(
        identity_ranking.worst_seat_improvement_db.abs() < 1e-9
            && identity_ranking.median_improvement_db.abs() < 1e-9
            && max_level_difference_db(&reference_curves, &reference_curves)? == 0.0,
        "identity switch candidate is not a zero-change control"
    );
    let identity_control = json!({"training": identity_scorecard.training,
        "gate": identity_gate, "ranking": identity_ranking});
    assign_switch_ranks(&mut switches, &trials)?;
    let switch_receipt = json!({"study": "frozen_stereo_preset_switch_training_v1",
        "dsp_identity_version": roomeq_model::DspIdentityVersion::CURRENT,
        "training_receipt_sha256": autoeq_artifacts::sha256_hex(&training_bytes),
        "reference_dsp_sha256": reference_hash, "reference_bundle_sha256": reference_json_hash, "validation_input_count": held_out.len(),
        "evaluation_band_hz": [evaluation.min_freq_hz, evaluation.max_freq_hz], "schroeder_hz": evaluation.schroeder_hz,
        "source_seat_order": [["L","lp0"],["L","lp1"],["L","lp2"],["R","lp0"],["R","lp1"],["R","lp2"]],
        "policy": switch_policy, "min_training_median_improvement_db": switch_floor,
        "evaluated": switches, "replacement": replacement,
        "identity_control": identity_control, "cut_removed_control": cut_removed_control});
    std::fs::write(
        directory.join("training-switch.json"),
        serde_json::to_vec_pretty(&switch_receipt)?,
    )?;
    Ok(())
}
