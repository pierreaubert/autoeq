//! Compare the delivered outputs of two frozen presets at one source level.

// Rust guideline compliant 2026-10-09

use super::{AcousticCorpusScenario, CandidateRecommendationStatus, VariantEvaluation};
use anyhow::{Context, Result, ensure};
use roomeq_model::quality::{
    AcousticQualityScorecard, QualityEvaluationConfig, QualityGatePolicy, QualityGateReport,
    evaluate_acoustic_quality, evaluate_quality_gate,
};
use roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn global_replay_limitation(graph: &roomeq_model::DspGraph) -> Option<String> {
    if let Err(error) = roomeq_workflow::electrical_headroom::canonical_electrical_routing(graph) {
        return Some(error.to_string());
    }
    // Seat microphones capture the canonical routed output. An ear-targeted
    // crosstalk stage has its own transfer and is outside that measurement.
    graph
        .global_plugins
        .iter()
        .find(|p| p.plugin_type == "xtc")
        .map(|_| "the global crosstalk-cancellation stage requires an ear transfer".into())
}

fn evaluate_training_preset_switch(
    current: &[roomeq_model::Curve],
    candidate: &[roomeq_model::Curve],
    config: QualityEvaluationConfig,
    policy: QualityGatePolicy,
    min_improvement_db: f64,
) -> Result<(AcousticQualityScorecard, QualityGateReport), String> {
    if !min_improvement_db.is_finite() {
        return Err("training preset improvement floor must be finite".into());
    }
    if !policy.max_p95_regression_db.is_finite()
        || policy.max_p95_regression_db < 0.0
        || !policy.max_upper_band_regression_db.is_finite()
        || policy.max_upper_band_regression_db < 0.0
        || !policy.max_boost_db.is_finite()
    {
        return Err("invalid training preset regression or boost limit".into());
    }
    let scorecard = evaluate_acoustic_quality(
        current,
        candidate,
        &[],
        &[],
        None,
        config,
        Default::default(),
    )?;
    let mut gate = evaluate_quality_gate(&scorecard, policy, true);
    let training = &scorecard.training;
    if training.improvement_median_db < min_improvement_db {
        gate.violations
            .push("training_preset_improvement_below_threshold".into());
    }
    if training.post_p95_abs_residual_db
        > training.pre_p95_abs_residual_db + policy.max_p95_regression_db
    {
        gate.violations
            .push("training_preset_p95_residual_regressed".into());
    }
    gate.passed = gate.violations.is_empty();
    Ok((scorecard, gate))
}

#[derive(Debug, Serialize)]
struct Seat {
    source: String,
    seat: Option<String>,
    index: usize,
}

#[derive(Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub(super) enum PresetComparison {
    Evaluated(Box<ComparedPresets>),
    Unavailable { reason: String },
}

#[derive(Debug, Serialize)]
pub(super) struct ComparedPresets {
    current_dsp_identity_version: roomeq_model::DspIdentityVersion,
    current_dsp_sha256: String,
    candidate_dsp_identity_version: roomeq_model::DspIdentityVersion,
    candidate_dsp_sha256: String,
    captures_sha256: String,
    min_improvement_db: f64,
    min_training_improvement_db: f64,
    training_gate: QualityGateReport,
    training_order: Vec<Seat>,
    reserved_order: Vec<Seat>,
    scorecard: AcousticQualityScorecard,
    gate: QualityGateReport,
}

impl ComparedPresets {
    fn passed(&self) -> bool {
        self.training_gate.passed && self.gate.passed
    }
}

impl PresetComparison {
    pub(super) fn evaluate(
        scenario: &AcousticCorpusScenario,
        current: &VariantEvaluation,
        candidate: &VariantEvaluation,
    ) -> Self {
        Self::try_evaluate(scenario, current, candidate).unwrap_or_else(|error| Self::Unavailable {
            reason: error.to_string(),
        })
    }

    fn try_evaluate(
        scenario: &AcousticCorpusScenario,
        current: &VariantEvaluation,
        candidate: &VariantEvaluation,
    ) -> Result<Self> {
        for (name, preset) in [("current", current), ("candidate", candidate)] {
            if let Some(reason) = &preset.frozen_graph.global_replay_limitation {
                anyhow::bail!("{name} preset has incomplete playback evidence: {reason}");
            }
        }
        ensure!(
            current.captures_sha256 == candidate.captures_sha256,
            "the two presets were replayed on different physical captures"
        );
        let key = |row: &FinalPhysicalSeatPlayback| {
            (
                row.partition.clone(),
                row.logical_input.clone(),
                row.seat_index,
            )
        };
        let after: BTreeMap<_, _> = candidate
            .playback_evidence
            .iter()
            .map(|r| (key(r), r))
            .collect();
        ensure!(
            after.len() == candidate.playback_evidence.len()
                && after.len() == current.playback_evidence.len(),
            "different or duplicated preset seats"
        );
        let mut seen = BTreeSet::new();
        let mut named_seats = BTreeSet::new();
        let (mut training_pre, mut training_post, mut held_pre, mut held_post) = Default::default();
        let (mut training_order, mut reserved_order): (Vec<Seat>, Vec<Seat>) = Default::default();
        for before in &current.playback_evidence {
            let id = key(before);
            let next = after
                .get(&id)
                .context("candidate is missing a replayed source or seat")?;
            ensure!(
                seen.insert(id) && before.seat_label == next.seat_label,
                "duplicated or mismatched physical seat"
            );
            if let Some(name) = &before.seat_label {
                ensure!(
                    named_seats.insert((&before.partition, &before.logical_input, name)),
                    "duplicate named position for the same partition and source"
                );
            }
            for bound in before
                .delivered_support
                .iter()
                .chain(&next.delivered_support)
            {
                let [low, high] = scenario.evaluation_band_hz;
                ensure!(
                    bound.max_magnitude_uncertainty_db == 0.0
                        || bound.omitted_band_hz[1] < low
                        || bound.omitted_band_hz[0] > high,
                    "source {} at position {} has an estimated contribution from {} inside the comparison band",
                    before.logical_input,
                    before.seat_index,
                    bound.physical_output
                );
            }
            let (pre, post, order): (&mut Vec<_>, &mut Vec<_>, _) = match before.partition.as_str()
            {
                "training" => (&mut training_pre, &mut training_post, &mut training_order),
                "held_out" => (&mut held_pre, &mut held_post, &mut reserved_order),
                partition => anyhow::bail!("unknown playback partition {partition}"),
            };
            pre.push(before.delivered.clone());
            post.push(next.delivered.clone());
            order.push(Seat {
                source: before.logical_input.clone(),
                seat: before.seat_label.clone(),
                index: before.seat_index,
            });
        }
        let evaluation = QualityEvaluationConfig {
            min_freq_hz: scenario.evaluation_band_hz[0],
            max_freq_hz: scenario.evaluation_band_hz[1],
            schroeder_hz: scenario.schroeder_hz,
            normalize_level: true,
        };
        // A replacement can earn promotion through less boost or a smaller peak
        // residual. Apply the existing allowed RMS trade at a common source level.
        let improvement_floor = |boost_reduction_db: f64| {
            if boost_reduction_db >= super::HEADROOM_TRADE_REDUCTION_DB {
                -super::HEADROOM_TRADE_RMS_DB
            } else {
                -super::RMS_TOLERANCE_DB
            }
        };
        let min_improvement_db =
            improvement_floor(current.scorecard.max_boost_db - candidate.scorecard.max_boost_db);
        let min_training_improvement_db =
            improvement_floor(current.training_max_boost_db - candidate.training_max_boost_db);
        let policy = QualityGatePolicy {
            min_held_out_improvement_db: min_improvement_db,
            ..Default::default()
        };
        let (_, training_gate) = evaluate_training_preset_switch(
            &training_pre,
            &training_post,
            evaluation,
            QualityGatePolicy::default(),
            min_training_improvement_db,
        )
        .map_err(anyhow::Error::msg)?;
        let scorecard = evaluate_acoustic_quality(
            &training_pre,
            &training_post,
            &held_pre,
            &held_post,
            None,
            evaluation,
            // The ratio of two complete transfers has its own phase and delay.
            // The absolute FIR latency of either preset cannot calibrate that ratio.
            Default::default(),
        )
        .map_err(anyhow::Error::msg)?;
        let gate = evaluate_quality_gate(&scorecard, policy, true);
        Ok(Self::Evaluated(Box::new(ComparedPresets {
            current_dsp_identity_version: current.frozen_graph.dsp_identity_version,
            current_dsp_sha256: current.frozen_graph.dsp_sha256.clone(),
            candidate_dsp_identity_version: candidate.frozen_graph.dsp_identity_version,
            candidate_dsp_sha256: candidate.frozen_graph.dsp_sha256.clone(),
            captures_sha256: current.captures_sha256.clone(),
            min_improvement_db,
            min_training_improvement_db,
            training_gate,
            training_order,
            reserved_order,
            scorecard,
            gate,
        })))
    }

    pub(super) fn markdown_summary(&self) -> String {
        let Self::Evaluated(result) = self else {
            return "unavailable".into();
        };
        let reserved = result
            .scorecard
            .held_out
            .as_ref()
            .map(|r| format!("{:+.3} dB", r.improvement_median_db))
            .unwrap_or_else(|| "unmeasured".into());
        let bass_loss = result
            .scorecard
            .useful_output
            .iter()
            .filter_map(|r| r.bass_unexplained_loss_rms_db)
            .reduce(f64::max)
            .map(|v| format!("{v:.3} dB"))
            .unwrap_or_else(|| "unmeasured".into());
        format!(
            "fit {:+.3} dB, reserved {reserved}, worst bass loss {bass_loss} ({})",
            result.scorecard.training.improvement_median_db,
            if result.passed() { "pass" } else { "fail" }
        )
    }

    pub(super) fn qualify(
        &self,
        status: CandidateRecommendationStatus,
    ) -> CandidateRecommendationStatus {
        if !status.is_recommended() {
            return status;
        }
        match self {
            Self::Unavailable { .. } => CandidateRecommendationStatus::PresetComparisonUnavailable,
            Self::Evaluated(result) if !result.passed() => {
                CandidateRecommendationStatus::FixedLevelPresetGateFailed
            }
            Self::Evaluated(_) => status,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roomeq_qa::acoustic::FrozenGraphReceipt;
    use roomeq_model::Curve;

    fn scenario() -> AcousticCorpusScenario {
        serde_json::from_value(serde_json::json!({
            "id": "direct", "tier": "pr", "provenance": "synthetic",
            "topology": "stereo", "config": "fixture.json", "sample_rate": 48000.0,
            "evaluation_band_hz": [25.0, 800.0], "schroeder_hz": 200.0
        }))
        .unwrap()
    }

    fn variant(shape: f64, trim: f64) -> VariantEvaluation {
        let curve = |scale: f64| Curve {
            freq: vec![25.0, 50.0, 100.0, 200.0, 400.0, 800.0].into(),
            spl: [4.0, -4.0, 4.0, -4.0, 4.0, -4.0]
                .map(|db| trim + scale * db)
                .to_vec()
                .into(),
            ..Default::default()
        };
        let pre = curve(1.0);
        let post = curve(shape);
        let playback_evidence = ["training", "held_out"]
            .into_iter()
            .map(|partition| FinalPhysicalSeatPlayback {
                seat_label: Some(format!("{partition}-position")),
                partition: partition.into(),
                logical_input: "L".into(),
                seat_index: 0,
                physical_outputs: vec!["L".into()],
                baseline: pre.clone(),
                delivered: post.clone(),
                baseline_support: Vec::new(),
                delivered_support: Vec::new(),
            })
            .collect();
        let scorecard = evaluate_acoustic_quality(
            std::slice::from_ref(&pre),
            std::slice::from_ref(&post),
            std::slice::from_ref(&pre),
            std::slice::from_ref(&post),
            None,
            QualityEvaluationConfig {
                min_freq_hz: 25.0,
                max_freq_hz: 800.0,
                schroeder_hz: Some(200.0),
                normalize_level: true,
            },
            Default::default(),
        )
        .unwrap();
        VariantEvaluation {
            fixed_level_output_loss: Default::default(),
            frozen_graph: FrozenGraphReceipt {
                target_files: Default::default(),
                global_replay_limitation: None,
                dsp_identity_version: roomeq_model::DspIdentityVersion::CURRENT,
                dsp_sha256: format!("shape={shape},trim={trim}"),
                bundle_json_sha256: String::new(),
                bundle_path: None,
            },
            captures_sha256: "same physical sweeps".into(),
            training_max_boost_db: scorecard.max_boost_db,
            selected_seed: None,
            playback_evidence,
            seed_distribution: None,
            scorecard,
            robustness: None,
        }
    }

    #[test]
    fn fixed_source_level_exposes_loss_hidden_by_the_candidates_own_baseline() {
        let current = variant(1.0, 0.0);
        let candidate = variant(0.7, -6.0);
        assert!(
            evaluate_quality_gate(&candidate.scorecard, QualityGatePolicy::default(), true).passed
        );
        let comparison = PresetComparison::evaluate(&scenario(), &current, &candidate);
        let PresetComparison::Evaluated(result) = &comparison else {
            panic!("{comparison:?}")
        };
        assert!(
            result
                .gate
                .violations
                .iter()
                .any(|v| v == "unexplained_bass_output_loss")
        );
        assert!(
            result
                .scorecard
                .useful_output
                .iter()
                .all(|row| row.unexplained_loss_rms_db > 4.5)
        );
        assert!(comparison.markdown_summary().contains("(fail)"));
        assert_eq!(
            comparison.qualify(CandidateRecommendationStatus::RecommendedForSyntheticControl),
            CandidateRecommendationStatus::FixedLevelPresetGateFailed
        );
        assert_eq!(
            comparison.qualify(CandidateRecommendationStatus::NoHeldOutEvidence),
            CandidateRecommendationStatus::NoHeldOutEvidence
        );
    }

    #[test]
    fn matches_reordered_rows_and_refuses_changed_captures_seats_or_duplicates() {
        let current = variant(1.0, 0.0);
        let mut candidate = variant(0.7, 0.0);
        candidate.playback_evidence.reverse();
        let recommended = CandidateRecommendationStatus::RecommendedForSyntheticControl;
        let compare = |candidate: &VariantEvaluation| {
            PresetComparison::evaluate(&scenario(), &current, candidate).qualify(recommended)
        };
        assert_eq!(compare(&candidate), recommended);
        candidate.captures_sha256 = "different measurements".into();
        assert_eq!(
            compare(&candidate),
            CandidateRecommendationStatus::PresetComparisonUnavailable
        );
        candidate.captures_sha256 = current.captures_sha256.clone();
        candidate.playback_evidence[0].seat_label = None;
        assert_eq!(
            compare(&candidate),
            CandidateRecommendationStatus::PresetComparisonUnavailable
        );
        candidate.playback_evidence[0] = candidate.playback_evidence[1].clone();
        assert_eq!(
            compare(&candidate),
            CandidateRecommendationStatus::PresetComparisonUnavailable
        );
        let mut changed_global = variant(0.7, 0.0);
        changed_global.frozen_graph.global_replay_limitation = Some("missing ear transfer".into());
        assert_eq!(
            compare(&changed_global),
            CandidateRecommendationStatus::PresetComparisonUnavailable
        );
        let mut bounded = variant(0.7, 0.0);
        bounded.playback_evidence[0].delivered_support.push(serde_json::from_value(serde_json::json!({
            "physical_output": "sub", "measured_band_hz": [25.0, 200.0], "omitted_band_hz": [250.0, 800.0],
            "acoustic_bound": {"partition":"training", "seat_index":0, "band_hz":[200.0, 2000.0],
                              "max_spl_db": -60.0, "evidence_id":"fixture"},
            "max_sum_omitted_amplitude_ratio": 0.001, "max_magnitude_uncertainty_db": 0.009,
            "max_phase_uncertainty_deg": 0.06
        })).unwrap());
        assert_eq!(
            compare(&bounded),
            CandidateRecommendationStatus::PresetComparisonUnavailable
        );
        bounded.playback_evidence[0].delivered_support[0].omitted_band_hz = [1000.0, 1800.0];
        assert_eq!(compare(&bounded), recommended);
    }

    #[test]
    fn preserves_headroom_trade_and_keeps_reserved_boost_out_of_training_gate() {
        let mut current = variant(0.7, 0.0);
        let candidate = variant(0.7, 0.0);
        // Only the reserved rows show lower peak demand for the replacement.
        current.scorecard.max_boost_db = candidate.scorecard.max_boost_db + 1.5;
        let comparison = PresetComparison::evaluate(&scenario(), &current, &candidate);
        let PresetComparison::Evaluated(result) = &comparison else {
            panic!("{comparison:?}")
        };
        assert_eq!(
            result.min_improvement_db,
            -super::super::HEADROOM_TRADE_RMS_DB
        );
        assert_eq!(
            result.min_training_improvement_db,
            -super::super::RMS_TOLERANCE_DB
        );
        assert!(result.passed());
        let recommended = CandidateRecommendationStatus::RecommendedForSyntheticControl;
        assert_eq!(comparison.qualify(recommended), recommended);
    }
}
