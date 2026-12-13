use super::apply::apply_deterministic_measurement_noise;
use super::apply::apply_head_position_perturbation;
use super::frozen_graph_receipt::freeze_graph;
use super::frozen_graph_receipt::score_frozen_variant;
use super::helpers::graph_reference;
use super::helpers::head_position_evidence_label;
use super::helpers::level_error_sign;
use super::helpers::replay_qa_partition;
use super::types::RobustnessPlayback;
use super::types::RobustnessSummary;
use super::types::VariantEvaluation;
use anyhow::{Context, Result, anyhow};
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::Curve;
use roomeq_model::quality::{
    AcousticCorpusScenario, AcousticQualityScorecard, QualityEvaluationConfig,
    TemporalQualityEvidence, evaluate_acoustic_quality,
};
use roomeq_workflow::load_config;
use std::path::Path;

pub(super) fn evaluate_variant(
    scenario: &AcousticCorpusScenario,
    override_config: Option<&Path>,
    variant: &str,
    graph_dir: Option<&Path>,
    report_directory: &Path,
) -> Result<VariantEvaluation> {
    let (room_config, _, _validation) = load_config(&scenario.config, override_config)
        .with_context(|| format!("failed to load {variant} scenario '{}'", scenario.id))?;
    let training_captures =
        roomeq_workflow::room_optimization::seat_replay::capture_training(&room_config)
            .map_err(|error| anyhow!(error.to_string()))?;
    // Seed selection and finalization must finish before any reserved response is scored.
    let scratch = tempfile::tempdir()?;
    let mut result =
        crate::roomeq_qa::optimize_room(&room_config, scenario.sample_rate, Some(scratch.path()))
            .with_context(|| {
            format!(
                "{variant} optimization failed for scenario '{}'",
                scenario.id
            )
        })?;
    let (mut frozen_graph, replay_assets) = freeze_graph(
        &mut result,
        &room_config,
        scenario.sample_rate,
        scratch.path(),
        graph_dir,
        &scenario.id,
        variant,
    )
    .with_context(|| format!("failed to freeze {variant} graph for '{}'", scenario.id))?;
    if let Some(path) = &mut frozen_graph.bundle_path {
        *path = graph_reference(path, report_directory)?;
    }
    score_frozen_variant(
        scenario,
        &room_config,
        &training_captures,
        result,
        frozen_graph,
        replay_assets.path(),
        variant,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_robustness(
    scenario: &AcousticCorpusScenario,
    result: &RoomOptimizationResult,
    asset_dir: &Path,
    channel_names: &[String],
    room_config: &roomeq_model::RoomConfig,
    training_physical: &std::collections::BTreeMap<String, Vec<Curve>>,
    held_physical: &std::collections::BTreeMap<String, Vec<Curve>>,
    nominal_playback: &[roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback],
    baseline: &AcousticQualityScorecard,
    temporal: TemporalQualityEvidence,
) -> Result<Option<RobustnessSummary>> {
    let Some(config) = scenario.robustness.as_ref() else {
        return Ok(None);
    };
    let use_held_out = !held_physical.is_empty();
    let held_labels: Vec<_> = scenario
        .held_out
        .iter()
        .filter_map(|capture| capture.seat_id.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let base_physical = if use_held_out {
        held_physical
    } else {
        training_physical
    };
    let base_metrics = if use_held_out {
        baseline
            .held_out
            .as_ref()
            .ok_or_else(|| anyhow!("robustness expected held-out baseline metrics"))?
    } else {
        &baseline.training
    };
    let seat_count = base_physical.values().map(Vec::len).max().unwrap_or(0);
    anyhow::ensure!(seat_count > 0, "robustness has no physical seat captures");

    let mut worst_weighted_rms_delta_db = f64::NEG_INFINITY;
    let mut worst_p95_delta_db = f64::NEG_INFINITY;
    let mut head_position_worst_weighted_rms_delta_db =
        config.head_position.as_ref().map(|_| f64::NEG_INFINITY);
    let mut head_position_timing_evidence_available = true;
    let mut all_finite = true;
    let mut playback_evidence = Vec::new();
    for seed in &config.seeds {
        // Seat dropout: rescore a seed-derived subset so a missing listening
        // position cannot silently pass. At least one curve is always kept.
        let drop_count = config
            .seat_dropout_fraction
            .map(|fraction| (seat_count as f64 * fraction).floor() as usize)
            .unwrap_or(0)
            .min(seat_count.saturating_sub(1));
        let drop_start = if drop_count == 0 {
            usize::MAX
        } else {
            (*seed as usize) % seat_count
        };
        let kept: Vec<usize> = (0..seat_count)
            .filter(|index| {
                drop_count == 0 || (index.wrapping_sub(drop_start) % seat_count) >= drop_count
            })
            .collect();
        let mut noisy_pre = Vec::with_capacity(kept.len());
        let mut noisy_post = Vec::with_capacity(kept.len());
        let mut noisy_physical = base_physical.clone();
        for (index, noisy) in noisy_physical.values_mut().flatten().enumerate() {
            apply_deterministic_measurement_noise(
                noisy,
                seed.wrapping_add(index as u64),
                config.noise_peak_db,
                config.coherence_floor,
            );
            // SPL calibration error: a deterministic per-curve level offset
            // with a seed-derived sign, modelling a re-capture at a slightly
            // different gain.
            if let Some(level_error_db) = config.level_calibration_error_db {
                let sign = if level_error_sign(*seed, index as u64) {
                    1.0
                } else {
                    -1.0
                };
                for value in &mut noisy.spl {
                    *value += sign * level_error_db;
                }
            }
            if let Some(head_position) = config.head_position.as_ref() {
                let timing_applied = apply_head_position_perturbation(
                    noisy,
                    seed.wrapping_add(index as u64),
                    head_position,
                    scenario.schroeder_hz,
                );
                head_position_timing_evidence_available &= timing_applied;
            }
        }
        let mut perturbed_config = room_config.clone();
        // The same bounded SPL perturbation can also affect an unmeasured
        // branch. Inflate, rather than silently reuse, its acoustic upper bound.
        let bound_margin_db =
            config.noise_peak_db.abs() + config.level_calibration_error_db.unwrap_or(0.0).abs();
        for bounds in perturbed_config
            .optimizer
            .upper_band_acoustic_bounds
            .values_mut()
        {
            for bound in bounds {
                bound.max_spl_db += bound_margin_db;
                bound.evidence_id = format!(
                    "{};qa_noise_seed={seed};upper_margin_db={bound_margin_db}",
                    bound.evidence_id
                );
            }
        }
        let mut retained_playback = Vec::new();
        for mut seat in replay_qa_partition(
            result,
            asset_dir,
            &perturbed_config,
            &noisy_physical,
            channel_names,
            scenario.sample_rate,
            if use_held_out { "held_out" } else { "training" },
        )? {
            if kept.contains(&seat.seat_index) {
                if use_held_out {
                    seat.seat_label = held_labels.get(seat.seat_index).cloned();
                } else {
                    seat.seat_label = nominal_playback
                        .iter()
                        .find(|original| {
                            original.partition == "training"
                                && original.logical_input == seat.logical_input
                                && original.seat_index == seat.seat_index
                        })
                        .and_then(|original| original.seat_label.clone());
                }
                noisy_pre.push(seat.baseline.clone());
                noisy_post.push(seat.delivered.clone());
                retained_playback.push(seat);
            }
        }
        playback_evidence.push(RobustnessPlayback {
            seed: *seed,
            seats: retained_playback,
        });
        let scorecard = evaluate_acoustic_quality(
            &noisy_pre,
            &noisy_post,
            &[],
            &[],
            None,
            QualityEvaluationConfig {
                min_freq_hz: scenario.evaluation_band_hz[0],
                max_freq_hz: scenario.evaluation_band_hz[1],
                schroeder_hz: scenario.schroeder_hz,
                normalize_level: true,
            },
            temporal.clone(),
        )
        .map_err(|error| anyhow!(error))?;
        worst_weighted_rms_delta_db = worst_weighted_rms_delta_db.max(
            scorecard.training.post_weighted_rms_median_db
                - base_metrics.post_weighted_rms_median_db,
        );
        worst_p95_delta_db = worst_p95_delta_db.max(
            scorecard.training.post_p95_abs_residual_db - base_metrics.post_p95_abs_residual_db,
        );
        if let Some(worst_delta) = head_position_worst_weighted_rms_delta_db.as_mut() {
            *worst_delta = (*worst_delta).max(
                scorecard.training.post_weighted_rms_median_db
                    - base_metrics.post_weighted_rms_median_db,
            );
        }
        all_finite &= scorecard.finite;
    }
    let head_position_evidence = head_position_evidence_label(
        config.head_position.as_ref(),
        head_position_timing_evidence_available,
    );
    Ok(Some(RobustnessSummary {
        playback_evidence,
        run_count: config.seeds.len(),
        seeds: config.seeds.clone(),
        noise_peak_db: config.noise_peak_db,
        coherence_floor: config.coherence_floor,
        level_error_db: config.level_calibration_error_db,
        dropout_fraction: config.seat_dropout_fraction,
        worst_weighted_rms_delta_db,
        worst_p95_delta_db,
        head_position_evidence: head_position_evidence.to_string(),
        head_position_level_db: config.head_position.as_ref().map(|value| value.level_db),
        head_position_timing_ms: config.head_position.as_ref().map(|value| value.timing_ms),
        head_position_timing_evidence_available,
        head_position_worst_weighted_rms_delta_db: head_position_worst_weighted_rms_delta_db
            .filter(|value| value.is_finite()),
        all_finite,
    }))
}
