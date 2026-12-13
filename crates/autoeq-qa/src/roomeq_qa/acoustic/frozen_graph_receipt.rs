use super::evaluate::evaluate_robustness;
use super::helpers::replay_qa_partition;
use super::helpers::sha256_hex;
use super::helpers::temporal_quality_evidence;
use super::output_loss::OutputLossReport;
use super::types::FrozenGraphReceipt;
use super::types::VariantEvaluation;
use super::types::align_held_out_captures;
use anyhow::{Context, Result, anyhow};
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::DspIdentityVersion;
use roomeq_model::quality::{
    AcousticCorpusScenario, QualityEvaluationConfig, evaluate_acoustic_quality,
};
use roomeq_workflow::load_curve_from_csv_with_frequency_samples;
use std::path::Path;

pub(super) fn freeze_graph(
    result: &mut RoomOptimizationResult,
    config: &roomeq_model::RoomConfig,
    sample_rate: f64,
    source_dir: &Path,
    graph_dir: Option<&Path>,
    case: &str,
    variant: &str,
) -> Result<(FrozenGraphReceipt, tempfile::TempDir)> {
    let prefix = format!("{case}-{variant}-");
    let mut builder = tempfile::Builder::new();
    builder.prefix(&prefix);
    let directory = if let Some(parent) = graph_dir {
        std::fs::create_dir_all(parent)?;
        builder.tempdir_in(parent)?
    } else {
        builder.tempdir()?
    };
    let path = directory.path().join("graph.json");
    let events = roomeq_workflow::final_ledger::ReconciliationEvents {
        final_acceptance: result.metadata.correction_acceptance.clone(),
        ..Default::default()
    };
    roomeq_workflow::save_output_bundle_with_resources_and_prepare(
        &mut result.to_dsp_chain_output(),
        &path,
        source_dir,
        &mut |graph, _| {
            roomeq_workflow::final_ledger::finalize_native_output(
                graph,
                &result.metadata.provisional_decisions,
                &events,
                Some(config),
            )
            .map_err(Into::into)
        },
    )
    .map_err(|error| anyhow!("{error}"))?;
    let bundle =
        roomeq_workflow::load_output_bundle_frozen(&path).map_err(|error| anyhow!("{error}"))?;
    let dsp_sha256 = bundle.dsp_sha256(sample_rate)?;
    let bundle_json_sha256 = bundle.raw_graph_sha256().to_owned();
    let target_files = super::output_loss::target_files(&bundle)?;
    // Seat replay takes file paths. Give it only the FIR bytes verified with
    // this graph, even if a retained package is moved during a long run.
    let replay_assets = tempfile::tempdir_in(source_dir)?;
    for resource in bundle.resources() {
        let replay_path = replay_assets.path().join(resource.relative_path());
        std::fs::create_dir_all(replay_path.parent().context("FIR resource has no parent")?)?;
        std::fs::write(replay_path, resource.bytes())?;
    }
    let graph = bundle.output();
    let global_replay_limitation = super::preset_comparison::global_replay_limitation(graph);
    result.channels.clone_from(&graph.channels);
    result.metadata = graph
        .metadata
        .clone()
        .context("frozen acoustic preset has no optimization metadata")?;
    let bundle_path = graph_dir.map(|_| directory.keep().join("graph.json"));
    Ok((
        FrozenGraphReceipt {
            dsp_identity_version: DspIdentityVersion::CURRENT,
            dsp_sha256,
            bundle_json_sha256,
            target_files,
            global_replay_limitation,
            bundle_path,
        },
        replay_assets,
    ))
}

pub(super) fn score_frozen_variant(
    scenario: &AcousticCorpusScenario,
    room_config: &roomeq_model::RoomConfig,
    training_captures: &[roomeq_workflow::room_optimization::seat_replay::Capture],
    result: RoomOptimizationResult,
    frozen_graph: FrozenGraphReceipt,
    replay_assets: &Path,
    variant: &str,
) -> Result<VariantEvaluation> {
    let loaded_held_out: Vec<_> = scenario
        .held_out
        .iter()
        .map(|measurement| {
            load_curve_from_csv_with_frequency_samples(&measurement.path, usize::MAX).map_err(
                |error| {
                    anyhow!(
                        "failed to load held-out curve '{}' for '{}': {error}",
                        measurement.path.display(),
                        scenario.id
                    )
                },
            )
        })
        .collect::<Result<_>>()?;
    let multi_output = room_config
        .system
        .as_ref()
        .is_some_and(|system| system.subwoofers.is_some())
        || room_config
            .speakers
            .values()
            .any(|speaker| !matches!(speaker, roomeq_model::SpeakerConfig::Single(_)));
    let (reserved_measurements, held_seat_labels) =
        align_held_out_captures(&scenario.held_out, &loaded_held_out, multi_output)?;

    let mut channel_names: Vec<_> = result.channel_results.keys().cloned().collect();
    if !loaded_held_out.is_empty()
        && (result
            .metadata
            .bass_management
            .as_ref()
            .and_then(|bass| bass.routing_graph.as_ref())
            .is_some()
            || result
                .channels
                .values()
                .any(|chain| chain.drivers.is_some()))
    {
        anyhow::ensure!(
            held_seat_labels.is_some(),
            "physical multi-output replay requires named held-out seats"
        );
    }
    if !scenario.channels.is_empty() {
        channel_names.retain(|name| scenario.channels.contains(name));
    }
    channel_names.sort();
    if channel_names.is_empty() {
        return Err(anyhow!(
            "scenario '{}' selected no {variant} result channels",
            scenario.id
        ));
    }
    let training_physical =
        roomeq_workflow::room_optimization::seat_replay::training_physical_captures(
            training_captures,
            &result,
        )
        .map_err(|error| anyhow!(error.to_string()))?;
    let held_physical = reserved_measurements.into_iter().collect();
    let captures_sha256 = sha256_hex(&serde_json::to_vec(&(
        "roomeq-acoustic-physical-captures-v1",
        &training_physical,
        &held_physical,
    ))?);
    let mut playback_evidence = replay_qa_partition(
        &result,
        replay_assets,
        room_config,
        &training_physical,
        &channel_names,
        scenario.sample_rate,
        "training",
    )?;
    for seat in &mut playback_evidence {
        seat.seat_label = roomeq_workflow::room_optimization::seat_replay::training_seat_label(
            training_captures,
            &seat.logical_input,
            seat.seat_index,
        );
    }
    let training_pre: Vec<_> = playback_evidence
        .iter()
        .map(|seat| seat.baseline.clone())
        .collect();
    let training_post: Vec<_> = playback_evidence
        .iter()
        .map(|seat| seat.delivered.clone())
        .collect();

    let mut held_out_pre = Vec::new();
    let mut held_out_post = Vec::new();
    for mut seat in replay_qa_partition(
        &result,
        replay_assets,
        room_config,
        &held_physical,
        &channel_names,
        scenario.sample_rate,
        "held_out",
    )? {
        seat.seat_label = held_seat_labels
            .as_ref()
            .and_then(|labels| labels.get(seat.seat_index))
            .cloned();
        held_out_pre.push(seat.baseline.clone());
        held_out_post.push(seat.delivered.clone());
        playback_evidence.push(seat);
    }

    let training_input_names: Vec<_> = playback_evidence
        .iter()
        .filter(|seat| seat.partition == "training")
        .map(|seat| seat.logical_input.clone())
        .collect();
    let temporal = temporal_quality_evidence(
        &result,
        &training_input_names,
        &training_pre,
        &training_post,
        scenario.sample_rate,
    );
    let evaluation = QualityEvaluationConfig {
        min_freq_hz: scenario.evaluation_band_hz[0],
        max_freq_hz: scenario.evaluation_band_hz[1],
        schroeder_hz: scenario.schroeder_hz,
        normalize_level: true,
    };
    let scorecard = evaluate_acoustic_quality(
        &training_pre,
        &training_post,
        &held_out_pre,
        &held_out_post,
        None,
        evaluation,
        temporal.clone(),
    )
    .map_err(|error| anyhow!(error))
    .with_context(|| {
        format!(
            "{variant} quality scoring failed for scenario '{}'",
            scenario.id
        )
    })?;
    let fixed_level_output_loss = OutputLossReport::evaluate(
        &playback_evidence,
        &result.channels,
        result
            .metadata
            .bass_management
            .as_ref()
            .and_then(|bass| bass.routing_graph.as_ref()),
        evaluation,
        frozen_graph.global_replay_limitation.as_deref(),
    )?;
    let training_max_boost_db = if held_out_pre.is_empty() {
        scorecard.max_boost_db
    } else {
        evaluate_acoustic_quality(
            &training_pre,
            &training_post,
            &[],
            &[],
            None,
            evaluation,
            temporal.clone(),
        )
        .map_err(anyhow::Error::msg)?
        .max_boost_db
    };
    let robustness = evaluate_robustness(
        scenario,
        &result,
        replay_assets,
        &channel_names,
        room_config,
        &training_physical,
        &held_physical,
        &playback_evidence,
        &scorecard,
        temporal,
    )?;
    Ok(VariantEvaluation {
        fixed_level_output_loss,
        frozen_graph,
        captures_sha256,
        training_max_boost_db,
        selected_seed: result
            .metadata
            .qa_seed_distribution
            .as_ref()
            .map(|distribution| distribution.selected_seed)
            .or(room_config.optimizer.seed),
        playback_evidence,
        seed_distribution: result.metadata.qa_seed_distribution,
        scorecard,
        robustness,
    })
}
