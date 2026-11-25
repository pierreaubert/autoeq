//! Isolated finalizer replay of a fixed subwoofer timing proposal on the large FEM room.

// Rust guideline compliant 2026-10-09

use super::*;
use anyhow::{Context, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

mod configured_gain_delay;

const RATE: f64 = 48_000.0;
const SEED: u64 = 424_283;
const STOCK_DSP: &str = "8469ac4609637894d3e74946ba68668614fe095f0e92c1119c5bd8e8705b5c02";

fn stage_fitting_data(directory: &Path) -> anyhow::Result<BTreeMap<String, String>> {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data_tests/roomeq");
    let room = fixtures.join("generate/fem/large_multi_seat_2_1");
    fs::create_dir(directory)?;
    let mut files = BTreeMap::new();
    let mut copy = |path: PathBuf| -> anyhow::Result<()> {
        let name = path.file_name().context("missing fixture filename")?;
        let bytes = fs::read(&path)?;
        fs::write(directory.join(name), &bytes)?;
        files.insert(
            name.to_string_lossy().into_owned(),
            autoeq_artifacts::sha256_hex(&bytes),
        );
        Ok(())
    };
    copy(room.join("config.json"))?;
    copy(fixtures.join("acoustic_corpus/qa_optimizer_robust_multiseat.json"))?;
    for speaker in ["left", "right", "subwoofer"] {
        for seat in 0..3 {
            copy(room.join(format!("{speaker}_lp{seat}.csv")))?;
        }
    }
    ensure!(
        files["config.json"] == "05f18851e21327eb5525492ea07adb34c7367d987eca8199322f71d193018245"
            && files["qa_optimizer_robust_multiseat.json"]
                == "cdd6ee524563cdac867031e97a7b2f10ff510fbe2a05854a0c4e724c87063fd0",
        "inspect changed fixture configuration for response paths before repeating the study"
    );
    Ok(files)
}

fn retime_sub_output(
    result: &mut RoomOptimizationResult,
    samples: u32,
    inverted: bool,
) -> anyhow::Result<()> {
    let bass = result
        .metadata
        .bass_management
        .as_mut()
        .context("missing bass management")?;
    let [output] = bass.sub_outputs.as_mut_slice() else {
        anyhow::bail!("expected one physical subwoofer");
    };
    ensure!(
        output.output_role == "Sub1"
            && !output.polarity_inverted
            && (output.delay_ms - 18.0).abs() < 1e-9,
        "unexpected starting subwoofer controls"
    );
    let optimization = bass
        .optimization
        .as_mut()
        .context("missing optimizer controls")?;
    let [selected] = optimization.sub_output_results.as_mut_slice() else {
        anyhow::bail!("expected one selected subwoofer");
    };
    ensure!(
        selected.output_role == output.output_role
            && selected.delay_ms == output.delay_ms
            && selected.polarity_inverted == output.polarity_inverted,
        "selected subwoofer differs from the published control"
    );
    let graph = bass.routing_graph.as_mut().context("missing routes")?;
    let mut sources = Vec::new();
    for route in graph
        .routes
        .iter_mut()
        .filter(|route| route.destination == "Sub1")
    {
        ensure!(
            route.route_kind == "redirected_bass_lowpass_to_sub"
                && !route.polarity_inverted
                && (route.delay_ms - output.delay_ms).abs() < 1e-9,
            "sub route has additional timing or polarity controls"
        );
        sources.push(route.source_channel.as_str());
        if samples != 864 {
            route.delay_ms = f64::from(samples) * 1000.0 / RATE;
        }
        route.polarity_inverted = inverted;
    }
    sources.sort_unstable();
    ensure!(
        sources == ["L", "R"],
        "expected both main inputs to feed Sub1"
    );
    if samples != 864 {
        output.delay_ms = f64::from(samples) * 1000.0 / RATE;
        selected.delay_ms = output.delay_ms;
    }
    output.polarity_inverted = inverted;
    selected.polarity_inverted = inverted;
    Ok(())
}

fn replay_setting(
    published: &RoomOptimizationResult,
    context: &TrialEvaluationContext<'_>,
    directory: &Path,
    name: &str,
    samples: u32,
    inverted: bool,
) -> anyhow::Result<Value> {
    let mut candidate = published.clone();
    candidate.finalized_decisions = None;
    retime_sub_output(&mut candidate, samples, inverted)?;
    let graph = candidate.to_dsp_chain_output();
    let identity = roomeq_export::canonical_dsp_identity(&graph, RATE, &[])?.dsp_identity;
    if samples == 864 {
        ensure!(
            identity == STOCK_DSP,
            "isolated control differs from the frozen current preset: {identity}"
        );
    }
    let yaml =
        roomeq_export::render_dsp_graph(&graph, roomeq_export::ExportFormat::CamillaDsp, RATE)?;
    fs::write(directory.join(format!("{name}.yaml")), &yaml)?;
    let policy = &context.config.optimizer.finalization;
    // The proposed graph already has its correction removed. Pass it through
    // the normal rebuild at unity to preserve the controls under study.
    let sub_roles = candidate
        .channels
        .keys()
        .filter(|role| is_subwoofer_channel(context.config, role))
        .cloned()
        .collect();
    let prepared = prepare_candidate(
        &candidate,
        (1.0, 1.0),
        &sub_roles,
        context.config,
        context.held_out,
        RATE,
        context.dir,
        context.store,
    )?;
    let prepared_graph = prepared.result.to_dsp_chain_output();
    let prepared_identity =
        roomeq_export::canonical_dsp_identity(&prepared_graph, RATE, &[])?.dsp_identity;
    let prepared_yaml = roomeq_export::render_dsp_graph(
        &prepared_graph,
        roomeq_export::ExportFormat::CamillaDsp,
        RATE,
    )?;
    fs::write(
        directory.join(format!("{name}-prepared.yaml")),
        &prepared_yaml,
    )?;
    let electrical = prepared.electrical.clone();
    let demand = physical_requirements_value(&prepared.physical);

    // The selector can stop at the crossover. Record the seat and electrical
    // evidence on the rebuilt preset independently of that decision.
    let mut seats = prepared.result.clone();
    let seat_error = seat_replay::validate_candidate_final_seats(
        &mut seats,
        context.original,
        context.captures,
        context.held_out,
        context.config,
        RATE,
        context.dir,
    )
    .err()
    .map(|error| error.to_string());
    let seat_report = seats
        .metadata
        .correction_acceptance
        .as_ref()
        .context("missing fitting-seat acceptance")?;
    let quality = seat_report
        .acoustic_quality
        .as_ref()
        .context("missing fitting-seat replay")?;
    let mut correlated = prepared.result.clone();
    let bass_error = seat_replay::validate_final_correlated_bass(
        &mut correlated,
        context.captures,
        context.held_out,
        context.config,
        RATE,
        context.dir,
    )
    .err()
    .map(|error| error.to_string());
    let correlated_stage = seat_replay::correlated_bass_stage(
        &correlated,
        context.captures,
        context.config,
        RATE,
        context.dir,
    );
    let trial = evaluate_prepared_trial(
        context,
        &Ok(prepared),
        ((0.0, 0.0, "output", 0.0, None), false),
        None,
    )?
    .context("missing structural trial")?;
    let reason = trial
        .check
        .diagnostic
        .as_deref()
        .map(serde_json::from_str::<Value>)
        .transpose()?;
    Ok(json!({
        "arm": name, "sub_delay_samples": samples, "sub_polarity_inverted": inverted, "proposed_dsp_sha256": identity,
        "camilladsp_yaml_sha256": autoeq_artifacts::sha256_hex(yaml.as_bytes()),
        "prepared_dsp_sha256": prepared_identity,
        "prepared_camilladsp_yaml_sha256": autoeq_artifacts::sha256_hex(prepared_yaml.as_bytes()),
        "selection_passed": trial.attempt.is_ok(), "selection_check": trial.check.id,
        "selection_reason": reason, "output_ceiling_dbfs": policy.output_ceiling_dbfs,
        "prepared_electrical_outputs": electrical, "declared_physical_requirements": demand,
        "independent_seat_error": seat_error, "independent_useful_output": quality.useful_output,
        "independent_seat_failure_checks": roomeq_engine::quality::runtime_acceptance_failure_checks(seat_report),
        "independent_correlated_error": bass_error, "independent_correlated_stage": correlated_stage,
    }))
}

#[test]
#[ignore = "isolated FEM research; set ROOMEQ_TIMING_STUDY_DIR to a fresh path"]
fn large_room_structural_timing_finalizer() -> anyhow::Result<()> {
    with_fitting_session("ROOMEQ_TIMING_STUDY_DIR", run_timing_study)
}

fn with_fitting_session(
    variable: &str,
    study: impl FnOnce(
        &Path,
        &BTreeMap<String, String>,
        &RoomOptimizationResult,
        &TrialEvaluationContext<'_>,
    ) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let directory =
        PathBuf::from(std::env::var_os(variable).with_context(|| format!("missing {variable}"))?);
    fs::create_dir(&directory).with_context(|| format!("create fresh {}", directory.display()))?;
    let inputs = directory.join("inputs");
    let hashes = stage_fitting_data(&inputs)?;
    let assets = directory.join("solver-assets");
    fs::create_dir(&assets)?;
    let (mut config, _, _) = crate::config_loader::load_config(
        &inputs.join("config.json"),
        Some(&inputs.join("qa_optimizer_robust_multiseat.json")),
    )?;
    config.optimizer.seed = Some(SEED);
    let published = crate::optimize_room(&config, RATE, None, Some(&assets))?;
    let (normalized, _) = input_snapshot::normalize_seat_identity(&config);
    let config = input_snapshot::freeze(&normalized)?;
    let captures = seat_replay::capture_training(&config)?;
    let held_out = HashMap::new();
    let store = autoeq_artifacts::FsArtifactStore::new();
    let mut original = optimize_room_impl_with_frequency_samples(
        &config,
        RATE,
        Some(&assets),
        None,
        None,
        &store,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )?;
    room_optimization_result::record_peq_candidates(&mut original, &config);
    validation_scorecard::attach_validation_scorecard(
        &mut original,
        &held_out,
        RATE,
        roomeq_model::auto_tune::resolved_schroeder_hz(&config.optimizer),
        config.optimizer.processing_mode.clone(),
    )?;
    let comparison = seat_replay::ConfiguredComparison::new(
        &original, &captures, &held_out, &config, RATE, &assets,
    );
    let context = TrialEvaluationContext {
        configured_comparison: &comparison,
        original: &original,
        captures: &captures,
        held_out: &held_out,
        config: &config,
        fs: RATE,
        dir: &assets,
        store: &store,
        diagnostic_trial: None,
        joint_trials: &[],
        allow_role_refinement: false,
        has_post_eq_alternative: false,
    };
    study(&directory, &hashes, &published, &context)
}

fn run_timing_study(
    directory: &Path,
    hashes: &BTreeMap<String, String>,
    published: &RoomOptimizationResult,
    context: &TrialEvaluationContext<'_>,
) -> anyhow::Result<()> {
    let mut trials = Vec::new();
    for (name, samples, inverted) in [
        ("control", 864, false),
        ("advance_24_samples", 840, false),
        ("inverted_2_5_ms", 120, true),
        ("zero_delay_control", 0, false),
    ] {
        trials.push(replay_setting(
            published, context, directory, name, samples, inverted,
        )?);
    }
    fs::write(
        directory.join("timing-finalization.json"),
        serde_json::to_vec_pretty(&json!({
            "scenario": "fem_large_multiseat_21", "variant": "current", "sample_rate_hz": RATE,
            "seed": SEED, "fitting_inputs_sha256": hashes, "reserved_responses_read": 0, "trials": trials,
        }))?,
    )?;
    Ok(())
}
