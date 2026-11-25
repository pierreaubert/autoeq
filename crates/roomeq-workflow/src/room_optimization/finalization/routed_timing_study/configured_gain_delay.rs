//! Training-only joint subwoofer gain and delay study on configured routes.

// Rust guideline compliant 2026-10-09

use super::super::delivered_peq_study::{finish_candidate, save_study_graph};
use super::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::io;
use std::process::Command;

#[derive(Clone, Copy, Deserialize, Serialize)]
struct Setting {
    index: usize,
    gain_db: i8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    send_tick: Option<i8>,
    delay_samples: u16,
    inverted: bool,
    eligible: bool,
}

#[derive(Deserialize)]
struct Screen {
    controls_sha256: String,
    trials: Vec<Setting>,
    ranked_indices: Vec<usize>,
}

fn receiver_phase(phase: &str, directory: &Path) -> anyhow::Result<()> {
    let script =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../qa/pilot/large_room_configured_sub.py");
    let mut command = Command::new("python3");
    command.arg(script).arg(phase).arg(directory);
    if let Some(binary) = std::env::var_os("ROOMEQ_CAMILLADSP_BIN") {
        command.arg("--camilladsp").arg(binary);
    }
    let output = command
        .output()
        .context("launch fitting-seat receiver study")?;
    ensure!(
        output.status.success(),
        "receiver phase {phase} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}

fn selected_settings(directory: &Path, independent: bool) -> anyhow::Result<Vec<Setting>> {
    let screen: Screen = serde_json::from_slice(&fs::read(directory.join("screen.json"))?)?;
    ensure!(
        screen.controls_sha256
            == autoeq_artifacts::sha256_hex(&fs::read(directory.join("controls.json"))?),
        "training screen used different controls"
    );
    ensure!(
        screen.trials.len() == 49 * 13 * 2,
        "incomplete training grid"
    );
    for (index, t) in screen.trials.iter().enumerate() {
        let tick = ((index / 2) % 13) as i8 - 6;
        let expected = if independent {
            (0, Some(tick))
        } else {
            (tick, None)
        };
        ensure!(
            t.index == index
                && (t.gain_db, t.send_tick) == expected
                && usize::from(t.delay_samples) == (index / 26) * 24
                && t.inverted == (index % 2 == 1),
            "unexpected controls at grid index {index}"
        );
    }
    let eligible: BTreeSet<_> = screen
        .trials
        .iter()
        .filter(|t| t.eligible)
        .map(|t| t.index)
        .collect();
    ensure!(
        eligible.len() == screen.ranked_indices.len()
            && eligible == screen.ranked_indices.iter().copied().collect(),
        "ranked settings differ from the training-eligible grid"
    );
    let mut selected = vec![screen.trials[12]]; // Configured 0 dB, 0 ms, original polarity.
    selected.extend(screen.ranked_indices.iter().map(|&i| screen.trials[i]));
    Ok(selected)
}

/// Relative L/R send gains for one redistribution tick.
///
/// The stereo routing matrix already applies the configured 0.5 send, so
/// the realized sends are `0.5 * relative` per side: tick 0 reproduces
/// 0.5/0.5, the sum stays at the configured total for every tick, and
/// negating the tick swaps the sides.
fn send_relative_gains(tick: i8) -> (f64, f64) {
    let step = f64::from(tick) / 8.0;
    (1.0 + step, 1.0 - step)
}

#[test]
fn send_redistribution_is_symmetric_and_sum_preserving() {
    assert_eq!(
        send_relative_gains(0),
        (1.0, 1.0),
        "zero redistribution is identity"
    );
    for tick in -6..=6i8 {
        let (left, right) = send_relative_gains(tick);
        assert!(
            left >= 0.25 && right >= 0.25,
            "sends stay nonnegative at tick {tick}"
        );
        assert!(
            (0.5 * left + 0.5 * right - 1.0).abs() < 1e-12,
            "configured total send is preserved at tick {tick}"
        );
        assert_eq!(
            send_relative_gains(-tick),
            (right, left),
            "swapping L and R negates the tick at {tick}"
        );
    }
    // Realized sends span the preregistered 0.125..=0.875 range.
    assert_eq!(0.5 * send_relative_gains(6).0, 0.875);
    assert_eq!(0.5 * send_relative_gains(6).1, 0.125);
}

fn configured_proposal(
    configured: &RoomOptimizationResult,
    context: &TrialEvaluationContext<'_>,
    setting: Setting,
) -> anyhow::Result<RoomOptimizationResult> {
    let mut candidate = configured.clone();
    candidate.finalized_decisions = None;
    let bass = configured
        .metadata
        .bass_management
        .as_ref()
        .context("missing configured routing")?;
    let [configured_output] = bass.sub_outputs.as_slice() else {
        anyhow::bail!("expected one configured physical sub");
    };
    let mut output = configured_output.clone();
    ensure!(
        output.output_role == "Sub1"
            && output.gain_db == 0.0
            && output.delay_ms == 0.0
            && !output.polarity_inverted,
        "configured subwoofer does not match the registered control"
    );
    output.gain_db = f64::from(setting.gain_db);
    output.headroom_contribution_db = output.gain_db;
    output.delay_ms = f64::from(setting.delay_samples) * 1000.0 / RATE;
    output.polarity_inverted = setting.inverted;
    let mut sources = Vec::new();
    if let Some(tick) = setting.send_tick {
        let group = bass
            .groups
            .iter()
            .find(|group| group.group_id == "lcr")
            .context("missing configured L/R group")?;
        let (left_gain, right_gain) = send_relative_gains(tick);
        for (role, relative_gain) in [("L", left_gain), ("R", right_gain)] {
            sources.push(roomeq_model::home_cinema::BassManagementSourceReport {
                source_channel: role.to_owned(),
                group_id: group.group_id.clone(),
                main_delay_ms: group.main_delay_ms,
                bass_route_delay_ms: group.bass_route_delay_ms,
                polarity_inverted: group.polarity_inverted,
                trim_db: group.trim_db + 20.0 * relative_gain.log10(),
                objective_before: None,
                objective_after: None,
                accepted: false,
                safety_restored: false,
                advisories: Vec::new(),
            });
        }
    }
    let mut controls = roomeq_engine::bass_management::joint_bass_management_report_from_parts(
        &bass.groups,
        &sources,
        std::slice::from_ref(&output),
    );
    // Preserve the pre-optimization splice measurements across every proposal.
    let splice = context
        .original
        .metadata
        .bass_management
        .as_ref()
        .and_then(|b| b.optimization.as_ref())
        .and_then(|o| o.crossover_cancellation.as_ref())
        .context("original configured splice evidence unavailable")?;
    controls.crossover_cancellation = Some(splice.clone());
    let mut rebuilt =
        roomeq_engine::home_cinema::bass_management_report_with_optimization_and_sample_rate(
            context.config,
            Some(output.gain_db),
            false,
            Some(controls),
            RATE,
        )
        .context("could not build configured routes")?;
    let retained = bass
        .routing_graph
        .as_ref()
        .context("missing configured routing graph")?;
    rebuilt
        .routing_graph
        .as_mut()
        .context("missing rebuilt routing graph")?
        .post_dsp_main_alignment_band_hz = retained.post_dsp_main_alignment_band_hz;
    candidate.metadata.bass_management = Some(rebuilt);
    Ok(candidate)
}

fn export_receiver_graph(
    graph: &roomeq_model::DspGraph,
    directory: &Path,
    name: &str,
) -> anyhow::Result<Value> {
    let identity = roomeq_export::canonical_dsp_identity(graph, RATE, &[])?.dsp_identity;
    let yaml =
        roomeq_export::render_dsp_graph(graph, roomeq_export::ExportFormat::CamillaDsp, RATE)?;
    fs::write(directory.join(format!("{name}.yaml")), &yaml)?;
    Ok(
        json!({"dsp_sha256": identity, "yaml_sha256": autoeq_artifacts::sha256_hex(yaml.as_bytes())}),
    )
}

fn export_control(
    result: &RoomOptimizationResult,
    directory: &Path,
    name: &str,
) -> anyhow::Result<Value> {
    let mut record = export_receiver_graph(&result.to_dsp_chain_output(), directory, name)?;
    let bass = result
        .metadata
        .bass_management
        .as_ref()
        .context("missing physical subwoofer controls")?;
    let routing = bass.routing_graph.as_ref().context("missing bass routes")?;
    record["routes"] = json!(routing.routes);
    record["matrix"] = json!(routing.matrix);
    record["sub_outputs"] = json!(bass.sub_outputs);
    Ok(record)
}

struct TrialPlayback<'a> {
    directory: &'a Path,
    stages: RefCell<BTreeMap<&'static str, Value>>,
}

impl crate::FinalizationDiagnosticSink for TrialPlayback<'_> {
    fn write_event(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        let stage = match name {
            "full-strength-output-post-safety-pre-alignment" => "after-safety",
            "full-strength-output-post-alignment" => "after-alignment",
            "full-strength-output-useful-output-replay" => "seat-replay",
            _ => return Ok(()),
        };
        let mut stages = self.stages.borrow_mut();
        if stages.contains_key(stage) {
            return Err(io::Error::other(format!(
                "duplicate receiver stage {stage}"
            )));
        }
        let mut event: Value = serde_json::from_slice(bytes)?;
        if stage == "seat-replay" {
            let mut seats = BTreeMap::new();
            for record in event["replay_records"]
                .as_array_mut()
                .ok_or_else(|| io::Error::other("missing seat replay"))?
            {
                if record["baseline_kind"]
                    != "pre_finalization_optimized_graph_without_eq_correction"
                {
                    continue;
                }
                let source = record["logical_input"]
                    .as_str()
                    .ok_or_else(|| io::Error::other("missing logical input"))?;
                let seat = record["seat_index"]
                    .as_u64()
                    .ok_or_else(|| io::Error::other("missing fitting position"))?;
                if record["partition"] != "training"
                    || seats.contains_key(&format!("{source}/lp{seat}"))
                {
                    return Err(io::Error::other("unexpected partition or duplicate seat"));
                }
                seats.insert(format!("{source}/lp{seat}"), json!({
                    "before": record["baseline_curve"].take(), "after": record["delivered_curve"].take(),
                }));
            }
            stages.insert(stage, json!(seats));
            return Ok(());
        }
        let graph = serde_json::from_value(event["result"]["dsp_graph"].take())?;
        let mut record =
            export_receiver_graph(&graph, self.directory, stage).map_err(io::Error::other)?;
        if stage == "after-safety" {
            record["required_attenuation_db_by_output"] =
                event["required_attenuation_db_by_output"].take();
        }
        stages.insert(stage, record);
        Ok(())
    }
}

fn replay_candidate(
    configured: &RoomOptimizationResult,
    context: &TrialEvaluationContext<'_>,
    directory: &Path,
    setting: Setting,
) -> anyhow::Result<Value> {
    let folder = directory.join(format!("trial-{:04}", setting.index));
    fs::create_dir(&folder)?;
    let proposal = configured_proposal(configured, context, setting)?;
    let proposed = export_control(&proposal, &folder, "proposal")?;
    let sub_roles = BTreeSet::from(["Sub1".to_owned()]);
    let prepared = prepare_candidate(
        &proposal,
        (1.0, 1.0),
        &sub_roles,
        context.config,
        context.held_out,
        RATE,
        context.dir,
        context.store,
    )?;
    let mut row = json!({
        "setting": setting, "proposal": proposed,
        "prepared": export_control(&prepared.result, &folder, "prepared")?,
        "prepared_electrical_outputs": prepared.electrical,
        "declared_physical_requirements": physical_requirements_value(&prepared.physical),
    });
    let sink = TrialPlayback {
        directory: &folder,
        stages: RefCell::default(),
    };
    let mut diagnostics = FinalizationDiagnosticCapture::new(&sink);
    let traced_context = TrialEvaluationContext {
        diagnostic_trial: Some(crate::FinalizationDiagnosticTrial::FullStrengthOutput),
        ..*context
    };
    let trial = evaluate_prepared_trial(
        &traced_context,
        &Ok(prepared),
        ((1.0, 1.0, "output", 0.0, None), false),
        Some(&mut diagnostics),
    )?
    .context("missing native trial")?;
    if let Some(error) = diagnostics.failure {
        anyhow::bail!("{error}");
    }
    for (stage, record) in sink.stages.into_inner() {
        row[stage] = record;
    }
    ensure!(
        row["after-safety"].is_object(),
        "native output protection was not captured"
    );
    let score = match trial.attempt {
        Ok(score) => score,
        Err(error) => {
            row["status"] = json!("native_rejected");
            row["reason"] = json!(error.to_string());
            row["selection_check"] = serde_json::from_str(
                trial
                    .check
                    .diagnostic
                    .as_deref()
                    .context("missing numeric refusal record")?,
            )?;
            return Ok(row);
        }
    };
    let mut delivered = trial
        .candidate
        .context("accepted trial missing its selected graph")?;
    row["native_objective"] = json!(score);
    if let Err(error) = finish_candidate(&mut delivered, context) {
        row["status"] = json!("final_checks_rejected");
        row["reason"] = json!(error.to_string());
        return Ok(row);
    }
    let report = delivered
        .metadata
        .correction_acceptance
        .as_ref()
        .context("missing acceptance report")?;
    let quality = report
        .acoustic_quality
        .as_ref()
        .context("missing training scorecard")?;
    ensure!(
        quality.held_out.is_none()
            && quality.final_seats.len() == 6
            && ["L", "R"]
                .iter()
                .all(
                    |source| ["lp0", "lp1", "lp2"].iter().enumerate().all(|(index, id)| {
                        quality.final_seats.iter().any(|seat| {
                            seat.partition == "training"
                                && seat.logical_input == *source
                                && seat.seat_index == index
                                && seat.seat_label.as_deref() == Some(*id)
                        })
                    })
                ),
        "unexpected native evaluation positions"
    );
    row["outcome"] = json!(report.derived_outcome());
    row["training_seats"] = json!(quality.final_seats);
    if !report.accepted || report.derived_outcome() != roomeq_model::RoomEqOutcome::Accepted {
        row["status"] = json!("no_correction_approval");
        return Ok(row);
    }
    let bundle_path = folder.join("graph.json");
    let digest = save_study_graph(delivered, context, &bundle_path)?;
    let bundle = crate::load_output_bundle_frozen(&bundle_path)
        .map_err(|error| anyhow::anyhow!("reopen {}: {error}", bundle_path.display()))?;
    let yaml = roomeq_export::render_dsp_graph(
        bundle.output(),
        roomeq_export::ExportFormat::CamillaDsp,
        RATE,
    )?;
    fs::write(folder.join("delivered.yaml"), &yaml)?;
    row["status"] = json!("native_accepted");
    row["delivered"] =
        json!({"dsp_sha256": digest, "yaml_sha256": autoeq_artifacts::sha256_hex(yaml.as_bytes())});
    Ok(row)
}

#[test]
#[ignore = "isolated FEM research; set ROOMEQ_GAIN_DELAY_STUDY_DIR to a fresh path"]
fn large_room_configured_gain_delay() -> anyhow::Result<()> {
    run_grid(false)
}

#[test]
#[ignore = "isolated FEM research; set ROOMEQ_SEND_STUDY_DIR to a fresh path"]
fn large_room_independent_send_delay() -> anyhow::Result<()> {
    run_grid(true)
}

fn run_grid(independent: bool) -> anyhow::Result<()> {
    with_fitting_session(
        if independent {
            "ROOMEQ_SEND_STUDY_DIR"
        } else {
            "ROOMEQ_GAIN_DELAY_STUDY_DIR"
        },
        |directory, hashes, published, context| {
            let configured = context.configured_comparison.fallback_graph()?;
            let stock = export_control(published, directory, "published")?;
            ensure!(
                stock["dsp_sha256"] == STOCK_DSP,
                "published control differs from the nightly"
            );
            let reference = export_control(&configured, directory, "configured")?;
            fs::write(
                directory.join("controls.json"),
                serde_json::to_vec_pretty(&json!({
                    "scenario": "fem_large_multiseat_21", "sample_rate_hz": RATE, "seed": SEED,
                    "fitting_inputs_sha256": hashes, "configured": reference, "published": stock,
                }))?,
            )?;
            receiver_phase(if independent { "fit-sends" } else { "fit" }, directory)?;
            let mut trials = Vec::new();
            for setting in selected_settings(directory, independent)? {
                trials.push(
                    replay_candidate(&configured, context, directory, setting)
                        .with_context(|| format!("native trial {}", setting.index))?,
                );
            }
            let screen = fs::read(directory.join("screen.json"))?;
            fs::write(
                directory.join("native-selection.json"),
                serde_json::to_vec_pretty(&json!({
                    "screen_sha256": autoeq_artifacts::sha256_hex(&screen), "trials": trials,
                }))?,
            )?;
            receiver_phase("verify", directory)
        },
    )
}
