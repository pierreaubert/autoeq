//! Capture the production finalizer on the six fitting inputs of the FEM 5.1 room.

// Rust guideline compliant 2026-10-09
use anyhow::{Context, Result, ensure};
use roomeq_workflow::{
    FinalizationDiagnosticSink, FinalizationDiagnosticTrial, RoomPipeline, RoomPipelineRequest,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

struct Trace(PathBuf);

impl FinalizationDiagnosticSink for Trace {
    fn write_event(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        fs::File::create_new(self.0.join(format!("{name}.json")))?.write_all(bytes)
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let output = PathBuf::from(args.next().context("expected a fresh output directory")?);
    if output == Path::new("--render-stage") {
        // Intermediate graphs are only for offline impulse playback in the isolated study.
        let event = PathBuf::from(args.next().context("expected a captured stage")?);
        let path = PathBuf::from(args.next().context("expected a new receiver preset path")?);
        ensure!(args.next().is_none(), "unexpected argument");
        let mut stage: serde_json::Value = serde_json::from_slice(&fs::read(event)?)?;
        let graph = serde_json::from_value(stage["result"]["dsp_graph"].take())?;
        let yaml = roomeq_export::render_dsp_graph(
            &graph,
            roomeq_export::ExportFormat::CamillaDsp,
            48_000.0,
        )?;
        fs::File::create_new(path)?.write_all(yaml.as_bytes())?;
        return Ok(());
    }
    let variant = args
        .next()
        .context("expected current, candidate or protected")?;
    let (override_name, protected_scoring) = match variant.to_str() {
        Some("current") => ("qa_optimizer.json", false),
        Some("candidate") => ("qa_optimizer_headroom_smooth.json", false),
        Some("protected") => ("qa_optimizer.json", true),
        _ => anyhow::bail!("expected current, candidate or protected"),
    };
    ensure!(args.next().is_none(), "unexpected argument");
    fs::create_dir(&output)?;
    let inputs = output.join("fitting");
    fs::create_dir(&inputs)?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data_tests/roomeq");
    let room = root.join("generate/fem/medium_surround_5_1");
    let mut hashes = BTreeMap::new();
    let mut stage = |source: &Path, name: &str| -> Result<()> {
        let bytes = fs::read(source.join(name))?;
        hashes.insert(name.to_owned(), autoeq_artifacts::sha256_hex(&bytes));
        fs::write(inputs.join(name), bytes)?;
        Ok(())
    };
    for role in [
        "left",
        "right",
        "center",
        "surround_left",
        "surround_right",
        "subwoofer",
    ] {
        stage(&room, &format!("{role}_lp0.csv"))?;
    }
    stage(&room, "config.json")?;
    stage(&root.join("acoustic_corpus"), override_name)?;
    let inputs = inputs.canonicalize()?;
    let (mut config, _, _) = roomeq_workflow::load_config(
        &inputs.join("config.json"),
        Some(&inputs.join(override_name)),
    )?;
    config.optimizer.seed = Some(424283);
    config.optimizer.finalization.protected_preset_scoring = protected_scoring;
    let trace = Trace(output.join("stages"));
    fs::create_dir(&trace.0)?;
    let assets = output.join("assets");
    fs::create_dir(&assets)?;
    let result = RoomPipeline::new(RoomPipelineRequest {
        config: &config,
        sample_rate: 48_000.0,
        output_dir: Some(&assets),
        probe_arrival_overrides: None,
    })
    .with_finalization_diagnostic_sink(FinalizationDiagnosticTrial::FullStrengthOutput, &trace)
    .run(None)?;
    let graph = result.to_dsp_chain_output();
    let identity = roomeq_export::canonical_dsp_identity(&graph, 48_000.0, &[])?.dsp_identity;
    fs::write(output.join("delivered.json"), serde_json::to_vec(&graph)?)?;
    fs::write(
        output.join("receipt.json"),
        serde_json::to_vec_pretty(&json!({
            "seed": config.optimizer.seed, "sample_rate": 48000, "fitting_sha256": hashes,
            "override": override_name, "protected_preset_scoring": protected_scoring,
            "dsp_sha256": identity
        }))?,
    )?;
    Ok(())
}
