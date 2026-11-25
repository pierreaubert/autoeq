use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use clap::{Parser, ValueEnum};
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::{Curve, DspIdentityVersion};
use roomeq_quality::{
    AcousticBaselinePlatform, AcousticCorpusBaseline, AcousticCorpusBaselineEntry,
    AcousticCorpusManifest, AcousticCorpusScenario, AcousticQualityScorecard,
    CandidateRecommendationStatus, HeadPositionPerturbationConfig, HeldOutEvidenceStatus, QaTier,
    QualityBaselineComparison, QualityBaselineMetrics, QualityBaselinePartition,
    QualityEvaluationConfig, QualityGateMode, QualityGatePolicy, QualityGateReport,
    QualityRegressionPolicy, TemporalChannelEvidence, TemporalQualityEvidence,
    compare_quality_to_baseline, derive_temporal_quality_evidence, evaluate_acoustic_quality,
    evaluate_quality_gate,
};
#[cfg(test)]
use roomeq_workflow::ctc::apply_channel_dsp_chain_to_curve;
use roomeq_workflow::{
    load_config, load_curve_from_csv_with_frequency_samples, load_merged_config_strict,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

mod baseline;
mod identities;
mod output_loss;
mod preset_comparison;
#[cfg(test)]
use baseline::merge_baseline_entries;
use baseline::write_recalibrated_baseline;
use output_loss::OutputLossReport;
use preset_comparison::PresetComparison;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TierArg {
    Pr,
    Nightly,
    Weekly,
    Release,
}

impl From<TierArg> for QaTier {
    fn from(value: TierArg) -> Self {
        match value {
            TierArg::Pr => QaTier::Pr,
            TierArg::Nightly => QaTier::Nightly,
            TierArg::Weekly => QaTier::Weekly,
            TierArg::Release => QaTier::Release,
        }
    }
}

#[derive(Debug, clap::Subcommand)]
enum Command {
    /// Verify every saved preset receipt and report its current canonical DSP hash.
    VerifyIdentities {
        /// Acoustic JSON report with retained native bundle paths.
        report: PathBuf,
    },
}

#[derive(Debug, Parser)]
#[command(
    author,
    version,
    args_conflicts_with_subcommands = true,
    about = "Evaluate RoomEQ on the repository acoustic corpus"
)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
    #[arg(
        long,
        default_value = "data_tests/roomeq/acoustic_corpus/manifest.json"
    )]
    manifest: PathBuf,
    /// Platform-scoped acoustic baseline. Defaults to the repository baseline
    /// for the current OS and architecture.
    #[arg(long)]
    baseline: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "pr")]
    tier: TierArg,
    /// Run exactly one registered scenario from the selected tier.
    #[arg(long)]
    scenario: Option<String>,
    /// Override report-only scenarios and enforce their quality thresholds.
    #[arg(long)]
    enforce: bool,
    /// Optional machine-readable report destination. JSON is always printed to stdout.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Keep the native preset and sidecars for each frozen variant under this directory.
    #[arg(long)]
    graph_dir: Option<PathBuf>,
    /// Optional concise Markdown report destination.
    #[arg(long)]
    markdown_output: Option<PathBuf>,
    /// Append a compact NDJSON trend record for CI history.
    #[arg(long)]
    history: Option<PathBuf>,
    /// Replace the baseline file with snapshots from this deterministic run.
    #[arg(long)]
    recalibrate_baseline: bool,
    /// Optional wall-clock regression limit for the complete corpus run.
    #[arg(long)]
    max_runtime_ms: Option<u128>,
    /// Optional peak-resident-memory regression limit (Linux CI).
    #[arg(long)]
    max_peak_rss_kib: Option<u64>,
}

#[derive(Debug, Serialize)]
struct ScenarioReport {
    fixed_level_output_loss: OutputLossReport,
    input_files: Vec<InputFileIdentity>,
    frozen_graph: FrozenGraphReceipt,
    sample_rate_hz: f64,
    selected_seed: Option<u64>,
    held_out_measurements: Vec<HeldOutEvidenceReport>,
    playback_evidence:
        Vec<roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback>,
    seed_distribution: Option<roomeq_model::QaSeedDistribution>,
    id: String,
    provenance: String,
    held_out_evidence_status: HeldOutEvidenceStatus,
    topology: String,
    scorecard: AcousticQualityScorecard,
    #[serde(skip_serializing_if = "Option::is_none")]
    baseline_comparison: Option<QualityBaselineComparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    robustness: Option<RobustnessSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate: Option<CandidateReport>,
    gate: QualityGateReport,
}

#[derive(Debug, Serialize)]
struct HeldOutEvidenceReport {
    channel: String,
    seat_id: Option<String>,
    path: String,
    evidence_class: roomeq_quality::HeldOutEvidenceClass,
}

#[derive(Debug, Serialize)]
struct CandidateReport {
    fixed_level_output_loss: OutputLossReport,
    frozen_graph: FrozenGraphReceipt,
    fixed_level_comparison: PresetComparison,
    playback_evidence:
        Vec<roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback>,
    seed_distribution: Option<roomeq_model::QaSeedDistribution>,
    config: String,
    scorecard: AcousticQualityScorecard,
    quality_gate: QualityGateReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    robustness: Option<RobustnessSummary>,
    deltas: CandidateDeltas,
    /// Numeric preference before checking whether the evidence can support promotion.
    numeric_preference: bool,
    held_out_evidence_status: HeldOutEvidenceStatus,
    recommendation_status: CandidateRecommendationStatus,
    recommended: bool,
}

#[derive(Debug, Serialize)]
struct CandidateDeltas {
    training_weighted_rms_db: f64,
    training_p95_db: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    held_out_weighted_rms_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    held_out_p95_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    held_out_modal_roughness_db_per_octave2: Option<f64>,
    max_boost_db: f64,
}

#[derive(Debug, Serialize)]
struct RobustnessSummary {
    playback_evidence: Vec<RobustnessPlayback>,
    run_count: usize,
    seeds: Vec<u64>,
    noise_peak_db: f64,
    coherence_floor: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    level_error_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dropout_fraction: Option<f64>,
    worst_weighted_rms_delta_db: f64,
    worst_p95_delta_db: f64,
    /// `not_provided` is intentional: ordinary seat/noise robustness is not a
    /// head-position experiment.  `synthetic_proxy` is never a binaural or
    /// precedence claim.
    head_position_evidence: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    head_position_level_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    head_position_timing_ms: Option<f64>,
    head_position_timing_evidence_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    head_position_worst_weighted_rms_delta_db: Option<f64>,
    all_finite: bool,
}

#[derive(Debug, Serialize)]
struct RobustnessPlayback {
    seed: u64,
    seats: Vec<roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback>,
}

struct VariantEvaluation {
    fixed_level_output_loss: OutputLossReport,
    frozen_graph: FrozenGraphReceipt,
    captures_sha256: String,
    training_max_boost_db: f64,
    selected_seed: Option<u64>,
    playback_evidence:
        Vec<roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback>,
    seed_distribution: Option<roomeq_model::QaSeedDistribution>,
    scorecard: AcousticQualityScorecard,
    robustness: Option<RobustnessSummary>,
}

#[derive(Debug, Serialize)]
struct CorpusReport {
    manifest_input: InputFileIdentity,
    #[serde(skip_serializing_if = "Option::is_none")]
    executable_sha256: Option<String>,
    baseline_input: InputFileIdentity,
    input_inventory_sha256: String,
    input_files: Vec<InputFileIdentity>,
    version: String,
    tier: String,
    platform: AcousticBaselinePlatform,
    #[serde(skip_serializing_if = "Option::is_none")]
    rustc_version: Option<String>,
    baseline: String,
    scenario_count: usize,
    passed: bool,
    scenarios: Vec<ScenarioReport>,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq, Serialize)]
struct InputFileIdentity {
    role: String,
    path: String,
    sha256: String,
    size_bytes: u64,
}

#[derive(Debug, Clone)]
struct InputSnapshot {
    identity: InputFileIdentity,
    requested_path: PathBuf,
    resolved_path: PathBuf,
}

#[derive(Debug, Serialize)]
struct ChangedInput {
    role: String,
    path: String,
    expected_sha256: String,
    observed_sha256: Option<String>,
    error: Option<String>,
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn path_label(path: &Path) -> String {
    let root = workspace_root().canonicalize().ok();
    let labeled = root
        .as_deref()
        .and_then(|root| path.strip_prefix(root).ok())
        .unwrap_or(path);
    labeled.to_string_lossy().replace('\\', "/")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn snapshot_file(role: impl Into<String>, path: &Path) -> Result<InputSnapshot> {
    let resolved_path = path
        .canonicalize()
        .with_context(|| format!("failed to resolve acoustic QA input {}", path.display()))?;
    anyhow::ensure!(
        resolved_path.is_file(),
        "acoustic QA input is not a file: {}",
        resolved_path.display()
    );
    let mut file = File::open(&resolved_path).with_context(|| {
        format!(
            "failed to open acoustic QA input {}",
            resolved_path.display()
        )
    })?;
    let before = file.metadata()?;
    let mut hasher = Sha256::new();
    let mut size_bytes = 0_u64;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        size_bytes += read as u64;
        hasher.update(&buffer[..read]);
    }
    let after = file.metadata()?;
    anyhow::ensure!(
        before.len() == size_bytes && after.len() == size_bytes,
        "acoustic QA input changed while it was being hashed: {}",
        resolved_path.display()
    );
    anyhow::ensure!(
        before.modified().ok() == after.modified().ok(),
        "acoustic QA input changed while it was being hashed: {}",
        resolved_path.display()
    );
    let digest = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok(InputSnapshot {
        identity: InputFileIdentity {
            role: role.into(),
            path: path_label(&resolved_path),
            sha256: digest,
            size_bytes,
        },
        requested_path: path.to_path_buf(),
        resolved_path,
    })
}

fn add_config_path(
    paths: &mut Vec<(String, PathBuf)>,
    role: impl Into<String>,
    path: impl AsRef<Path>,
    config_dir: &Path,
) {
    let path = path.as_ref();
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        config_dir.join(path)
    };
    paths.push((role.into(), path));
}

fn collect_measurement_reference_paths(
    reference: &roomeq_model::MeasurementRef,
    config_dir: &Path,
    variant: &str,
    paths: &mut Vec<(String, PathBuf)>,
) {
    use roomeq_model::MeasurementRef;

    match reference.original() {
        MeasurementRef::Loaded { .. } => unreachable!("original removes loaded snapshots"),
        MeasurementRef::Path(path) | MeasurementRef::Named { path, .. } => {
            paths.push((format!("{variant}_training_measurement"), path.clone()));
        }
        MeasurementRef::Inline(inline) => {
            if let Some(path) = &inline.csv_path {
                add_config_path(
                    paths,
                    format!("{variant}_inline_measurement_csv"),
                    path,
                    config_dir,
                );
            }
            if let Some(path) = &inline.wav_path {
                add_config_path(
                    paths,
                    format!("{variant}_inline_measurement_wav"),
                    path,
                    config_dir,
                );
            }
        }
    }
}

fn capture_artifact_role_name(
    role: autoeq_core::capture_handoff::CaptureArtifactRole,
) -> &'static str {
    use autoeq_core::capture_handoff::CaptureArtifactRole;

    match role {
        CaptureArtifactRole::Configuration => "configuration",
        CaptureArtifactRole::RawAudio => "raw_audio",
        CaptureArtifactRole::ProcessedAudio => "processed_audio",
        CaptureArtifactRole::MagnitudeResponse => "magnitude_response",
        CaptureArtifactRole::ComplexResponse => "complex_response",
        CaptureArtifactRole::Calibration => "calibration",
        CaptureArtifactRole::ImpulseResponse => "impulse_response",
        CaptureArtifactRole::CtcMeasurement => "ctc_measurement",
        CaptureArtifactRole::Coherence => "coherence",
        CaptureArtifactRole::SupportingEvidence => "supporting_evidence",
    }
}

fn collect_capture_handoff_paths(
    config: &roomeq_model::RoomConfig,
    config_path: &Path,
    variant: &str,
    paths: &mut Vec<(String, PathBuf)>,
) -> Result<()> {
    let Some(marker) = config
        .recording_config
        .as_ref()
        .and_then(|recording| recording.capture_handoff_file.as_deref())
    else {
        return Ok(());
    };
    let config_dir = config_path.parent().unwrap_or(Path::new("."));
    let handoff_path = config_dir.join(marker);
    paths.push((format!("{variant}_capture_handoff"), handoff_path.clone()));
    let handoff: autoeq_core::capture_handoff::CaptureHandoff =
        serde_json::from_slice(&std::fs::read(&handoff_path).with_context(|| {
            format!(
                "failed to read declared capture handoff {}",
                handoff_path.display()
            )
        })?)
        .with_context(|| format!("failed to parse capture handoff {}", handoff_path.display()))?;
    handoff.validate().map_err(anyhow::Error::msg)?;
    for artifact in handoff.artifacts {
        paths.push((
            format!(
                "{variant}_capture_artifact:{}",
                capture_artifact_role_name(artifact.role)
            ),
            config_dir.join(artifact.file),
        ));
    }
    Ok(())
}

fn collect_room_config_file_references(
    config: &roomeq_model::RoomConfig,
    config_path: &Path,
    variant: &str,
    paths: &mut Vec<(String, PathBuf)>,
) -> Result<()> {
    use roomeq_model::TargetCurveConfig;

    let config_dir = config_path.parent().unwrap_or(Path::new("."));
    for speaker in config.speakers.values() {
        for source in roomeq_model::validation_rules::collect_sources(speaker) {
            match source {
                roomeq_model::MeasurementSource::Single(single) => {
                    collect_measurement_reference_paths(
                        &single.measurement,
                        config_dir,
                        variant,
                        paths,
                    );
                }
                roomeq_model::MeasurementSource::Multiple(multiple) => {
                    for reference in &multiple.measurements {
                        collect_measurement_reference_paths(reference, config_dir, variant, paths);
                    }
                }
                roomeq_model::MeasurementSource::InMemory(_)
                | roomeq_model::MeasurementSource::InMemoryMultiple(_) => {}
            }
        }
    }
    if let Some(TargetCurveConfig::Path(path)) = &config.target_curve {
        paths.push((format!("{variant}_target_curve"), path.clone()));
    }
    if let Some(path) = config
        .optimizer
        .target_response
        .as_ref()
        .and_then(|target| target.curve_path.as_ref())
    {
        paths.push((format!("{variant}_target_response_curve"), path.clone()));
    }
    for reference in config.provenance.measurements.values() {
        if let Some(path) = &reference.sidecar_path {
            paths.push((format!("{variant}_measurement_provenance"), path.clone()));
        }
    }
    if let Some(recording) = &config.recording_config {
        for path in recording
            .mic_calibration_path
            .iter()
            .chain(recording.mic_calibration_paths.iter().flatten().flatten())
            .chain(recording.mic_phase_calibration_path.iter())
            .chain(
                recording
                    .mic_phase_calibration_paths
                    .iter()
                    .flatten()
                    .flatten(),
            )
            .chain(recording.probe_wav_relative.iter())
            .chain(recording.bass_anchor_wav_relative.iter())
        {
            add_config_path(
                paths,
                format!("{variant}_recording_resource"),
                path,
                config_dir,
            );
        }
    }
    for source in config.measured_impulse_responses.values() {
        paths.push((
            format!("{variant}_measured_impulse_response"),
            source.path.clone(),
        ));
    }
    if let Some(ctc) = &config.ctc {
        if let Some(path) = &ctc.reference_sweep {
            paths.push((format!("{variant}_ctc_reference_sweep"), path.clone()));
        }
        if let Some(hrtf) = &ctc.hrtf {
            paths.push((format!("{variant}_ctc_hrtf"), hrtf.hrtf_file.clone()));
        }
        if let Some(measurements) = &ctc.measurements {
            for measurement in &measurements.files {
                for path in [
                    measurement.ir.as_ref(),
                    measurement.raw_sweep.as_ref(),
                    measurement.loopback.as_ref(),
                ]
                .into_iter()
                .flatten()
                {
                    paths.push((format!("{variant}_ctc_measurement"), path.clone()));
                }
            }
        }
    }
    collect_capture_handoff_paths(config, config_path, variant, paths)
}

fn scenario_input_snapshots(scenario: &AcousticCorpusScenario) -> Result<Vec<InputSnapshot>> {
    let mut paths = vec![("scenario_config".to_string(), scenario.config.clone())];
    if let Some(path) = &scenario.override_config {
        paths.push(("current_override_config".to_string(), path.clone()));
    }
    if let Some(path) = &scenario.candidate_override_config {
        paths.push(("candidate_override_config".to_string(), path.clone()));
    }

    let variants = [
        ("current", scenario.override_config.as_deref()),
        ("candidate", scenario.candidate_override_config.as_deref()),
    ];
    for (variant, override_path) in variants {
        if variant == "candidate" && override_path.is_none() {
            continue;
        }
        let (config, _) = load_merged_config_strict(&scenario.config, override_path)
            .with_context(|| format!("failed to inventory {variant} inputs for {}", scenario.id))?;
        let mut referenced_paths = Vec::new();
        collect_room_config_file_references(
            &config,
            &scenario.config,
            variant,
            &mut referenced_paths,
        )?;
        paths.extend(referenced_paths);
    }

    for measurement in &scenario.held_out {
        let seat = measurement.seat_id.as_deref().unwrap_or("unnamed");
        paths.push((
            format!("held_out_measurement:{}:{seat}", measurement.channel),
            measurement.path.clone(),
        ));
    }

    paths.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
    paths.dedup();
    let snapshots = paths
        .into_iter()
        .map(|(role, path)| snapshot_file(role, &path))
        .collect::<Result<Vec<_>>>()?;
    let fitting_files: std::collections::BTreeMap<_, _> = snapshots
        .iter()
        .map(|snapshot| &snapshot.identity)
        .filter(|file| !file.role.starts_with("held_out_measurement:"))
        .map(|file| (&file.sha256, &file.path))
        .collect();
    for reserved in snapshots
        .iter()
        .map(|snapshot| &snapshot.identity)
        .filter(|file| file.role.starts_with("held_out_measurement:"))
    {
        if let Some(source) = fitting_files.get(&reserved.sha256) {
            anyhow::bail!(
                "reserved measurement '{}' repeats fitting input '{}' by content for scenario '{}'",
                reserved.path,
                source,
                scenario.id
            );
        }
    }
    Ok(snapshots)
}

fn input_identities(snapshots: &[InputSnapshot]) -> Vec<InputFileIdentity> {
    let mut identities: Vec<_> = snapshots
        .iter()
        .map(|snapshot| snapshot.identity.clone())
        .collect();
    identities.sort_by(|left, right| {
        left.path
            .cmp(&right.path)
            .then_with(|| left.role.cmp(&right.role))
    });
    identities
}

fn input_inventory_sha256(inputs: &[InputFileIdentity]) -> Result<String> {
    Ok(sha256_hex(&serde_json::to_vec(inputs)?))
}

fn changed_inputs(snapshots: &[InputSnapshot]) -> Vec<ChangedInput> {
    snapshots
        .iter()
        .filter_map(|snapshot| {
            let current_path = match snapshot.requested_path.canonicalize() {
                Ok(path) => path,
                Err(error) => {
                    return Some(ChangedInput {
                        role: snapshot.identity.role.clone(),
                        path: snapshot.identity.path.clone(),
                        expected_sha256: snapshot.identity.sha256.clone(),
                        observed_sha256: None,
                        error: Some(format!("input path no longer resolves: {error}")),
                    });
                }
            };
            if current_path != snapshot.resolved_path {
                return Some(ChangedInput {
                    role: snapshot.identity.role.clone(),
                    path: snapshot.identity.path.clone(),
                    expected_sha256: snapshot.identity.sha256.clone(),
                    observed_sha256: None,
                    error: Some(format!(
                        "input path now resolves to {}",
                        current_path.display()
                    )),
                });
            }
            match snapshot_file(&snapshot.identity.role, &snapshot.requested_path) {
                Ok(current)
                    if current.identity.sha256 == snapshot.identity.sha256
                        && current.identity.size_bytes == snapshot.identity.size_bytes
                        && current.identity.path == snapshot.identity.path =>
                {
                    None
                }
                Ok(current) => Some(ChangedInput {
                    role: snapshot.identity.role.clone(),
                    path: snapshot.identity.path.clone(),
                    expected_sha256: snapshot.identity.sha256.clone(),
                    observed_sha256: Some(current.identity.sha256),
                    error: None,
                }),
                Err(error) => Some(ChangedInput {
                    role: snapshot.identity.role.clone(),
                    path: snapshot.identity.path.clone(),
                    expected_sha256: snapshot.identity.sha256.clone(),
                    observed_sha256: None,
                    error: Some(format!("{error:#}")),
                }),
            }
        })
        .collect()
}

fn record_variant_failure(
    output: Option<&Path>,
    scenario: &AcousticCorpusScenario,
    variant: &str,
    error: anyhow::Error,
    completed: serde_json::Value,
) -> anyhow::Error {
    let record = serde_json::json!({
        "status": "failed", "passed": false,
        "failed_scenario": scenario.id, "failed_variant": variant,
        "sample_rate": scenario.sample_rate, "config": scenario.config,
        "override_config": scenario.override_config,
        "candidate_override_config": scenario.candidate_override_config,
        "evaluation_band_hz": scenario.evaluation_band_hz,
        "held_out": scenario.held_out,
        "held_out_evidence_status": scenario.held_out_evidence_status(),
        "error": format!("{error:#}"), "completed": completed,
    });
    let serialized = match serde_json::to_string_pretty(&record) {
        Ok(serialized) => serialized,
        Err(write_error) => {
            return error.context(format!(
                "failed to serialize failure evidence: {write_error}"
            ));
        }
    };
    println!("{serialized}");
    if let Some(path) = output {
        let write = (|| -> std::io::Result<()> {
            if let Some(parent) = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(path, serialized)
        })();
        if let Err(write_error) = write {
            return error.context(format!(
                "failed to write acoustic failure evidence to {}: {write_error}",
                path.display()
            ));
        }
    }
    error
}

pub fn run() -> Result<()> {
    let run_started = std::time::Instant::now();
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let mut args = Args::parse();
    if let Some(Command::VerifyIdentities { report }) = args.command {
        println!(
            "{}",
            serde_json::to_string_pretty(&identities::verify_report(&report)?)?
        );
        return Ok(());
    }
    if args.recalibrate_baseline && args.graph_dir.is_none() {
        args.graph_dir = Some(PathBuf::from("target/qa/roomeq-acoustic-graphs"));
    }
    let report_directory = args
        .output
        .as_deref()
        .and_then(Path::parent)
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let executable_snapshot = if args.recalibrate_baseline {
        Some(snapshot_file("executable", &std::env::current_exe()?)?)
    } else {
        None
    };
    let platform = AcousticBaselinePlatform::current();
    let baseline_path = args
        .baseline
        .clone()
        .unwrap_or_else(|| default_baseline_path_for(&platform.os, &platform.arch));
    let baseline_path = if args.recalibrate_baseline {
        baseline_path.canonicalize()?
    } else {
        baseline_path
    };
    if args.recalibrate_baseline {
        let baseline_resolved = baseline_path.canonicalize()?;
        for destination in [&args.output, &args.markdown_output, &args.history]
            .into_iter()
            .flatten()
        {
            if destination.canonicalize().ok().as_ref() == Some(&baseline_resolved) {
                return Err(anyhow!(
                    "report destination must not overwrite the baseline being recalibrated"
                ));
            }
        }
    }
    let manifest_snapshot = snapshot_file("manifest", &args.manifest)?;
    let baseline_snapshot = snapshot_file("baseline", &baseline_path)?;
    let manifest = AcousticCorpusManifest::load(&args.manifest).map_err(|error| anyhow!(error))?;
    let registry = crate::registry::load_registry()?;
    let suite = registry
        .suite_for_runner("acoustic")
        .ok_or_else(|| anyhow!("RoomEQ QA registry has no acoustic suite"))?;
    let manifest_ids = manifest
        .scenarios
        .iter()
        .map(|scenario| scenario.id.as_str())
        .collect::<Vec<_>>();
    let registry_ids = suite.cases.iter().map(String::as_str).collect::<Vec<_>>();
    if manifest_ids != registry_ids {
        return Err(anyhow!(
            "acoustic corpus drifted from RoomEQ QA registry: registry={registry_ids:?}, manifest={manifest_ids:?}"
        ));
    }
    let baseline = AcousticCorpusBaseline::load(&baseline_path).map_err(|error| anyhow!(error))?;
    baseline
        .validate_for_platform(&platform)
        .map_err(|error| anyhow!(error))?;
    if baseline.version != manifest.version {
        return Err(anyhow!(
            "acoustic corpus baseline version '{}' does not match manifest version '{}'",
            baseline.version,
            manifest.version
        ));
    }
    let tier: QaTier = args.tier.into();
    let selected: Vec<_> = manifest
        .scenarios_for(tier)
        .filter(|scenario| {
            args.scenario
                .as_deref()
                .is_none_or(|requested| scenario.id == requested)
        })
        .collect();
    if selected.is_empty() {
        return Err(match args.scenario.as_deref() {
            Some(requested) => anyhow!(
                "acoustic corpus scenario '{requested}' is not registered in the selected {:?} tier",
                args.tier
            ),
            None => anyhow!("no corpus scenarios selected for {:?}", args.tier),
        });
    }

    let mut scenario_snapshots = Vec::with_capacity(selected.len());
    for scenario in &selected {
        scenario_snapshots.push((scenario.id.clone(), scenario_input_snapshots(scenario)?));
    }
    let mut all_input_snapshots = vec![manifest_snapshot.clone(), baseline_snapshot.clone()];
    all_input_snapshots.extend(executable_snapshot.iter().cloned());
    for (_, snapshots) in &scenario_snapshots {
        all_input_snapshots.extend(snapshots.iter().cloned());
    }
    let input_files = input_identities(&all_input_snapshots);
    let input_digest = input_inventory_sha256(&input_files)?;

    let mut scenarios = Vec::with_capacity(selected.len());
    for scenario in selected {
        eprintln!("Acoustic corpus: {}", scenario.id);
        let current = evaluate_variant(
            scenario,
            scenario.override_config.as_deref(),
            "current",
            args.graph_dir.as_deref(),
            report_directory,
        )
        .map_err(|error| {
            record_variant_failure(
                args.output.as_deref(),
                scenario,
                "current",
                error,
                serde_json::json!({"completed_scenarios": scenarios}),
            )
        })?;
        let scorecard = &current.scorecard;
        let enforce = args.enforce || scenario.gate_mode == QualityGateMode::Enforce;
        let candidate = scenario
            .candidate_override_config
            .as_deref()
            .map(|candidate_config| {
                let candidate_evaluation =
                    evaluate_variant(scenario, Some(candidate_config), "candidate", args.graph_dir.as_deref(), report_directory)
                        .map_err(|error| record_variant_failure(args.output.as_deref(), scenario, "candidate", error,
                            serde_json::json!({"completed_scenarios": scenarios, "current": {
                                "scorecard": scorecard, "frozen_graph": current.frozen_graph, "playback_evidence": current.playback_evidence,
                                "fixed_level_output_loss": current.fixed_level_output_loss,
                                "seed_distribution": current.seed_distribution, "robustness": current.robustness,
                            }})))?;
                let fixed_level_comparison = PresetComparison::evaluate(scenario, &current, &candidate_evaluation);
                let candidate_scorecard = candidate_evaluation.scorecard;
                let deltas = candidate_deltas(scorecard, &candidate_scorecard);
                let numeric_preference =
                    candidate_numeric_preference(&candidate_scorecard, &deltas);
                let candidate_gate = evaluate_quality_gate(
                    &candidate_scorecard,
                    QualityGatePolicy::default(),
                    true,
                );
                let held_out_evidence_status = scenario.held_out_evidence_status();
                let recommendation_status = fixed_level_comparison.qualify(candidate_recommendation_status(
                    numeric_preference,
                    candidate_gate.passed,
                    held_out_evidence_status,
                    enforce,
                ));
                Ok::<_, anyhow::Error>(CandidateReport {
                    fixed_level_output_loss: candidate_evaluation.fixed_level_output_loss,
                    frozen_graph: candidate_evaluation.frozen_graph,
                    fixed_level_comparison,
                    playback_evidence: candidate_evaluation.playback_evidence,
                    seed_distribution: candidate_evaluation.seed_distribution,
                    config: candidate_config
                        .file_name()
                        .unwrap_or(candidate_config.as_os_str())
                        .to_string_lossy()
                        .into_owned(),
                    scorecard: candidate_scorecard,
                    quality_gate: candidate_gate,
                    robustness: candidate_evaluation.robustness,
                    deltas,
                    numeric_preference,
                    held_out_evidence_status,
                    recommendation_status,
                    recommended: recommendation_status.is_recommended(),
                })
            })
            .transpose()?;
        let mut gate = evaluate_quality_gate(scorecard, QualityGatePolicy::default(), enforce);
        let baseline_comparison = if let Some(snapshot) = baseline.get(&scenario.id) {
            let comparison = compare_quality_to_baseline(
                scorecard,
                snapshot,
                QualityRegressionPolicy::default(),
            )
            .map_err(|error| anyhow!(error))?;
            if !comparison.violations.is_empty() {
                if args.recalibrate_baseline {
                    gate.advisories.push(format!(
                        "baseline regression comparison ignored during explicit recalibration: {}",
                        comparison.violations.join(",")
                    ));
                } else {
                    gate.violations
                        .extend(comparison.violations.iter().cloned());
                    if enforce {
                        gate.passed = false;
                    }
                }
            }
            Some(comparison)
        } else {
            gate.advisories.push("corpus_baseline_missing".to_string());
            None
        };
        let scenario_inputs = scenario_snapshots
            .iter()
            .find(|(id, _)| id == &scenario.id)
            .map(|(_, snapshots)| input_identities(snapshots))
            .ok_or_else(|| anyhow!("missing input inventory for scenario {}", scenario.id))?;
        scenarios.push(ScenarioReport {
            fixed_level_output_loss: current.fixed_level_output_loss,
            frozen_graph: current.frozen_graph,
            sample_rate_hz: scenario.sample_rate,
            selected_seed: current.selected_seed,
            input_files: scenario_inputs,
            held_out_measurements: scenario
                .held_out
                .iter()
                .map(|measurement| HeldOutEvidenceReport {
                    channel: measurement.channel.clone(),
                    seat_id: measurement.seat_id.clone(),
                    path: path_label(&measurement.path),
                    evidence_class: measurement.evidence_class,
                })
                .collect(),
            seed_distribution: current.seed_distribution,
            playback_evidence: current.playback_evidence,
            id: scenario.id.clone(),
            provenance: scenario.provenance.as_str().to_string(),
            held_out_evidence_status: scenario.held_out_evidence_status(),
            topology: scenario.topology.clone(),
            scorecard: current.scorecard,
            baseline_comparison,
            robustness: current.robustness,
            candidate,
            gate,
        });
    }

    let changed = changed_inputs(&all_input_snapshots);
    if !changed.is_empty() {
        let failure = serde_json::json!({
            "status": "failed",
            "passed": false,
            "reason": "acoustic_corpus_input_changed_during_scoring",
            "version": manifest.version,
            "tier": format!("{:?}", args.tier).to_lowercase(),
            "platform": platform,
            "rustc_version": rustc_version(),
            "input_inventory_sha256": input_digest,
            "input_files": input_files,
            "changed_inputs": changed,
            "completed_scenarios": scenarios,
        });
        let json = serde_json::to_string_pretty(&failure)?;
        println!("{json}");
        if let Some(path) = &args.output {
            write_report(path, &json)?;
        }
        if let Some(path) = &args.markdown_output {
            write_report(
                path,
                "# RoomEQ acoustic quality\n\nResult: **FAIL**\n\nInput files changed while scoring. See the JSON report for changed identities.\n",
            )?;
        }
        return Err(anyhow!(
            "acoustic corpus input files changed during scoring; refusing to report a passing run"
        ));
    }

    let report = CorpusReport {
        manifest_input: manifest_snapshot.identity,
        executable_sha256: executable_snapshot.map(|snapshot| snapshot.identity.sha256),
        baseline_input: baseline_snapshot.identity,
        input_inventory_sha256: input_digest,
        input_files,
        version: manifest.version,
        tier: format!("{:?}", args.tier).to_lowercase(),
        platform,
        rustc_version: rustc_version(),
        baseline: baseline_path.display().to_string(),
        scenario_count: scenarios.len(),
        passed: scenarios.iter().all(|scenario| scenario.gate.passed),
        scenarios,
    };
    let json = serde_json::to_string_pretty(&report)?;
    print_terminal_summary(&report);
    println!("{json}");
    if let Some(path) = &args.output {
        write_report(path, &json)?;
    }
    if let Some(path) = &args.markdown_output {
        write_report(path, &render_markdown(&report))?;
    }
    let elapsed_ms = run_started.elapsed().as_millis();
    let peak_rss_kib = peak_rss_kib();
    if let Some(path) = &args.history {
        append_history(path, &report, elapsed_ms, peak_rss_kib)?;
    }
    if args
        .max_runtime_ms
        .is_some_and(|maximum| elapsed_ms > maximum)
    {
        return Err(anyhow!(
            "acoustic corpus runtime regression: {elapsed_ms} ms exceeds {} ms",
            args.max_runtime_ms.unwrap()
        ));
    }
    if let (Some(maximum), Some(actual)) = (args.max_peak_rss_kib, peak_rss_kib)
        && actual > maximum
    {
        return Err(anyhow!(
            "acoustic corpus memory regression: {actual} KiB exceeds {maximum} KiB"
        ));
    }
    if !report.passed {
        return Err(anyhow!(
            "one or more enforced acoustic corpus scenarios failed"
        ));
    }
    if args.recalibrate_baseline {
        write_recalibrated_baseline(&baseline_path, &report, report_directory)?;
    }
    Ok(())
}

fn default_baseline_path_for(os: &str, arch: &str) -> PathBuf {
    let file_name = if os == "macos" && arch == "aarch64" {
        "baseline.json".to_string()
    } else {
        format!("baseline.{os}-{arch}.json")
    };
    Path::new("data_tests/roomeq/acoustic_corpus").join(file_name)
}

fn rustc_version() -> Option<String> {
    let output = std::process::Command::new("rustc")
        .arg("--version")
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .filter(|version| !version.is_empty())
}

type HeldOutCaptureMap = std::collections::HashMap<String, Vec<Curve>>;

fn align_held_out_captures(
    measurements: &[roomeq_quality::HeldOutMeasurement],
    curves: &[Curve],
    require_named: bool,
) -> Result<(HeldOutCaptureMap, Option<Vec<String>>)> {
    use std::collections::BTreeMap;
    anyhow::ensure!(
        measurements.len() == curves.len(),
        "held-out descriptors and captures differ in length"
    );
    let named = measurements
        .iter()
        .filter(|measurement| measurement.seat_id.is_some())
        .count();
    if named == 0 {
        anyhow::ensure!(
            !require_named || measurements.is_empty(),
            "coherent physical-output held-outs require explicit seat_id values; list order is not seat evidence"
        );
        let mut physical = HeldOutCaptureMap::new();
        for (measurement, curve) in measurements.iter().zip(curves) {
            physical
                .entry(measurement.channel.clone())
                .or_default()
                .push(curve.clone());
        }
        return Ok((physical, None));
    }
    anyhow::ensure!(
        named == measurements.len(),
        "cannot mix named and unnamed held-out seats"
    );
    let mut by_output = BTreeMap::<String, BTreeMap<String, Curve>>::new();
    for (measurement, curve) in measurements.iter().zip(curves) {
        let label = measurement.seat_id.as_ref().unwrap();
        anyhow::ensure!(!label.trim().is_empty(), "empty held-out seat_id");
        let previous = by_output
            .entry(measurement.channel.clone())
            .or_default()
            .insert(label.clone(), curve.clone());
        anyhow::ensure!(
            previous.is_none(),
            "duplicate held-out output '{}' seat '{}'",
            measurement.channel,
            label
        );
    }
    let labels: Vec<_> = by_output.values().next().unwrap().keys().cloned().collect();
    for (output, seats) in &by_output {
        anyhow::ensure!(
            seats.keys().eq(labels.iter()),
            "held-out output '{output}' has a different seat identity set; no broadcasting or index pairing is allowed"
        );
    }
    Ok((
        by_output
            .into_iter()
            .map(|(output, seats)| (output, seats.into_values().collect()))
            .collect(),
        Some(labels),
    ))
}

#[derive(Debug, Serialize, Deserialize)]
struct FrozenGraphReceipt {
    #[serde(default)]
    dsp_identity_version: DspIdentityVersion,
    dsp_sha256: String,
    bundle_json_sha256: String,
    #[serde(default)]
    target_files: std::collections::BTreeMap<String, output_loss::TargetFile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    global_replay_limitation: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bundle_path: Option<PathBuf>,
}

fn graph_reference(path: &Path, document_directory: &Path) -> Result<PathBuf> {
    let absolute = path.canonicalize()?;
    if let Ok(parent) = document_directory.canonicalize()
        && let Ok(relative) = absolute.strip_prefix(parent)
    {
        return Ok(relative.to_owned());
    }
    Ok(absolute)
}

fn freeze_graph(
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
    let target_files = output_loss::target_files(&bundle)?;
    // Seat replay takes file paths. Give it only the FIR bytes verified with
    // this graph, even if a retained package is moved during a long run.
    let replay_assets = tempfile::tempdir_in(source_dir)?;
    for resource in bundle.resources() {
        let replay_path = replay_assets.path().join(resource.relative_path());
        std::fs::create_dir_all(replay_path.parent().context("FIR resource has no parent")?)?;
        std::fs::write(replay_path, resource.bytes())?;
    }
    let graph = bundle.output();
    let global_replay_limitation = preset_comparison::global_replay_limitation(graph);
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

fn evaluate_variant(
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
    let mut result = crate::optimize_room(&room_config, scenario.sample_rate, Some(scratch.path()))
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

fn score_frozen_variant(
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

fn replay_qa_partition(
    result: &RoomOptimizationResult,
    asset_dir: &Path,
    config: &roomeq_model::RoomConfig,
    physical: &std::collections::BTreeMap<String, Vec<Curve>>,
    inputs: &[String],
    sample_rate: f64,
    partition: &str,
) -> Result<Vec<roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback>> {
    let routed = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .is_some();
    let mut playback = Vec::new();
    for input in inputs {
        let seats = if routed {
            physical.values().map(Vec::len).max().unwrap_or(0)
        } else if let Some(drivers) = result
            .channels
            .get(input)
            .and_then(|chain| chain.drivers.as_ref())
        {
            drivers
                .iter()
                .filter_map(|driver| physical.get(&driver.name))
                .map(Vec::len)
                .max()
                .unwrap_or(0)
        } else {
            physical.get(input).map_or(0, Vec::len)
        };
        for seat in 0..seats {
            playback.push(
                roomeq_workflow::room_optimization::seat_replay::replay_final_physical_seat(
                    result,
                    physical,
                    input,
                    seat,
                    config,
                    sample_rate,
                    asset_dir,
                    partition,
                )
                .map_err(|error| anyhow!(error.to_string()))?,
            );
        }
    }
    Ok(playback)
}

fn temporal_quality_evidence(
    result: &RoomOptimizationResult,
    channel_names: &[String],
    training_pre: &[Curve],
    training_post: &[Curve],
    sample_rate: f64,
) -> TemporalQualityEvidence {
    let channels: Vec<_> = channel_names
        .iter()
        .map(|name| {
            let masking = result.channels[name].fir_temporal_masking.as_ref();
            TemporalChannelEvidence {
                pre_ringing_audible_db: masking.map(|metrics| metrics.pre_ringing_audible_db),
                main_time_ms: masking.map(|metrics| metrics.main_time_ms),
                fir_taps: result.channel_results[name]
                    .fir_coeffs
                    .as_ref()
                    .map(Vec::len),
            }
        })
        .collect();
    derive_temporal_quality_evidence(&channels, training_pre, training_post, sample_rate)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_robustness(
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

/// Deterministic sign for the SPL calibration offset of one curve.
fn level_error_sign(seed: u64, index: u64) -> bool {
    let mut state = seed.wrapping_add(index).max(1);
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    state & 1 == 1
}

fn apply_deterministic_measurement_noise(
    curve: &mut Curve,
    seed: u64,
    peak_db: f64,
    coherence_floor: f64,
) {
    let mut state = seed.max(1);
    for value in &mut curve.spl {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let unit = state as f64 / u64::MAX as f64;
        *value += (2.0 * unit - 1.0) * peak_db;
    }
    curve.coherence = Some(ndarray::Array1::from_elem(
        curve.freq.len(),
        coherence_floor,
    ));
}

/// Apply a bounded, deterministic head-position sensitivity proxy.
///
/// The level perturbation is intentionally concentrated above the transition
/// region, where small listener/microphone moves most often change directivity
/// and interference.  A timing perturbation is applied only when a measured
/// phase vector exists; returning `false` keeps that evidence gap explicit.
fn apply_head_position_perturbation(
    curve: &mut Curve,
    seed: u64,
    config: &HeadPositionPerturbationConfig,
    schroeder_hz: Option<f64>,
) -> bool {
    let transition_hz = schroeder_hz.unwrap_or(300.0).max(100.0);
    let sign = if level_error_sign(seed, 0) { 1.0 } else { -1.0 };
    for (index, (frequency, level)) in curve.freq.iter().zip(curve.spl.iter_mut()).enumerate() {
        if !frequency.is_finite() || *frequency <= 0.0 {
            continue;
        }
        let upper_weight = ((*frequency / transition_hz).log2() / 2.0).clamp(0.0, 1.0);
        let ripple = ((*frequency).log2() * 3.17 + seed as f64 * 0.000_001 + index as f64).sin();
        *level += sign * config.level_db * upper_weight * (0.5 + 0.5 * ripple);
    }
    if config.timing_ms == 0.0 {
        return true;
    }
    let Some(phase) = curve.phase.as_mut() else {
        return false;
    };
    for (frequency, phase_deg) in curve.freq.iter().zip(phase.iter_mut()) {
        *phase_deg += sign * 360.0 * frequency * config.timing_ms / 1_000.0;
    }
    curve.min_phase = None;
    curve.excess_phase = None;
    curve.excess_delay_ms = None;
    true
}

fn head_position_evidence_label(
    config: Option<&HeadPositionPerturbationConfig>,
    timing_evidence_available: bool,
) -> &'static str {
    match config {
        None => "not_provided",
        Some(_) if !timing_evidence_available => "synthetic_proxy_timing_evidence_missing",
        Some(_) => "synthetic_proxy",
    }
}

fn candidate_deltas(
    current: &AcousticQualityScorecard,
    candidate: &AcousticQualityScorecard,
) -> CandidateDeltas {
    CandidateDeltas {
        training_weighted_rms_db: candidate.training.post_weighted_rms_median_db
            - current.training.post_weighted_rms_median_db,
        training_p95_db: candidate.training.post_p95_abs_residual_db
            - current.training.post_p95_abs_residual_db,
        held_out_weighted_rms_db: candidate
            .held_out
            .as_ref()
            .zip(current.held_out.as_ref())
            .map(|(candidate, current)| {
                candidate.post_weighted_rms_median_db - current.post_weighted_rms_median_db
            }),
        held_out_p95_db: candidate
            .held_out
            .as_ref()
            .zip(current.held_out.as_ref())
            .map(|(candidate, current)| {
                candidate.post_p95_abs_residual_db - current.post_p95_abs_residual_db
            }),
        held_out_modal_roughness_db_per_octave2: candidate
            .held_out
            .as_ref()
            .and_then(|partition| partition.bass_post_modal_roughness_db_per_octave2)
            .zip(
                current
                    .held_out
                    .as_ref()
                    .and_then(|partition| partition.bass_post_modal_roughness_db_per_octave2),
            )
            .map(|(candidate, current)| candidate - current),
        max_boost_db: candidate.max_boost_db - current.max_boost_db,
    }
}

const RMS_TOLERANCE_DB: f64 = 0.05;
const HEADROOM_TRADE_REDUCTION_DB: f64 = 1.0;
const HEADROOM_TRADE_RMS_DB: f64 = 0.30;

fn candidate_numeric_preference(
    candidate: &AcousticQualityScorecard,
    deltas: &CandidateDeltas,
) -> bool {
    const P95_TOLERANCE_DB: f64 = 0.10;
    const MODAL_TOLERANCE_DB_PER_OCTAVE2: f64 = 0.5;

    let weighted_delta = deltas
        .held_out_weighted_rms_db
        .unwrap_or(deltas.training_weighted_rms_db);
    let p95_delta = deltas.held_out_p95_db.unwrap_or(deltas.training_p95_db);
    let modal_delta = deltas
        .held_out_modal_roughness_db_per_octave2
        .unwrap_or(0.0);
    let no_regression = weighted_delta <= RMS_TOLERANCE_DB
        && p95_delta <= P95_TOLERANCE_DB
        && modal_delta <= MODAL_TOLERANCE_DB_PER_OCTAVE2
        && deltas.max_boost_db <= 0.25;
    let material_improvement =
        weighted_delta < -RMS_TOLERANCE_DB || p95_delta < -P95_TOLERANCE_DB || modal_delta < -0.5;
    let headroom_tradeoff = deltas.max_boost_db <= -HEADROOM_TRADE_REDUCTION_DB
        && weighted_delta <= HEADROOM_TRADE_RMS_DB
        && p95_delta <= P95_TOLERANCE_DB
        && modal_delta <= MODAL_TOLERANCE_DB_PER_OCTAVE2;
    candidate.finite && ((no_regression && material_improvement) || headroom_tradeoff)
}

fn candidate_recommendation_status(
    numeric_preference: bool,
    candidate_quality_gate_passed: bool,
    evidence: HeldOutEvidenceStatus,
    enforced: bool,
) -> CandidateRecommendationStatus {
    use CandidateRecommendationStatus as Recommendation;
    use HeldOutEvidenceStatus as Evidence;

    if !candidate_quality_gate_passed {
        return Recommendation::CandidateQualityGateFailed;
    }
    match evidence {
        Evidence::NoHeldOutMeasurements => Recommendation::NoHeldOutEvidence,
        Evidence::MixedEvidenceClasses => Recommendation::MixedEvidenceNotPromoted,
        Evidence::UnknownEvidenceNotAuthorizingGeneralization => {
            Recommendation::UnknownEvidenceNotPromoted
        }
        Evidence::DeterministicPerturbationRobustnessOnly => {
            Recommendation::DeterministicPerturbationsNotIndependentMeasuredEvidence
        }
        Evidence::IndependentMeasuredSeatsIncomplete => {
            Recommendation::IndependentMeasuredSeatsIncomplete
        }
        Evidence::IndependentMeasuredSeatsReportOnly => {
            Recommendation::IndependentMeasuredSeatsReportOnly
        }
        Evidence::IndependentMeasuredSeatsEnforced if numeric_preference => {
            Recommendation::RecommendedForMeasuredGeneralization
        }
        Evidence::IndependentMeasuredSeatsEnforced => {
            Recommendation::CandidateNotNumericallyPreferred
        }
        Evidence::FemGeneratedModelSpaceOnly if !enforced => {
            Recommendation::FemModelSpaceReportOnly
        }
        Evidence::FemGeneratedModelSpaceOnly if numeric_preference => {
            Recommendation::RecommendedForFemModelSpace
        }
        Evidence::FemGeneratedModelSpaceOnly => Recommendation::CandidateNotNumericallyPreferred,
        Evidence::SyntheticControlOnly if !enforced => Recommendation::SyntheticControlReportOnly,
        Evidence::SyntheticControlOnly if numeric_preference => {
            Recommendation::RecommendedForSyntheticControl
        }
        Evidence::SyntheticControlOnly => Recommendation::CandidateNotNumericallyPreferred,
    }
}

fn print_terminal_summary(report: &CorpusReport) {
    let enforced = report
        .scenarios
        .iter()
        .filter(|scenario| scenario.gate.enforced)
        .count();
    let violations: usize = report
        .scenarios
        .iter()
        .map(|scenario| scenario.gate.violations.len())
        .sum();
    let recommended = report
        .scenarios
        .iter()
        .filter(|scenario| {
            scenario
                .candidate
                .as_ref()
                .is_some_and(|candidate| candidate.recommended)
        })
        .count();
    let numeric_preferences_not_promoted = report
        .scenarios
        .iter()
        .filter(|scenario| {
            scenario
                .candidate
                .as_ref()
                .is_some_and(|candidate| candidate.numeric_preference && !candidate.recommended)
        })
        .count();
    eprintln!(
        "Acoustic summary: {} scenarios, {} enforced, {} violations, {} candidate promotions, {} numeric preferences not promoted, {}",
        report.scenario_count,
        enforced,
        violations,
        recommended,
        numeric_preferences_not_promoted,
        if report.passed { "PASS" } else { "FAIL" }
    );
}

fn render_markdown(report: &CorpusReport) -> String {
    let mut markdown = format!(
        "# RoomEQ acoustic quality\n\nTier: {}  \nPlatform: {}  \nCompiler: {}  \nBaseline: `{}`  \nInput inventory SHA-256: `{}`  \nResult: **{}**\n\n",
        report.tier,
        report.platform.label(),
        report.rustc_version.as_deref().unwrap_or("unknown"),
        report.baseline,
        report.input_inventory_sha256,
        if report.passed { "PASS" } else { "FAIL" }
    );
    markdown.push_str(
        "| Scenario | Topology | Held-out evidence | Post RMS (dB) | P95 (dB) | Modal roughness (dB/oct²) | Gate | Preset switch at fixed level | Candidate recommendation |\n",
    );
    markdown.push_str("|---|---|---|---:|---:|---:|---|---|---|\n");
    for scenario in &report.scenarios {
        let partition = scenario
            .scorecard
            .held_out
            .as_ref()
            .unwrap_or(&scenario.scorecard.training);
        let modal = partition
            .bass_post_modal_roughness_db_per_octave2
            .map(|value| format!("{value:.2}"))
            .unwrap_or_else(|| "n/a".to_string());
        let switch = scenario
            .candidate
            .as_ref()
            .map(|c| c.fixed_level_comparison.markdown_summary())
            .unwrap_or_default();
        let candidate = scenario
            .candidate
            .as_ref()
            .map(|candidate| candidate.recommendation_status.as_str())
            .unwrap_or("not run");
        markdown.push_str(&format!(
            "| {} | {} | {} | {:.3} | {:.3} | {} | {} | {} | {} |\n",
            scenario.id,
            scenario.topology,
            scenario.held_out_evidence_status.as_str(),
            partition.post_weighted_rms_median_db,
            partition.post_p95_abs_residual_db,
            modal,
            if scenario.gate.passed { "pass" } else { "fail" },
            switch,
            candidate,
        ));
    }
    markdown.push_str("\n## Worst output loss by source and seat\n\nEach cell gives loss RMS in dB, input, seat index and sampled band. Gross counts every cut. Target-relative loss credits corrections toward the published channel target at its saved relative level. Coverage counts seats with a supported target. The JSON includes delivered target shortfall for every assessed seat.\n\n");
    markdown.push_str("| Scenario | Preset | Partition | Gross | Target-relative | Gross bass | Target-relative bass | Target coverage |\n|---|---|---|---|---|---|---|---|\n");
    for scenario in &report.scenarios {
        markdown.push_str(
            &scenario
                .fixed_level_output_loss
                .markdown_rows(&scenario.id, "current"),
        );
        if let Some(candidate) = &scenario.candidate {
            markdown.push_str(
                &candidate
                    .fixed_level_output_loss
                    .markdown_rows(&scenario.id, "candidate"),
            );
        }
    }
    markdown
}

fn append_history(
    path: &Path,
    report: &CorpusReport,
    elapsed_ms: u128,
    peak_rss_kib: Option<u64>,
) -> Result<()> {
    use std::io::Write;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create history directory {}", parent.display()))?;
    }
    let scenarios: Vec<_> = report
        .scenarios
        .iter()
        .map(|scenario| {
            let partition = scenario
                .scorecard
                .held_out
                .as_ref()
                .unwrap_or(&scenario.scorecard.training);
            serde_json::json!({
                "id": scenario.id,
                "post_weighted_rms_db": partition.post_weighted_rms_median_db,
                "post_p95_db": partition.post_p95_abs_residual_db,
                "modal_roughness_db_per_octave2":
                    partition.bass_post_modal_roughness_db_per_octave2,
                "passed": scenario.gate.passed,
            })
        })
        .collect();
    let record = serde_json::json!({
        "version": report.version,
        "tier": report.tier,
        "platform": report.platform,
        "rustc_version": report.rustc_version,
        "baseline": report.baseline,
        "input_inventory_sha256": report.input_inventory_sha256,
        "generated_at": chrono::Utc::now().to_rfc3339(),
        "passed": report.passed,
        "elapsed_ms": elapsed_ms,
        "peak_rss_kib": peak_rss_kib,
        "scenarios": scenarios,
    });
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("failed to open history {}", path.display()))?;
    writeln!(file, "{}", serde_json::to_string(&record)?)
        .with_context(|| format!("failed to append history {}", path.display()))
}

fn peak_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        let value = line.strip_prefix("VmHWM:")?.trim();
        value.split_whitespace().next()?.parse().ok()
    })
}

fn write_report(path: &Path, json: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create report directory {}", parent.display()))?;
    }
    std::fs::write(path, json).with_context(|| format!("failed to write report {}", path.display()))
}

#[cfg(test)]
mod tests;
