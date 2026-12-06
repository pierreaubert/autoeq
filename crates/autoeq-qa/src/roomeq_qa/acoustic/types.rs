
use super::baseline::write_recalibrated_baseline;
use super::candidate::candidate_deltas;
use super::candidate::candidate_numeric_preference;
use super::candidate::candidate_recommendation_status;
use super::collect::collect_room_config_file_references;
use super::corpus_report::append_history;
use super::corpus_report::print_terminal_summary;
use super::corpus_report::render_markdown;
use super::evaluate::evaluate_variant;
use super::identities;
use super::input::input_identities;
use super::input::input_inventory_sha256;
use super::helpers::default_baseline_path_for;
use super::helpers::path_label;
use super::helpers::peak_rss_kib;
use super::helpers::record_variant_failure;
use super::helpers::write_report;
use super::output_loss::OutputLossReport;
use super::preset_comparison::PresetComparison;
use anyhow::{Context, Result, anyhow};
use clap::{Parser, ValueEnum};
use roomeq_model::{Curve, DspIdentityVersion};
use roomeq_model::quality::{
    AcousticBaselinePlatform, AcousticCorpusBaseline, AcousticCorpusManifest,
    AcousticCorpusScenario, AcousticQualityScorecard, CandidateRecommendationStatus,
    HeldOutEvidenceStatus, QaTier, QualityBaselineComparison, QualityGateMode, QualityGatePolicy,
    QualityGateReport, QualityRegressionPolicy, compare_quality_to_baseline, evaluate_quality_gate,
};
use roomeq_workflow::load_merged_config_strict;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub(super) enum TierArg {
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
pub(super) enum Command {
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
pub(super) struct Args {
    #[command(subcommand)]
    pub(super) command: Option<Command>,
    #[arg(
        long,
        default_value = "data_tests/roomeq/acoustic_corpus/manifest.json"
    )]
    pub(super) manifest: PathBuf,
    /// Platform-scoped acoustic baseline. Defaults to the repository baseline
    /// for the current OS and architecture.
    #[arg(long)]
    pub(super) baseline: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "pr")]
    pub(super) tier: TierArg,
    /// Run exactly one registered scenario from the selected tier.
    #[arg(long)]
    pub(super) scenario: Option<String>,
    /// Override report-only scenarios and enforce their quality thresholds.
    #[arg(long)]
    pub(super) enforce: bool,
    /// Optional machine-readable report destination. JSON is always printed to stdout.
    #[arg(long)]
    pub(super) output: Option<PathBuf>,
    /// Keep the native preset and sidecars for each frozen variant under this directory.
    #[arg(long)]
    pub(super) graph_dir: Option<PathBuf>,
    /// Optional concise Markdown report destination.
    #[arg(long)]
    pub(super) markdown_output: Option<PathBuf>,
    /// Append a compact NDJSON trend record for CI history.
    #[arg(long)]
    pub(super) history: Option<PathBuf>,
    /// Replace the baseline file with snapshots from this deterministic run.
    #[arg(long)]
    pub(super) recalibrate_baseline: bool,
    /// Optional wall-clock regression limit for the complete corpus run.
    #[arg(long)]
    pub(super) max_runtime_ms: Option<u128>,
    /// Optional peak-resident-memory regression limit (Linux CI).
    #[arg(long)]
    pub(super) max_peak_rss_kib: Option<u64>,
}

#[derive(Debug, Serialize)]
pub(super) struct ScenarioReport {
    pub(super) fixed_level_output_loss: OutputLossReport,
    pub(super) input_files: Vec<InputFileIdentity>,
    pub(super) frozen_graph: FrozenGraphReceipt,
    pub(super) sample_rate_hz: f64,
    pub(super) selected_seed: Option<u64>,
    pub(super) held_out_measurements: Vec<HeldOutEvidenceReport>,
    pub(super) playback_evidence:
        Vec<roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback>,
    pub(super) seed_distribution: Option<roomeq_model::QaSeedDistribution>,
    pub(super) id: String,
    pub(super) provenance: String,
    pub(super) held_out_evidence_status: HeldOutEvidenceStatus,
    pub(super) topology: String,
    pub(super) scorecard: AcousticQualityScorecard,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) baseline_comparison: Option<QualityBaselineComparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) robustness: Option<RobustnessSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) candidate: Option<CandidateReport>,
    pub(super) gate: QualityGateReport,
}

#[derive(Debug, Serialize)]
pub(super) struct HeldOutEvidenceReport {
    pub(super) channel: String,
    pub(super) seat_id: Option<String>,
    pub(super) path: String,
    pub(super) evidence_class: roomeq_model::quality::HeldOutEvidenceClass,
}

#[derive(Debug, Serialize)]
pub(super) struct CandidateReport {
    pub(super) fixed_level_output_loss: OutputLossReport,
    pub(super) frozen_graph: FrozenGraphReceipt,
    pub(super) fixed_level_comparison: PresetComparison,
    pub(super) playback_evidence:
        Vec<roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback>,
    pub(super) seed_distribution: Option<roomeq_model::QaSeedDistribution>,
    pub(super) config: String,
    pub(super) scorecard: AcousticQualityScorecard,
    pub(super) quality_gate: QualityGateReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) robustness: Option<RobustnessSummary>,
    pub(super) deltas: CandidateDeltas,
    /// Numeric preference before checking whether the evidence can support promotion.
    pub(super) numeric_preference: bool,
    pub(super) held_out_evidence_status: HeldOutEvidenceStatus,
    pub(super) recommendation_status: CandidateRecommendationStatus,
    pub(super) recommended: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct CandidateDeltas {
    pub(super) training_weighted_rms_db: f64,
    pub(super) training_p95_db: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) held_out_weighted_rms_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) held_out_p95_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) held_out_modal_roughness_db_per_octave2: Option<f64>,
    pub(super) max_boost_db: f64,
}

#[derive(Debug, Serialize)]
pub(super) struct RobustnessSummary {
    pub(super) playback_evidence: Vec<RobustnessPlayback>,
    pub(super) run_count: usize,
    pub(super) seeds: Vec<u64>,
    pub(super) noise_peak_db: f64,
    pub(super) coherence_floor: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) level_error_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) dropout_fraction: Option<f64>,
    pub(super) worst_weighted_rms_delta_db: f64,
    pub(super) worst_p95_delta_db: f64,
    /// `not_provided` is intentional: ordinary seat/noise robustness is not a
    /// head-position experiment.  `synthetic_proxy` is never a binaural or
    /// precedence claim.
    pub(super) head_position_evidence: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) head_position_level_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) head_position_timing_ms: Option<f64>,
    pub(super) head_position_timing_evidence_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) head_position_worst_weighted_rms_delta_db: Option<f64>,
    pub(super) all_finite: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct RobustnessPlayback {
    pub(super) seed: u64,
    pub(super) seats:
        Vec<roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback>,
}

pub(super) struct VariantEvaluation {
    pub(super) fixed_level_output_loss: OutputLossReport,
    pub(super) frozen_graph: FrozenGraphReceipt,
    pub(super) captures_sha256: String,
    pub(super) training_max_boost_db: f64,
    pub(super) selected_seed: Option<u64>,
    pub(super) playback_evidence:
        Vec<roomeq_workflow::room_optimization::seat_replay::FinalPhysicalSeatPlayback>,
    pub(super) seed_distribution: Option<roomeq_model::QaSeedDistribution>,
    pub(super) scorecard: AcousticQualityScorecard,
    pub(super) robustness: Option<RobustnessSummary>,
}

#[derive(Debug, Serialize)]
pub(super) struct CorpusReport {
    pub(super) manifest_input: InputFileIdentity,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) executable_sha256: Option<String>,
    pub(super) baseline_input: InputFileIdentity,
    pub(super) input_inventory_sha256: String,
    pub(super) input_files: Vec<InputFileIdentity>,
    pub(super) version: String,
    pub(super) tier: String,
    pub(super) platform: AcousticBaselinePlatform,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) rustc_version: Option<String>,
    pub(super) baseline: String,
    pub(super) scenario_count: usize,
    pub(super) passed: bool,
    pub(super) scenarios: Vec<ScenarioReport>,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq, Serialize)]
pub(super) struct InputFileIdentity {
    pub(super) role: String,
    pub(super) path: String,
    pub(super) sha256: String,
    pub(super) size_bytes: u64,
}

#[derive(Debug, Clone)]
pub(super) struct InputSnapshot {
    pub(super) identity: InputFileIdentity,
    pub(super) requested_path: PathBuf,
    pub(super) resolved_path: PathBuf,
}

#[derive(Debug, Serialize)]
pub(super) struct ChangedInput {
    pub(super) role: String,
    pub(super) path: String,
    pub(super) expected_sha256: String,
    pub(super) observed_sha256: Option<String>,
    pub(super) error: Option<String>,
}

pub(super) fn snapshot_file(role: impl Into<String>, path: &Path) -> Result<InputSnapshot> {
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

pub(super) fn scenario_input_snapshots(
    scenario: &AcousticCorpusScenario,
) -> Result<Vec<InputSnapshot>> {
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

pub(super) fn changed_inputs(snapshots: &[InputSnapshot]) -> Vec<ChangedInput> {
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
    let registry = crate::roomeq_qa::registry::load_registry()?;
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

pub(super) fn rustc_version() -> Option<String> {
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

pub(super) type HeldOutCaptureMap = std::collections::HashMap<String, Vec<Curve>>;

pub(super) fn align_held_out_captures(
    measurements: &[roomeq_model::quality::HeldOutMeasurement],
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
pub(super) struct FrozenGraphReceipt {
    #[serde(default)]
    pub(super) dsp_identity_version: DspIdentityVersion,
    pub(super) dsp_sha256: String,
    pub(super) bundle_json_sha256: String,
    #[serde(default)]
    pub(super) target_files: std::collections::BTreeMap<String, super::output_loss::TargetFile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) global_replay_limitation: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) bundle_path: Option<PathBuf>,
}
