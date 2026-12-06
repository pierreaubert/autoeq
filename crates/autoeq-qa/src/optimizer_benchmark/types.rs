
use super::budget_profile_record::BudgetProfileRecord;
use super::helpers::quantile;
use super::helpers::sha256_hex;
use crate::optimizer_benchmark_sources::SourceSnapshot;
use autoeq_optim::optim::run_control::OptimizerRunControl;
use autoeq_optim::optim::{ObjectiveData, OptimizerTermination};
use clap::Parser;
use ndarray::Array1;
use roomeq_engine::Curve;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

pub(super) type CurvePoints = Vec<(f64, f64)>;

pub(super) type HeadphoneEarCurves = (CurvePoints, CurvePoints);

/// Options that change a reproducible benchmark matrix run.
#[derive(Debug, Clone, Default)]
pub struct BenchmarkRunOptions {
    /// Override the manifest's search evaluation cap.
    pub evaluation_budget: Option<usize>,
    /// Sweep these evaluation budgets (overrides the single cap and
    /// any manifest axis). Budgets vary at fixed filter count.
    pub evaluation_budgets: Option<Vec<usize>>,
    /// Sweep these PEQ filter counts (overrides any manifest axis).
    pub filter_counts: Option<Vec<usize>>,
    /// Override the manifest's cooperative per-cell wall-clock cutoff in milliseconds.
    pub time_budget_millis: Option<u64>,
    /// Override the manifest's seeds.
    pub seeds: Option<Vec<u64>>,
    /// Stop after this many matrix cells (for smoke checks only).
    pub limit_cells: Option<usize>,
}

#[derive(Default)]
pub(super) struct CancellationInner {
    pub(super) requested: AtomicBool,
    pub(super) active: Mutex<Option<OptimizerRunControl>>,
}

/// Common filter limits for the benchmark matrix.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FilterLimits {
    /// Lowest center frequency in Hz.
    pub min_frequency_hz: f64,
    /// Highest center frequency in Hz.
    pub max_frequency_hz: f64,
    /// Lowest filter Q.
    pub min_q: f64,
    /// Highest filter Q.
    pub max_q: f64,
    /// Lowest filter gain in dB.
    pub min_gain_db: f64,
    /// Highest filter gain in dB.
    pub max_gain_db: f64,
}

/// Fixture provenance and case-specific data declaration.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FixtureDeclaration {
    /// Stable case identifier.
    pub id: String,
    /// `headphone` or `speaker`.
    pub domain: String,
    /// Built-in fixture loader identifier.
    pub kind: String,
    /// Source summary.
    pub source: String,
    /// Optional source URL recorded by the checked-in declaration.
    #[serde(default)]
    pub source_url: Option<String>,
    /// Exact rights statement for this fixture.
    pub license: String,
    /// Paths used to build this fixture, relative to the repository root.
    #[serde(default)]
    pub source_paths: Vec<String>,
    /// Documented input normalization and limitations.
    pub normalization: String,
    /// Scored frequency range lower bound in Hz.
    pub frequency_min_hz: f64,
    /// Scored frequency range upper bound in Hz.
    pub frequency_max_hz: f64,
    /// Analytic fixture grid size; absent for measured data.
    #[serde(default)]
    pub frequency_points: Option<usize>,
    /// Analytic plant PEQ rows as `[center_hz, q, gain_db]`.
    #[serde(default)]
    pub plant_filters_hz_q_gain_db: Vec<[f64; 3]>,
    /// Analytic baseline tilt in dB per octave.
    #[serde(default)]
    pub tilt_db_per_octave: f64,
    /// Analytic residual ripple amplitude in dB.
    #[serde(default)]
    pub ripple_amplitude_db: f64,
    /// Analytic residual ripple cycles per octave.
    #[serde(default)]
    pub ripple_cycles_per_octave: f64,
    /// Analytic right-channel level shape offset in dB.
    #[serde(default)]
    pub right_channel_offset_db: f64,
    /// Per-device clock and calibration declarations. `not recorded` is kept
    /// explicit for historical fixtures whose sources omit these facts.
    #[serde(default)]
    pub capture_devices: Vec<CaptureDeviceDeclaration>,
}

/// Device-specific acquisition identity retained with each measured fixture.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CaptureDeviceDeclaration {
    /// Measurement role, such as a microphone or interface.
    pub role: String,
    /// Device name or `not recorded`.
    pub device: String,
    /// Device clock domain or `not recorded`.
    pub clock_domain: String,
    /// Calibration identity/status or `not recorded`.
    pub calibration: String,
}

/// Machine-readable report for one complete or partial fixed matrix run.
#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkReport {
    /// Report protocol identifier.
    pub schema: &'static str,
    /// SHA-256 of the checked-in manifest bytes.
    pub manifest_sha256: String,
    /// Version of the optimizer crate implementation.
    pub optimizer_version: &'static str,
    /// Declared common candidate-evaluation cap.
    pub declared_evaluation_budget: usize,
    /// Cooperative per-cell optimizer cutoff in milliseconds.
    pub declared_time_budget_millis: u64,
    /// Seed set actually requested.
    pub seeds: Vec<u64>,
    /// Evaluation budgets actually swept (one entry = fixed budget).
    pub declared_evaluation_budgets: Vec<usize>,
    /// Filter counts actually swept (one entry = fixed count).
    pub filter_counts: Vec<usize>,
    /// Whether every requested fixture/backend/seed cell ran.
    pub complete_matrix: bool,
    /// Whether cancellation stopped the matrix or a cell.
    pub cancelled: bool,
    /// Fixed fixture declarations and source hashes.
    pub fixtures: Vec<FixtureProvenance>,
    /// Individual backend/seed outcomes.
    pub cells: Vec<BenchmarkCell>,
    /// Descriptive distributions across seeds for each fixture/backend.
    pub distributions: Vec<BenchmarkDistribution>,
}

/// Source identities included in a benchmark report.
#[derive(Debug, Clone, Serialize)]
pub struct FixtureProvenance {
    /// Full checked-in declaration.
    pub declaration: FixtureDeclaration,
    /// SHA-256 values keyed by repository-relative path.
    pub source_sha256: BTreeMap<String, String>,
    /// Analytic fixture declaration hash when it has no source file.
    pub declaration_sha256: Option<String>,
}

/// Effective configuration and actual evaluation counts for one cell.
#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkCell {
    /// Fixed case identifier.
    pub case_id: String,
    /// `headphone` or `speaker`.
    pub domain: String,
    /// Requested registry name (canonical for this matrix).
    pub requested_backend: String,
    /// Backend resolved by the production registry.
    pub resolved_backend: String,
    /// Optimizer implementation version.
    pub optimizer_version: &'static str,
    /// Stochastic seed supplied to the optimizer.
    pub seed: u64,
    /// Common hard candidate-evaluation cap.
    pub declared_evaluation_budget: usize,
    /// Cooperative cutoff for the cell's optimizer invocation in milliseconds.
    pub time_budget_millis: u64,
    /// Whether the final cell snapshot observed its cooperative deadline flag.
    pub timed_out: bool,
    /// Whether the final cell snapshot observed an explicit user-cancel flag.
    pub user_cancelled: bool,
    /// Effective solver population/batch/generation settings, if reported.
    pub budget_profile: Option<BudgetProfileRecord>,
    /// Shared PEQ and search configuration passed to the optimizer.
    pub search_config: SearchConfigRecord,
    /// Wall time from baseline scoring through final metric reporting.
    pub elapsed_millis: u64,
    /// Time spent inside the controlled optimizer call, including finalization.
    pub optimizer_elapsed_millis: u64,
    /// Search, finalization, and post-run scorer accounting.
    pub evaluation_counts: EvaluationCountsRecord,
    /// Typed optimizer termination after applying the final run-control snapshot.
    pub termination: Option<OptimizerTermination>,
    /// Backend status text or a preflight refusal reason.
    pub status: String,
    /// Actionable refusal or budget-exhaustion detail, when present.
    pub refusal: Option<String>,
    /// True only when the production optimizer finalizer accepted the result.
    pub feasible: bool,
    /// What the cell actually delivered, split so delivery, useful
    /// improvement, timeouts, and refusals are never counted as one another.
    pub delivered_decision: DeliveredDecision,
    /// Finite final PEQ parameter triplets, when the result was accepted.
    pub parameters: Option<Vec<f64>>,
    /// Per-measurement baseline and final training losses.
    pub training: Vec<ObjectiveMetric>,
    /// Held-out measurement outcomes, empty for fixtures without held-out data.
    pub held_out: Vec<ObjectiveMetric>,
    /// Worst held-out loss when available, otherwise worst training loss.
    pub comparison_loss: Option<f64>,
    /// Number of selected held-out/training measurements expected in comparison.
    pub comparison_measurements_expected: usize,
    /// Number of selected measurements with a finite final score.
    pub comparison_measurements_available: usize,
    /// Whether every selected comparison measurement has a finite final score.
    pub comparison_available: bool,
    /// Common realized transfer/gain/Q summary for the accepted candidate.
    pub realized: Option<RealizedFilterSummary>,
    /// Finite bound violation computed from final candidate evidence.
    pub maximum_bound_violation: Option<f64>,
}

/// Delivered outcome of one benchmark cell.
///
/// A delivered artifact, a useful correction, and a timeout that kept its
/// incumbent are different outcomes and must be counted separately:
/// `feasible` alone cannot distinguish an accepted improvement from an
/// accepted regression, nor a converged run from a timed-out one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveredDecision {
    /// Feasible candidate whose worst comparison loss beat the baseline.
    AcceptedImprovement,
    /// Feasible candidate that did not beat the baseline comparison loss.
    AcceptedNoImprovement,
    /// Feasible candidate delivered without complete comparison scoring.
    AcceptedComparisonUnavailable,
    /// Cooperative time budget hit; the feasible incumbent was retained.
    TimedOutWithIncumbent,
    /// Cooperative time budget hit with no feasible candidate.
    TimedOutNoCandidate,
    /// Explicit cancellation before a feasible candidate was delivered.
    Cancelled,
    /// Refused before or during search (see `refusal` for the reason).
    Refused,
    /// Search completed without a feasible candidate and no refusal reason.
    Infeasible,
}

/// Classify what a cell delivered from its terminal evidence.
///
/// Improvement compares worst final versus worst baseline loss over the
/// same selected comparison measurements, mirroring `comparison_loss`.
#[allow(clippy::too_many_arguments)]
pub(super) fn delivered_decision(
    feasible: bool,
    timed_out: bool,
    user_cancelled: bool,
    has_refusal: bool,
    comparison_available: bool,
    baseline_worst: Option<f64>,
    final_worst: Option<f64>,
) -> DeliveredDecision {
    if !feasible {
        if timed_out {
            return DeliveredDecision::TimedOutNoCandidate;
        }
        if user_cancelled {
            return DeliveredDecision::Cancelled;
        }
        if has_refusal {
            return DeliveredDecision::Refused;
        }
        return DeliveredDecision::Infeasible;
    }
    if timed_out {
        return DeliveredDecision::TimedOutWithIncumbent;
    }
    match (comparison_available, baseline_worst, final_worst) {
        (true, Some(baseline), Some(final_loss)) if final_loss < baseline => {
            DeliveredDecision::AcceptedImprovement
        }
        (true, Some(_), Some(_)) => DeliveredDecision::AcceptedNoImprovement,
        _ => DeliveredDecision::AcceptedComparisonUnavailable,
    }
}

/// Declared search parameters that affect backend work.
#[derive(Debug, Clone, Serialize)]
pub struct SearchConfigRecord {
    /// Number of PEQ filters.
    pub filter_count: usize,
    /// Candidate-vector dimension.
    pub parameter_dimension: usize,
    /// Effective common population setting.
    pub population_size: usize,
    /// DE strategy setting.
    pub de_strategy: String,
    /// BO acquisition function.
    pub bo_acquisition: String,
    /// BO initial sample request.
    pub bo_initial_samples: usize,
    /// BO batch request.
    pub bo_batch_size: usize,
    /// Whether backend parallelism is disabled for reproducibility.
    pub deterministic_single_thread: bool,
    /// PEQ model identifier.
    pub peq_model: String,
    /// Sample rate used for digital filter realization.
    pub sample_rate_hz: f64,
    /// Frequency bounds in Hz.
    pub frequency_bounds_hz: [f64; 2],
    /// Q bounds.
    pub q_bounds: [f64; 2],
    /// Gain bounds in dB.
    pub gain_bounds_db: [f64; 2],
}

/// Search and validation evaluation accounting for a cell.
#[derive(Debug, Clone, Default, Serialize)]
pub struct EvaluationCountsRecord {
    /// Search candidate calls admitted under the common hard cap.
    pub search_started: usize,
    /// Admitted search calls that returned.
    pub search_completed: usize,
    /// Search candidate calls that unwound before returning.
    pub search_failed: usize,
    /// Measurement losses started during search candidate calls.
    pub search_components_started: usize,
    /// Measurement losses returned during search candidate calls.
    pub search_components_completed: usize,
    /// Solver objective calls refused after cancellation or cap exhaustion.
    pub search_refused: usize,
    /// Candidate calls made by production finalization.
    pub finalization_started: usize,
    /// Finalization candidate calls that returned.
    pub finalization_completed: usize,
    /// Finalization candidate calls that unwound before returning.
    pub finalization_failed: usize,
    /// Measurement losses evaluated during finalization.
    pub finalization_components_started: usize,
    /// Finalization measurement losses that returned.
    pub finalization_components_completed: usize,
    /// Explicit baseline/training/held-out metric calls after/before search.
    pub metric_candidate_evaluations: usize,
    /// Per-measurement scorer calls made for those reported metrics.
    pub metric_components_completed: usize,
    /// Total returned full candidate objective calls, including checks.
    pub total_completed_candidate_evaluations: usize,
    /// Candidate calls that panicked across search and finalization.
    pub total_failed_candidate_evaluations: usize,
}

/// Per-measurement realized objective values.
#[derive(Debug, Clone, Serialize)]
pub struct ObjectiveMetric {
    /// Stable measurement identifier, for example `left` or `heldout_right_1`.
    pub measurement_id: String,
    /// Baseline score at the common deterministic initial vector.
    pub baseline_loss: Option<f64>,
    /// Final score at the accepted PEQ candidate.
    pub final_loss: Option<f64>,
}

/// Summary computed from the realized filter transfer and parameters.
#[derive(Debug, Clone, Serialize)]
pub struct RealizedFilterSummary {
    /// Number of non-negligible filter gains.
    pub active_filter_count: usize,
    /// Maximum absolute filter gain in dB.
    pub max_absolute_filter_gain_db: f64,
    /// Maximum filter Q.
    pub maximum_q: f64,
    /// Minimum realized correction dB in the scored band.
    pub minimum_transfer_db: f64,
    /// Maximum realized correction dB in the scored band.
    pub maximum_transfer_db: f64,
    /// RMS realized correction magnitude in dB over the scored grid.
    pub rms_transfer_db: f64,
}

/// Descriptive across-seed/backend outcome summary. No product tier is
/// derived from these values.
#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkDistribution {
    /// Fixed case identifier.
    pub case_id: String,
    /// Canonical resolved backend identity.
    pub resolved_backend: String,
    /// Declared per-cell search evaluation budget grouping these rows.
    pub declared_evaluation_budget: usize,
    /// PEQ filter count grouping these rows.
    pub filter_count: usize,
    /// Number of completed seed cells.
    pub seed_count: usize,
    /// Number of feasible seed cells.
    pub feasible_count: usize,
    /// Refusals or failed cells with a reason.
    pub refused_count: usize,
    /// Cells missing at least one required finite comparison score.
    pub comparison_unavailable_count: usize,
    /// Median comparison loss across feasible cells.
    pub median_comparison_loss: Option<f64>,
    /// 5th percentile comparison loss across feasible cells.
    pub p05_comparison_loss: Option<f64>,
    /// 95th percentile comparison loss across feasible cells.
    pub p95_comparison_loss: Option<f64>,
    /// Median actual admitted search evaluations.
    pub median_search_evaluations: Option<f64>,
    /// Median finalization (validation) evaluations, counted separately
    /// from search so restart policies cannot hide validation work.
    pub median_finalization_evaluations: Option<f64>,
    /// 95th percentile runtime in milliseconds.
    pub p95_elapsed_millis: Option<f64>,
    /// Cells that delivered a feasible improvement over baseline.
    pub delivered_improvement_count: usize,
    /// Cells that delivered a feasible candidate without improving.
    pub delivered_no_improvement_count: usize,
    /// Timed-out cells that retained a feasible incumbent.
    pub timed_out_with_incumbent_count: usize,
    /// Cells that delivered nothing (refused, infeasible, cancelled, or
    /// timed out with no candidate).
    pub not_delivered_count: usize,
}

#[derive(Debug, Clone)]
pub(super) struct MeasurementObjective {
    pub(super) id: String,
    pub(super) data: ObjectiveData,
    /// Input curve after the fixture's declared 425 Hz source normalization.
    /// The RoomEQ engine applies and records its correction-band normalization
    /// separately for each dispatch.
    pub(super) source_curve: Curve,
}

#[derive(Debug, Clone)]
pub(super) struct LoadedCase {
    pub(super) declaration: FixtureDeclaration,
    pub(super) freqs: Array1<f64>,
    pub(super) training: Vec<MeasurementObjective>,
    pub(super) held_out: Vec<MeasurementObjective>,
}

pub(super) fn worst_metric(
    metrics: &[ObjectiveMetric],
    select: impl Fn(&ObjectiveMetric) -> Option<f64>,
) -> Option<f64> {
    let mut selected = metrics.iter().map(select);
    let first = selected.next()??;
    if !first.is_finite() {
        return None;
    }
    selected.try_fold(first, |worst, next| {
        let value = next?;
        value.is_finite().then_some(worst.max(value))
    })
}

pub(super) fn summarize_distributions(cells: &[BenchmarkCell]) -> Vec<BenchmarkDistribution> {
    let mut keys = BTreeMap::<(String, String, usize, usize), Vec<&BenchmarkCell>>::new();
    for cell in cells {
        keys.entry((
            cell.case_id.clone(),
            cell.resolved_backend.clone(),
            cell.declared_evaluation_budget,
            cell.search_config.filter_count,
        ))
        .or_default()
        .push(cell);
    }
    keys.into_iter()
        .map(
            |((case_id, resolved_backend, declared_evaluation_budget, filter_count), rows)| {
                let mut losses = rows
                    .iter()
                    .filter(|row| row.feasible)
                    .filter_map(|row| row.comparison_loss)
                    .collect::<Vec<_>>();
                let mut evals = rows
                    .iter()
                    .map(|row| row.evaluation_counts.search_completed as f64)
                    .collect::<Vec<_>>();
                let mut finalization_evals = rows
                    .iter()
                    .map(|row| row.evaluation_counts.finalization_completed as f64)
                    .collect::<Vec<_>>();
                finalization_evals.sort_by(f64::total_cmp);
                let decision_count = |decisions: &[DeliveredDecision]| {
                    rows.iter()
                        .filter(|row| decisions.contains(&row.delivered_decision))
                        .count()
                };
                let mut runtimes = rows
                    .iter()
                    .map(|row| row.elapsed_millis as f64)
                    .collect::<Vec<_>>();
                losses.sort_by(f64::total_cmp);
                evals.sort_by(f64::total_cmp);
                runtimes.sort_by(f64::total_cmp);
                BenchmarkDistribution {
                    case_id,
                    resolved_backend,
                    declared_evaluation_budget,
                    filter_count,
                    seed_count: rows.len(),
                    feasible_count: rows.iter().filter(|row| row.feasible).count(),
                    refused_count: rows.iter().filter(|row| row.refusal.is_some()).count(),
                    comparison_unavailable_count: rows
                        .iter()
                        .filter(|row| !row.comparison_available)
                        .count(),
                    median_comparison_loss: quantile(&losses, 0.5),
                    p05_comparison_loss: quantile(&losses, 0.05),
                    p95_comparison_loss: quantile(&losses, 0.95),
                    median_search_evaluations: quantile(&evals, 0.5),
                    median_finalization_evaluations: quantile(&finalization_evals, 0.5),
                    p95_elapsed_millis: quantile(&runtimes, 0.95),
                    delivered_improvement_count: decision_count(&[
                        DeliveredDecision::AcceptedImprovement,
                    ]),
                    delivered_no_improvement_count: decision_count(&[
                        DeliveredDecision::AcceptedNoImprovement,
                        DeliveredDecision::AcceptedComparisonUnavailable,
                    ]),
                    timed_out_with_incumbent_count: decision_count(&[
                        DeliveredDecision::TimedOutWithIncumbent,
                    ]),
                    not_delivered_count: decision_count(&[
                        DeliveredDecision::TimedOutNoCandidate,
                        DeliveredDecision::Cancelled,
                        DeliveredDecision::Refused,
                        DeliveredDecision::Infeasible,
                    ]),
                }
            },
        )
        .collect()
}

pub(super) fn fixture_provenance(
    declaration: &FixtureDeclaration,
    sources: &SourceSnapshot,
) -> Result<FixtureProvenance, String> {
    let hashes = sources.hashes().clone();
    let declaration_sha256 = if declaration.source_paths.is_empty() {
        Some(sha256_hex(
            &serde_json::to_vec(declaration).map_err(|error| error.to_string())?,
        ))
    } else {
        None
    };
    Ok(FixtureProvenance {
        declaration: declaration.clone(),
        source_sha256: hashes,
        declaration_sha256,
    })
}

/// Create a report JSON writer for callers that want to preserve partial runs.
pub fn write_report(path: Option<&Path>, report: &BenchmarkReport) -> Result<(), String> {
    match path {
        Some(path) => {
            let file = File::create(path)
                .map_err(|error| format!("cannot create {}: {error}", path.display()))?;
            serde_json::to_writer_pretty(file, report)
                .map_err(|error| format!("cannot write {}: {error}", path.display()))
        }
        None => serde_json::to_writer_pretty(std::io::stdout(), report)
            .map_err(|error| format!("cannot write report to stdout: {error}")),
    }
}

/// Public CLI option shape shared with the dedicated binary.
#[derive(Debug, Parser)]
#[command(
    name = "optimizer-benchmark",
    about = "Run the fixed AutoEQ optimizer benchmark matrix"
)]
pub struct BenchmarkCliArgs {
    /// Select the separate 44.1/96 kHz filter-realization canary inventory.
    #[arg(long)]
    pub rate_canary: bool,
    /// Write the JSON report to a file instead of stdout.
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Override the common search evaluation cap.
    #[arg(long)]
    pub evaluation_budget: Option<usize>,
    /// Sweep evaluation budgets as a comma-separated list (budget
    /// response at fixed filter count).
    #[arg(long, value_delimiter = ',')]
    pub evaluation_budgets: Vec<usize>,
    /// Sweep PEQ filter counts as a comma-separated list.
    #[arg(long, value_delimiter = ',')]
    pub filter_counts: Vec<usize>,
    /// Override the cooperative per-cell optimizer cutoff in seconds.
    #[arg(long)]
    pub time_budget_seconds: Option<u64>,
    /// Override seeds as a comma-separated list.
    #[arg(long, value_delimiter = ',')]
    pub seeds: Vec<u64>,
    /// Run only the first N cells, for smoke checks.
    #[arg(long)]
    pub limit_cells: Option<usize>,
    /// Run exactly one cell from a JSON `BenchmarkCellSpec` file.
    #[arg(long, conflicts_with = "list_cell_specs")]
    pub cell_spec: Option<PathBuf>,
    /// Print the immutable per-cell specification matrix as JSON.
    #[arg(long, conflicts_with = "cell_spec")]
    pub list_cell_specs: bool,
}
