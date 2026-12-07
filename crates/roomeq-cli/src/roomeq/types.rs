
use super::intersect::intersect_span_of;
use super::helpers::manifest_path_for;
use super::helpers::parse_frequency_samples;
use super::resolve::resolve_reference_path;
use clap::Parser;
use log::warn;
use roomeq_model::MeasurementRef;
use roomeq_workflow::{DEFAULT_FREQUENCY_SAMPLES, ExportFormat};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// User-facing summary of the FINAL acceptance record.
///
/// The outcome and reason come only from the final acceptance report and
/// override any per-stage history: a rejected run with applied-looking
/// stages is still rejected, and an accepted run with failed advisory
/// stages is still accepted. Band and support fields come from the final
/// scorecard when present; anything unmeasured is listed as unassessed and
/// never contributes a passing claim. Constraint detail beyond the HEAD
/// acceptance report awaits the K4 ledger (blocked on the model lane).
#[derive(Debug, Clone, serde::Serialize)]
pub struct FinalDecisionSummary {
    /// One of `accepted`, `unchanged`, `safe_fallback`, `rejected`, `insufficient_evidence`, `unknown`.
    pub outcome: String,
    /// First recorded reason, or `unavailable` when none was recorded.
    pub reason: String,
    /// Active-correction band from the final scorecard, when reported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub correction_band_hz: Option<[f64; 2]>,
    /// Fixed observation band from the final scorecard, when reported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evaluated_band_hz: Option<[f64; 2]>,
    /// Requested sub-bands with no measured support (never passing).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unassessed_bands_hz: Vec<[f64; 2]>,
}

/// Transactional completion marker for one CLI pipeline run.
///
/// The native DSP graph is always written first and is never deleted when a
/// secondary external export fails. This manifest records which assets are
/// valid and who owns them, so a stale or partial export file can never be
/// mistaken for a complete run.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct RunManifest {
    /// Schema version ([`RUN_MANIFEST_VERSION`]).
    pub(super) version: u32,
    /// `"complete"`, `"partial"`, or `"rejected"` (diagnostics only).
    pub(super) status: String,
    /// Sample rate the filters were designed for.
    pub(super) sample_rate: f64,
    /// Native graph asset; playback approval requires a non-rejected status.
    pub(super) native_graph: PathBuf,
    /// Requested external export format, if any.
    pub(super) export_format: Option<String>,
    /// Requested external export path, if any.
    pub(super) export_path: Option<PathBuf>,
    /// Export outcome: `"saved"`, `"failed"`, `"unsupported"`, or `None`
    /// when no export was requested.
    pub(super) export_status: Option<String>,
    /// Export failure detail, if any.
    pub(super) export_error: Option<String>,
    /// Exact asset ownership: every file this run claims as its output.
    /// A failed export path is deliberately absent here.
    pub(super) assets_owned: Vec<PathBuf>,
    /// Fallback-chain provenance, present only when the CLI tried more
    /// than one override. Names the requested (first) and realized
    /// (winning) attempt so the shipped artifact says which override
    /// produced it, not just the base config label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) fallback: Option<ManifestFallbackProvenance>,
}

/// Which fallback attempt produced the shipped native graph.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct ManifestFallbackProvenance {
    /// 1-based index of the winning attempt, or `None` when every attempt
    /// failed and the manifest describes the last diagnostic.
    pub(super) winning_attempt: Option<usize>,
    /// Total attempts in the fallback chain.
    pub(super) attempts_total: usize,
    /// First (requested) attempt label: override path or `"(no override)"`.
    pub(super) requested_label: String,
    /// Winning (realized) attempt label, or `"none"` when every attempt
    /// failed and the manifest describes the last diagnostic.
    pub(super) realized_label: String,
    /// Labels of every attempt that ran, in order.
    pub(super) tried_labels: Vec<String>,
}

/// Stamp fallback-chain provenance onto the shipped run manifest.
///
/// Best-effort: a missing or unreadable manifest keeps its previous
/// content with a warning rather than failing the run. The manifest is
/// a sidecar outside the payload binding, so post-hoc stamping cannot
/// invalidate the shipped graph's ledger.
pub(super) fn record_fallback_provenance(
    output_path: &std::path::Path,
    winner: Option<usize>,
    attempts: &[Option<PathBuf>],
    ran: usize,
    label_of: &dyn Fn(&Option<PathBuf>) -> String,
) {
    if attempts.len() < 2 {
        return;
    }
    let path = manifest_path_for(output_path);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) => {
            warn!(
                "Fallback provenance skipped: cannot read {:?}: {:#}",
                path, error
            );
            return;
        }
    };
    let mut manifest: RunManifest = match serde_json::from_str(&text) {
        Ok(manifest) => manifest,
        Err(error) => {
            warn!(
                "Fallback provenance skipped: cannot parse {:?}: {:#}",
                path, error
            );
            return;
        }
    };
    let ran = ran.min(attempts.len());
    let tried_labels: Vec<String> = attempts.iter().take(ran).map(label_of).collect();
    manifest.fallback = Some(ManifestFallbackProvenance {
        winning_attempt: winner.map(|index| index + 1),
        attempts_total: attempts.len(),
        requested_label: tried_labels
            .first()
            .cloned()
            .unwrap_or_else(|| "(no override)".to_string()),
        realized_label: winner
            .and_then(|index| tried_labels.get(index).cloned())
            .unwrap_or_else(|| "none".to_string()),
        tried_labels,
    });
    if let Err(error) = std::fs::write(
        &path,
        serde_json::to_string_pretty(&manifest).unwrap_or_default(),
    ) {
        warn!(
            "Fallback provenance skipped: cannot write {:?}: {:#}",
            path, error
        );
    }
}

/// Room EQ - Optimize multi-channel speaker systems
#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Automatic equalization for speakers and subwoofers in a room",
    after_help = "Start with the stereo or 2.1 case in examples/roomeq/README.md. For an individual speaker or headphone curve, use autoeq --curve."
)]
pub(super) struct Args {
    /// Path to room configuration JSON file
    #[arg(short, long, required_unless_present_any = ["schema", "convert", "verify_captures", "verification_graph", "verification_session", "verification_convert_ir"])]
    pub(super) config: Option<PathBuf>,

    /// Output DSP chain JSON file
    #[arg(short, long, required_unless_present_any = ["schema", "convert", "verify_captures", "verification_graph", "verification_session", "verification_convert_ir"])]
    pub(super) output: Option<PathBuf>,

    /// Optional standalone interactive HTML report destination path
    #[arg(long)]
    pub(super) report_html: Option<PathBuf>,

    /// Sample rate for filter design (default: 48000 Hz)
    #[arg(long, default_value_t = 48000.0)]
    pub(super) sample_rate: f64,

    /// Number of log-frequency points used to interpolate dense measurements
    #[arg(long, default_value_t = DEFAULT_FREQUENCY_SAMPLES, value_parser = parse_frequency_samples)]
    pub(super) freq_samples: usize,

    /// Enable exact single-channel DE crash recovery in DIR.
    #[arg(
        long,
        value_name = "DIR",
        conflicts_with_all = [
            "fallback_overrides",
            "export_format",
            "export_path",
            "verification_bundle",
            "verification_prediction_inputs",
            "verification_graph",
            "dry_run"
        ]
    )]
    pub(super) recovery_dir: Option<PathBuf>,

    /// Resume an existing exact RoomEQ recovery journal.
    #[arg(long, requires = "recovery_dir")]
    pub(super) resume_recovery: bool,

    /// Verbose output (deprecated, use RUST_LOG env var)
    #[arg(short, long)]
    pub(super) verbose: bool,

    /// Dump JSON schema and exit. Values: "input" (RoomConfig), "output" (DspChainOutput)
    #[arg(long, value_name = "TYPE")]
    pub(super) schema: Option<String>,

    /// Path to override config JSON file (overrides any section: optimizer, speakers, crossovers, etc.)
    #[arg(long, alias = "optim-config")]
    pub(super) override_config: Option<PathBuf>,

    /// Fallback override configs, tried in order when earlier attempts do
    /// not approve playback (comma-separated). The first attempt with an
    /// accepted outcome wins; if none accepts, the first unchanged
    /// (identity) result wins over diagnostics. Export and verification
    /// bundle options apply via re-run or --convert on the shipped output.
    #[arg(long, value_delimiter = ',')]
    pub(super) fallback_overrides: Vec<PathBuf>,

    /// Export DSP chain (camilladsp, apo, easyeffects, wavelet, pipewire, roon, rew, coefficients)
    #[arg(long, value_parser = crate::export_args::parser())]
    pub(super) export_format: Option<ExportFormat>,

    /// Export output file path (defaults to output path with format-appropriate extension)
    #[arg(long)]
    pub(super) export_path: Option<PathBuf>,

    /// Convert an existing DSP chain JSON to an export format (no optimization)
    #[arg(long)]
    pub(super) convert: Option<PathBuf>,

    /// Validate configuration and check measurement files exist, but do not run optimization
    #[arg(long)]
    pub(super) dry_run: bool,

    /// Write a playback-verification bundle for the finalized graph into DIR
    /// (runs after optimization and save; bundle covers the saved output).
    /// Requires --baseline-graph, --calibration-id, --stimulus-hash and
    /// --verification-seats. Exit codes: 0 approved playback (optimize path
    /// only), 1 procedure ran without approval, 2 rejected operator input.
    #[arg(long, value_name = "DIR")]
    pub(super) verification_bundle: Option<PathBuf>,
    /// Generate comparison predictions from a declared physical-output IR matrix.
    #[arg(long, value_name = "JSON", requires = "verification_bundle")]
    pub(super) verification_prediction_inputs: Option<PathBuf>,
    /// Generate a bundle from saved native DSP JSON without rerunning optimization.
    /// Exit 0 means bundle creation only, never recorded-playback approval.
    #[arg(long, value_name = "JSON", requires = "verification_bundle", conflicts_with_all = ["config", "output", "convert", "schema", "verify_captures"])]
    pub(super) verification_graph: Option<PathBuf>,

    /// Baseline graph fingerprint the verification bundle compares against
    /// (16 hex chars from the referenced run; required with
    /// --verification-bundle, never inferred).
    #[arg(long, value_name = "FINGERPRINT")]
    pub(super) baseline_graph: Option<String>,

    /// Calibration identity the operator will record with (required with
    /// --verification-bundle, never inferred).
    #[arg(long, value_name = "ID")]
    pub(super) calibration_id: Option<String>,

    /// Stimulus content hash the operator will play (required with
    /// --verification-bundle, never inferred).
    #[arg(long, value_name = "HASH")]
    pub(super) stimulus_hash: Option<String>,

    /// Comma-separated seat IDs the operator will capture (required with
    /// --verification-bundle, never inferred).
    #[arg(long, value_name = "SEATS")]
    pub(super) verification_seats: Option<String>,

    /// Verify an operator capture manifest and write a machine-readable
    /// report (standalone: needs no --config/--output). Never starts
    /// playback or recording and never overwrites raw takes. A validated
    /// import without declared IR predictions stays insufficient_evidence.
    /// A coverage plan with ir_comparisons checks calibrated mono IR WAVs.
    /// Exit 0 for a complete declared acoustic comparison, 1 for failed,
    /// incomplete, or synthetic evidence, 2 on rejected input.
    #[arg(long, value_name = "MANIFEST")]
    pub(super) verify_captures: Option<PathBuf>,

    /// Destination for the verification report (required with
    /// --verify-captures; must differ from every raw take).
    #[arg(long, value_name = "PATH")]
    pub(super) verification_report: Option<PathBuf>,

    /// Create or reopen a relocatable commissioning session. Use --coverage-plan
    /// to select a candidate, --verify-captures to import takes, and
    /// --verification-report to compare complete evidence.
    #[arg(long, value_name = "JSON", conflicts_with_all = ["config", "output", "convert", "schema", "verification_graph", "verification_bundle", "expected_graph", "expected_stimulus", "dry_run", "export_format", "recovery_dir"])]
    pub(super) verification_session: Option<PathBuf>,

    /// Convert a declared calibrated time/amplitude CSV into a WAV handoff.
    #[arg(long, value_name = "JSON", conflicts_with_all = ["config", "output", "convert", "schema", "verification_graph", "verification_bundle", "verification_session", "verify_captures"])]
    pub(super) verification_convert_ir: Option<PathBuf>,

    /// Native candidate graph bound to a new session or candidate revision.
    #[arg(long, value_name = "JSON", requires = "verification_session")]
    pub(super) verification_session_graph: Option<PathBuf>,

    /// Import pre-fit baseline captures and their declared acquisition identities.
    #[arg(long, value_name = "JSON", requires = "verification_session")]
    pub(super) verification_baseline: Option<PathBuf>,

    /// Select a baseline repeat when several compatible repeats exist.
    #[arg(long, value_name = "ID", requires = "verification_session")]
    pub(super) verification_baseline_repeat: Option<String>,

    /// Record a deployment declaration or attach an uninterpreted readback.
    #[arg(long, value_name = "JSON", requires = "verification_session")]
    pub(super) verification_deployment: Option<PathBuf>,

    /// Freeze a source protocol before capture or select its previously frozen report protocol.
    #[arg(long, value_name = "JSON", requires = "verification_session")]
    pub(super) verification_field_protocol: Option<PathBuf>,

    /// Operator capture-handoff evidence used by the measured field decision.
    #[arg(long, value_name = "JSON", requires = "verification_session")]
    pub(super) verification_field_evidence: Option<PathBuf>,

    /// Write a field decision report from the frozen session and protocol.
    #[arg(long, value_name = "JSON", requires = "verification_session")]
    pub(super) verification_field_report: Option<PathBuf>,

    /// Expected graph fingerprint for --verify-captures (without it only
    /// manifest self-consistency is checked; stale graphs then pass
    /// validation but stay unapproved).
    #[arg(long, value_name = "FINGERPRINT")]
    pub(super) expected_graph: Option<String>,

    /// Expected stimulus hash for --verify-captures.
    #[arg(long, value_name = "HASH")]
    pub(super) expected_stimulus: Option<String>,

    /// Bundle plan (verification-bundle.json) for trial, required
    /// source/seat coverage, and capture sample-rate checks. Optional
    /// ir_comparisons entries enable declared calibrated IR comparisons.
    #[arg(long, value_name = "BUNDLE_JSON")]
    pub(super) coverage_plan: Option<PathBuf>,
}

/// Shippability of one fallback attempt, read back from its saved output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FallbackAttemptOutcome {
    Accepted,
    Unchanged,
    NotShippable,
}

pub(super) struct FallbackCandidateRequest {
    pub(super) sample_rate: f64,
    pub(super) freq_samples: usize,
    pub(super) config_path: PathBuf,
    pub(super) output_path: PathBuf,
    pub(super) override_config: Option<PathBuf>,
    pub(super) shutdown: Arc<AtomicBool>,
}

/// Winner selection over complete attempt outcomes: the first accepted
/// attempt wins; otherwise the first unchanged (identity) result wins over
/// diagnostics; otherwise nothing ships. The runtime loop stops at the
/// first accepted attempt, which is equivalent: later attempts cannot
/// displace an earlier accept.
pub(super) fn select_fallback_winner(outcomes: &[FallbackAttemptOutcome]) -> Option<usize> {
    outcomes
        .iter()
        .position(|outcome| *outcome == FallbackAttemptOutcome::Accepted)
        .or_else(|| {
            outcomes
                .iter()
                .position(|outcome| *outcome == FallbackAttemptOutcome::Unchanged)
        })
}

/// Operator identities for post-save verification-bundle generation.
pub(super) struct BundleOptions {
    pub(super) prediction_manifest: Option<PathBuf>,
    pub(super) dest_dir: Option<PathBuf>,
    pub(super) baseline_graph: Option<String>,
    pub(super) calibration_id: Option<String>,
    pub(super) stimulus_hash: Option<String>,
    pub(super) seats: Option<String>,
}

/// One resolved measurement slot: which source feeds which seat.
#[derive(Debug, Clone)]
pub(super) struct SeatSource {
    pub(super) speaker: String,
    pub(super) seat: String,
    pub(super) kind: &'static str,
    pub(super) reference: Option<MeasurementRef>,
    pub(super) path: Option<PathBuf>,
    /// Whether `seat` came from an explicit measurement name (as opposed to
    /// a positional fallback). Multi-sub dry-run output qualifies named
    /// seats with their subwoofer so repeats across subs do not
    /// false-positive the duplicate check.
    pub(super) named: bool,
}

/// Physical frequency support observed for one measurement.
#[derive(Debug, Clone, Copy)]
pub(super) struct SpanInfo {
    pub(super) fmin_hz: f64,
    pub(super) fmax_hz: f64,
    pub(super) has_phase: bool,
}

/// Seat labels assigned more than once within one speaker (a swapped or
/// duplicated seat assignment is visible here, not silently averaged).
pub(super) fn duplicate_seats(entries: &[SeatSource]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut duplicates = Vec::new();
    for entry in entries {
        if !seen.insert(entry.seat.clone()) && !duplicates.contains(&entry.seat) {
            duplicates.push(entry.seat.clone());
        }
    }
    duplicates
}

/// Observed post-alignment support of one measurement: inline spans come
/// straight from the embedded grid, file spans from the loaded (and grid
/// capped) curve, so support already lost in measurement alignment shows up
/// here instead of being silently inherited by the exporter.
pub(super) fn probe_span(
    reference: &MeasurementRef,
    config_dir: &std::path::Path,
    freq_samples: usize,
) -> Option<SpanInfo> {
    if let MeasurementRef::Inline(inline) = reference
        && !inline.frequencies.is_empty()
    {
        let (fmin_hz, fmax_hz) = intersect_span_of(inline.frequencies.iter().copied())?;
        return Some(SpanInfo {
            fmin_hz,
            fmax_hz,
            has_phase: inline.phase_deg.as_ref().is_some_and(|p| !p.is_empty()),
        });
    }
    let resolved = match reference {
        MeasurementRef::Path(_) | MeasurementRef::Named { .. } => {
            let path = resolve_reference_path(reference, config_dir)?;
            match reference {
                MeasurementRef::Path(_) => MeasurementRef::Path(path),
                MeasurementRef::Named { path: _, name } => MeasurementRef::Named {
                    path,
                    name: name.clone(),
                },
                _ => return None,
            }
        }
        inline => inline.clone(),
    };
    let curve =
        roomeq_workflow::load_measurement_with_frequency_samples(&resolved, freq_samples).ok()?;
    let (fmin_hz, fmax_hz) = intersect_span_of(curve.freq.iter().copied())?;
    Some(SpanInfo {
        fmin_hz,
        fmax_hz,
        has_phase: curve.phase.as_ref().is_some_and(|p| !p.is_empty()),
    })
}
