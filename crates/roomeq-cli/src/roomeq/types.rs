use super::helpers::manifest_path_for;
use super::helpers::parse_frequency_samples;
use super::intersect::intersect_span_of;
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
    #[arg(short, long, required_unless_present_any = ["schema", "convert", "rme_list_ports"])]
    pub(super) config: Option<PathBuf>,

    /// Output DSP chain JSON file
    #[arg(short, long, required_unless_present_any = ["schema", "convert", "rme_list_ports"])]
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

    /// Export DSP chain (camilladsp, apo, easyeffects, wavelet, pipewire, roon, rew, coefficients, rme-adi2, rme-totalmix)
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

    /// RME ADI-2 model for SysEx DeviceID: dac (0x71), pro (0x72), or 2-4-pro (0x73)
    #[arg(long, default_value = "dac", value_name = "MODEL")]
    pub(super) rme_device: String,

    /// Upload the resulting EQ directly to a connected RME ADI-2 DAC/Pro over USB MIDI
    #[arg(long, default_value_t = false)]
    pub(super) rme_midi_write: bool,

    /// RME ADI-2 destination: line, phones, iem, or preset:1..20 (default: line)
    #[arg(long, default_value = "line", value_name = "TARGET")]
    pub(super) rme_target: String,

    /// Name for an RME ADI-2 EQ preset slot (up to 14 printable ASCII characters)
    #[arg(long, value_name = "NAME")]
    pub(super) rme_preset_name: Option<String>,

    /// Substring filter to select a specific MIDI port for RME ADI-2 communication
    #[arg(long, value_name = "SUBSTR")]
    pub(super) rme_midi_port: Option<String>,

    /// Skip MIDI read-back verification after uploading to RME ADI-2
    #[arg(long, default_value_t = false)]
    pub(super) rme_no_verify: bool,

    /// Print the encoded RME ADI-2 SysEx frames as hex without opening a MIDI port
    #[arg(long, default_value_t = false)]
    pub(super) rme_dry_run: bool,

    /// List available MIDI input/output ports (highlighting RME ADI-2 ports) and exit
    #[arg(long, default_value_t = false)]
    pub(super) rme_list_ports: bool,

    /// Push the resulting Room EQ live to RME TotalMix FX over UDP Global OSC (UFX+, UFX II/III, UCX II, 802 FS)
    #[arg(long, default_value_t = false)]
    pub(super) rme_osc_write: bool,

    /// Target host:port for RME TotalMix FX Global OSC (default: 127.0.0.1:7001)
    #[arg(long, default_value = "127.0.0.1:7001", value_name = "HOST:PORT")]
    pub(super) rme_osc_host: String,

    /// Optional comma-separated RoomEQ-channel to TotalMix 1-based output map (e.g. L=1,R=2,Sub1=3)
    #[arg(long, value_name = "MAP")]
    pub(super) rme_osc_channels: Option<String>,

    /// Print encoded TotalMix FX Global OSC messages without opening a UDP socket
    #[arg(long, default_value_t = false)]
    pub(super) rme_osc_dry_run: bool,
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
