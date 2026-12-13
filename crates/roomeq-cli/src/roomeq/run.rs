use super::consts::WAVELET_IMPORT_NOTICE;
use super::consts::export_preflight_warnings;
use super::execute::execute_fallback_candidate;
use super::execute::execute_optimization;
use super::execute::execute_with_fallback;
use super::helpers::collect_measurement_paths;
use super::helpers::enabled_phase_controls;
use super::helpers::is_known_algorithm;
use super::helpers::manifest_path_for;
use super::helpers::strict_input_schema;
use super::intersect::intersect_spans;
use super::multisub::multisub_seat_order_mismatch;
use super::require::require_output_playback_approval;
use super::resolve::resolve_external_destination;
use super::resolve::resolve_seat_sources;
use super::types::Args;
use super::types::BundleOptions;
use super::types::duplicate_seats;
use super::types::probe_span;
use super::validate::validate_optimizer_resources;
use anyhow::{Context, Result, anyhow};
use clap::Parser;
use log::{info, warn};
use roomeq_model::DspChainOutput;
use roomeq_workflow::{
    ExportFormat, load_config_with_frequency_samples,
    output_bundle::{self as bundle},
};
use schemars::schema_for;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// Run-log path for a pipeline output, e.g. `dsp.json` -> `dsp_files/roomeq.log`.
pub(super) fn run_log_path_for(output_path: &std::path::Path) -> PathBuf {
    bundle::run_log_path_for(output_path)
}

/// Every file the run owns: the slim JSON plus all files in the sibling
/// assets directory (sidecars, curves, manifest, log) plus an optional
/// external export next to the JSON.
pub(super) fn owned_assets(
    output_path: &std::path::Path,
    export_path: Option<&std::path::Path>,
) -> Vec<PathBuf> {
    let mut owned = vec![output_path.to_path_buf()];
    let assets_dir = bundle::assets_dir_for(output_path);
    // Owned assets are files: recurse into real subdirectories (e.g. the
    // rebased FIR `resources/` bundle) instead of claiming the directory
    // itself, which no artifact check can verify as bytes. Symlinks are
    // listed as-is so a dangling link still fails verification downstream.
    let mut pending_dirs = vec![assets_dir];
    let mut names = Vec::new();
    while let Some(dir) = pending_dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                pending_dirs.push(entry.path());
            } else {
                names.push(entry.path());
            }
        }
    }
    names.sort();
    owned.extend(names);
    for required in [
        manifest_path_for(output_path),
        run_log_path_for(output_path),
    ] {
        if !owned.contains(&required) {
            owned.push(required);
        }
    }
    if let Some(path) = export_path
        && !owned.contains(&path.to_path_buf())
    {
        owned.push(path.to_path_buf());
    }
    owned
}

/// Append run-summary lines to the run log inside the assets directory.
/// The log is a run summary (not a full stderr capture); detailed logs
/// remain on stderr via `RUST_LOG`.
///
/// Checked append: the destination is validated before writing — an
/// existing non-file or symlink destination, or an assets directory
/// escaping the output tree through a symlink, is refused instead of
/// followed. Existing content is never rewritten: lines are appended
/// with one checked write (plus a separator newline when the current
/// log does not end with one).
pub(super) fn append_run_log(
    output_path: &std::path::Path,
    lines: &[String],
) -> anyhow::Result<()> {
    use std::io::{Read, Seek, SeekFrom, Write};

    let path = run_log_path_for(output_path);
    if let Ok(metadata) = std::fs::symlink_metadata(&path) {
        if metadata.file_type().is_symlink() {
            anyhow::bail!(
                "run log destination {} is a symlink; refusing to follow it",
                path.display()
            );
        }
        if !metadata.is_file() {
            anyhow::bail!("run log destination {} is not a file", path.display());
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create run log directory {}", parent.display()))?;
        // The assets directory must stay inside the output tree: a
        // symlinked assets directory pointing elsewhere is an escape.
        if let (Ok(canonical_assets), Some(output_parent)) =
            (std::fs::canonicalize(parent), output_path.parent())
            && let Ok(canonical_output_parent) = std::fs::canonicalize(output_parent)
            && !canonical_assets.starts_with(&canonical_output_parent)
        {
            anyhow::bail!(
                "run log directory {} escapes the output tree {}",
                canonical_assets.display(),
                canonical_output_parent.display()
            );
        }
    }
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(&path)
        .with_context(|| format!("Failed to open run log {}", path.display()))?;
    let len = file
        .metadata()
        .with_context(|| format!("Failed to stat run log {}", path.display()))?
        .len();
    let mut text = String::new();
    if len > 0 {
        file.seek(SeekFrom::End(-1))
            .with_context(|| format!("Failed to inspect run log {}", path.display()))?;
        let mut last = [0u8; 1];
        file.read_exact(&mut last)
            .with_context(|| format!("Failed to inspect run log {}", path.display()))?;
        if last[0] != b'\n' {
            text.push('\n');
        }
    }
    for line in lines {
        text.push_str(line);
        text.push('\n');
    }
    file.write_all(text.as_bytes())
        .with_context(|| format!("Failed to append run log {}", path.display()))?;
    file.flush()
        .with_context(|| format!("Failed to flush run log {}", path.display()))?;
    Ok(())
}

pub fn run_command() -> Result<()> {
    run_command_with_shutdown(Arc::new(AtomicBool::new(false)))
}

/// Run the RoomEQ CLI while observing a caller-owned Ctrl-C/shutdown flag.
///
/// The optimization pipeline checks the flag at observer and publication
/// boundaries. A cancellation observed before candidate publication returns an
/// error and preserves the existing canonical bundle. A flag set after bundle
/// publication has begun does not interrupt or roll back that transaction.
pub fn run_command_with_shutdown(shutdown: Arc<AtomicBool>) -> Result<()> {
    // Initialize logger safely
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args = Args::parse();

    if let Some(schema_type) = &args.schema {
        let json = match schema_type.as_str() {
            "input" => {
                let schema = strict_input_schema();
                serde_json::to_string_pretty(&schema).unwrap()
            }
            "output" => {
                let schema = schema_for!(DspChainOutput);
                serde_json::to_string_pretty(&schema).unwrap()
            }
            other => {
                eprintln!("Unknown schema type: {other}. Use 'input' or 'output'.");
                std::process::exit(1);
            }
        };
        println!("{json}");
        return Ok(());
    }

    if args.verbose {
        warn!("The --verbose flag is deprecated. Use RUST_LOG=debug instead.");
    }

    // Convert mode: load existing DSP chain JSON and export
    if let Some(convert_path) = &args.convert {
        let format = args
            .export_format
            .ok_or_else(|| anyhow!("--export-format is required with --convert"))?;

        let (dsp_output, resources) = bundle::load_playback_graph(convert_path)?;
        require_output_playback_approval(&dsp_output)?;

        let requested = args
            .export_path
            .unwrap_or_else(|| format.default_conversion_path(convert_path));
        let native_path = std::fs::canonicalize(convert_path)
            .with_context(|| format!("Failed to resolve native graph {convert_path:?}"))?;
        let export_path = resolve_external_destination(&native_path, &requested)?;
        info!("Converting {:?} to {:?} format", convert_path, format);
        roomeq_workflow::export::export_dsp_chain_with_resources(
            &dsp_output,
            format,
            &export_path,
            args.sample_rate,
            &resources,
        )?;
        if format == ExportFormat::Wavelet {
            warn!("{WAVELET_IMPORT_NOTICE}");
        }
        info!("Exported to {:?}", export_path);
        return Ok(());
    }

    // Standalone capture verification: no optimization runs. Rejections
    // exit 2; validated-but-unapproved imports exit 1 with their report.
    if let Some(spec) = &args.verification_convert_ir {
        match crate::verification::convert_ir::convert(spec) {
            Ok(path) => println!("Wrote calibrated IR handoff {}", path.display()),
            Err(error) => {
                eprintln!("IR conversion rejected: {error:#}");
                std::process::exit(crate::verification::EXIT_REJECTED_INPUT);
            }
        }
        return Ok(());
    }
    if let Some(session) = &args.verification_session {
        use crate::verification::session::{SessionInputs, run_session};
        let inputs = SessionInputs {
            plan: args.coverage_plan.as_deref(),
            graph: args.verification_session_graph.as_deref(),
            baseline_input: args.verification_baseline.as_deref(),
            baseline_repeat: args.verification_baseline_repeat.as_deref(),
            deployment_input: args.verification_deployment.as_deref(),
            field_protocol: args.verification_field_protocol.as_deref(),
            field_evidence: args.verification_field_evidence.as_deref(),
            field_report: args.verification_field_report.as_deref(),
            manifest: args.verify_captures.as_deref(),
            report: args.verification_report.as_deref(),
        };
        let (actions, exit_code) = match run_session(session, &inputs) {
            Ok(result) => result,
            Err(error) => {
                eprintln!("Commissioning session rejected: {error:#}");
                std::process::exit(crate::verification::EXIT_REJECTED_INPUT);
            }
        };
        if actions.is_empty() {
            println!("Capture coverage complete; use --verification-report to compare.");
        } else {
            for action in actions {
                println!("{action}");
            }
        }
        if exit_code != 0 {
            std::process::exit(exit_code);
        }
        return Ok(());
    }
    if let Some(manifest) = &args.verify_captures {
        let report = args.verification_report.clone().ok_or_else(|| {
            anyhow!("--verification-report <PATH> is required with --verify-captures")
        })?;
        return run_verify_captures(
            manifest.clone(),
            report,
            args.expected_graph,
            args.expected_stimulus,
            args.coverage_plan,
        );
    }

    // Bundle generation runs after optimization; fail fast on missing
    // operator identities before spending the optimization budget.
    if args.verification_bundle.is_some() {
        for (flag, value) in [
            ("--baseline-graph", args.baseline_graph.as_ref()),
            ("--calibration-id", args.calibration_id.as_ref()),
            ("--stimulus-hash", args.stimulus_hash.as_ref()),
        ] {
            if value.is_none_or(|text| text.trim().is_empty()) {
                eprintln!("{flag} is required with --verification-bundle");
                std::process::exit(crate::verification::EXIT_REJECTED_INPUT);
            }
        }
        if args
            .verification_seats
            .as_ref()
            .is_none_or(|seats| seats.split(',').all(|seat| seat.trim().is_empty()))
        {
            eprintln!("--verification-seats <SEATS> is required with --verification-bundle");
            std::process::exit(crate::verification::EXIT_REJECTED_INPUT);
        }
    }

    if let Some(graph_path) = &args.verification_graph {
        let result = (|| -> Result<PathBuf> {
            let (graph, resources) = bundle::load_playback_graph(graph_path)?;
            crate::verification::generate_verification_bundle_with_resources(
                &graph,
                &crate::verification::BundleRequest {
                    prediction_manifest: args.verification_prediction_inputs.clone(),
                    baseline_graph: args.baseline_graph.clone().unwrap_or_default(),
                    calibration_id: args.calibration_id.clone().unwrap_or_default(),
                    stimulus_hash: args.stimulus_hash.clone().unwrap_or_default(),
                    seats: args
                        .verification_seats
                        .clone()
                        .unwrap_or_default()
                        .split(',')
                        .map(|s| s.trim().to_owned())
                        .collect(),
                    sample_rate_hz: args.sample_rate,
                },
                &resources,
                args.verification_bundle
                    .as_deref()
                    .ok_or_else(|| anyhow!("Missing verification bundle directory"))?,
            )
        })();
        match result {
            Ok(path) => {
                info!("Created prediction bundle {path:?}; playback remains unverified");
                return Ok(());
            }
            Err(error) => {
                eprintln!("Verification bundle refused: {error:#}");
                std::process::exit(crate::verification::EXIT_REJECTED_INPUT);
            }
        }
    }
    // Unwrap required args (safe because of required_unless_present)
    let config_path = args
        .config
        .ok_or_else(|| anyhow!("Config file is required"))?;
    let output_path = args
        .output
        .ok_or_else(|| anyhow!("Output file is required"))?;

    // Dry-run mode: validate config and check files exist
    if args.dry_run {
        return run_dry_run(
            config_path,
            args.override_config,
            args.freq_samples,
            args.export_format,
        );
    }

    let report_html = args.report_html;
    let outcome = if args.fallback_overrides.is_empty() {
        execute_optimization(
            args.sample_rate,
            args.freq_samples,
            config_path,
            output_path.clone(),
            args.override_config,
            args.export_format,
            args.export_path,
            BundleOptions {
                prediction_manifest: args.verification_prediction_inputs,
                dest_dir: args.verification_bundle,
                baseline_graph: args.baseline_graph,
                calibration_id: args.calibration_id,
                stimulus_hash: args.stimulus_hash,
                seats: args.verification_seats,
            },
            shutdown,
            args.recovery_dir,
            args.resume_recovery,
        )
    } else {
        if args.export_format.is_some() || args.verification_bundle.is_some() {
            warn!(
                "Fallback mode runs attempts without export/verification output; re-run the winning override or use --convert on the shipped output."
            );
        }
        execute_with_fallback(
            args.sample_rate,
            args.freq_samples,
            config_path,
            output_path.clone(),
            args.override_config,
            args.fallback_overrides,
            shutdown,
            execute_fallback_candidate,
        )
    };
    outcome?;
    if let Some(report_html_path) = report_html {
        let raw_bytes = std::fs::read_to_string(&output_path).with_context(|| {
            format!(
                "reading DSP output {} for HTML report",
                output_path.display()
            )
        })?;
        let graph_value: serde_json::Value = serde_json::from_str(&raw_bytes)
            .with_context(|| "parsing DSP output JSON for HTML report")?;
        let prepared =
            autoeq_report_native::prepare_live_report(&graph_value, output_path.parent())
                .map_err(|e| anyhow!("preparing RoomEQ HTML report failed: {e}"))?;
        let mut options = autoeq_report_wasm::report_dataset::ReportDatasetOptions::default();
        options.payload_binding =
            autoeq_report_native::verify_live_payload_binding(&graph_value, &prepared);
        let document =
            autoeq_report_wasm::report_dataset_payload::build_report_document(&prepared, &options)
                .map_err(|e| anyhow!("building RoomEQ HTML report document failed: {e}"))?;
        let payload = document.browser_payload();
        let assets = autoeq_report_wasm::assemble::checked_in_assets()
            .map_err(|e| anyhow!("loading HTML report shell assets failed: {e}"))?;
        let html = autoeq_report_wasm::assemble::assemble_html(
            document.title(),
            &serde_json::to_string(&payload)?,
            &assets,
        );
        if let Some(parent) = report_html_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&report_html_path, html).with_context(|| {
            format!(
                "writing RoomEQ HTML report to {}",
                report_html_path.display()
            )
        })?;
        info!("Wrote RoomEQ HTML report to {:?}", report_html_path);
    }
    Ok(())
}

/// Standalone capture verification: import the operator manifest, run
/// pre-result checks, and write the machine-readable report.
///
/// Rejections exit 2; validated-but-unapproved imports exit 1 with their
/// report. Exit 0 is reserved for approved playback, which needs
/// prediction comparison against real captures elsewhere.
pub(super) fn run_verify_captures(
    manifest: PathBuf,
    report: PathBuf,
    expected_graph: Option<String>,
    expected_stimulus: Option<String>,
    coverage_plan: Option<PathBuf>,
) -> Result<()> {
    match crate::verification::verify_operator_captures(&crate::verification::VerifyRequest {
        manifest,
        report,
        expected_graph,
        expected_stimulus,
        coverage_plan,
    }) {
        Ok((written, exit_code)) => {
            info!("Wrote verification report to {:?}", written);
            if exit_code == 0 {
                Ok(())
            } else {
                std::process::exit(exit_code);
            }
        }
        Err(error) => {
            eprintln!("Capture verification rejected: {error:#}");
            std::process::exit(crate::verification::EXIT_REJECTED_INPUT);
        }
    }
}

/// Validate configuration and check measurement files exist without running optimization
pub(super) fn run_dry_run(
    config_path: PathBuf,
    override_config_path: Option<PathBuf>,
    freq_samples: usize,
    export_format: Option<ExportFormat>,
) -> Result<()> {
    info!("Loading room configuration from {:?}", config_path);

    let (room_config, config_dir, validation) = load_config_with_frequency_samples(
        &config_path,
        override_config_path.as_deref(),
        freq_samples,
    )?;

    println!("\n=== Configuration Validation ===\n");

    // Run validation
    if validation.production_ready() {
        println!("Configuration: VALID");
    } else {
        println!("Configuration: INVALID");
    }

    let mut warnings: Vec<String> = validation.warnings().map(|w| w.to_string()).collect();
    let mut fatal: Vec<String> = validation.errors().map(|e| e.to_string()).collect();

    println!("\n=== Source x Seat Mapping ===\n");
    println!("Found {} speakers:", room_config.speakers.len());

    let mut file_errors = Vec::new();
    let mut probed_spans: Vec<(String, f64, f64)> = Vec::new();
    let mut with_phase = 0usize;
    let mut without_phase = 0usize;

    for (name, speaker_config) in &room_config.speakers {
        println!("\n  Speaker: {}", name);
        let entries = resolve_seat_sources(name, speaker_config);
        for duplicate in duplicate_seats(&entries) {
            warnings.push(format!(
                "Speaker '{name}': seat '{duplicate}' is assigned more than once; \
check for swapped or duplicated seat names"
            ));
        }
        if let Some(mismatch) = multisub_seat_order_mismatch(speaker_config) {
            warnings.push(format!("Speaker '{name}': {mismatch}"));
        }
        for entry in &entries {
            match entry.reference.as_ref() {
                Some(reference) => {
                    let span = probe_span(reference, &config_dir, freq_samples);
                    let phase_tag = match span {
                        Some(span) => {
                            probed_spans.push((
                                format!("{} / {}", entry.speaker, entry.seat),
                                span.fmin_hz,
                                span.fmax_hz,
                            ));
                            if span.has_phase {
                                with_phase += 1;
                                "PHASE"
                            } else {
                                without_phase += 1;
                                "NO-PHASE"
                            }
                        }
                        None => "SPAN-UNKNOWN",
                    };
                    let location = entry
                        .path
                        .as_ref()
                        .map(|path| format!("{path:?}"))
                        .unwrap_or_else(|| "(inline)".to_string());
                    println!(
                        "    seat '{}' [{}] [{}] {}",
                        entry.seat, entry.kind, phase_tag, location
                    );
                }
                None => println!(
                    "    seat '{}' [{}] [SPAN-UNKNOWN] (in-memory)",
                    entry.seat, entry.kind
                ),
            }
        }

        // File existence, resolving relative paths against the config dir.
        let paths = collect_measurement_paths(speaker_config);
        for path in &paths {
            let effective = if path.exists() {
                Some(path.clone())
            } else {
                let joined = config_dir.join(path);
                joined.exists().then_some(joined)
            };
            match effective {
                Some(found) => println!("    [OK] {:?} (as {:?})", path, found),
                None => {
                    println!("    [MISSING] {:?}", path);
                    file_errors.push(format!("Speaker '{}': file not found: {:?}", name, path));
                }
            }
        }
    }

    println!("\n=== Frequency Support ===\n");
    if probed_spans.is_empty() {
        println!("No measurable frequency spans (in-memory sources only).");
    } else {
        for (slot, fmin, fmax) in &probed_spans {
            println!("  {slot}: {fmin:.1}..{fmax:.1} Hz");
        }
        let spans: Vec<(f64, f64)> = probed_spans
            .iter()
            .map(|(_, fmin, fmax)| (*fmin, *fmax))
            .collect();
        match intersect_spans(&spans) {
            Some((fmin, fmax)) => {
                println!("  Intersection: {fmin:.1}..{fmax:.1} Hz");
                let band = (
                    room_config.optimizer.min_freq,
                    room_config.optimizer.max_freq,
                );
                if fmin > band.0 || fmax < band.1 {
                    warnings.push(format!(
                        "measurement support {fmin:.1}..{fmax:.1} Hz does not cover the \
optimizer band {:.1}..{:.1} Hz; support lost in measurement alignment \
cannot be recovered by the exporter",
                        band.0, band.1
                    ));
                }
            }
            None => fatal.push(
                "measurements have disjoint frequency spans: no common intersection to optimize"
                    .to_string(),
            ),
        }
    }

    println!("\n=== Strategy & Budgets ===\n");
    let opt = &room_config.optimizer;
    println!("  Algorithm: {}", opt.algorithm);
    if !is_known_algorithm(&opt.algorithm) {
        fatal.push(format!(
            "unknown optimizer algorithm '{}'; check --schema input and the optimizer registry",
            opt.algorithm
        ));
    }
    println!("  Strategy: {}", opt.strategy);
    println!("  Loss: {}", opt.loss_type);
    println!("  Processing mode: {:?}", opt.processing_mode);
    if let Some(multi_seat) = opt.multi_seat.as_ref() {
        println!(
            "  Multi-seat: enabled={} strategy={:?} primary_seat={}",
            multi_seat.enabled, multi_seat.strategy, multi_seat.primary_seat
        );
    }
    let auto_note = opt
        .auto_optimizer
        .as_ref()
        .map(|_| " (auto selection may override these)")
        .unwrap_or("");
    println!(
        "  Effective budgets: outer max_iter={} x inner population={}{}",
        opt.max_iter, opt.population, auto_note
    );
    println!(
        "  Refinement: {} ({})",
        if opt.refine { "enabled" } else { "disabled" },
        opt.local_algo
    );
    fatal.extend(validate_optimizer_resources(opt));

    println!("\n=== Phase Control ===\n");
    let controls = enabled_phase_controls(opt);
    if controls.is_empty() {
        println!("  No phase-control stage enabled in configuration.");
    } else {
        println!("  Enabled: {}", controls.join(", "));
    }
    println!("  Measurements carrying phase: {with_phase}; without phase: {without_phase}");
    if !controls.is_empty() && with_phase == 0 && (without_phase > 0 || !probed_spans.is_empty()) {
        warnings.push(
            "phase control is enabled but no measurement carries phase data; \
phase stages will have nothing to align (missing phase)"
                .to_string(),
        );
    }

    if let Some(format) = export_format {
        println!("\n=== Export Pre-flight ({format:?}) ===\n");
        for message in export_preflight_warnings(&room_config, format) {
            println!("  - {message}");
        }
    }

    if !warnings.is_empty() {
        println!("\nWarnings:");
        for warning in &warnings {
            println!("  - {}", warning);
        }
    }

    if !fatal.is_empty() {
        println!("\nErrors:");
        for error in &fatal {
            println!("  - {}", error);
        }
    }

    println!("\n=== Result ===\n");

    if !fatal.is_empty() || !file_errors.is_empty() {
        println!("VALIDATION FAILED");
        if !fatal.is_empty() {
            println!("  {} configuration error(s)", fatal.len());
        }
        if !file_errors.is_empty() {
            println!("  {} file(s) missing", file_errors.len());
            for error in &file_errors {
                println!("    - {}", error);
            }
        }
        let mut detail: Vec<String> = fatal;
        detail.extend(file_errors);
        anyhow::bail!("Configuration validation failed: {}", detail.join("; "));
    }

    println!("All checks passed! Configuration is valid and all files exist.");
    Ok(())
}
