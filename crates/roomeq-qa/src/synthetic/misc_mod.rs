
use super::helpers::fmt_epa;
use super::types::TestResult;
use anyhow::Result;
use roomeq_model::ProcessingMode;

pub(super) fn multichannel_mode_supported(
    layout: &super::channel_layout::ChannelLayout,
    mode: &ProcessingMode,
) -> bool {
    // Kautz correction is validated for individual speakers and no-LFE
    // multichannel systems. Independently corrected mains and subs cannot yet
    // be safely recombined by the routed-bass workflow.
    !(layout.has_lfe && *mode == ProcessingMode::KautzModal)
}

pub(super) fn write_parameter_matrix_artifact(
    path: &std::path::Path,
    value: &impl serde::Serialize,
) -> Result<()> {
    let parent = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut pending = tempfile::NamedTempFile::new_in(parent)?;
    // Bindings use `to_value`, which widens f32 routing-matrix coefficients.
    // Write that same representation so persisted JSON verifies independently.
    let normalized = serde_json::to_value(value)?;
    serde_json::to_writer_pretty(&mut pending, &normalized)?;
    pending.as_file().sync_all()?;
    pending.persist(path)?;
    Ok(())
}

pub(super) fn create_parameter_matrix_bundle(
    root: &std::path::Path,
    row: usize,
) -> Result<std::path::PathBuf> {
    std::fs::create_dir_all(root)?;
    Ok(tempfile::Builder::new()
        .prefix(&format!("row-{row:02}-"))
        .tempdir_in(root)?
        .keep())
}

pub(super) fn structural_refusal_requirements(error: &str) -> Option<Vec<f64>> {
    let causes = error
        .strip_prefix("5 of 5 QA seeds failed; reliability evidence recorded; causes: seed ")?;
    let seeds: Vec<_> = causes.split("; seed ").collect();
    if seeds.len() != 5 {
        return None;
    }
    let mut unique_seeds = std::collections::BTreeSet::new();
    seeds
        .into_iter()
        .map(|cause| {
            let (seed, detail) =
                cause.split_once(": optimization failed: structural baseline needs ")?;
            if !unique_seeds.insert(seed.parse::<u64>().ok()?) {
                return None;
            }
            let (required, rest) =
                detail.split_once(" dB attenuation on non-subwoofer output '")?;
            let (output, rest) =
                rest.split_once("' beyond 12.000 dB limit (required physical-output cuts: ")?;
            let required = required.parse::<f64>().ok()?;
            (required.is_finite()
                && required > 12.0
                && matches!(output, "C" | "L" | "R" | "SL" | "SR")
                && rest.contains(&format!("{output}={required:.3} dB (main)"))
                && rest.ends_with(')')
                && rest.contains("Sub1="))
            .then_some(required)
        })
        .collect()
}

/// Tally one finished matrix test, preserving the serial failure printout.
pub(super) fn record_result(
    result: TestResult,
    passed: &mut usize,
    failed: &mut usize,
    all_results: &mut Vec<TestResult>,
) {
    if result.passed {
        *passed += 1;
    } else {
        *failed += 1;
        println!(
            "  FAIL: {} -- {} (epa={})",
            result.name,
            result.reason,
            fmt_epa(result.epa_preference)
        );
    }
    all_results.push(result);
}

pub(super) fn flag_group_output(results: Vec<TestResult>) -> (Vec<TestResult>, bool) {
    let failed = results.iter().any(|result| !result.passed);
    (results, failed)
}
