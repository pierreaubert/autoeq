//! Reopen retained acoustic presets using the hash version recorded by their producer.

// Rust guideline compliant 2026-10-09

use super::FrozenGraphReceipt;
use anyhow::{Context, Result, ensure};
use roomeq_model::DspIdentityVersion;
use roomeq_workflow::{FrozenOutputBundle, load_output_bundle_frozen};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct SavedReport {
    scenario_count: usize,
    scenarios: Vec<SavedScenario>,
}

#[derive(Deserialize)]
struct SavedScenario {
    id: String,
    sample_rate_hz: f64,
    frozen_graph: FrozenGraphReceipt,
    candidate: Option<SavedCandidate>,
}

#[derive(Deserialize)]
struct SavedCandidate {
    frozen_graph: FrozenGraphReceipt,
}

#[derive(Debug, Serialize)]
pub(super) struct VerifiedPreset {
    scenario: String,
    variant: &'static str,
    sample_rate_hz: f64,
    bundle_json_sha256: String,
    recorded_version: DspIdentityVersion,
    recorded_dsp_sha256: String,
    current_version: DspIdentityVersion,
    current_dsp_sha256: String,
}

impl FrozenGraphReceipt {
    pub(super) fn verify(&self, graph: &FrozenOutputBundle, rate: f64) -> Result<()> {
        ensure!(
            graph.raw_graph_sha256() == self.bundle_json_sha256,
            "native graph bytes differ from the saved bundle SHA-256"
        );
        ensure!(
            graph.dsp_sha256_for_version(rate, self.dsp_identity_version)? == self.dsp_sha256,
            "native DSP differs from the saved version {} SHA-256",
            u32::from(self.dsp_identity_version)
        );
        Ok(())
    }

    pub(super) fn path_in(&self, directory: &Path) -> Result<PathBuf> {
        let path = self
            .bundle_path
            .as_ref()
            .context("no retained native bundle path")?;
        let joined = directory.join(path);
        // Preserve a literal host path if it exists. Downloaded Windows bundles
        // also carry relative paths serialized with a backslash separator.
        if !joined.is_file()
            && let Some(text) = path.to_str()
            && text.contains('\\')
            && !text.starts_with('\\')
            && text.as_bytes().get(1) != Some(&b':')
        {
            return Ok(directory.join(text.replace('\\', "/")));
        }
        Ok(joined)
    }
}

/// Verify all recorded graph and DSP identities without fitting or changing a preset.
pub(super) fn verify_report(report: &Path) -> Result<Vec<VerifiedPreset>> {
    let file = File::open(report).with_context(|| format!("open {}", report.display()))?;
    let saved: SavedReport = serde_json::from_reader(BufReader::new(file))
        .with_context(|| format!("read acoustic receipts from {}", report.display()))?;
    ensure!(
        saved.scenario_count != 0 && saved.scenario_count == saved.scenarios.len(),
        "expected {} scenarios, found {}",
        saved.scenario_count,
        saved.scenarios.len()
    );
    let directory = report.parent().unwrap_or_else(|| Path::new("."));
    let mut seen = HashSet::new();
    let mut presets = Vec::new();
    for scenario in saved.scenarios {
        ensure!(
            !scenario.id.is_empty() && seen.insert(scenario.id.clone()),
            "empty or duplicate scenario ID {:?}",
            scenario.id
        );
        let variants = std::iter::once(("current", scenario.frozen_graph))
            .chain(scenario.candidate.map(|c| ("candidate", c.frozen_graph)));
        for (variant, receipt) in variants {
            let path = receipt
                .path_in(directory)
                .with_context(|| format!("{} {variant}", scenario.id))?;
            let bundle = load_output_bundle_frozen(&path)
                .map_err(|error| anyhow::anyhow!("{error}"))
                .with_context(|| format!("open {} {variant} at {}", scenario.id, path.display()))?;
            receipt
                .verify(&bundle, scenario.sample_rate_hz)
                .with_context(|| format!("verify {} {variant}", scenario.id))?;
            let current_dsp_sha256 = if receipt.dsp_identity_version == DspIdentityVersion::CURRENT
            {
                receipt.dsp_sha256.clone()
            } else {
                bundle.dsp_sha256(scenario.sample_rate_hz)?
            };
            presets.push(VerifiedPreset {
                scenario: scenario.id.clone(),
                variant,
                sample_rate_hz: scenario.sample_rate_hz,
                bundle_json_sha256: receipt.bundle_json_sha256,
                recorded_version: receipt.dsp_identity_version,
                recorded_dsp_sha256: receipt.dsp_sha256,
                current_version: DspIdentityVersion::CURRENT,
                current_dsp_sha256,
            });
        }
    }
    Ok(presets)
}
