
use super::helpers::VERIFICATION_BUNDLE_VERSION;
use super::helpers::channel_delay_ms;
use super::trial_level::TrialLevel;
use super::types::BundleResource;
use super::types::ChannelSnapshot;
use super::types::VerificationManifest;
use crate::final_ledger::GraphIdentity;
use roomeq_model::DspGraph;
use roomeq_model::decision_ledger::{CaptureKind, PlaybackComparison};
use serde::{Deserialize, Serialize};

/// One playback verification bundle, bound to frozen graph identities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationBundle {
    pub bundle_version: String,
    /// Immutable baseline graph fingerprint.
    pub baseline_graph: String,
    /// Immutable candidate graph fingerprint.
    pub candidate_graph: String,
    pub manifest: VerificationManifest,
    pub channels: Vec<ChannelSnapshot>,
    pub resources: Vec<BundleResource>,
    pub trial_level: TrialLevel,
    /// Expected small-signal/delivered outputs per channel, in dB.
    pub expected_outputs_db: Vec<(String, f64)>,
}

impl VerificationBundle {
    /// Build a bundle from frozen baseline/candidate identities and the
    /// exact exported candidate DSP. The stimulus hash, calibration, and
    /// policy version are caller-supplied: this constructor never invents
    /// measurement identities.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        baseline_graph: &GraphIdentity,
        candidate_graph: &GraphIdentity,
        candidate_dsp: &DspGraph,
        source_ids: Vec<String>,
        seat_ids: Vec<String>,
        held_out_seats: Vec<String>,
        sample_rate_hz: f64,
        calibration_id: String,
        stimulus_hash: String,
        comparison_policy_version: String,
        trial_level: TrialLevel,
        resources: Vec<BundleResource>,
    ) -> Result<Self, String> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err(String::from(
                "verification sample rate must be finite and positive",
            ));
        }
        if stimulus_hash.trim().is_empty() {
            return Err(String::from("verification stimulus hash must not be empty"));
        }
        if calibration_id.trim().is_empty() {
            return Err(String::from(
                "verification calibration identity must not be empty",
            ));
        }
        candidate_dsp.validate().map_err(|message| {
            format!("verification bundle needs a valid candidate graph: {message}")
        })?;
        let mut channels = Vec::new();
        for (name, chain) in &candidate_dsp.channels {
            let plugin_kinds = chain
                .plugins
                .iter()
                .map(|plugin| plugin.plugin_type.clone())
                .collect();
            let mut fir_tails = Vec::new();
            for plugin in &chain.plugins {
                if plugin.plugin_type == "convolution" {
                    let ir_file = plugin
                        .parameters
                        .get("ir_file")
                        .and_then(|value| value.as_str())
                        .ok_or_else(|| {
                            format!("channel '{name}' convolution plugin has no ir_file")
                        })?;
                    let taps = resources
                        .iter()
                        .find(|resource| resource.resource_id == ir_file)
                        .ok_or_else(|| {
                            format!("channel '{name}' FIR resource '{ir_file}' missing from bundle")
                        })?
                        .taps;
                    fir_tails.push((ir_file.to_string(), taps));
                }
            }
            let delay_ms = channel_delay_ms(&chain.plugins)?;
            channels.push(ChannelSnapshot {
                channel: name.clone(),
                plugin_kinds,
                fir_tails,
                delay_ms,
            });
        }
        channels.sort_by(|left, right| left.channel.cmp(&right.channel));
        Ok(VerificationBundle {
            bundle_version: VERIFICATION_BUNDLE_VERSION.to_string(),
            baseline_graph: baseline_graph.fingerprint.clone(),
            candidate_graph: candidate_graph.fingerprint.clone(),
            manifest: VerificationManifest {
                source_ids,
                seat_ids,
                held_out_seats,
                sample_rate_hz,
                calibration_id,
                stimulus_hash,
                comparison_policy_version,
            },
            channels,
            resources,
            trial_level,
            expected_outputs_db: Vec::new(),
        })
    }

    /// K5 comparison descriptor for one source/seat pair in this bundle.
    pub fn comparison_for(
        &self,
        source_id: &str,
        seat_id: &str,
        capture_kind: CaptureKind,
    ) -> PlaybackComparison {
        PlaybackComparison {
            baseline_graph_identity: Some(self.baseline_graph.clone()),
            candidate_graph_identity: Some(self.candidate_graph.clone()),
            sample_rate_hz: Some(self.manifest.sample_rate_hz as u32),
            calibration_ref: Some(self.manifest.calibration_id.clone()),
            source_id: source_id.to_string(),
            seat_ids: vec![seat_id.to_string()],
            stimulus_hash: Some(self.manifest.stimulus_hash.clone()),
            processing_state: self.trial_level.processing_state().to_string(),
            comparison_policy_version: self.manifest.comparison_policy_version.clone(),
            capture_kind,
            ..PlaybackComparison::default()
        }
    }
}

/// Keep exact FIR tails and the delay ledger intact to the exported chain.
///
/// Every bundle FIR tail must resolve to a convolution `ir_file` in the
/// exported graph with the same declared resource tap count, and every delay
/// ledger entry must match the sum of serial channel delay plugins. Tails are
/// never truncated. Resource bytes must be checked separately by the importer;
/// this function has no file access and cannot authenticate content hashes.
///
/// # Errors
/// Returns an error for missing resources/channels, malformed delay values,
/// branch-local delays, or inconsistent snapshot and ledger delays.
pub fn verify_fir_tails_and_delays(
    bundle: &VerificationBundle,
    graph: &DspGraph,
    delay_ledger_ms: &[(String, f64)],
) -> Result<(), String> {
    graph
        .validate()
        .map_err(|message| format!("exported graph invalid: {message}"))?;
    for (name, delay) in delay_ledger_ms {
        if !delay.is_finite()
            || *delay < 0.0
            || !bundle
                .channels
                .iter()
                .any(|channel| &channel.channel == name)
        {
            return Err(format!("invalid or unknown delay ledger channel '{name}'"));
        }
    }
    for channel in &bundle.channels {
        let chain = graph.channels.get(&channel.channel).ok_or_else(|| {
            format!(
                "exported graph lost verification channel '{}'",
                channel.channel
            )
        })?;
        let exported_ms = channel_delay_ms(&chain.plugins)?;
        // The 1e-9 ms tolerance is for serialization arithmetic,
        // not an acoustic timing acceptance budget.
        let delays_match = |left: Option<f64>, right: Option<f64>| match (left, right) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.is_finite() && b.is_finite() && a >= 0.0 && b >= 0.0 && (a - b).abs() <= 1e-9
            }
            _ => false,
        };
        if !delays_match(channel.delay_ms, exported_ms) {
            return Err(format!(
                "delay snapshot for '{}' does not match the exported chain",
                channel.channel
            ));
        }
        for (ir_file, taps) in &channel.fir_tails {
            let resource = bundle
                .resources
                .iter()
                .find(|resource| &resource.resource_id == ir_file)
                .ok_or_else(|| format!("bundle resource '{ir_file}' missing"))?;
            if resource.taps != *taps {
                return Err(format!(
                    "FIR tail for '{ir_file}' changed: bundle has {taps} taps, resource has {}",
                    resource.taps
                ));
            }
            let exported = chain.plugins.iter().find(|plugin| {
                plugin.plugin_type == "convolution"
                    && plugin
                        .parameters
                        .get("ir_file")
                        .and_then(|value| value.as_str())
                        == Some(ir_file.as_str())
            });
            if exported.is_none() {
                return Err(format!(
                    "exported chain lost convolution resource '{ir_file}' on '{}'",
                    channel.channel
                ));
            }
        }
        for (ledger_channel, ledger_ms) in delay_ledger_ms {
            if ledger_channel == &channel.channel {
                match exported_ms {
                    Some(exported_ms) if (exported_ms - ledger_ms).abs() <= 1e-9 => {}
                    _ => {
                        return Err(format!(
                            "delay ledger for '{}' ({} ms) does not match the exported chain",
                            channel.channel, ledger_ms
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}
