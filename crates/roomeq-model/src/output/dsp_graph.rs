
use super::helpers::validate_plugins;
use super::types::ChannelDspChain;
use super::types::OptimizationMetadata;
pub use crate::contracts::CurveData;
use crate::contracts::Plugin;
/// Portable serialized plugin descriptor shared with canonical DSP realization.
#[doc(inline)]
pub use autoeq_core::serialized_plugins::PluginConfigWrapper;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// DSP chain output (AudioEngine PluginConfig format)
//
// This is the canonical graph external renderers consume: global routing
// plugins, stable channel identities, per-driver branches, resolved topology
// metadata, and optimization curves for lossless conversion.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[schemars(rename = "DspChainOutput")]
pub struct DspGraph {
    /// Output version
    #[serde(default = "crate::config::default_config_version")]
    pub version: String,
    /// Required artifact-bundle manifest schema for newly published bundles.
    /// Absent on legacy graphs, which may still use embedded measurements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_bundle_schema_version: Option<u32>,
    /// Global graph-level plugins, e.g. matrix routing that combines several
    /// programme inputs before per-output correction chains.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub global_plugins: Vec<PluginConfigWrapper>,
    /// Per-channel DSP chains
    pub channels: HashMap<String, ChannelDspChain>,
    /// Coherent deployed response for each logical input after routing.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub deployed_source_curves: HashMap<String, CurveData>,
    /// Metadata about the optimization
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<OptimizationMetadata>,
    /// Versioned correction decision ledger (global K4 contract). Optional
    /// so legacy outputs without decision metadata stay readable; engine
    /// stages record provisional entries and only workflow reconciliation
    /// binds final records to this delivered graph.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correction_decisions: Option<crate::decision_ledger::CorrectionDecisionLedger>,
}

impl DspGraph {
    pub fn new(version: impl Into<String>) -> Self {
        Self {
            version: version.into(),
            artifact_bundle_schema_version: None,
            global_plugins: Vec::new(),
            channels: HashMap::new(),
            deployed_source_curves: HashMap::new(),
            metadata: None,
            correction_decisions: None,
        }
    }

    pub fn add_channel(&mut self, name: impl Into<String>, plugins: Vec<Plugin>) {
        let name = name.into();
        self.channels.insert(
            name.clone(),
            ChannelDspChain {
                physical_correction_target: None,
                channel: name,
                plugins: plugins
                    .into_iter()
                    .map(|plugin| PluginConfigWrapper {
                        plugin_type: plugin.kind,
                        parameters: plugin.parameters,
                    })
                    .collect(),
                drivers: None,
                initial_curve: None,
                final_curve: None,
                eq_response: None,
                target_curve: None,
                pre_ir: None,
                post_ir: None,
                fir_temporal_masking: None,
                direct_early_late_correction: None,
                joint_sub: None,
                early_reflections: None,
                t60_octaves: None,
                speech_transmission: None,
                waterfall: None,
                resonance_decays: None,
                wavelet: None,
                early_late_curves: None,
            },
        );
    }

    /// Validate the backend-neutral graph invariants shared by all exporters.
    pub fn validate(&self) -> Result<(), String> {
        if self.version.trim().is_empty() {
            return Err("DSP graph version must not be empty".to_string());
        }
        if self.channels.is_empty() {
            return Err("DSP graph requires at least one channel".to_string());
        }
        validate_plugins("global graph", &self.global_plugins)?;
        for (name, chain) in &self.channels {
            if name.trim().is_empty() {
                return Err("DSP graph channel names must not be empty".to_string());
            }
            if chain.channel != *name {
                return Err(format!(
                    "DSP graph channel key '{name}' does not match embedded channel name '{}'",
                    chain.channel
                ));
            }
            if let Some(target) = &chain.physical_correction_target {
                target
                    .validate()
                    .map_err(|reason| format!("channel '{name}' physical target: {reason}"))?;
            }
            validate_plugins(&format!("channel '{name}'"), &chain.plugins)?;
            if let Some(drivers) = &chain.drivers {
                for driver in drivers {
                    validate_plugins(
                        &format!("channel '{name}' driver '{}'", driver.name),
                        &driver.plugins,
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// Whether `identity` binds the given graph.
pub fn graph_identity_binds(
    identity: &crate::decision_ledger::GraphIdentity,
    graph: &DspGraph,
) -> bool {
    canonical_graph_identity(graph) == *identity
}

/// Compute the immutable identity of a delivered graph.
pub fn canonical_graph_identity(graph: &DspGraph) -> crate::decision_ledger::GraphIdentity {
    let value = serde_json::to_value(graph).expect("DspGraph serializes");
    crate::decision_ledger::canonical_value_identity(&value)
}
