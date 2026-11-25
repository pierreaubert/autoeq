use super::conformance::{
    validate_camilladsp_input, validate_pipewire_input, validate_serial_external_input,
};
use roomeq_model::{DspGraph, RoomConfig};
use serde::Serialize;
use std::path::{Path, PathBuf};

#[cfg(test)]
mod limiter_tests {
    use super::*;

    #[test]
    fn capability_query_reports_limiter_refusal_for_every_backend() {
        let output = DspGraph {
            version: "1.3.0".into(),
            artifact_bundle_schema_version: None,
            global_plugins: vec![],
            metadata: None,
            correction_decisions: None,
            deployed_source_curves: Default::default(),
            channels: std::collections::HashMap::from([(
                "Sub1".into(),
                serde_json::from_value(serde_json::json!({"channel": "Sub1", "plugins": [
                    autoeq_core::runtime_limiter::plugin(0.0)
                ]}))
                .unwrap(),
            )]),
        };

        let capabilities = query_export_capabilities(&output);
        assert_eq!(capabilities.len(), 8);
        assert!(capabilities.iter().all(|capability| !capability.supported));
        assert!(capabilities.iter().all(|capability| {
            capability
                .reasons
                .iter()
                .any(|reason| reason.code == ExportCapabilityCode::MandatoryRuntimeLimiter)
        }));
        let json = serde_json::to_value(capabilities).unwrap();
        assert_eq!(json[0]["reasons"][0]["code"], "mandatory_runtime_limiter");
    }

    #[test]
    fn capability_query_reports_rate_and_unverified_convolution_requirements() {
        let graph = DspGraph::new("1.3.0");
        let invalid_rate =
            query_export_capability_at_sample_rate(&graph, ExportFormat::CamillaDsp, f64::NAN);
        assert!(!invalid_rate.supported);
        assert_eq!(
            invalid_rate.reasons[0].code,
            ExportCapabilityCode::InvalidSampleRate
        );

        let mut graph = DspGraph::new("1.3.0");
        graph.channels.insert(
            "L".into(),
            serde_json::from_value(serde_json::json!({
                "channel": "L",
                "plugins": [{
                    "plugin_type": "convolution",
                    "parameters": {"ir_file": "L_fir_48000hz.wav"}
                }]
            }))
            .unwrap(),
        );
        let capability = query_export_capability(&graph, ExportFormat::CamillaDsp);
        assert!(!capability.resources_verified);
        assert!(!capability.ready_to_export);
        assert_eq!(
            capability.required_convolution_resources,
            vec!["L_fir_48000hz.wav"]
        );
        assert!(
            capability
                .reasons
                .iter()
                .any(|reason| reason.code == ExportCapabilityCode::ConvolutionResourcesUnverified)
        );
    }

    #[test]
    fn capability_query_matches_existing_format_checks() {
        let graph = DspGraph::new("1.3.0");
        for capability in query_export_capabilities(&graph) {
            assert_eq!(
                capability.supported,
                external_export_supported(&graph, capability.format).is_ok(),
                "{:?}",
                capability.format
            );
        }
    }

    #[test]
    fn external_formats_cannot_drop_runtime_sub_protection() {
        let output = DspGraph {
            version: "1.3.0".into(),
            artifact_bundle_schema_version: None,
            global_plugins: vec![],
            metadata: None,
            correction_decisions: None,
            deployed_source_curves: Default::default(),
            channels: std::collections::HashMap::from([(
                "Sub1".into(),
                serde_json::from_value(serde_json::json!({"channel": "Sub1", "plugins": [
                    autoeq_core::runtime_limiter::plugin(0.0)
                ]}))
                .unwrap(),
            )]),
        };
        for format in [
            ExportFormat::CamillaDsp,
            ExportFormat::EqualizerApo,
            ExportFormat::EasyEffects,
            ExportFormat::Wavelet,
            ExportFormat::PipeWire,
            ExportFormat::RoonDsp,
            ExportFormat::Rew,
            ExportFormat::BiquadCoefficients,
        ] {
            let error = ensure_external_export_supported(&output, format).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("mandatory runtime sub-output limiter"),
                "{error}"
            );
        }
    }
}

/// Supported export formats for DSP chain output
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ExportFormat {
    /// CamillaDSP YAML configuration
    #[serde(rename = "camilladsp")]
    CamillaDsp,
    /// Equalizer APO / Peace GUI text format (also works with PipeWire parametric-equalizer module)
    #[serde(rename = "apo")]
    EqualizerApo,
    /// EasyEffects JSON preset
    #[serde(rename = "easyeffects")]
    EasyEffects,
    /// Relative magnitude profile for Wavelet's normalizing AutoEq importer.
    #[serde(rename = "wavelet")]
    Wavelet,
    /// PipeWire filter-chain SPA-JSON configuration
    #[serde(rename = "pipewire")]
    PipeWire,
    /// Roon DSP Engine preset (JSON)
    #[serde(rename = "roon")]
    RoonDsp,
    /// REW Generic EQ reference text for manual entry; REW cannot reload this text.
    #[serde(rename = "rew")]
    Rew,
    /// Raw normalized biquad coefficients with channel/order metadata
    #[serde(rename = "coefficients")]
    BiquadCoefficients,
}

/// Strongest independent observation recorded for a format, weakest first.
///
/// A compatibility result says whether RoomEQ can render a graph; this
/// says how the rendered artifact was actually checked. Levels are
/// ordered so "strongest" is comparable, and a missing runner stays a
/// visible low level instead of silently inheriting a stronger claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationLevel {
    /// Only the renderer's own syntax/shape checks ran.
    SyntaxOnly,
    /// Serialized values were compared with an independent calculation.
    SerializedValues,
    /// A portable parser or typed reference reproduced the artifact.
    TypedReference,
    /// The stock consumer application played the artifact and its
    /// output was recorded.
    StockReceiverPlayback,
    /// Decoded PCM from the real backend was compared sample-wise
    /// against independently specified expectations.
    PcmPlayback,
}

/// Strongest observation on record for one format, with its exact scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FormatObservation {
    pub format: ExportFormat,
    pub level: ObservationLevel,
    /// Qualified scope actually observed (versions, rates, layouts) and
    /// the named gap that remains, when one is known.
    pub scope: &'static str,
    /// Lane or script that produced the observation.
    pub runner: &'static str,
}

/// The strongest-observation table for every external format.
///
/// Update a row only when its lane actually ran at the stronger level;
/// the compatibility page should publish this table verbatim so a
/// missing runner leaves a visible gap.
pub fn format_observations() -> Vec<FormatObservation> {
    vec![
        FormatObservation {
            format: ExportFormat::CamillaDsp,
            level: ObservationLevel::PcmPlayback,
            scope: "CamillaDSP 4.1.3, routed/serial PCM contracts at 44.1/48/96 kHz",
            runner: "scripts/run_camilladsp_backend_contracts.py",
        },
        FormatObservation {
            format: ExportFormat::PipeWire,
            level: ObservationLevel::PcmPlayback,
            scope: "PipeWire 1.0.5 and 1.4.2 daemon playback, six supported layouts; mixed speaker/AUX refused",
            runner: "scripts/run-pipewire-export-tests.sh",
        },
        FormatObservation {
            format: ExportFormat::EqualizerApo,
            level: ObservationLevel::StockReceiverPlayback,
            scope: "Stock Equalizer APO 1.4.2 under Wine at 44.1/48/96 kHz; native Windows endpoint still pending",
            runner: "scripts/run-equalizer-apo-wine.sh",
        },
        FormatObservation {
            format: ExportFormat::EasyEffects,
            level: ObservationLevel::StockReceiverPlayback,
            scope: "EasyEffects 7.1.6 stock playback at 48 kHz; fractional delay refused with a CamillaDSP alternative",
            runner: "scripts/check_easyeffects_playback.py",
        },
        FormatObservation {
            format: ExportFormat::Rew,
            level: ObservationLevel::TypedReference,
            scope: "REW 5.40 beta 132 typed filter impulses at 44.1/48/96 kHz plus saved-settings GUI reopen",
            runner: "scripts/check_rew_filter_sheets.py",
        },
        FormatObservation {
            format: ExportFormat::BiquadCoefficients,
            level: ObservationLevel::TypedReference,
            scope: "Independent state-variable receiver over serialized coefficients at 44.1/48/96 kHz",
            runner: "scripts/check_biquad_stereo.py",
        },
        FormatObservation {
            format: ExportFormat::Wavelet,
            level: ObservationLevel::SerializedValues,
            scope: "127-band serialized values vs independent calculation; stock Android import/playback still pending",
            runner: "scripts/check_wavelet_profiles.py",
        },
        FormatObservation {
            format: ExportFormat::RoonDsp,
            level: ObservationLevel::SyntaxOnly,
            scope: "Portable renderer/parser checks only; private-zone application run still pending",
            runner: "scripts/roon-qa/run-app-qa.sh (manual)",
        },
    ]
}

/// Strongest observation recorded for `format`.
pub fn strongest_observation(format: ExportFormat) -> FormatObservation {
    format_observations()
        .into_iter()
        .find(|observation| observation.format == format)
        .expect("every external format has an observation row")
}

/// Configuration-level observations; final graph checks decide exportability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportConfigAdviceCode {
    /// The backend can represent standard bass-management routing.
    RoutedBassManagement,
    /// The backend cannot represent routed bass-management graphs.
    RoutedBassManagementUnsupported,
    /// Configured protection may install a limiter unsupported by the backend.
    MandatoryRuntimeLimiter,
    /// Wavelet normalizes the profile before playback.
    NormalizedMagnitudeProfile,
    /// The realized stages, rate, and resources require a final check.
    FinalGraphRequired,
}

/// A structured configuration-level export observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ExportConfigAdvice {
    /// The observation to present in the calling application.
    pub code: ExportConfigAdviceCode,
}

/// Describe known target capabilities before optimization.
///
/// This advisory does not validate the configuration or approve an export.
/// Finalization may produce different stages or no routed sub outputs. Check
/// the actual graph, operating rate, and resources before delivery.
pub fn query_config_export_advice(
    config: &RoomConfig,
    format: ExportFormat,
) -> Vec<ExportConfigAdvice> {
    let mut advice = Vec::new();
    let has_subs = config
        .system
        .as_ref()
        .and_then(|s| s.subwoofers.as_ref())
        .is_some_and(|subs| !subs.outputs.is_empty());
    if has_subs {
        let code = if matches!(
            format,
            ExportFormat::CamillaDsp | ExportFormat::PipeWire | ExportFormat::EqualizerApo
        ) {
            ExportConfigAdviceCode::RoutedBassManagement
        } else {
            ExportConfigAdviceCode::RoutedBassManagementUnsupported
        };
        advice.push(ExportConfigAdvice { code });
    }
    if config.optimizer.finalization.subwoofer_limiter {
        advice.push(ExportConfigAdvice {
            code: ExportConfigAdviceCode::MandatoryRuntimeLimiter,
        });
    }
    if format == ExportFormat::Wavelet {
        advice.push(ExportConfigAdvice {
            code: ExportConfigAdviceCode::NormalizedMagnitudeProfile,
        });
    }
    advice.push(ExportConfigAdvice {
        code: ExportConfigAdviceCode::FinalGraphRequired,
    });
    advice
}

/// Stable reason codes explaining why one backend cannot render a graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportCapabilityCode {
    /// Graph validation failed before backend rendering.
    InvalidGraph,
    /// The requested sample rate is not finite and positive.
    InvalidSampleRate,
    /// The external backend cannot preserve the mandatory runtime limiter.
    MandatoryRuntimeLimiter,
    /// The graph contains routing or global stages the backend cannot represent.
    RoutedGraphUnsupported,
    /// Backend-specific validation or rendering rejected the graph.
    BackendValidation,
    /// Convolution resources exist but this graph-only query did not verify their bytes.
    ConvolutionResourcesUnverified,
}

/// One machine-readable limitation returned by an export capability query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExportCapabilityReason {
    /// Stable machine-readable cause.
    pub code: ExportCapabilityCode,
    /// Human-readable detail from the graph or renderer validation.
    pub message: String,
}

/// Current graph compatibility for one external export backend.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExportCapability {
    /// The external backend that was checked.
    pub format: ExportFormat,
    /// Whether the backend renderer accepted the graph at the checked rate.
    pub supported: bool,
    /// Whether rendering can proceed without resource resolution.
    ///
    /// This does not verify import or playback in an external application.
    /// In particular, REW Generic EQ text is a reference for manual entry.
    pub ready_to_export: bool,
    /// Sample rate used for the renderer dry run.
    pub sample_rate_hz: f64,
    /// Convolution members the caller must resolve and verify before packaging.
    pub required_convolution_resources: Vec<String>,
    /// Whether all required convolution resources were available to this query.
    pub resources_verified: bool,
    /// Machine-readable reasons and requirements.
    pub reasons: Vec<ExportCapabilityReason>,
}

fn push_capability_reason(
    capability: &mut ExportCapability,
    code: ExportCapabilityCode,
    message: String,
) {
    capability
        .reasons
        .push(ExportCapabilityReason { code, message });
}

fn capability_default_sample_rate(graph: &DspGraph) -> f64 {
    graph
        .correction_decisions
        .as_ref()
        .and_then(|ledger| ledger.acceptance_evidence.as_ref())
        .and_then(|evidence| evidence.payload.get("sample_rate_hz"))
        .and_then(serde_json::Value::as_f64)
        .filter(|rate| rate.is_finite() && *rate > 0.0)
        .unwrap_or(48_000.0)
}

/// Return the current capability for every external format.
///
/// The query uses the sample rate recorded in graph evidence, or 48 kHz when
/// the graph has no sample-rate evidence. It runs the actual
/// path-free renderer for each backend. Convolution resources are listed as
/// unverified because this query has no resource directory or byte inputs.
/// Renderer acceptance does not establish external application import or playback.
pub fn query_export_capabilities(graph: &DspGraph) -> Vec<ExportCapability> {
    query_export_capabilities_at_sample_rate(graph, capability_default_sample_rate(graph))
}

/// Return the current capability for every backend at an explicit sample rate.
pub fn query_export_capabilities_at_sample_rate(
    graph: &DspGraph,
    sample_rate_hz: f64,
) -> Vec<ExportCapability> {
    [
        ExportFormat::CamillaDsp,
        ExportFormat::EqualizerApo,
        ExportFormat::EasyEffects,
        ExportFormat::Wavelet,
        ExportFormat::PipeWire,
        ExportFormat::RoonDsp,
        ExportFormat::Rew,
        ExportFormat::BiquadCoefficients,
    ]
    .into_iter()
    .map(|format| query_export_capability_at_sample_rate(graph, format, sample_rate_hz))
    .collect()
}

/// Return whether one external format can render and preserve the graph.
///
/// Convolution paths are surfaced as unverified requirements. The query does
/// not claim the export is ready until a caller resolves and verifies them.
pub fn query_export_capability(graph: &DspGraph, format: ExportFormat) -> ExportCapability {
    query_export_capability_at_sample_rate(graph, format, capability_default_sample_rate(graph))
}

/// Return one backend capability at an explicit sample rate.
pub fn query_export_capability_at_sample_rate(
    graph: &DspGraph,
    format: ExportFormat,
    sample_rate_hz: f64,
) -> ExportCapability {
    let mut capability = ExportCapability {
        format,
        supported: false,
        ready_to_export: false,
        sample_rate_hz,
        required_convolution_resources: Vec::new(),
        resources_verified: false,
        reasons: Vec::new(),
    };
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        push_capability_reason(
            &mut capability,
            ExportCapabilityCode::InvalidSampleRate,
            format!("sample rate must be finite and positive, got {sample_rate_hz}"),
        );
        return capability;
    }
    if let Err(error) = graph.validate() {
        push_capability_reason(
            &mut capability,
            ExportCapabilityCode::InvalidGraph,
            error.to_string(),
        );
        return capability;
    }
    if graph
        .global_plugins
        .iter()
        .chain(graph.channels.values().flat_map(|chain| {
            chain.plugins.iter().chain(
                chain
                    .drivers
                    .iter()
                    .flatten()
                    .flat_map(|driver| driver.plugins.iter()),
            )
        }))
        .any(|plugin| plugin.plugin_type == "limiter")
    {
        push_capability_reason(
            &mut capability,
            ExportCapabilityCode::MandatoryRuntimeLimiter,
            format!(
                "{format:?} export cannot preserve the mandatory runtime sub-output limiter; use native playback"
            ),
        );
        return capability;
    }

    let has_extended_graph = has_routed_bass_management(graph) || !graph.global_plugins.is_empty();
    let extended_graph_unsupported = has_extended_graph
        && match format {
            ExportFormat::CamillaDsp | ExportFormat::PipeWire => {
                !has_only_bass_management_matrix(graph)
            }
            ExportFormat::EqualizerApo => false,
            _ => true,
        };
    if extended_graph_unsupported {
        push_capability_reason(
            &mut capability,
            ExportCapabilityCode::RoutedGraphUnsupported,
            format!(
                "{format:?} export cannot represent routed home-cinema bass management or global graph stages safely"
            ),
        );
        return capability;
    }
    if let Err(error) = ensure_external_export_supported(graph, format) {
        push_capability_reason(
            &mut capability,
            ExportCapabilityCode::BackendValidation,
            error.to_string(),
        );
        return capability;
    }

    // This dry run is important for Equalizer APO: its renderer accepts some
    // static routings, but rejects arbitrary graphs that the shared precheck
    // cannot classify without rendering.
    if let Err(error) = super::render_dsp_graph(graph, format, sample_rate_hz) {
        push_capability_reason(
            &mut capability,
            ExportCapabilityCode::BackendValidation,
            error.to_string(),
        );
        return capability;
    }

    let resources = match super::checked_convolution_resource_references(graph) {
        Ok(resources) => resources,
        Err(error) => {
            push_capability_reason(
                &mut capability,
                ExportCapabilityCode::BackendValidation,
                error.to_string(),
            );
            return capability;
        }
    };
    capability.supported = true;
    capability.resources_verified = resources.is_empty();
    capability.required_convolution_resources = resources;
    capability.ready_to_export = capability.resources_verified;
    if !capability.resources_verified {
        push_capability_reason(
            &mut capability,
            ExportCapabilityCode::ConvolutionResourcesUnverified,
            "the graph references convolution resources; resolve and verify them before export"
                .to_string(),
        );
    }
    capability
}

impl ExportFormat {
    pub fn default_extension(&self) -> &'static str {
        match self {
            ExportFormat::CamillaDsp => "yaml",
            ExportFormat::EqualizerApo => "txt",
            ExportFormat::EasyEffects => "json",
            ExportFormat::Wavelet => "txt",
            ExportFormat::PipeWire => "conf",
            ExportFormat::RoonDsp => "json",
            ExportFormat::Rew => "txt",
            ExportFormat::BiquadCoefficients => "json",
        }
    }

    pub fn default_file_name(&self) -> &'static str {
        match self {
            ExportFormat::CamillaDsp => "room_eq_cdsp.yaml",
            ExportFormat::EqualizerApo => "room_eq.txt",
            ExportFormat::EasyEffects => "room_eq.easyeffects.json",
            ExportFormat::Wavelet => "room_eq.wavelet.txt",
            ExportFormat::PipeWire => "room_eq.conf",
            ExportFormat::RoonDsp => "room_eq.roon.json",
            ExportFormat::Rew => "room_eq_rew.txt",
            ExportFormat::BiquadCoefficients => "room_eq_biquads.json",
        }
    }

    /// Choose a filename that preserves the native graph and its other exports.
    pub fn default_conversion_path(&self, native_path: &Path) -> PathBuf {
        let extension = self.default_extension();
        let needs_target_name = matches!(
            self,
            Self::Wavelet
                | Self::Rew
                | Self::EasyEffects
                | Self::RoonDsp
                | Self::BiquadCoefficients
        );
        let would_replace_native = native_path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(std::ffi::OsStr::new(extension)));
        if needs_target_name || would_replace_native {
            let qualified = match self {
                Self::EasyEffects => "easyeffects.json",
                Self::RoonDsp => "roon.json",
                Self::BiquadCoefficients => "biquads.json",
                Self::CamillaDsp => "cdsp.yaml",
                Self::EqualizerApo => "apo.txt",
                Self::Wavelet => "wavelet.txt",
                Self::Rew => "rew.txt",
                Self::PipeWire => "pipewire.conf",
            };
            return native_path.with_extension(qualified);
        }
        native_path.with_extension(extension)
    }

    pub fn default_export_path(&self, output_path: &Path) -> PathBuf {
        if matches!(self, ExportFormat::CamillaDsp)
            && let Some(stem) = output_path.file_stem().and_then(|stem| stem.to_str())
        {
            let mut path = output_path.to_path_buf();
            path.set_file_name(format!("{stem}_cdsp.{}", self.default_extension()));
            return path;
        }

        self.default_conversion_path(output_path)
    }
}

pub fn external_export_supported(output: &DspGraph, format: ExportFormat) -> anyhow::Result<()> {
    ensure_external_export_supported(output, format)
}

pub(super) fn ensure_external_export_supported(
    output: &DspGraph,
    format: ExportFormat,
) -> anyhow::Result<()> {
    if output
        .global_plugins
        .iter()
        .chain(output.channels.values().flat_map(|chain| {
            chain.plugins.iter().chain(
                chain
                    .drivers
                    .iter()
                    .flatten()
                    .flat_map(|driver| driver.plugins.iter()),
            )
        }))
        .any(|plugin| plugin.plugin_type == "limiter")
    {
        anyhow::bail!(
            "{format:?} export cannot preserve the mandatory runtime sub-output limiter; use native playback"
        );
    }
    let has_routed_bass_management = has_routed_bass_management(output);
    let has_global_plugins = !output.global_plugins.is_empty();

    if matches!(format, ExportFormat::CamillaDsp) {
        if (has_routed_bass_management || has_global_plugins)
            && !has_only_bass_management_matrix(output)
        {
            return unsupported_graph_error(format);
        }
        return validate_camilladsp_input(output, None);
    }

    // PipeWire renders routed bass-management graphs natively
    // (filter-chain node graph with mixer summing), under the same
    // matrix-only restriction as CamillaDSP.
    if matches!(format, ExportFormat::PipeWire) {
        if (has_routed_bass_management || has_global_plugins)
            && !has_only_bass_management_matrix(output)
        {
            return unsupported_graph_error(format);
        }
        return validate_pipewire_input(output, None);
    }

    // Equalizer APO has its own graph renderer. It performs stricter
    // capability checks at render time because some static Channel/Copy
    // routings are representable while arbitrary graphs are not.
    if matches!(format, ExportFormat::EqualizerApo) {
        if !has_routed_bass_management && !has_global_plugins {
            return validate_serial_external_input(output, format);
        }
        return Ok(());
    }

    if !has_routed_bass_management && !has_global_plugins {
        return validate_serial_external_input(output, format);
    }

    unsupported_graph_error(format)
}

fn unsupported_graph_error(format: ExportFormat) -> anyhow::Result<()> {
    anyhow::bail!(
        "{format:?} export cannot represent routed home-cinema bass management safely. \
         Use SotF JSON or Apply as Graph so global_plugins and route-level bass-management DSP are preserved."
    );
}

fn has_routed_bass_management(output: &DspGraph) -> bool {
    output
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.bass_management.as_ref())
        .and_then(|report| report.routing_graph.as_ref())
        .is_some_and(|graph| !graph.routes.is_empty())
        || output.global_plugins.iter().any(|plugin| {
            plugin.plugin_type == "matrix"
                && plugin
                    .parameters
                    .get("metadata")
                    .and_then(|metadata| metadata.get("routes"))
                    .and_then(|routes| routes.as_array())
                    .is_some_and(|routes| !routes.is_empty())
        })
}

fn has_only_bass_management_matrix(output: &DspGraph) -> bool {
    has_routed_bass_management(output)
        && output.global_plugins.iter().all(|plugin| {
            plugin.plugin_type == "matrix"
                && plugin
                    .parameters
                    .get("label")
                    .and_then(|label| label.as_str())
                    == Some("home_cinema_bass_management")
        })
}
