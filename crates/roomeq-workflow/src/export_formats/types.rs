use serde::Serialize;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub(super) struct BiquadExport {
    pub(super) filter_type: String,
    pub(super) freq: f64,
    pub(super) q: f64,
    pub(super) gain_db: f64,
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
    /// RME ADI-2 DAC SysEx (.syx) binary preset / live EQ payload
    #[serde(rename = "rme-adi2")]
    RmeAdi2,
    /// RME TotalMix FX Room EQ (.tmreq) XML preset (UFX+, UFX II/III, UCX II, 802 FS, MADIface XT II)
    #[serde(rename = "rme-totalmix")]
    RmeTotalMix,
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
            ExportFormat::RmeAdi2 => "syx",
            ExportFormat::RmeTotalMix => "tmreq",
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
            ExportFormat::RmeAdi2 => "room_eq_rme_adi2.syx",
            ExportFormat::RmeTotalMix => "room_eq_totalmix.tmreq",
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
                Self::RmeAdi2 => "rme-adi2.syx",
                Self::RmeTotalMix => "totalmix.tmreq",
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ExportNodeKind {
    Processor,
    Router,
}

impl ExportNodeKind {
    fn label(self) -> &'static str {
        match self {
            Self::Processor => "processor",
            Self::Router => "router",
        }
    }
}

#[derive(Debug)]
struct ExportNodeReference {
    kind: ExportNodeKind,
    name: String,
    context: String,
}

/// Backend-neutral accounting for nodes emitted by an external exporter.
///
/// Exporters register every definition and pipeline reference while rendering.
/// The final validation prevents dangling references and duplicate identifiers
/// without requiring a backend-specific parser. Later exporters can reuse the
/// same accounting and add their own native syntax/schema validation.
#[derive(Debug)]
pub(super) struct ExportArtifactManifest {
    format: ExportFormat,
    definitions: BTreeSet<(ExportNodeKind, String)>,
    references: Vec<ExportNodeReference>,
}

impl ExportArtifactManifest {
    pub(super) fn new(format: ExportFormat) -> Self {
        Self {
            format,
            definitions: BTreeSet::new(),
            references: Vec::new(),
        }
    }

    pub(super) fn define_node(&mut self, kind: ExportNodeKind, name: &str) -> anyhow::Result<()> {
        if name.is_empty() {
            anyhow::bail!(
                "{:?} export emitted an empty {} name",
                self.format,
                kind.label()
            );
        }
        if !self.definitions.insert((kind, name.to_string())) {
            anyhow::bail!(
                "{:?} export emitted duplicate {} name '{name}'",
                self.format,
                kind.label()
            );
        }
        Ok(())
    }

    pub(super) fn reference_node(
        &mut self,
        kind: ExportNodeKind,
        name: &str,
        context: impl Into<String>,
    ) {
        self.references.push(ExportNodeReference {
            kind,
            name: name.to_string(),
            context: context.into(),
        });
    }

    pub(super) fn reference_channel(
        &self,
        channel_index: usize,
        channel_count: usize,
        context: &str,
    ) -> anyhow::Result<()> {
        if channel_index >= channel_count {
            anyhow::bail!(
                "{:?} export {context} references channel {channel_index}, but only \
                 {channel_count} channels are available",
                self.format
            );
        }
        Ok(())
    }

    pub(super) fn validate(&self) -> anyhow::Result<()> {
        // Index both sides once so validation stays linear in node count
        // instead of scanning references per definition.
        let defined: BTreeSet<(ExportNodeKind, &str)> = self
            .definitions
            .iter()
            .map(|(kind, name)| (*kind, name.as_str()))
            .collect();
        for reference in &self.references {
            if !defined.contains(&(reference.kind, reference.name.as_str())) {
                anyhow::bail!(
                    "{:?} export {} references missing {} '{}'",
                    self.format,
                    reference.context,
                    reference.kind.label(),
                    reference.name
                );
            }
        }
        let referenced: BTreeSet<(ExportNodeKind, &str)> = self
            .references
            .iter()
            .map(|reference| (reference.kind, reference.name.as_str()))
            .collect();
        for (kind, name) in &self.definitions {
            if !referenced.contains(&(*kind, name.as_str())) {
                anyhow::bail!(
                    "{:?} export emitted unreferenced {} '{name}'",
                    self.format,
                    kind.label()
                );
            }
        }
        Ok(())
    }
}

/// Additional latency introduced solely by backend fractional-delay support.
/// This excludes requested delays, pre-existing FIR latency and device buffers.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CamillaDspDelayRealization {
    pub sample_rate_hz: u32,
    pub serial_padding_samples: usize,
    pub pre_route_padding_samples: usize,
    pub route_padding_samples: usize,
    pub post_route_padding_samples: usize,
    pub common_padding_samples: usize,
    pub additional_latency_ms: f64,
    pub fractional_delay_present: bool,
    pub usable_band_upper_hz: f64,
    pub magnitude_tolerance_db: f64,
}
