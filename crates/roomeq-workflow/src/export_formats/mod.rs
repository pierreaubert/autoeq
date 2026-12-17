//! Export canonical RoomEQ DSP graphs to external audio processing formats.
//!
//! Supports:
//! - CamillaDSP (YAML config)
//! - Equalizer APO / Peace GUI (text config)
//! - EasyEffects (JSON preset)
//! - Wavelet (GraphicEQ text)
//! - PipeWire filter-chain (SPA-JSON .conf)
//! - Roon DSP Engine (JSON)
//! - Room EQ Wizard Generic EQ (text)
//! - Canonical normalized biquad coefficients (JSON)

use channel::equalizer_apo_channel_name;
use channel::sorted_channels;
pub use conformance::validate_camilladsp_input;
use conformance::validate_serial_external_input;
pub use export_format::{
    ExportCapability, ExportCapabilityCode, ExportCapabilityReason, ExportConfigAdvice,
    ExportConfigAdviceCode, FormatObservation, ObservationLevel, external_export_supported,
    format_observations, query_config_export_advice, query_export_capabilities,
    query_export_capabilities_at_sample_rate, query_export_capability,
    query_export_capability_at_sample_rate, strongest_observation,
};
use extract::extract_convolution_paths;
use extract::extract_delay_ms;
use extract::extract_eq_filters;
use extract::extract_gain_db;
pub use extract::{checked_convolution_resource_references, convolution_resource_references};
use helpers::apo_filter_type;
pub use helpers::parse_biquad_filter_type;
pub use identity::{BoundConvolution, DspIdentity, canonical_dsp_identity, package_fingerprint};
use math_audio_iir_fir::peq_linkwitzriley_q;
pub use package::{
    ConvolutionResource, ExportPackage, ExportPackageMember, package_convolution_sidecars,
    validate_final_convolution_identity,
};
use pipewire::pipewire_channel_position;
use roomeq_model::{
    BassManagementRoute, BassManagementRoutingGraph, DspGraph, PluginConfigWrapper,
};
pub use types::{CamillaDspDelayRealization, ExportFormat};

mod apo;
mod channel;
mod collect;
mod conformance;
mod delay;
mod easyeffects;
mod export_format;
mod extract;
mod hash;
mod helpers;
pub mod identity;
mod package;
mod pipewire;
mod rew;
pub mod rme_adi2;
pub mod rme_totalmix;
mod roon_convolver;
pub mod roundtrip;
#[cfg(test)]
mod tests;
mod types;
mod write;

#[path = "lib/camilladsp.rs"]
mod camilladsp;
#[path = "lib/export.rs"]
mod export;
#[path = "lib/misc_mod.rs"]
mod misc_mod;
#[path = "lib/types_mod.rs"]
mod types_mod;
#[path = "lib/write_mod.rs"]
mod write_mod;

pub use camilladsp::camilladsp_delay_realization;
pub use export::{build_export_package, render_dsp_graph};
pub use rme_adi2::{
    dsp_graph_to_rme_adi2_state, export_rme_adi2_syx, export_rme_adi2_syx_for_device,
};
pub use rme_totalmix::{dsp_graph_to_rme_totalmix_state, export_rme_totalmix_tmreq};

use camilladsp::camilladsp_routing_graph;
use misc_mod::plugins_for_stage;
