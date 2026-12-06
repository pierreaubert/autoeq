//! Output generation for room EQ DSP chains

pub use roomeq_model::dsp::output::{biquad, create};

mod build;
mod compute;
mod epa_flatness;
mod helpers;
mod mixed_phase_transport;
#[cfg(test)]
mod tests;

pub use build::*;
pub use compute::*;
#[doc(inline)]
pub use epa_flatness::{
    compute_epa_spectral_flatness, compute_epa_spectral_flatness_with_correction_band,
};
pub use helpers::*;
pub use mixed_phase_transport::{create_mixed_phase_convolution_plugin, take_mixed_phase_reports};
pub use roomeq_model::dsp::output::create::*;
pub use roomeq_model::dsp::output::{biquad_to_json, biquad_to_warped_json};
