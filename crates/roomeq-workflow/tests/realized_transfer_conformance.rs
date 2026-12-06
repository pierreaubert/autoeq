//! Independent realized-transfer conformance for routed multi-sub exports.
//!
//! The reference transfer is computed from the canonical [`DspGraph`]
//! (plugin parameters, routing coefficients, delays, polarity). The realized
//! transfer is reconstructed from the emitted CamillaDSP YAML text: filter
//! parameters are re-parsed from the rendered document (including its decimal
//! quantization), the mixer stages are re-parsed, and the pipeline order is
//! checked. Comparing the two proves the exporter transcribes gain, signed
//! polarity, delay units, all-pass phase, routing coefficients, and
//! convolution content faithfully instead of dropping or rescaling them.
//!
//! The opt-in `tool_contract_camilladsp` test also runs an actual backend for
//! sampled steady-state physical-sub peaks. This does not cover every matrix
//! bundle, broadband transients, clipping, or acoustic/listening outcomes.
//! The analytic anchors (LR −6.02 dB at fc, all-pass unity magnitude) are
//! checked independently of backend availability.


#[path = "realized_transfer_conformance/sidecar_contract.rs"]
mod sidecar_contract;

#[path = "realized_transfer_conformance/helpers.rs"]
mod helpers;
#[path = "realized_transfer_conformance/parse.rs"]
mod parse;
#[path = "realized_transfer_conformance/realized_filter.rs"]
mod realized_filter;
#[path = "realized_transfer_conformance/reference.rs"]
mod reference;
#[cfg(test)]
#[path = "realized_transfer_conformance/tests.rs"]
mod tests;
#[path = "realized_transfer_conformance/types.rs"]
mod types;
