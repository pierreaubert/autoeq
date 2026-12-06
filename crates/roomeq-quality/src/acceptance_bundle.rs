//! Multi-view acceptance bundle for RoomEQ correction.
//!
//! Extends spectral comparisons with the standard view set: magnitude,
//! common-reference IR/step, octave-band ETC, frequency-resolved decay,
//! calibrated ambient noise, and full routed-chain headroom. Every view is
//! computed under one shared [`ViewSettings`] and carries its own
//! [`ViewProvenance`]; a smoother plot alone never passes a gate, and reduced
//! playback ringing is never reported as changed passive room damping.


#[doc(inline)]
pub use captured_decay::{
    DecayFit, MatchedDecayBand, MatchedDecaySettings, MatchedDecayView, matched_capture_decay,
};
#[doc(inline)]
pub use captured_etc::{MatchedEtcView, matched_capture_etc};
#[doc(inline)]
pub use captured_noise::{
    CapturedNoiseSettings, CapturedNoiseView, NoiseAnalysisError, NoisePressureCalibration,
    calibrated_capture_noise,
};
#[doc(inline)]
pub use production::graph_acceptance_evidence;

mod captured_decay;
mod captured_etc;
mod captured_noise;
mod production;
mod validation;

#[path = "acceptance_bundle/assess.rs"]
mod assess;
#[path = "acceptance_bundle/derive_.rs"]
mod derive_;
#[path = "acceptance_bundle/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "acceptance_bundle/tests.rs"]
mod tests;
#[path = "acceptance_bundle/types.rs"]
mod types;
#[path = "acceptance_bundle/view_settings.rs"]
mod view_settings;

pub use assess::*;
pub use derive_::*;
pub use helpers::*;
pub use types::*;
pub use view_settings::*;
