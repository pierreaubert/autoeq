//! Renders saved playback, psychoacoustic, and FIR timing evidence.
//!
//! These sections display serialized evidence without repeating measurement or
//! payload verification. Playback status requires the caller's binding result
//! from the authoritative bundle verifier.


#[path = "evidence_sections/acceptance.rs"]
mod acceptance;
#[path = "evidence_sections/capture.rs"]
mod capture;
#[path = "evidence_sections/consts.rs"]
mod consts;
#[path = "evidence_sections/correction.rs"]
mod correction;
#[path = "evidence_sections/epa.rs"]
mod epa;
#[path = "evidence_sections/evidence.rs"]
mod evidence;
#[path = "evidence_sections/global.rs"]
mod global;
#[path = "evidence_sections/k4.rs"]
mod k4;
#[path = "evidence_sections/helpers.rs"]
mod helpers;
#[path = "evidence_sections/mixed.rs"]
mod mixed;
#[path = "evidence_sections/playback.rs"]
mod playback;
#[path = "evidence_sections/python.rs"]
mod python;
#[path = "evidence_sections/resonance.rs"]
mod resonance;
#[cfg(test)]
#[path = "evidence_sections/tests.rs"]
mod tests;
#[path = "evidence_sections/waveform.rs"]
mod waveform;

pub use capture::*;
pub(crate) use consts::*;
pub(crate) use epa::*;
pub use evidence::*;
pub use global::*;
pub(crate) use mixed::*;
pub(crate) use playback::*;
pub use resonance::*;
