//! Verified file-backed capture handoffs with frozen response samples.
//!
//! A matching inventory detects changed or mixed-session artifacts. Calibration
//! and timing remain declarations; independent device validation is separate.


#[path = "capture_handoff/consts.rs"]
mod consts;
#[path = "capture_handoff/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "capture_handoff/tests.rs"]
mod tests;
#[path = "capture_handoff/verify.rs"]
mod verify;

pub use consts::*;
pub(crate) use helpers::*;
pub use verify::*;
