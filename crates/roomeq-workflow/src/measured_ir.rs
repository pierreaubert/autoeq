//! Measured room-IR ingestion for the R1–R5 acoustic report.
//!
//! Channels declaring `RoomConfig::measured_impulse_responses` load a
//! `time_ms,amplitude` CSV captured in the room (swept-sine deconvolution
//! or equivalent) and attach it as the chain's `pre_ir`, replacing the
//! synthesized prediction. The R-analysis then runs on measured data only:
//! anything the IR cannot support returns `None` and the viewer cell stays
//! pending — never a fabricated curve. Runs without declarations behave
//! exactly as before.


#[path = "measured_ir/attach.rs"]
mod attach;
#[path = "measured_ir/capture.rs"]
mod capture;
#[path = "measured_ir/consts.rs"]
mod consts;
#[path = "measured_ir/grid.rs"]
mod grid;
#[path = "measured_ir/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "measured_ir/tests.rs"]
mod tests;
#[path = "measured_ir/types.rs"]
mod types;

pub use attach::*;
pub use types::*;
