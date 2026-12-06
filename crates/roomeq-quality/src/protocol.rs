//! Blinded validation protocol staging for Stage 2.
//!
//! Names the auditory comparison, fixes the decision rules *before* data
//! collection (tamper-evident preregistration hash), sizes trials by power
//! analysis, and records results in sidecars. No listening happens here:
//! this module stages the validation so later stages can run it without
//! moving the goalposts.


#[path = "protocol/abx.rs"]
mod abx;
#[path = "protocol/blinded_protocol.rs"]
mod blinded_protocol;
#[path = "protocol/comparison_spec.rs"]
mod comparison_spec;
#[path = "protocol/helpers.rs"]
mod helpers;
#[path = "protocol/score.rs"]
mod score;
#[cfg(test)]
#[path = "protocol/tests.rs"]
mod tests;
#[path = "protocol/types.rs"]
mod types;
#[path = "protocol/write.rs"]
mod write;

pub use abx::*;
pub use blinded_protocol::*;
pub use comparison_spec::*;
pub use helpers::*;
pub use score::*;
pub use types::*;
pub use write::*;
