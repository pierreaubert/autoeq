//! Joint transfer-matrix multi-sub optimization.
//!
//! Retains the transfer matrix `H[s,k](f)` from every independently controlled
//! sub `k` to every relevant seat `s`, with one common reference label per
//! seat. Gains and delays are optimized jointly over seat-to-seat variation,
//! unnormalized usable output and required drive, and target error; shared EQ
//! is then applied to the residual common response only. LFE versus
//! redirected-bass gains are traced in a ledger that refuses double
//! application to the same physical output.


#[path = "joint_objective/bass_gain_ledger.rs"]
mod bass_gain_ledger;
#[path = "joint_objective/helpers.rs"]
mod helpers;
#[path = "joint_objective/optimize.rs"]
mod optimize;
#[path = "joint_objective/process.rs"]
mod process;
#[cfg(test)]
#[path = "joint_objective/tests.rs"]
mod tests;
#[path = "joint_objective/types.rs"]
mod types;

pub use bass_gain_ledger::*;
pub use helpers::*;
pub use optimize::*;
pub use process::*;
pub use types::*;
