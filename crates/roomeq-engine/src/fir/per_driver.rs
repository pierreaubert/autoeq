//! Conservative joint, finite-tap correction of calibrated physical branches.
//!
//! Never invert an individual branch towards the full-range acoustic target.
//! Room-null masks constrain electrical boost, not the acoustic benefit of
//! changing relative branch phase. All branches receive identical causal support.


#[path = "per_driver/error.rs"]
mod error;
#[path = "per_driver/magnitude_basis.rs"]
mod magnitude_basis;
#[path = "per_driver/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "per_driver/tests.rs"]
mod tests;
#[path = "per_driver/types.rs"]
mod types;

pub use error::*;
pub use magnitude_basis::*;
pub use helpers::*;
pub use types::*;
