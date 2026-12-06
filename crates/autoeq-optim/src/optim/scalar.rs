//! Shared bounded scalar-objective optimizer dispatch.
//!
//! RoomEQ has a few optimisation problems that are not PEQ filter fitting:
//! GD-Opt v2, multi-sub all-pass, and other small bounded black-box searches.
//! They should still honor the user-selected optimizer algorithm without each
//! caller wiring algorithm-specific code.


#[path = "scalar/helpers.rs"]
mod helpers;
#[path = "scalar/optimize.rs"]
mod optimize;
#[path = "scalar/scalar_optim_config.rs"]
mod scalar_optim_config;
#[cfg(test)]
#[path = "scalar/tests.rs"]
mod tests;
#[path = "scalar/types.rs"]
mod types;

pub use optimize::*;
pub use scalar_optim_config::*;
pub use types::*;
