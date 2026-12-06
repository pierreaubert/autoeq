//! Integration tests for FIR filter generation
//!
//! Tests the round-trip accuracy of FIR correction filters and validates
//! that different phase types work correctly.

#[path = "fir_design_tests/compute.rs"]
mod compute;
#[path = "fir_design_tests/create.rs"]
mod create;
#[path = "fir_design_tests/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "fir_design_tests/tests.rs"]
mod tests;
