//! Integration tests for the roomeq binary


#[path = "../../autoeq-cli/tests/common/mod.rs"]
mod common;

#[path = "roomeq_integration_test/capture.rs"]
mod capture;
#[path = "roomeq_integration_test/consts.rs"]
mod consts;
#[path = "roomeq_integration_test/helpers.rs"]
mod helpers;
#[path = "roomeq_integration_test/read.rs"]
mod read;
#[path = "roomeq_integration_test/spawned_room_eq.rs"]
mod spawned_room_eq;
#[cfg(test)]
#[path = "roomeq_integration_test/tests.rs"]
mod tests;
#[path = "roomeq_integration_test/types.rs"]
mod types;
#[path = "roomeq_integration_test/write.rs"]
mod write;
