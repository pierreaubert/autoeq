//! Strictly verifies the supported Equalizer APO text emitted for product profiles.


#[path = "apo_profile_verifier/helpers.rs"]
mod helpers;
#[path = "apo_profile_verifier/parse.rs"]
mod parse;
#[cfg(test)]
#[path = "apo_profile_verifier/tests.rs"]
mod tests;
#[path = "apo_profile_verifier/types.rs"]
mod types;
#[path = "apo_profile_verifier/verify.rs"]
mod verify;

pub(super) use verify::*;
