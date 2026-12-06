//! Real trial result import and per-claim conclusions.
//!
//! Validates imported listener rows against their preregistered protocol:
//! trial ids, per-condition counts, the randomization mapping and the
//! protocol hash must all match, and a post-hoc intent change fails
//! closed. Effects use Wilson 95% intervals; the protocol's exact binomial
//! test is cross-checked against an independent integer-combinatorics
//! calculation before any claim is scored.
//!
//! Each declared claim ends as success, failure or inconclusive.
//! Underpowered or missing trials stay inconclusive and never promote a
//! listening claim. Synthetic tables exercise these code paths only: they
//! stay labelled synthetic and [`qualifies_for_listening_claim`] rejects
//! them, so no real-outcome claim can rest on synthetic rows. Real data
//! collection itself is operator work outside this crate.


#[path = "trial_import/binomial.rs"]
mod binomial;
#[path = "trial_import/claim_verdict.rs"]
mod claim_verdict;
#[path = "trial_import/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "trial_import/tests.rs"]
mod tests;
#[path = "trial_import/types.rs"]
mod types;
#[path = "trial_import/validate.rs"]
mod validate;

pub use claim_verdict::*;
pub use helpers::*;
pub use types::*;
pub use validate::*;
