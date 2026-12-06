//! CI admission: stereo, home-cinema (main/sub), and multi-sub entry paths
//! optimize end to end, and every emitted graph finalizes a bound ledger.
//!
//! The stereo leg pins the baseline path. The home-cinema leg carries
//! measured phase so the overlap-band summation search runs in production
//! (its advisories prove the hook ran; adoption is covered at unit level).
//! The multi-sub legs pin the detailed mode and explicit joint refusal
//! when the timing scope is unknown. Engine construction leaves
//! `correction_decisions` empty; only reconciliation at emission attaches
//! the finalized, graph-bound ledger.


#[path = "roomeq_admission_correction/assert.rs"]
mod assert;
#[path = "roomeq_admission_correction/declared.rs"]
mod declared;
#[path = "roomeq_admission_correction/helpers.rs"]
mod helpers;
#[path = "roomeq_admission_correction/multisub.rs"]
mod multisub;
#[cfg(test)]
#[path = "roomeq_admission_correction/tests.rs"]
mod tests;
