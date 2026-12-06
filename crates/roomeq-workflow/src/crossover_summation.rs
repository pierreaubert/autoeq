//! Crossover-overlap summation verification wiring (Wave 1, step 2).
//!
//! This module wires the engine [`summation_search`](roomeq_engine::summation_search)
//! into workflow verification: the polarity/delay/gain search runs on the
//! MLP seat, and the accepted alignment replays its combined response at
//! the MLP and every other seat. Per-seat rows are never merged, and the
//! reconciliation binds K4 [`DecisionRecord`] rows to the delivered graph.


#[path = "crossover_summation/consts.rs"]
mod consts;
#[path = "crossover_summation/crossover_channel_state.rs"]
mod crossover_channel_state;
#[path = "crossover_summation/crossover_summation_report.rs"]
mod crossover_summation_report;
#[path = "crossover_summation/helpers.rs"]
mod helpers;
#[path = "crossover_summation/reconcile.rs"]
mod reconcile;
#[path = "crossover_summation/seat_replay_report.rs"]
mod seat_replay_report;
#[cfg(test)]
#[path = "crossover_summation/tests.rs"]
mod tests;
#[path = "crossover_summation/types.rs"]
mod types;

pub use consts::*;
pub use crossover_channel_state::*;
pub use crossover_summation_report::*;
pub use reconcile::*;
pub use seat_replay_report::*;
pub use types::*;
