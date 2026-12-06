//! Raw, position-identified evidence survives optimization until final replay.


#[cfg(test)]
use band::band_concealment_findings;
#[cfg(test)]
use helpers::apply;
#[cfg(test)]
use helpers::{correction_differs, transplant_trial_safety};

use super::RoomOptimizationResult;
pub use crate::evidence_intake::{
    Capture, capture_training, training_logical_seats, training_seat_label,
};
use bounded_sum::Summed;
pub(super) use configured_reference::ConfiguredComparison;
pub(super) use configured_reference::attach_configured_comparison;
pub(super) use configured_reference::configured_selection_metrics;
#[cfg(test)]
use roomeq_model::MeasurementSource;
use roomeq_model::{Curve, PluginConfigWrapper, Result, RoomConfig, SpeakerConfig};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

#[cfg(test)]
mod asymmetric;
mod bounded_sum;
mod configured_reference;
mod correlated_bass;

#[path = "seat_replay/band.rs"]
mod band;
#[path = "seat_replay/capture.rs"]
mod capture;
#[path = "seat_replay/helpers.rs"]
mod helpers;
#[path = "seat_replay/physical.rs"]
mod physical;
#[path = "seat_replay/replay.rs"]
mod replay;
#[path = "seat_replay/restore.rs"]
mod restore;
#[cfg(test)]
#[path = "seat_replay/tests.rs"]
mod tests;
#[path = "seat_replay/types.rs"]
mod types;
#[path = "seat_replay/validate.rs"]
mod validate;

pub use capture::*;
pub use physical::*;
pub use replay::*;
pub(super) use restore::*;
pub use types::*;
pub use validate::*;

use helpers::MONO_BASS_MAX_HZ;
use helpers::invalid;
use physical::physical_captures;
use replay::replay;
use types::ReplayContext;
