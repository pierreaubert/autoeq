//! Validation stage metadata for staged RoomEQ validation corpora.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Validation stage, in staging order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ValidationStage {
    /// Seeded measurement corpora (deterministic resampling/noise).
    SeededMeasurement,
    /// Small intake corpus for fast iteration.
    SmallIntake,
    /// Targeted synthetic cases (implementation behavior, not thresholds).
    TargetedSynthetic,
    /// Full room corpora with held-out rooms.
    FullRoom,
}

impl ValidationStage {
    /// Stable staging order index.
    pub fn order(self) -> u8 {
        match self {
            Self::SeededMeasurement => 0,
            Self::SmallIntake => 1,
            Self::TargetedSynthetic => 2,
            Self::FullRoom => 3,
        }
    }
}
