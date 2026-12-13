//! Coherent MIMO Active Room Damping configuration (§5.1).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_mimo_max_freq_hz() -> f64 {
    150.0
}

fn default_mimo_max_support_level_db() -> f64 {
    -6.0
}

fn default_mimo_tap_length() -> usize {
    512
}

/// Configuration for 20–150 Hz coherent MIMO Active Room Damping ("Open-Source
/// Active Room Treatment", Brännmark & Ahlén 2009).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MimoActiveDampingConfig {
    /// Enable coherent MIMO active room damping across bass-capable speakers/subs.
    #[serde(default)]
    pub enabled: bool,
    /// Upper support bandwidth cap in Hz (default `150.0` Hz; zero cross-feed above this).
    #[serde(default = "default_mimo_max_freq_hz")]
    pub max_freq_hz: f64,
    /// Haas localization guard: maximum support speaker RMS level relative to
    /// primary source in dB (default `-6.0` dB, i.e. `<= 0.50` linear norm).
    #[serde(default = "default_mimo_max_support_level_db")]
    pub max_support_level_db: f64,
    /// FIR support filter tap length per physical source (default `512`).
    #[serde(default = "default_mimo_tap_length")]
    pub tap_length: usize,
    /// Explicit physical support channels participating in MIMO cancellation
    /// (empty uses all bass-capable physical outputs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub support_channels: Vec<String>,
}

impl Default for MimoActiveDampingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_freq_hz: default_mimo_max_freq_hz(),
            max_support_level_db: default_mimo_max_support_level_db(),
            tap_length: default_mimo_tap_length(),
            support_channels: Vec::new(),
        }
    }
}
