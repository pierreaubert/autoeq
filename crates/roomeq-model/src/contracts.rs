//! Engine-neutral contracts shared by RoomEQ execution and exporters.

use crate::Curve;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize, Serializer};

/// Version of the canonical document used to hash a delivered DSP graph.
///
/// Receipts written before version tags use V1. New receipts use [`Self::CURRENT`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(try_from = "u32", into = "u32")]
#[schemars(with = "u32", extend("enum" = [1, 2]))]
#[repr(u32)]
pub enum DspIdentityVersion {
    /// Includes the complete parameter object of each global plugin.
    #[default]
    V1 = 1,
    /// Excludes advisories and search evidence from RoomEQ's global bass matrix.
    V2 = 2,
}

impl DspIdentityVersion {
    /// Version written when publishing new presets and acoustic reports.
    pub const CURRENT: Self = Self::V2;
}

impl From<DspIdentityVersion> for u32 {
    fn from(value: DspIdentityVersion) -> Self {
        value as u32
    }
}

impl TryFrom<u32> for DspIdentityVersion {
    type Error = String;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::V1),
            2 => Ok(Self::V2),
            _ => Err(format!("unsupported DSP identity version {value}")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Plugin {
    pub kind: String,
    #[serde(default)]
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ChannelChain {
    pub plugins: Vec<Plugin>,
}

/// Frequency response curve data for serialization
///
/// Represents a curve with frequency points and SPL values.
/// Conversion preserves the source level; it does not normalize captures.
/// Display normalization, when present, is identified by `norm_range`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct CurveData {
    /// Frequency points in Hz
    pub freq: Vec<f64>,
    /// Sound pressure level in dB, in the source curve's reference convention.
    pub spl: Vec<f64>,
    /// Phase in degrees (optional)
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_wrapped_phase"
    )]
    pub phase: Option<Vec<f64>>,
    /// Optional frequency range used for normalization
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub norm_range: Option<(f64, f64)>,
    /// Measured noise floor on this grid, in the same level reference as `spl`.
    /// A level-reference shift must shift this array by the same amount.
    /// Absent for legacy curves or when capture noise was not measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_floor_db: Option<Vec<f64>>,
    /// Measured coherence on this grid; absence is not perfect coherence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coherence: Option<Vec<f64>>,
}

fn wrap_phase_degrees(phase: f64) -> f64 {
    if phase.is_finite() {
        (phase + 180.0).rem_euclid(360.0) - 180.0
    } else {
        phase
    }
}

fn serialize_wrapped_phase<S>(phase: &Option<Vec<f64>>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    phase
        .as_ref()
        .map(|values| {
            values
                .iter()
                .copied()
                .map(wrap_phase_degrees)
                .collect::<Vec<_>>()
        })
        .serialize(serializer)
}

impl From<Curve> for CurveData {
    fn from(curve: Curve) -> Self {
        CurveData {
            freq: curve.freq.to_vec(),
            spl: curve.spl.to_vec(),
            phase: curve.phase.map(|p| p.to_vec()),
            norm_range: None,
            noise_floor_db: curve.noise_floor_db.map(|values| values.to_vec()),
            coherence: curve.coherence.map(|values| values.to_vec()),
        }
    }
}

impl From<&Curve> for CurveData {
    fn from(curve: &Curve) -> Self {
        CurveData {
            freq: curve.freq.to_vec(),
            spl: curve.spl.to_vec(),
            phase: curve.phase.as_ref().map(|p| p.to_vec()),
            norm_range: None,
            noise_floor_db: curve.noise_floor_db.as_ref().map(|values| values.to_vec()),
            coherence: curve.coherence.as_ref().map(|values| values.to_vec()),
        }
    }
}

impl From<CurveData> for Curve {
    fn from(data: CurveData) -> Self {
        Curve {
            freq: ndarray::Array1::from(data.freq),
            spl: ndarray::Array1::from(data.spl),
            phase: data.phase.map(ndarray::Array1::from),
            noise_floor_db: data.noise_floor_db.map(ndarray::Array1::from),
            coherence: data.coherence.map(ndarray::Array1::from),
            ..Default::default()
        }
    }
}

/// The delivered graph assembles these leaf contracts with the full
/// optimization report; its definition lives with that assembly.
pub use crate::output::DspGraph;
