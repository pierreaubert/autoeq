
use super::helpers::ESTIMATED_POSITION_MAX_RMS_M;
use super::helpers::ESTIMATED_POSITION_MAX_SIGMA_M;
use super::types::EstimatedRangeCell;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Capture-estimated speaker position for delay alignment.
///
/// Emitted by sotf-capture's `recording_configuration` from its
/// localization report (one block per speaker plus its full range
/// row). This is a consumed value, not display evidence: RoomEQ delay
/// alignment must call [`Self::gated`] and keep declared geometry on
/// any fallback reason — estimates never silently replace it.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EstimatedPosition {
    /// Estimated acoustic-centre position in meters, chirp band;
    /// `None` when refused upstream (see `reason`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_m: Option<[f64; 3]>,
    /// Per-axis one-sigma uncertainty in meters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_m: Option<[f64; 3]>,
    /// RMS range residual of the multilateration fit in meters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_residual_m: Option<f64>,
    /// True when coplanar anchors leave a mirror solution; never consumed.
    #[serde(default)]
    pub mirror_ambiguous: bool,
    /// Stable machine token explaining a missing position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Full range row: one cell per recording microphone, plan order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ranges: Vec<EstimatedRangeCell>,
}

impl EstimatedPosition {
    /// Delay-alignment gate: the estimated position when it qualifies
    /// as consumed input, else the named fallback reason.
    ///
    /// Refusals (upstream token, missing position), mirror ambiguity,
    /// non-finite values, RMS residual above
    /// [`ESTIMATED_POSITION_MAX_RMS_M`], and any per-axis sigma above
    /// [`ESTIMATED_POSITION_MAX_SIGMA_M`] all fall back to declared
    /// geometry — the caller's ruling, never silent replacement.
    pub fn gated(&self) -> Result<[f64; 3], &'static str> {
        if self.reason.is_some() {
            return Err("refused_upstream");
        }
        let Some(position) = self.position_m else {
            return Err("position_missing");
        };
        if !position.iter().all(|c| c.is_finite()) {
            return Err("non_finite");
        }
        if self.mirror_ambiguous {
            return Err("mirror_ambiguous");
        }
        match self.rms_residual_m {
            Some(rms) if rms.is_finite() && rms <= ESTIMATED_POSITION_MAX_RMS_M => {}
            _ => return Err("residual_high"),
        }
        match self.sigma_m {
            Some(sigma)
                if sigma
                    .iter()
                    .all(|s| s.is_finite() && *s <= ESTIMATED_POSITION_MAX_SIGMA_M) => {}
            _ => return Err("sigma_high"),
        }
        Ok(position)
    }
}
