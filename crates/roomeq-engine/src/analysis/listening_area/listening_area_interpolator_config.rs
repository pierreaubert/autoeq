
use super::helpers::PHASE_AMBIGUITY_THRESHOLD;

/// Configuration for the spatial interpolator.
#[derive(Debug, Clone)]
pub struct ListeningAreaInterpolatorConfig {
    /// IDW power exponent. Higher values concentrate weight on the nearest
    /// calibration points; default 2.0 gives a smooth fall-off in 2D rooms.
    pub idw_power: f64,
    /// Distance offset added to the IDW denominator to avoid division by zero
    /// when a query point lands exactly on a calibration point. Has units of
    /// position. Default `1e-9`.
    pub epsilon: f64,
    /// Resultant-magnitude threshold below which an interpolated phase is
    /// flagged ambiguous (see [`InterpolatedResponse::phase_ambiguous`]).
    /// Default [`PHASE_AMBIGUITY_THRESHOLD`].
    pub ambiguity_threshold: f64,
}

impl Default for ListeningAreaInterpolatorConfig {
    fn default() -> Self {
        Self {
            idw_power: 2.0,
            epsilon: 1e-9,
            ambiguity_threshold: PHASE_AMBIGUITY_THRESHOLD,
        }
    }
}
