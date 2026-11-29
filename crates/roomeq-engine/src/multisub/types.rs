use crate::Curve;
use autoeq_optim::DriverOptimizationResult;

// Structural validation only: callers must derive labels from capture
// evidence. Matching strings by themselves do not authenticate acquisition.
pub(crate) fn timing_scopes_are_shared(
    scope: Option<&[Vec<String>]>,
    subs: usize,
    seats: usize,
) -> bool {
    scope.is_some_and(|scope| {
        subs > 0
            && seats > 0
            && scope.len() == subs
            && scope.iter().all(|row| row.len() == seats)
            && (0..seats).all(|seat| {
                let reference = scope[0][seat].trim();
                !reference.is_empty()
                    && !reference.eq_ignore_ascii_case("unknown")
                    && scope.iter().all(|row| row[seat] == scope[0][seat])
            })
    })
}

/// Separate spatial and temporal views of an optimized multi-sub system.
#[derive(Debug, Clone)]
pub struct MultiSubCombinedResponse {
    /// Magnitude-only spatial aggregate used for global EQ and score reporting.
    pub spatial_magnitude: Curve,
    /// Complex response at the configured primary seat, when phase is trustworthy.
    pub primary_seat_complex: Option<Curve>,
}

impl MultiSubCombinedResponse {
    /// Compatibility view used by callers that historically consumed one curve.
    pub fn legacy_combined_curve(&self) -> Curve {
        self.primary_seat_complex
            .clone()
            .unwrap_or_else(|| self.spatial_magnitude.clone())
    }
}

/// Detailed result for standard multi-sub optimization.
#[derive(Debug, Clone)]
pub struct MultiSubOptimizationResult {
    pub base: DriverOptimizationResult,
    pub combined_response: MultiSubCombinedResponse,
    pub phase_controls_enabled: bool,
    pub advisories: Vec<String>,
}

/// Result of multi-sub optimization with all-pass filters.
#[derive(Debug, Clone)]
pub struct MultiSubAllPassResult {
    /// Standard optimization result (gains, delays)
    pub base: DriverOptimizationResult,
    /// Per-subwoofer all-pass filter parameters: Vec of (frequency_hz, q)
    pub allpass_filters: Vec<(f64, f64)>,
    /// Combined frequency response after optimization
    pub combined_curve: Curve,
    /// Separate spatial magnitude and primary-seat complex responses.
    pub combined_response: MultiSubCombinedResponse,
    /// Whether delay and all-pass controls were enabled from trustworthy phase data.
    pub phase_controls_enabled: bool,
    /// Machine-readable advisories raised while selecting the optimization mode.
    pub advisories: Vec<String>,
}

/// In-memory measurements for a multi-sub group and its optional seat matrix.
pub struct PreparedMultiSubGroup {
    pub subwoofers: Vec<Curve>,
    pub seat_measurements: Option<Vec<Vec<Curve>>>,
    /// Verified shared-timing labels per `[sub][seat]`; every sub must
    /// agree within each seat before coherent joint or legacy multi-seat optimization.
    /// `None` is unknown: coherent dispatch refuses it without substituting
    /// another optimizer. The measurement adapter derives these labels from
    /// stationary capture provenance; phase columns alone do not authorize timing.
    pub reference_scope: Option<Vec<Vec<String>>>,
}
