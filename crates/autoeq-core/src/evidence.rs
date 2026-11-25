//! Validated K1 measurement-evidence envelope and band evidence.
//!
//! The envelope records what a measurement is and how far it can be trusted.
//! It wraps a [`Curve`](crate::Curve) without changing the curve's numerical
//! meaning: absent metadata stays unknown, never zero error or good quality.

// Rust guideline compliant 2026-02-21

use crate::Curve;
use crate::error::{AutoeqError, Result};
use crate::measurement_quality::{MeasurementQualityReport, assess_measurement_quality};
use serde::{Deserialize, Serialize};

/// Version tag for the K1 evidence envelope contract.
pub const EVIDENCE_ENVELOPE_VERSION: &str = "autoeq.evidence.k1.v1";

fn default_evidence_version() -> String {
    EVIDENCE_ENVELOPE_VERSION.to_string()
}

/// How the underlying capture was acquired.
///
/// Moving-microphone magnitude data cannot supply phase or impulse
/// responses; stationary captures keep a timing reference. `Unknown`
/// is the default for legacy data and must never read as a claim.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CaptureKind {
    /// Stationary microphone sweep or impulse response.
    StationaryIr,
    /// Spatial magnitude capture (e.g. moving microphone).
    SpatialMagnitude,
    /// Gated/windowed direct-sound measurement.
    DirectSound,
    /// Capture mode was not recorded.
    #[default]
    Unknown,
}

/// Absolute-level calibration status of a measurement.
///
/// Relative data is a known limitation, not an unknown: only `Unknown`
/// marks missing metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationStatus {
    /// Absolute SPL calibration applied to the stated reference.
    Calibrated,
    /// Relative response only; absolute SPL is not known.
    Relative,
    /// Calibration state was not recorded.
    #[default]
    Unknown,
}

/// Whether the bands of one envelope share a timing/gain reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CommonReferenceScope {
    /// Bands share one timing and gain reference.
    Shared,
    /// Bands were captured with independent references.
    Independent,
    /// Reference scope was not recorded.
    #[default]
    Unknown,
}

/// Declared kind of an uncertainty magnitude.
///
/// RMS estimates, bounds, and confidence intervals must never be
/// averaged into one fictitious standard error, so the kind travels
/// with the value. No combiner is provided on purpose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UncertaintyKind {
    /// Root-mean-square estimate of variation.
    RmsEstimate,
    /// Hard bound on the error magnitude.
    Bound,
    /// Confidence interval half-width at the stated policy.
    ConfidenceInterval,
}

/// A nonnegative uncertainty magnitude with its declared kind.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Uncertainty {
    /// Which statistical meaning `magnitude_db` carries.
    pub kind: UncertaintyKind,
    /// Nonnegative magnitude in dB.
    pub magnitude_db: f64,
}

/// Band-local measurement evidence over `[low_hz, high_hz]`.
///
/// Every optional quantity is unknown when `None`. A negative finite
/// `snr_db` is evidence of a noise-limited band, not malformed input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceBand {
    /// Stable band identifier, unique within one envelope.
    pub id: String,
    /// Lower band edge in Hz: finite and positive.
    pub low_hz: f64,
    /// Upper band edge in Hz: finite and above `low_hz`.
    pub high_hz: f64,
    /// Signal-to-noise ratio in dB; any finite sign is representable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snr_db: Option<f64>,
    /// Magnitude-squared coherence in `[0, 1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coherence: Option<f64>,
    /// Repeatability magnitude spread with its declared kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spread: Option<Uncertainty>,
    /// Bias common to every repeat on the same calibration (microphone
    /// cal-file error, fixed placement offset). Averaging more sweeps on
    /// the same calibration cannot reduce this component; `None` means
    /// no common component was declared, not that it is zero for a
    /// different calibration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub common_bias: Option<Uncertainty>,
    /// Timing uncertainty in seconds; converts to phase uncertainty
    /// via [`crate::alignment::timing_uncertainty_to_phase_deg`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing_uncertainty_s: Option<f64>,
    /// Machine-readable reason codes for this band.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    /// Evidence references (fixture, capture, or analysis IDs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub references: Vec<String>,
}

impl EvidenceBand {
    /// Validate one band's bounds and uncertainty magnitudes.
    ///
    /// # Errors
    /// Returns [`AutoeqError::InvalidMeasurement`] for non-finite or
    /// non-positive bounds, reversed bounds, coherence outside
    /// `[0, 1]`, non-finite SNR, negative uncertainty magnitudes, or
    /// an empty band ID.
    pub fn validate(&self, context: &str) -> Result<()> {
        if self.id.is_empty() {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!("{context} band ID must not be empty"),
            });
        }
        if !self.low_hz.is_finite() || !self.high_hz.is_finite() {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "{context} band '{}' bounds must be finite, got {}..{}",
                    self.id, self.low_hz, self.high_hz
                ),
            });
        }
        if self.low_hz <= 0.0 || self.high_hz <= 0.0 {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "{context} band '{}' bounds must be positive, got {}..{}",
                    self.id, self.low_hz, self.high_hz
                ),
            });
        }
        if self.low_hz >= self.high_hz {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "{context} band '{}' bounds must be ordered low < high, got {}..{}",
                    self.id, self.low_hz, self.high_hz
                ),
            });
        }
        if let Some(snr) = self.snr_db
            && !snr.is_finite()
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!("{context} band '{}' SNR must be finite, got {snr}", self.id),
            });
        }
        if let Some(coherence) = self.coherence
            && !(0.0..=1.0).contains(&coherence)
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "{context} band '{}' coherence must lie in [0, 1], got {coherence}",
                    self.id
                ),
            });
        }
        if let Some(spread) = &self.spread
            && (!spread.magnitude_db.is_finite() || spread.magnitude_db < 0.0)
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "{context} band '{}' spread must be finite and nonnegative, got {}",
                    self.id, spread.magnitude_db
                ),
            });
        }
        if let Some(bias) = &self.common_bias
            && (!bias.magnitude_db.is_finite() || bias.magnitude_db < 0.0)
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "{context} band '{}' common bias must be finite and nonnegative, got {}",
                    self.id, bias.magnitude_db
                ),
            });
        }
        if let (Some(spread), Some(bias)) = (&self.spread, &self.common_bias)
            && bias.magnitude_db > spread.magnitude_db
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "{context} band '{}' common bias {} exceeds its total spread {}",
                    self.id, bias.magnitude_db, spread.magnitude_db
                ),
            });
        }
        if let Some(timing) = self.timing_uncertainty_s
            && (!timing.is_finite() || timing < 0.0)
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "{context} band '{}' timing uncertainty must be finite and nonnegative, got {timing}",
                    self.id
                ),
            });
        }
        Ok(())
    }

    /// True when the band carries at least one known uncertainty quantity.
    pub fn is_characterized(&self) -> bool {
        self.snr_db.is_some()
            || self.coherence.is_some()
            || self.spread.is_some()
            || self.common_bias.is_some()
            || self.timing_uncertainty_s.is_some()
    }
}

/// K1 evidence envelope wrapping an optional measured curve.
///
/// Construction leaves every provenance field unknown unless the
/// caller states it. Validation never invents absolute calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceEnvelope {
    /// Contract version tag.
    #[serde(default = "default_evidence_version")]
    pub version: String,
    /// Stable measurement ID (opaque; paths are never read here).
    pub measurement_id: String,
    /// Source (loudspeaker/driver) identity, if recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    /// Seat/position identity, if recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seat_id: Option<String>,
    /// How the capture was acquired.
    #[serde(default)]
    pub capture: CaptureKind,
    /// Absolute-level calibration status.
    #[serde(default)]
    pub calibration: CalibrationStatus,
    /// Calibration identity (microphone + cal file); repeats sharing it
    /// also share any declared common bias. `None` is unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_id: Option<String>,
    /// Reference identity (loopback, reference channel); `None` is unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_identity: Option<String>,
    /// Original IR time origin in seconds; `None` is unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_origin_s: Option<f64>,
    /// Whether bands share one timing/gain reference.
    #[serde(default)]
    pub common_reference_scope: CommonReferenceScope,
    /// Band-local evidence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bands: Vec<EvidenceBand>,
    /// Wrapped measurement curve, if attached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curve: Option<Curve>,
}

impl EvidenceEnvelope {
    /// Create an envelope with every provenance field unknown.
    pub fn new(measurement_id: impl Into<String>) -> Self {
        Self {
            version: default_evidence_version(),
            measurement_id: measurement_id.into(),
            source_id: None,
            seat_id: None,
            capture: CaptureKind::Unknown,
            calibration: CalibrationStatus::Unknown,
            calibration_id: None,
            reference_identity: None,
            time_origin_s: None,
            common_reference_scope: CommonReferenceScope::Unknown,
            bands: Vec::new(),
            curve: None,
        }
    }

    /// Wrap a legacy curve, keeping its data and unknown provenance.
    pub fn legacy_wrapping(measurement_id: impl Into<String>, curve: Curve) -> Self {
        let mut envelope = Self::new(measurement_id);
        envelope.curve = Some(curve);
        envelope
    }

    /// Run the current aggregate quality assessment on the wrapped curve.
    ///
    /// The classification is owned by `measurement_quality`; this
    /// envelope only supplies the input unchanged.
    pub fn legacy_quality_report(&self) -> Option<MeasurementQualityReport> {
        self.curve.as_ref().map(assess_measurement_quality)
    }

    /// Validate IDs, bands, and scalar provenance fields.
    ///
    /// # Errors
    /// Returns [`AutoeqError::InvalidMeasurement`] for an empty
    /// measurement ID, a non-finite time origin, any invalid band, or
    /// duplicated band IDs.
    pub fn validate(&self, context: &str) -> Result<()> {
        if self.measurement_id.is_empty() {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!("{context} measurement ID must not be empty"),
            });
        }
        if let Some(origin) = self.time_origin_s
            && !origin.is_finite()
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!("{context} time origin must be finite, got {origin}"),
            });
        }
        for band in &self.bands {
            band.validate(context)?;
        }
        let mut ids: Vec<&str> = self.bands.iter().map(|band| band.id.as_str()).collect();
        ids.sort_unstable();
        if ids.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!("{context} band IDs must be unique"),
            });
        }
        Ok(())
    }

    /// Evidence-completeness gate, not an acoustic quality judgment.
    ///
    /// True only when capture and calibration are stated (relative-only
    /// calibration counts as stated) and every band carries at least
    /// one known uncertainty quantity. Missing metadata stays unknown
    /// and therefore never reads as good.
    pub fn is_known_good(&self) -> bool {
        self.capture != CaptureKind::Unknown
            && self.calibration != CalibrationStatus::Unknown
            && !self.bands.is_empty()
            && self.bands.iter().all(EvidenceBand::is_characterized)
    }
}

fn combine_band_spread(
    bands: &[&EvidenceBand],
) -> Result<(Option<Uncertainty>, Option<Uncertainty>)> {
    let spreads: Vec<Uncertainty> = bands.iter().filter_map(|band| band.spread).collect();
    if spreads.len() != bands.len() {
        // One uncharacterized repeat leaves the combined value unknown.
        return Ok((None, None));
    }
    if spreads
        .iter()
        .any(|spread| spread.kind != UncertaintyKind::RmsEstimate)
    {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "band '{}' repeat spread is not an RMS estimate; bounds and intervals have no repeat combiner",
                bands[0].id
            ),
        });
    }
    let biases: Vec<Option<f64>> = bands
        .iter()
        .map(|band| band.common_bias.map(|bias| bias.magnitude_db))
        .collect();
    let common = match biases.first().copied().flatten() {
        Some(first) => {
            if biases.iter().any(|bias| *bias != Some(first)) {
                return Err(AutoeqError::InvalidMeasurement {
                    message: format!(
                        "band '{}' repeats disagree on their common bias; they cannot share one calibration",
                        bands[0].id
                    ),
                });
            }
            first
        }
        None => 0.0,
    };
    let independent_variance: f64 = spreads
        .iter()
        .map(|spread| (spread.magnitude_db.powi(2) - common.powi(2)).max(0.0))
        .sum::<f64>()
        / spreads.len() as f64;
    let combined = (common.powi(2) + independent_variance / spreads.len() as f64).sqrt();
    Ok((
        Some(Uncertainty {
            kind: UncertaintyKind::RmsEstimate,
            magnitude_db: combined,
        }),
        (common > 0.0).then_some(Uncertainty {
            kind: UncertaintyKind::RmsEstimate,
            magnitude_db: common,
        }),
    ))
}

/// Combine repeated sweeps of one measurement into a single envelope.
///
/// Repeats must agree on every stated source/seat/capture/calibration
/// identity and share one curve grid. The combined magnitude is the
/// power-average of the repeats. Band spread combines only RMS
/// estimates: the declared common bias (same calibration) is preserved
/// whole, while the independent remainder shrinks with the repeat
/// count, so another sweep on the same microphone resolves only the
/// independent part. Phase survives only when every repeat shares the
/// same timing reference identity and time origin; timing uncertainty
/// likewise stays whole under a shared reference and shrinks as
/// `1/sqrt(N)` only across independent references.
///
/// # Errors
/// Returns [`AutoeqError::InvalidMeasurement`] for fewer than two
/// repeats, disagreeing stated identities or grids, non-RMS spread
/// kinds, or mismatched common-bias declarations.
pub fn combine_repeats(
    repeats: &[EvidenceEnvelope],
    measurement_id: impl Into<String>,
) -> Result<EvidenceEnvelope> {
    let context = "repeat combiner";
    if repeats.len() < 2 {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!("{context} requires at least two repeated sweeps"),
        });
    }
    for repeat in repeats {
        repeat.validate(context)?;
    }
    let first = &repeats[0];
    let check_identity = |name: &str, values: Vec<Option<&str>>| -> Result<Option<String>> {
        let stated: Vec<&str> = values.into_iter().flatten().collect();
        if stated.windows(2).any(|pair| pair[0] != pair[1]) {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!("{context} repeats disagree on {name} identity"),
            });
        }
        Ok(stated.first().map(|value| value.to_string()))
    };
    let source_id = check_identity(
        "source",
        repeats.iter().map(|r| r.source_id.as_deref()).collect(),
    )?;
    let seat_id = check_identity(
        "seat",
        repeats.iter().map(|r| r.seat_id.as_deref()).collect(),
    )?;
    let calibration_id = check_identity(
        "calibration",
        repeats
            .iter()
            .map(|r| r.calibration_id.as_deref())
            .collect(),
    )?;
    let reference_identity = check_identity(
        "timing reference",
        repeats
            .iter()
            .map(|r| r.reference_identity.as_deref())
            .collect(),
    )?;
    if repeats.iter().any(|r| r.capture != first.capture)
        || repeats.iter().any(|r| r.calibration != first.calibration)
    {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!("{context} repeats disagree on capture kind or calibration status"),
        });
    }
    // Timing is shared only when every repeat states the same reference
    // identity and time origin; an unstated reference is unknown, not shared.
    let shared_timing = first.reference_identity.is_some()
        && repeats.iter().all(|r| {
            r.reference_identity == first.reference_identity
                && r.time_origin_s == first.time_origin_s
        });
    let curves: Vec<&Curve> = repeats.iter().filter_map(|r| r.curve.as_ref()).collect();
    let combined_curve = if curves.len() == repeats.len() {
        let grid = &curves[0].freq;
        if curves
            .iter()
            .any(|curve| curve.freq.len() != grid.len() || curve.freq != *grid)
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!("{context} repeats do not share one frequency grid"),
            });
        }
        let n = curves.len() as f64;
        let spl: Vec<f64> = (0..grid.len())
            .map(|i| {
                let power: f64 = curves
                    .iter()
                    .map(|curve| 10f64.powf(curve.spl[i] / 10.0))
                    .sum::<f64>()
                    / n;
                10.0 * power.log10()
            })
            .collect();
        let phase = if shared_timing && curves.iter().all(|curve| curve.phase.is_some()) {
            Some(ndarray::Array1::from_vec(
                (0..grid.len())
                    .map(|i| {
                        let (sin, cos) = curves.iter().fold((0.0, 0.0), |(s, c), curve| {
                            let radians = curve.phase.as_ref().expect("checked")[i].to_radians();
                            (s + radians.sin(), c + radians.cos())
                        });
                        (sin / n).atan2(cos / n).to_degrees()
                    })
                    .collect(),
            ))
        } else {
            None
        };
        Some(Curve {
            freq: grid.clone(),
            spl: ndarray::Array1::from_vec(spl),
            phase,
            ..Default::default()
        })
    } else if curves.is_empty() {
        None
    } else {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!("{context} repeats must either all carry curves or none"),
        });
    };
    let mut bands = Vec::with_capacity(first.bands.len());
    for band in &first.bands {
        let matching: Vec<&EvidenceBand> = repeats
            .iter()
            .map(|repeat| {
                repeat
                    .bands
                    .iter()
                    .find(|other| other.id == band.id)
                    .ok_or_else(|| AutoeqError::InvalidMeasurement {
                        message: format!("{context} repeat is missing band '{}'", band.id),
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        if matching
            .iter()
            .any(|other| other.low_hz != band.low_hz || other.high_hz != band.high_hz)
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!("{context} repeats disagree on band '{}' bounds", band.id),
            });
        }
        let (spread, common_bias) = combine_band_spread(&matching)?;
        let n = matching.len() as f64;
        let snr_db = matching
            .iter()
            .map(|other| other.snr_db)
            .collect::<Option<Vec<_>>>()
            .map(|values| values.iter().sum::<f64>() / n + 10.0 * n.log10());
        let coherence = matching
            .iter()
            .map(|other| other.coherence)
            .collect::<Option<Vec<_>>>()
            .map(|values| values.into_iter().fold(1.0, f64::min));
        let timing_uncertainty_s = matching
            .iter()
            .map(|other| other.timing_uncertainty_s)
            .collect::<Option<Vec<_>>>()
            .map(|values| {
                if shared_timing {
                    values.into_iter().fold(0.0, f64::max)
                } else {
                    values.iter().map(|v| v * v).sum::<f64>().sqrt() / n
                }
            });
        bands.push(EvidenceBand {
            id: band.id.clone(),
            low_hz: band.low_hz,
            high_hz: band.high_hz,
            snr_db,
            coherence,
            spread,
            common_bias,
            timing_uncertainty_s,
            reasons: vec![format!("combined {} repeats", repeats.len())],
            references: repeats
                .iter()
                .map(|repeat| repeat.measurement_id.clone())
                .collect(),
        });
    }
    let combined = EvidenceEnvelope {
        version: default_evidence_version(),
        measurement_id: measurement_id.into(),
        source_id,
        seat_id,
        capture: first.capture,
        calibration: first.calibration,
        calibration_id,
        reference_identity,
        time_origin_s: shared_timing.then_some(first.time_origin_s).flatten(),
        common_reference_scope: if shared_timing {
            CommonReferenceScope::Shared
        } else {
            first.common_reference_scope
        },
        bands,
        curve: combined_curve,
    };
    combined.validate(context)?;
    Ok(combined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measurement_quality::MeasurementQuality;
    use ndarray::Array1;

    fn legacy_curve() -> Curve {
        Curve {
            freq: Array1::from_vec(vec![20.0, 100.0, 1000.0]),
            spl: Array1::from_vec(vec![80.0, 81.0, 79.0]),
            phase: Some(Array1::from_vec(vec![0.0, -5.0, -20.0])),
            coherence: Some(Array1::from_vec(vec![0.95, 0.98, 0.94])),
            noise_floor_db: Some(Array1::from_vec(vec![40.0, 42.0, 41.0])),
            ..Default::default()
        }
    }

    fn characterized_band(id: &str) -> EvidenceBand {
        EvidenceBand {
            id: id.to_string(),
            low_hz: 20.0,
            high_hz: 20_000.0,
            snr_db: Some(30.0),
            coherence: Some(0.95),
            spread: Some(Uncertainty {
                kind: UncertaintyKind::RmsEstimate,
                magnitude_db: 0.5,
            }),
            common_bias: None,
            timing_uncertainty_s: Some(0.000_5),
            reasons: vec!["fixture".to_string()],
            references: vec!["capture-1".to_string()],
        }
    }

    #[test]
    fn core_evidence_unknown_is_not_good() {
        let mut envelope = EvidenceEnvelope::new("meas-1");
        envelope.bands.push(EvidenceBand {
            id: "band-1".to_string(),
            low_hz: 20.0,
            high_hz: 20_000.0,
            snr_db: None,
            coherence: None,
            spread: None,
            common_bias: None,
            timing_uncertainty_s: None,
            reasons: Vec::new(),
            references: Vec::new(),
        });
        envelope.validate("unknown evidence").unwrap();

        assert_eq!(envelope.capture, CaptureKind::Unknown);
        assert_eq!(envelope.calibration, CalibrationStatus::Unknown);
        assert!(!envelope.bands[0].is_characterized());
        assert!(!envelope.is_known_good());

        // Unknown survives a serde round trip instead of defaulting to good.
        let round_tripped: EvidenceEnvelope =
            serde_json::from_str(&serde_json::to_string(&envelope).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(&round_tripped).unwrap(),
            serde_json::to_value(&envelope).unwrap()
        );
        assert!(!round_tripped.is_known_good());

        // Positive control: fully stated evidence reads as known good.
        let mut stated = EvidenceEnvelope::new("meas-2");
        stated.capture = CaptureKind::StationaryIr;
        stated.calibration = CalibrationStatus::Calibrated;
        stated.bands.push(characterized_band("band-1"));
        stated.validate("stated evidence").unwrap();
        assert!(stated.is_known_good());
    }

    #[test]
    fn core_evidence_rejects_invalid_bands() {
        let valid = characterized_band("band-1");
        valid.validate("valid band").unwrap();

        let mut zero = characterized_band("band-1");
        zero.low_hz = 0.0;
        assert!(zero.validate("zero bound").is_err());

        let mut reversed = characterized_band("band-1");
        reversed.low_hz = 1000.0;
        reversed.high_hz = 100.0;
        assert!(reversed.validate("reversed bounds").is_err());

        for bounds in [
            (f64::NAN, 1000.0),
            (20.0, f64::NAN),
            (20.0, f64::INFINITY),
            (f64::NEG_INFINITY, 1000.0),
        ] {
            let mut nonfinite = characterized_band("band-1");
            nonfinite.low_hz = bounds.0;
            nonfinite.high_hz = bounds.1;
            assert!(
                nonfinite.validate("nonfinite bounds").is_err(),
                "accepted bounds {bounds:?}"
            );
        }

        for coherence in [f64::NAN, -0.1, 1.5, f64::INFINITY] {
            let mut invalid = characterized_band("band-1");
            invalid.coherence = Some(coherence);
            assert!(
                invalid.validate("invalid coherence").is_err(),
                "accepted coherence {coherence}"
            );
        }

        let mut negative_spread = characterized_band("band-1");
        negative_spread.spread = Some(Uncertainty {
            kind: UncertaintyKind::Bound,
            magnitude_db: -0.5,
        });
        assert!(negative_spread.validate("negative spread").is_err());

        let mut negative_timing = characterized_band("band-1");
        negative_timing.timing_uncertainty_s = Some(-1e-6);
        assert!(negative_timing.validate("negative timing").is_err());

        let mut empty_id = characterized_band("band-1");
        empty_id.id.clear();
        assert!(empty_id.validate("empty ID").is_err());

        // Duplicate IDs are rejected at the envelope level.
        let mut envelope = EvidenceEnvelope::new("meas-dup");
        envelope.bands.push(characterized_band("same"));
        envelope.bands.push(characterized_band("same"));
        assert!(envelope.validate("duplicate IDs").is_err());

        // Negative finite SNR is evidence, not malformed input.
        let mut low_snr = characterized_band("band-1");
        low_snr.snr_db = Some(-6.0);
        low_snr.validate("negative SNR").unwrap();
        let mut envelope = EvidenceEnvelope::new("meas-snr");
        envelope.capture = CaptureKind::SpatialMagnitude;
        envelope.calibration = CalibrationStatus::Relative;
        envelope.bands.push(low_snr);
        envelope.validate("negative SNR envelope").unwrap();
        let round_tripped: EvidenceEnvelope =
            serde_json::from_str(&serde_json::to_string(&envelope).unwrap()).unwrap();
        assert_eq!(round_tripped.bands[0].snr_db, Some(-6.0));
    }

    #[test]
    fn core_evidence_legacy_curve_unchanged() {
        let curve = legacy_curve();
        let expected_hash = curve.content_hash().unwrap();
        let expected_report = assess_measurement_quality(&curve);

        let envelope = EvidenceEnvelope::legacy_wrapping("legacy-1", curve);
        let wrapped = envelope.curve.as_ref().expect("wrapped curve");
        assert_eq!(wrapped.content_hash().unwrap(), expected_hash);
        assert_eq!(wrapped.freq.to_vec(), vec![20.0, 100.0, 1000.0]);
        assert_eq!(wrapped.spl.to_vec(), vec![80.0, 81.0, 79.0]);

        // The current aggregate classification is unchanged by the wrapper.
        let report = envelope.legacy_quality_report().expect("quality report");
        assert_eq!(report, expected_report);
        assert_eq!(report.quality, MeasurementQuality::Good);

        // Legacy construction keeps provenance unknown.
        assert_eq!(envelope.capture, CaptureKind::Unknown);
        assert_eq!(envelope.calibration, CalibrationStatus::Unknown);
        assert!(!envelope.is_known_good());
    }

    fn repeat(id: &str, spl_offset: f64, spread: f64, common: Option<f64>) -> EvidenceEnvelope {
        let mut envelope = EvidenceEnvelope::new(id);
        envelope.capture = CaptureKind::StationaryIr;
        envelope.calibration = CalibrationStatus::Calibrated;
        envelope.calibration_id = Some("mic-a".into());
        envelope.reference_identity = Some("loopback".into());
        envelope.time_origin_s = Some(0.0);
        let mut curve = legacy_curve();
        curve.spl.mapv_inplace(|v| v + spl_offset);
        envelope.curve = Some(curve);
        let mut band = characterized_band("band-1");
        band.spread = Some(Uncertainty {
            kind: UncertaintyKind::RmsEstimate,
            magnitude_db: spread,
        });
        band.common_bias = common.map(|magnitude_db| Uncertainty {
            kind: UncertaintyKind::RmsEstimate,
            magnitude_db,
        });
        envelope.bands.push(band);
        envelope
    }

    #[test]
    fn combine_repeats_shrinks_only_the_independent_uncertainty() {
        // Four repeats, total RMS spread 1.0 dB of which 0.6 dB is common
        // calibration bias: combined = sqrt(0.6^2 + (1 - 0.36)/4) = 0.721.
        let repeats: Vec<_> = (0..4)
            .map(|i| repeat(&format!("r{i}"), 0.1 * f64::from(i), 1.0, Some(0.6)))
            .collect();
        let combined = combine_repeats(&repeats, "combined").unwrap();
        let band = &combined.bands[0];
        let spread = band.spread.expect("combined spread");
        assert!(
            (spread.magnitude_db - 0.52f64.sqrt()).abs() < 1e-12,
            "{spread:?}"
        );
        assert_eq!(
            band.common_bias.map(|bias| bias.magnitude_db),
            Some(0.6),
            "common bias must survive averaging whole"
        );
        assert_eq!(combined.calibration_id.as_deref(), Some("mic-a"));
        // Shared timing reference: phase and timing uncertainty stay whole.
        assert!(combined.curve.as_ref().unwrap().phase.is_some());
        assert_eq!(band.timing_uncertainty_s, Some(0.000_5));

        // Pure common bias does not shrink at all.
        let common_only: Vec<_> = (0..4)
            .map(|i| repeat(&format!("c{i}"), 0.0, 0.6, Some(0.6)))
            .collect();
        let combined = combine_repeats(&common_only, "combined").unwrap();
        assert!((combined.bands[0].spread.unwrap().magnitude_db - 0.6).abs() < 1e-12);
    }

    #[test]
    fn combine_repeats_refuses_mismatched_identity_and_non_rms_spreads() {
        let mut other_mic = repeat("other", 0.0, 1.0, Some(0.6));
        other_mic.calibration_id = Some("mic-b".into());
        let repeats = vec![repeat("a", 0.0, 1.0, Some(0.6)), other_mic];
        assert!(combine_repeats(&repeats, "x").is_err());

        let mut bound = repeat("bound", 0.0, 1.0, None);
        bound.bands[0].spread = Some(Uncertainty {
            kind: UncertaintyKind::Bound,
            magnitude_db: 1.0,
        });
        let repeats = vec![repeat("a", 0.0, 1.0, None), bound];
        assert!(combine_repeats(&repeats, "x").is_err());

        // Different timing references: phase cannot survive combining.
        let mut independent = repeat("ind", 0.0, 1.0, Some(0.6));
        independent.reference_identity = Some("other-loopback".into());
        let repeats = vec![repeat("a", 0.0, 1.0, Some(0.6)), independent];
        assert!(
            combine_repeats(&repeats, "x").is_err(),
            "disagreeing stated timing identities must be refused"
        );
        let mut unknown_ref = repeat("unk", 0.0, 1.0, Some(0.6));
        unknown_ref.reference_identity = None;
        let repeats = vec![repeat("a", 0.0, 1.0, Some(0.6)), unknown_ref];
        let combined = combine_repeats(&repeats, "x").unwrap();
        assert!(
            combined.curve.as_ref().unwrap().phase.is_none(),
            "phase must not survive without a shared timing reference"
        );
    }
}
