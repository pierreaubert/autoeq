//! Named physical components of an objective evaluation.
//!
//! The scalar fitness mixes unlike quantities by loss type (a blended
//! ERB/band RMS for flat losses, `100 - score + flat/3` for speaker
//! score, `1000 - score + 20 * flat` for headphone score), so a fixed
//! delta in scalar units means different physical things per objective.
//! These types carry the separate, named quantities — full-grid dB
//! residual before any deadband, worst band/seat, feasibility, and the
//! scalar fitness breakdown — so stopping and reporting can compare a
//! common physical quantity instead of raw scalar deltas. Nothing here
//! changes any loss value: `scalar_fitness` is exactly what the scalar
//! entry points return.

use ndarray::Array1;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Identity of the weighting scheme behind every physical residual here:
/// ERB-rate cell widths on the evaluated grid slice, RMS-integrated.
pub const RESIDUAL_WEIGHTING_IDENTITY: &str = "erb_rate_cell_rms_v1";

fn default_weighting_identity() -> String {
    RESIDUAL_WEIGHTING_IDENTITY.to_string()
}

/// SHA-256 of target SPL samples (little-endian f64) on their frequency
/// grid, so two residuals against different targets are never equated.
pub fn target_samples_sha256(target: &Array1<f64>) -> String {
    let mut hasher = Sha256::new();
    hasher.update((target.len() as u64).to_le_bytes());
    for value in target.iter() {
        hasher.update(value.to_le_bytes());
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// One objective evaluation with its physical components.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObjectiveEvaluation {
    /// Penalised scalar fitness, identical to the scalar entry points.
    pub scalar_fitness: f64,
    /// Physical dB residual of the (first/only) objective, when the loss
    /// has a single deviation curve. `None` for driver/array objectives.
    pub physical: Option<PhysicalResidual>,
    /// Per-objective physical residuals for multi-objective data, in
    /// objective order. Empty for single-curve data.
    pub seats: Vec<SeatResidual>,
    /// Index of the seat with the worst physical RMS (first on ties).
    pub worst_seat_index: Option<usize>,
    /// Feasibility as assessed by the penalty terms.
    pub feasibility: FeasibilityAssessment,
    /// Named summands behind `scalar_fitness`.
    pub components: ObjectiveComponents,
}

/// ERB-rate-weighted physical residual over the objective active band.
///
/// Computed from the pre-deadband error on the band-sliced grid; ERB cell
/// widths are recomputed on that slice, so edge cells differ from the
/// full-grid acceptance metric. `band_hz` and
/// `auditory_frequency_measure` record exactly what was integrated so
/// the number is never silently equated with a differently-banded one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PhysicalResidual {
    /// Versioned auditory frequency measure identifier.
    pub auditory_frequency_measure: String,
    /// Integration band in Hz: objective active band intersected with
    /// the frequency grid support.
    pub band_hz: [f64; 2],
    /// ERB-rate-weighted RMS residual in dB.
    pub target_weighted_rms_db: f64,
    /// ERB-rate-weighted 95th percentile absolute residual in dB.
    pub p95_abs_residual_db: f64,
    /// Worst absolute residual bin in dB (not measure-integrated).
    pub worst_abs_residual_db: f64,
    /// ERB-rate-weighted RMS per fixed band (bass 20-200 Hz,
    /// mid 200-4000 Hz, treble 4000-20000 Hz), intersected with the
    /// integration band; `None` where a band has no support.
    pub band_rms_db: BandRms,
    /// The band with the largest RMS, when any band has support.
    pub worst_band: Option<BandResidual>,
    /// Digest of the target samples this residual was measured against;
    /// `None` when the caller did not supply the target identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_samples_sha256: Option<String>,
    /// Weighting scheme identity (see [`RESIDUAL_WEIGHTING_IDENTITY`]).
    #[serde(default = "default_weighting_identity")]
    pub weighting: String,
}

/// Per-band ERB-rate-weighted RMS residuals in dB.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BandRms {
    pub bass: Option<f64>,
    pub mid: Option<f64>,
    pub treble: Option<f64>,
}

/// Which fixed band carries the worst residual.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BandResidual {
    Bass,
    Mid,
    Treble,
}

/// Physical residual of one objective (seat) in a multi-objective set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SeatResidual {
    /// Index into the multi-objective objectives vector. Objective data
    /// carries no seat labels; callers map indices to seats.
    pub objective_index: usize,
    pub physical: PhysicalResidual,
}

/// Named summands behind the scalar fitness.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct ObjectiveComponents {
    /// Base loss before constraint penalties (scalarised across seats).
    pub base_loss: f64,
    /// TV² smoothness regularizer contribution (prepared flat path).
    pub smoothness_penalty: f64,
    /// Narrow-null boost penalty contribution (prepared flat path).
    pub null_boost_penalty: f64,
    /// EPA spectral-flatness regression contribution.
    pub epa_regression: f64,
    /// Preference score for score objectives, when assessed.
    pub preference_score: Option<f64>,
    /// Constraint penalty breakdown.
    pub penalty: PenaltyBreakdown,
}

/// Constraint penalty terms in application order.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct PenaltyBreakdown {
    pub ceiling: f64,
    pub spacing: f64,
    pub min_gain: f64,
    pub q_rail: f64,
}

impl PenaltyBreakdown {
    pub(crate) fn total(&self) -> f64 {
        self.ceiling + self.spacing + self.min_gain + self.q_rail
    }
}

/// Feasibility as assessed by the penalty terms of one evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FeasibilityAssessment {
    /// Finite scalar and every penalty term is zero.
    Feasible,
    /// Finite scalar with at least one positive penalty term.
    Penalized,
    /// No finite candidate (guard refusal or non-finite objective).
    Invalid,
    /// All penalty weights are zero (native-constraint backends enforce
    /// constraints elsewhere), so feasibility was not assessed here.
    NotAssessed,
}

const BANDS_HZ: [(f64, f64); 3] = [(20.0, 200.0), (200.0, 4000.0), (4000.0, 20000.0)];

/// Physical residual of a pre-deadband `error` curve over the objective
/// active band `[min_freq, max_freq]` intersected with the grid support.
///
/// Returns `None` when the band has fewer than two supported bins or the
/// ERB integration is undefined for the slice.
pub fn physical_residual(
    freqs: &Array1<f64>,
    error: &Array1<f64>,
    min_freq: f64,
    max_freq: f64,
) -> Option<PhysicalResidual> {
    physical_residual_with_target(freqs, error, min_freq, max_freq, None)
}

/// [`physical_residual`] with the target identity recorded on the result.
pub fn physical_residual_with_target(
    freqs: &Array1<f64>,
    error: &Array1<f64>,
    min_freq: f64,
    max_freq: f64,
    target: Option<&Array1<f64>>,
) -> Option<PhysicalResidual> {
    if freqs.len() != error.len() || freqs.len() < 2 {
        return None;
    }
    let lo = min_freq.max(freqs[0]);
    let hi = max_freq.min(freqs[freqs.len() - 1]);
    if lo >= hi {
        return None;
    }
    let slice = |band_lo: f64, band_hi: f64| -> Option<(Array1<f64>, Vec<f64>)> {
        let indices: Vec<usize> = (0..freqs.len())
            .filter(|&i| freqs[i] >= band_lo && freqs[i] <= band_hi)
            .collect();
        if indices.len() < 2 {
            return None;
        }
        Some((
            Array1::from_iter(indices.iter().map(|&i| freqs[i])),
            indices.iter().map(|&i| error[i]).collect(),
        ))
    };
    let (band_freqs, band_error) = slice(lo, hi)?;
    let rms = autoeq_core::erb_rate_weighted_rms(&band_freqs, &band_error)?;
    let absolute: Vec<f64> = band_error.iter().map(|value| value.abs()).collect();
    let p95 = autoeq_core::erb_rate_weighted_percentile(&band_freqs, &absolute, 0.95)?;
    let worst = absolute.iter().copied().fold(0.0_f64, f64::max);
    let band_values: [Option<f64>; 3] = std::array::from_fn(|band| {
        let (band_lo, band_hi) = BANDS_HZ[band];
        let (freqs_b, error_b) = slice(lo.max(band_lo), hi.min(band_hi))?;
        autoeq_core::erb_rate_weighted_rms(&freqs_b, &error_b)
    });
    let worst_band = band_values
        .iter()
        .enumerate()
        .filter_map(|(index, value)| value.map(|value| (index, value)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(index, _)| match index {
            0 => BandResidual::Bass,
            1 => BandResidual::Mid,
            _ => BandResidual::Treble,
        });
    Some(PhysicalResidual {
        auditory_frequency_measure: autoeq_core::AUDITORY_FREQUENCY_MEASURE_VERSION.to_string(),
        band_hz: [lo, hi],
        target_weighted_rms_db: rms,
        p95_abs_residual_db: p95,
        worst_abs_residual_db: worst,
        band_rms_db: BandRms {
            bass: band_values[0],
            mid: band_values[1],
            treble: band_values[2],
        },
        worst_band,
        target_samples_sha256: target.map(target_samples_sha256),
        weighting: default_weighting_identity(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_records_target_and_weighting_identity() {
        let freqs = Array1::from_vec(vec![100.0, 200.0, 400.0, 800.0]);
        let error = Array1::from_elem(4, 1.0);
        let flat = Array1::from_elem(4, 80.0);
        let tilted = Array1::from_vec(vec![83.0, 81.0, 79.0, 77.0]);
        let a = physical_residual_with_target(&freqs, &error, 20.0, 20000.0, Some(&flat))
            .expect("supported");
        let b = physical_residual_with_target(&freqs, &error, 20.0, 20000.0, Some(&tilted))
            .expect("supported");
        // Same error curve, same physical numbers, different targets: the
        // recorded identity is the only thing that keeps them apart.
        assert_eq!(a.target_weighted_rms_db, b.target_weighted_rms_db);
        assert_ne!(a.target_samples_sha256, b.target_samples_sha256);
        assert_eq!(
            a.target_samples_sha256.as_deref(),
            Some(target_samples_sha256(&flat).as_str())
        );
        assert_eq!(a.weighting, RESIDUAL_WEIGHTING_IDENTITY);
        let anonymous = physical_residual(&freqs, &error, 20.0, 20000.0).expect("supported");
        assert_eq!(anonymous.target_samples_sha256, None);
        // Legacy payloads without the new fields still deserialize.
        let mut value = serde_json::to_value(&a).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .remove("target_samples_sha256");
        value.as_object_mut().unwrap().remove("weighting");
        let legacy: PhysicalResidual = serde_json::from_value(value).unwrap();
        assert_eq!(legacy.weighting, RESIDUAL_WEIGHTING_IDENTITY);
        assert_eq!(legacy.target_samples_sha256, None);
    }

    #[test]
    fn constant_residual_reports_constant_physical_quantities() {
        let freqs = Array1::from_vec(vec![100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0]);
        let error = Array1::from_elem(6, 3.5);
        let physical = physical_residual(&freqs, &error, 20.0, 20000.0).expect("supported band");
        assert!((physical.target_weighted_rms_db - 3.5).abs() < 1e-12);
        assert!((physical.p95_abs_residual_db - 3.5).abs() < 1e-12);
        assert!((physical.worst_abs_residual_db - 3.5).abs() < 1e-12);
        assert_eq!(physical.band_hz, [100.0, 3200.0]);
    }

    #[test]
    fn localized_bass_defect_names_worst_band() {
        let freqs = Array1::from_vec(vec![50.0, 100.0, 150.0, 500.0, 1000.0, 8000.0]);
        let error = Array1::from_vec(vec![12.0, 12.0, 12.0, 0.0, 0.0, 0.0]);
        let physical = physical_residual(&freqs, &error, 20.0, 20000.0).expect("supported band");
        assert_eq!(physical.worst_band, Some(BandResidual::Bass));
        assert!((physical.band_rms_db.bass.unwrap() - 12.0).abs() < 1e-9);
        assert!(physical.target_weighted_rms_db < 12.0);
        assert!((physical.worst_abs_residual_db - 12.0).abs() < 1e-12);
    }

    #[test]
    fn unsupported_band_is_none() {
        let freqs = Array1::from_vec(vec![100.0, 200.0]);
        let error = Array1::from_vec(vec![1.0, 1.0]);
        assert!(physical_residual(&freqs, &error, 500.0, 1000.0).is_none());
    }
}
