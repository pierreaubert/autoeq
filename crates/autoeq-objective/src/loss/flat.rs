//! Flat loss via ERB + band-weighted perceptual error.
//!
//! Previously this module implemented a 2-band RMS split at 3 kHz.
//! It now delegates to [`combined_weighted_loss`] for better perceptual
//! relevance. See `loss/enhanced_weights.rs` for the underlying math.

use super::enhanced_weights::{FrequencyBandWeights, PreparedWeightedLoss, combined_weighted_loss};
use ndarray::Array1;
use std::sync::Arc;

/// Default blend for `flat_loss`: 70% ERB-weighted, 30% band-weighted.
///
/// ERB (Equivalent Rectangular Bandwidth) models cochlear filter bandwidth
/// and is the standard perceptual frequency scale. The 30% band component
/// adds the bass/mid/treble bias defined by `FrequencyBandWeights::default`.
const DEFAULT_FLAT_ERB_WEIGHT: f64 = 0.7;
const DEFAULT_FLAT_BAND_WEIGHT: f64 = 0.3;

/// Fixed-grid flat-loss kernel for allocation-free candidate evaluation.
#[derive(Debug, Clone)]
pub struct PreparedFlatLoss {
    weighted: PreparedWeightedLoss,
    null_suppression: Option<Arc<Array1<f64>>>,
    hf_weights: Option<Arc<Vec<f64>>>,
}

fn hf_taper_weight(freq: f64, taper_start_hz: f64, taper_end_hz: f64) -> f64 {
    const MIN_HF_WEIGHT: f64 = 0.05;
    if !freq.is_finite()
        || !taper_start_hz.is_finite()
        || !taper_end_hz.is_finite()
        || taper_start_hz <= 0.0
        || taper_end_hz <= taper_start_hz
    {
        return 1.0;
    }
    if freq <= taper_start_hz {
        1.0
    } else if freq >= taper_end_hz {
        MIN_HF_WEIGHT
    } else {
        let t = (freq.ln() - taper_start_hz.ln()) / (taper_end_hz.ln() - taper_start_hz.ln());
        (0.5 * (1.0 + (std::f64::consts::PI * t).cos())).clamp(MIN_HF_WEIGHT, 1.0)
    }
}

impl PreparedFlatLoss {
    /// Precompute the active range and all perceptual integration weights.
    pub fn new(freqs: &Array1<f64>, min_freq: f64, max_freq: f64) -> Self {
        Self {
            weighted: PreparedWeightedLoss::new(
                freqs,
                min_freq,
                max_freq,
                FrequencyBandWeights::default(),
            ),
            null_suppression: None,
            hf_weights: None,
        }
    }

    /// Precompute the active range with a raised-cosine HF weight taper
    /// over `[taper_start_hz, taper_end_hz]` clamped to `[0.05, 1.0]`.
    pub fn new_with_hf_taper(
        freqs: &Array1<f64>,
        min_freq: f64,
        max_freq: f64,
        taper_start_hz: f64,
        taper_end_hz: f64,
    ) -> Self {
        let weighted = PreparedWeightedLoss::new(
            freqs,
            min_freq,
            max_freq,
            FrequencyBandWeights::default(),
        );
        let hf_weights = weighted
            .indices()
            .iter()
            .map(|&index| hf_taper_weight(freqs[index], taper_start_hz, taper_end_hz))
            .collect();
        Self {
            weighted,
            null_suppression: None,
            hf_weights: Some(Arc::new(hf_weights)),
        }
    }

    /// Prepare the RoomEQ flat objective with a dip-only narrow-null mask.
    /// The optional mask is kept outside the public allocating `flat_loss`
    /// helper so speaker/headphone callers retain their historical behavior.
    pub fn new_with_null_suppression(
        freqs: &Array1<f64>,
        min_freq: f64,
        max_freq: f64,
        null_suppression: Arc<Array1<f64>>,
    ) -> Self {
        Self {
            weighted: PreparedWeightedLoss::new(
                freqs,
                min_freq,
                max_freq,
                FrequencyBandWeights::default(),
            ),
            null_suppression: Some(null_suppression),
            hf_weights: None,
        }
    }

    /// Evaluate a full-grid residual without allocating.
    pub fn evaluate(&self, error: &Array1<f64>) -> f64 {
        match (self.null_suppression.as_deref(), self.hf_weights.as_deref()) {
            (Some(mask), None) => self.weighted.evaluate_with_dip_suppression(
                error,
                DEFAULT_FLAT_ERB_WEIGHT,
                DEFAULT_FLAT_BAND_WEIGHT,
                mask.as_slice().unwrap_or(&[]),
            ),
            (None, Some(hf_weights)) => self.weighted.evaluate_weighted(
                error,
                DEFAULT_FLAT_ERB_WEIGHT,
                DEFAULT_FLAT_BAND_WEIGHT,
                |active_index, _| hf_weights[active_index],
            ),
            (Some(mask), Some(hf_weights)) => {
                let Some(mask_slice) = mask.as_slice() else {
                    return f64::INFINITY;
                };
                if mask_slice.len() != error.len() {
                    return f64::INFINITY;
                }
                let indices = self.weighted.indices();
                self.weighted.evaluate_weighted(
                    error,
                    DEFAULT_FLAT_ERB_WEIGHT,
                    DEFAULT_FLAT_BAND_WEIGHT,
                    |active_index, value| {
                        let dip = if value < 0.0 {
                            mask_slice[indices[active_index]].clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        dip * hf_weights[active_index]
                    },
                )
            }
            (None, None) => {
                self.weighted
                    .evaluate(error, DEFAULT_FLAT_ERB_WEIGHT, DEFAULT_FLAT_BAND_WEIGHT)
            }
        }
    }

    /// Score actual positive correction, independently of target residuals.
    pub(crate) fn evaluate_null_boost(&self, correction: &Array1<f64>) -> f64 {
        self.null_suppression.as_deref().map_or(0.0, |mask| {
            self.weighted.evaluate_null_boost(
                correction,
                DEFAULT_FLAT_ERB_WEIGHT,
                DEFAULT_FLAT_BAND_WEIGHT,
                mask.as_slice().unwrap_or(&[]),
            )
        })
    }
}

/// Compute the flat loss as an ERB + band weighted combination of `error`
/// values inside `[min_freq, max_freq]`.
///
/// Values at frequencies outside the range are excluded before the loss
/// is computed. Returns `f64::INFINITY` if no points remain in range.
///
/// # Arguments
/// * `freqs` - Frequency points in Hz
/// * `error` - Error values at each frequency point
/// * `min_freq` - Minimum frequency in Hz (inclusive)
/// * `max_freq` - Maximum frequency in Hz (inclusive)
pub fn flat_loss(freqs: &Array1<f64>, error: &Array1<f64>, min_freq: f64, max_freq: f64) -> f64 {
    let (f_in, e_in) = filter_in_range(freqs, error, min_freq, max_freq);
    if f_in.is_empty() {
        return f64::INFINITY;
    }
    let bands = FrequencyBandWeights::default();
    combined_weighted_loss(
        &f_in,
        &e_in,
        &bands,
        DEFAULT_FLAT_ERB_WEIGHT,
        DEFAULT_FLAT_BAND_WEIGHT,
    )
}

fn filter_in_range(
    freqs: &Array1<f64>,
    error: &Array1<f64>,
    min_freq: f64,
    max_freq: f64,
) -> (Array1<f64>, Array1<f64>) {
    assert_eq!(freqs.len(), error.len());
    let mut f_out = Vec::new();
    let mut e_out = Vec::new();
    for (&f, &e) in freqs.iter().zip(error.iter()) {
        if f >= min_freq && f <= max_freq {
            f_out.push(f);
            e_out.push(e);
        }
    }
    (Array1::from(f_out), Array1::from(e_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn zero_error_gives_zero_loss() {
        let freqs = array![100.0, 1000.0, 10000.0];
        let err = array![0.0, 0.0, 0.0];
        assert!(flat_loss(&freqs, &err, 20.0, 20000.0).abs() < 1e-12);
    }

    #[test]
    fn loss_scales_monotonically_with_error_magnitude() {
        let freqs = array![100.0, 500.0, 2000.0, 8000.0];
        let err_small: Array1<f64> = array![0.5, 0.5, 0.5, 0.5];
        let err_large: Array1<f64> = array![2.0, 2.0, 2.0, 2.0];
        let small = flat_loss(&freqs, &err_small, 20.0, 20000.0);
        let large = flat_loss(&freqs, &err_large, 20.0, 20000.0);
        assert!(
            large > small,
            "larger error should give larger loss (got {small} vs {large})"
        );
    }

    #[test]
    fn loss_scales_linearly_when_errors_are_uniformly_scaled() {
        let freqs = array![100.0, 1000.0, 10000.0];
        let err = array![1.0, 1.0, 1.0];
        let err_scaled = array![3.0, 3.0, 3.0];
        let a = flat_loss(&freqs, &err, 20.0, 20000.0);
        let b = flat_loss(&freqs, &err_scaled, 20.0, 20000.0);
        assert!(
            (b - 3.0 * a).abs() < 1e-9,
            "loss should scale linearly (a={a}, b={b})"
        );
    }

    #[test]
    fn range_filter_excludes_out_of_range_points() {
        // With range 200..=10000 the 50 Hz and 15 kHz entries are filtered
        // out, so changing their error values must not affect the loss.
        let freqs = array![50.0, 500.0, 5000.0, 15000.0];
        let err_a = array![10.0, 0.5, 0.5, 10.0];
        let err_b = array![0.0, 0.5, 0.5, 0.0];
        let a = flat_loss(&freqs, &err_a, 200.0, 10000.0);
        let b = flat_loss(&freqs, &err_b, 200.0, 10000.0);
        assert!(
            (a - b).abs() < 1e-9,
            "out-of-range points must not affect loss (a={a}, b={b})"
        );
    }

    #[test]
    fn empty_range_returns_infinity() {
        let freqs = array![100.0, 200.0, 500.0];
        let err = array![1.0, 1.0, 1.0];
        assert!(flat_loss(&freqs, &err, 5000.0, 10000.0).is_infinite());
    }

    #[test]
    fn equivalent_log_grids_have_the_same_uniform_error_loss() {
        let sparse_freqs =
            Array1::from_iter((0..=20).map(|index| 20.0 * 1000.0_f64.powf(index as f64 / 20.0)));
        let dense_freqs =
            Array1::from_iter((0..=400).map(|index| 20.0 * 1000.0_f64.powf(index as f64 / 400.0)));
        let sparse_error = Array1::from_elem(sparse_freqs.len(), 1.0);
        let dense_error = Array1::from_elem(dense_freqs.len(), 1.0);
        let sparse_loss = flat_loss(&sparse_freqs, &sparse_error, 20.0, 20_000.0);
        let dense_loss = flat_loss(&dense_freqs, &dense_error, 20.0, 20_000.0);
        assert!(
            (sparse_loss - dense_loss).abs() < 1e-12,
            "grid density changed uniform loss: sparse={sparse_loss}, dense={dense_loss}"
        );
    }

    #[test]
    fn prepared_flat_loss_matches_allocating_reference() {
        let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 200);
        let error = freqs.mapv(|frequency| (frequency.log10() * 4.2).sin() * 3.0);
        let expected = flat_loss(&freqs, &error, 35.0, 16_000.0);
        let actual = PreparedFlatLoss::new(&freqs, 35.0, 16_000.0).evaluate(&error);
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn prepared_flat_loss_suppresses_only_boost_into_nulls() {
        let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 128);
        let dip = Array1::from_elem(freqs.len(), -2.0);
        let peak = Array1::from_elem(freqs.len(), 2.0);
        let mut mask = Array1::ones(freqs.len());
        mask[64] = 0.0;
        let masked =
            PreparedFlatLoss::new_with_null_suppression(&freqs, 20.0, 20_000.0, Arc::new(mask));
        let unmasked = PreparedFlatLoss::new(&freqs, 20.0, 20_000.0);

        assert!(
            masked.evaluate(&dip) < unmasked.evaluate(&dip),
            "narrow-null dip suppression must reduce boost incentive"
        );
        assert_eq!(masked.evaluate(&peak), unmasked.evaluate(&peak));
    }
}
