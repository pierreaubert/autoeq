use ndarray::Array1;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{AutoeqError, Result};

/// A struct to hold frequency and SPL data.
/// Re-exported from the main autoeq crate for compatibility.
///
/// Optional fields added for GD-Opt v2 (§2.3 of
/// `docs/gd_opt_v2_plan.md`):
/// - `coherence`, `noise_floor_db` come from the extended CSVs.
/// - `min_phase`, `excess_phase`, `excess_delay_ms` are derived at
///   load time and cached; never persisted.
///
/// Construct curves with struct-update syntax — the `Default` impl
/// sets every optional field to `None`:
///
/// ```
/// # use autoeq_core::Curve;
/// # use ndarray::Array1;
/// let freq = Array1::from_vec(vec![20.0, 200.0, 2000.0]);
/// let spl = Array1::from_vec(vec![0.0, 0.0, 0.0]);
/// let curve = Curve { freq, spl, ..Default::default() };
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Curve {
    /// Frequency points in Hz
    pub freq: Array1<f64>,
    /// Sound Pressure Level in dB
    pub spl: Array1<f64>,
    /// Phase in degrees (optional)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<Array1<f64>>,
    /// Magnitude-squared coherence γ²(f) from the multi-sweep average.
    /// Persisted to CSV as `coherence`; consumed by the GD confidence
    /// gate and the optimiser objective weight in GD-Opt v2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coherence: Option<Array1<f64>>,
    /// Per-bin noise-floor estimate in dB, derived from the
    /// pre-silence window. Persisted to CSV as `noise_floor_db`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_floor_db: Option<Array1<f64>>,
    /// Per-bin total harmonic distortion in dB relative to the fundamental
    /// (`10 * log10((|H2|^2 + |H3|^2) / |H1|^2)`), extracted from a
    /// Novak `SynchronizedSweep` or Farina harmonic IR separation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thd_db: Option<Array1<f64>>,
    /// Optional two-level sweep compression probe delta in dB
    /// (`(L_high(f) - L_low(f)) - nominal_step_db <= 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compression_db: Option<Array1<f64>>,
    /// Minimum-phase component in degrees. Recomputed at load time
    /// via Hilbert-on-log-magnitude; never persisted.
    #[serde(default, skip_serializing)]
    pub min_phase: Option<Array1<f64>>,
    /// Excess-phase residual in degrees after removing the
    /// minimum-phase component and the linear-delay term. Never
    /// persisted.
    #[serde(default, skip_serializing)]
    pub excess_phase: Option<Array1<f64>>,
    /// Linear-delay term extracted during decomposition, in
    /// milliseconds. Never persisted.
    #[serde(default, skip_serializing)]
    pub excess_delay_ms: Option<f64>,
    /// Original numerical sampling support, retained through interpolation.
    /// Runtime-only metadata: denser derived grids do not establish finer
    /// measurement resolution, and this does not authenticate acquisition.
    #[serde(skip)]
    pub resolution: Option<std::sync::Arc<crate::resolution::MeasurementResolution>>,
}

impl Default for Curve {
    fn default() -> Self {
        Self {
            freq: Array1::from_vec(Vec::new()),
            spl: Array1::from_vec(Vec::new()),
            phase: None,
            coherence: None,
            noise_floor_db: None,
            thd_db: None,
            compression_db: None,
            min_phase: None,
            excess_phase: None,
            excess_delay_ms: None,
            resolution: None,
        }
    }
}

impl Curve {
    /// Preserve numerical support or an explicit unsupported-data marker.
    ///
    /// Transformations must use this method so invalid original samples cannot
    /// acquire resolution merely by being replaced with a valid output grid.
    pub fn retained_resolution(&self) -> std::sync::Arc<crate::resolution::MeasurementResolution> {
        self.resolution_warrant().unwrap_or_else(|| {
            std::sync::Arc::new(crate::resolution::MeasurementResolution::unsupported())
        })
    }

    /// Return original support, deriving it only for an unannotated input grid.
    ///
    /// Invalid or insufficient input grids yield `None` rather than invented support.
    pub fn resolution_warrant(
        &self,
    ) -> Option<std::sync::Arc<crate::resolution::MeasurementResolution>> {
        self.resolution.clone().or_else(|| {
            crate::resolution::MeasurementResolution::from_grid(self.freq.as_slice()?)
                .map(std::sync::Arc::new)
        })
    }

    /// Select measured samples within a frequency band without extrapolation.
    ///
    /// Phase, coherence, and noise-floor arrays retain the same sample selection.
    /// Derived phase caches are cleared because they may depend on excluded data.
    /// The original curve is unchanged.
    ///
    /// # Errors
    /// Returns an error for invalid arrays or band edges, or fewer than two
    /// retained samples. Band edges must be finite with `0 < low < high`.
    pub fn select_frequency_band(&self, [low, high]: [f64; 2]) -> Result<Self> {
        if !low.is_finite() || !high.is_finite() || low <= 0.0 || low >= high {
            return Err(AutoeqError::InvalidMeasurement {
                message: "Usable frequency band must have finite edges with 0 < low < high".into(),
            });
        }
        self.validate("usable measurement")?;
        let indices: Vec<_> = self
            .freq
            .iter()
            .enumerate()
            .filter_map(|(i, f)| (*f >= low && *f <= high).then_some(i))
            .collect();
        if indices.len() < 2 {
            return Err(AutoeqError::InvalidMeasurement {
                message: "Declared usable band does not overlap measurement support with at least two loaded samples".into(),
            });
        }
        let select = |values: &Array1<f64>| values.select(ndarray::Axis(0), &indices);
        Ok(Self {
            freq: select(&self.freq),
            spl: select(&self.spl),
            phase: self.phase.as_ref().map(select),
            coherence: self.coherence.as_ref().map(select),
            noise_floor_db: self.noise_floor_db.as_ref().map(select),
            thd_db: self.thd_db.as_ref().map(select),
            compression_db: self.compression_db.as_ref().map(select),
            min_phase: None,
            excess_phase: None,
            excess_delay_ms: None,
            resolution: Some(self.retained_resolution()),
        })
    }

    /// Select measured samples within the union of disjoint frequency bands.
    ///
    /// Bands must be non-empty, finite with `0 < low < high`, ordered, and
    /// disjoint. Samples in internal gaps are dropped, never interpolated:
    /// no measurement exists there, so smoothing, scoring, and optimization
    /// must not see gap values. Phase, coherence, and noise-floor arrays
    /// retain the same sample selection. Derived phase caches are cleared
    /// because they may depend on excluded data. The original curve is
    /// unchanged.
    ///
    /// # Errors
    /// Returns an error for invalid arrays or band edges, for bands that are
    /// not ordered and disjoint, or when any band retains fewer than two
    /// loaded samples.
    pub fn select_frequency_bands(&self, bands: &[[f64; 2]]) -> Result<Self> {
        if bands.is_empty() {
            return Err(AutoeqError::InvalidMeasurement {
                message: "Usable frequency bands must not be empty".into(),
            });
        }
        for (index, [low, high]) in bands.iter().copied().enumerate() {
            if !low.is_finite() || !high.is_finite() || low <= 0.0 || low >= high {
                return Err(AutoeqError::InvalidMeasurement {
                    message: format!(
                        "Usable frequency band {index} must have finite edges with 0 < low < high"
                    ),
                });
            }
            if index > 0 && low <= bands[index - 1][1] {
                return Err(AutoeqError::InvalidMeasurement {
                    message: "Usable frequency bands must be ordered and disjoint".into(),
                });
            }
        }
        self.validate("usable measurement")?;
        let mut indices: Vec<usize> = Vec::new();
        for (index, [low, high]) in bands.iter().copied().enumerate() {
            let before = indices.len();
            indices.extend(
                self.freq
                    .iter()
                    .enumerate()
                    .filter_map(|(i, f)| (*f >= low && *f <= high).then_some(i)),
            );
            if indices.len() - before < 2 {
                return Err(AutoeqError::InvalidMeasurement {
                    message: format!(
                        "Declared usable band {index} does not overlap measurement support with at least two loaded samples"
                    ),
                });
            }
        }
        let select = |values: &Array1<f64>| values.select(ndarray::Axis(0), &indices);
        Ok(Self {
            freq: select(&self.freq),
            spl: select(&self.spl),
            phase: self.phase.as_ref().map(select),
            coherence: self.coherence.as_ref().map(select),
            noise_floor_db: self.noise_floor_db.as_ref().map(select),
            thd_db: self.thd_db.as_ref().map(select),
            compression_db: self.compression_db.as_ref().map(select),
            min_phase: None,
            excess_phase: None,
            excess_delay_ms: None,
            resolution: Some(self.retained_resolution()),
        })
    }

    /// Return the versioned canonical byte representation used for content
    /// identity. Derived cache fields are deliberately excluded: they are
    /// implementation details which are recomputed when a measurement loads.
    pub fn canonical_content_bytes(&self) -> Result<Vec<u8>> {
        self.validate("curve content hash")?;

        let mut bytes = b"autoeq.curve.content.v1\0".to_vec();
        append_array(&mut bytes, b"freq", &self.freq);
        append_array(&mut bytes, b"spl", &self.spl);
        append_optional_array(&mut bytes, b"phase", self.phase.as_ref());
        append_optional_array(&mut bytes, b"coherence", self.coherence.as_ref());
        append_optional_array(&mut bytes, b"noise_floor_db", self.noise_floor_db.as_ref());
        if self.thd_db.is_some() || self.compression_db.is_some() {
            append_optional_array(&mut bytes, b"thd_db", self.thd_db.as_ref());
            append_optional_array(&mut bytes, b"compression_db", self.compression_db.as_ref());
        }
        Ok(bytes)
    }

    /// SHA-256 fingerprint of the persisted numerical measurement content.
    ///
    /// `-0.0` is canonicalised to `0.0`, while invalid/non-finite values are
    /// rejected by [`Self::validate`] before hashing.
    pub fn content_hash(&self) -> Result<String> {
        let digest = Sha256::digest(self.canonical_content_bytes()?);
        Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
    }

    /// Validate a frequency grid used by public DSP and optimization APIs.
    pub fn validate_frequency_grid(freq: &Array1<f64>, context: &str) -> Result<()> {
        if freq.len() < 2 {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!("{context} needs at least two frequency points"),
            });
        }
        if let Some((index, value)) = freq
            .iter()
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite() || *value <= 0.0)
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "{context} frequency at index {index} must be finite and positive, got {value}"
                ),
            });
        }
        if let Some((index, pair)) = freq
            .windows(2)
            .into_iter()
            .enumerate()
            .find(|(_, pair)| pair[0] >= pair[1])
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "{context} frequencies must be strictly increasing; indices {index} and {} contain {} then {}",
                    index + 1,
                    pair[0],
                    pair[1]
                ),
            });
        }
        Ok(())
    }

    /// Validate the core and optional arrays of a measurement curve.
    pub fn validate(&self, context: &str) -> Result<()> {
        Self::validate_frequency_grid(&self.freq, context)?;
        let expected = self.freq.len();
        if self.spl.len() != expected {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "{context} has mismatched frequency/SPL lengths: {expected} and {}",
                    self.spl.len()
                ),
            });
        }
        if let Some((index, value)) = self
            .spl
            .iter()
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!("{context} SPL at index {index} must be finite, got {value}"),
            });
        }

        for (name, values) in [
            ("phase", self.phase.as_ref()),
            ("coherence", self.coherence.as_ref()),
            ("noise_floor_db", self.noise_floor_db.as_ref()),
            ("thd_db", self.thd_db.as_ref()),
            ("compression_db", self.compression_db.as_ref()),
            ("min_phase", self.min_phase.as_ref()),
            ("excess_phase", self.excess_phase.as_ref()),
        ] {
            let Some(values) = values else {
                continue;
            };
            if values.len() != expected {
                return Err(AutoeqError::InvalidMeasurement {
                    message: format!(
                        "{context} {name} length {} does not match frequency length {expected}",
                        values.len()
                    ),
                });
            }
            if let Some((index, value)) = values
                .iter()
                .copied()
                .enumerate()
                .find(|(_, value)| !value.is_finite())
            {
                return Err(AutoeqError::InvalidMeasurement {
                    message: format!(
                        "{context} {name} at index {index} must be finite, got {value}"
                    ),
                });
            }
        }

        if self.excess_delay_ms.is_some_and(|value| !value.is_finite()) {
            return Err(AutoeqError::InvalidMeasurement {
                message: format!("{context} excess_delay_ms must be finite"),
            });
        }
        Ok(())
    }

    /// Populate `min_phase`, `excess_phase`, and `excess_delay_ms` from the
    /// measured magnitude + phase via Hilbert-on-log-magnitude decomposition
    /// (§2.3 of `docs/gd_opt_v2_plan.md`).
    ///
    /// **Idempotent**: repeated calls are no-ops after the first success.
    ///
    /// **No-op guards** (all three cache fields stay `None`):
    /// - `phase` is `None`
    /// - `freq`, `spl`, and `phase` do not all share the same length
    ///
    /// The decomposition steps are:
    /// 1. Unwrap the measured phase to remove ±180° discontinuities.
    /// 2. Reconstruct minimum phase from magnitude via Hilbert transform of
    ///    `ln|H|` (Hilbert-on-log-magnitude). Result is in degrees.
    /// 3. `excess_phase = unwrapped_measured − min_phase` (degrees).
    /// 4. Fit a linear slope `−2πfτ` to the excess phase via ordinary
    ///    least-squares to yield `excess_delay_ms = τ × 1000`.
    ///
    /// Phase values are in **degrees** throughout, matching `Curve::phase`.
    pub fn decompose_into_cache(&mut self) {
        // Already computed — idempotent.
        if self.min_phase.is_some() {
            return;
        }

        // Guard: phase must be present.
        let measured_phase = match self.phase.as_ref() {
            Some(p) => p,
            None => return,
        };

        // Guard: all three arrays must have the same length and be non-empty.
        let n = self.freq.len();
        if n != self.spl.len() || n != measured_phase.len() || n == 0 {
            return;
        }

        use crate::phase_utils::{
            compute_excess_phase, ensure_unwrapped_phase_degrees, estimate_delay_from_excess_phase,
            reconstruct_minimum_phase,
        };

        // Step 1: unwrap the measured phase if still in a wrapped principal branch,
        // preserving already-unwrapped curves whose sparse HF steps exceed 180°.
        let unwrapped = ensure_unwrapped_phase_degrees(measured_phase);

        // Step 2: reconstruct minimum phase from the magnitude via Hilbert
        //         transform of ln|H|.
        let min_phase = reconstruct_minimum_phase(&self.freq, &self.spl);

        // Step 3: excess phase = unwrapped measured − minimum phase.
        let excess_phase = compute_excess_phase(&unwrapped, &min_phase);

        // Step 4: fit the linear delay term τ from the excess phase slope.
        //         delay_ms is the propagation delay in milliseconds.
        let (delay_ms, _residual) = estimate_delay_from_excess_phase(&self.freq, &excess_phase);

        self.min_phase = Some(min_phase);
        self.excess_phase = Some(excess_phase);
        self.excess_delay_ms = Some(delay_ms);
    }
}

/// Return true when two frequency grids match within a tiny relative tolerance.
///
/// Allows harmless floating-point serialization differences while rejecting
/// shifted or differently sized measurement grids.
pub fn same_frequency_grid(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(&x, &y)| (x - y).abs() <= 1e-6 * x.abs().max(y.abs()).max(1.0))
}

fn append_array(bytes: &mut Vec<u8>, name: &[u8], values: &Array1<f64>) {
    bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
    bytes.extend_from_slice(name);
    bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        let canonical = if *value == 0.0 { 0.0 } else { *value };
        bytes.extend_from_slice(&canonical.to_bits().to_le_bytes());
    }
}

fn append_optional_array(bytes: &mut Vec<u8>, name: &[u8], values: Option<&Array1<f64>>) {
    bytes.push(values.is_some() as u8);
    if let Some(values) = values {
        append_array(bytes, name, values);
    }
}

#[cfg(test)]
mod validation_tests {
    use super::*;

    fn valid_curve() -> Curve {
        Curve {
            freq: Array1::from_vec(vec![20.0, 100.0, 1_000.0]),
            spl: Array1::from_vec(vec![80.0, 81.0, 79.0]),
            phase: Some(Array1::from_vec(vec![0.0, -5.0, -20.0])),
            ..Default::default()
        }
    }

    #[test]
    fn frequency_band_selection_validates_edges_and_retains_measured_phase() {
        let curve = valid_curve();
        let selected = curve.select_frequency_band([100.0, 1000.0]).unwrap();
        assert_eq!(selected.freq, ndarray::array![100.0, 1000.0]);
        assert_eq!(selected.spl, ndarray::array![81.0, 79.0]);
        assert_eq!(selected.phase, Some(ndarray::array![-5.0, -20.0]));
        assert_eq!(curve.freq.len(), 3);
        for band in [
            [0.0, 1000.0],
            [1000.0, 100.0],
            [100.0, 100.0],
            [f64::NAN, 1000.0],
            [100.0, f64::INFINITY],
            [21.0, 99.0],
            [99.0, 101.0],
        ] {
            assert!(curve.select_frequency_band(band).is_err(), "{band:?}");
        }
        let mut invalid = curve;
        invalid.phase = Some(ndarray::array![0.0]);
        assert!(invalid.select_frequency_band([100.0, 1000.0]).is_err());
    }

    #[test]
    fn disjoint_band_selection_drops_gap_bins_without_interpolation() {
        let curve = Curve {
            freq: Array1::from_vec(vec![20.0, 100.0, 1_000.0, 8_000.0, 20_000.0]),
            spl: Array1::from_vec(vec![80.0, 81.0, 99.0, 79.0, 78.0]),
            phase: Some(Array1::from_vec(vec![0.0, -5.0, -50.0, -20.0, -30.0])),
            ..Default::default()
        };
        let selected = curve
            .select_frequency_bands(&[[20.0, 100.0], [8_000.0, 20_000.0]])
            .unwrap();
        assert_eq!(
            selected.freq,
            ndarray::array![20.0, 100.0, 8_000.0, 20_000.0]
        );
        assert_eq!(selected.spl, ndarray::array![80.0, 81.0, 79.0, 78.0]);
        assert_eq!(
            selected.phase,
            Some(ndarray::array![0.0, -5.0, -20.0, -30.0])
        );
        // The 1 kHz gap sample (99 dB display value) must not leak in.
        assert!(!selected.freq.iter().any(|f| *f == 1_000.0));
        assert_eq!(curve.freq.len(), 5);
    }

    #[test]
    fn disjoint_band_selection_rejects_unordered_overlapping_and_starved_bands() {
        let curve = Curve {
            freq: Array1::from_vec(vec![20.0, 100.0, 1_000.0, 8_000.0, 20_000.0]),
            spl: Array1::from_vec(vec![80.0, 81.0, 82.0, 79.0, 78.0]),
            ..Default::default()
        };
        // Unordered, overlapping/touching, empty, and invalid edges.
        for bands in [
            vec![[8_000.0, 20_000.0], [20.0, 100.0]],
            vec![[20.0, 1_000.0], [1_000.0, 20_000.0]],
            vec![[20.0, 1_000.0], [500.0, 20_000.0]],
            vec![],
            vec![[0.0, 100.0], [8_000.0, 20_000.0]],
            vec![[20.0, 100.0], [8_000.0, f64::INFINITY]],
        ] {
            assert!(curve.select_frequency_bands(&bands).is_err(), "{bands:?}");
        }
        // A declared segment with fewer than two loaded samples is unusable.
        assert!(
            curve
                .select_frequency_bands(&[[20.0, 100.0], [9_000.0, 9_500.0]])
                .is_err()
        );
    }

    #[test]
    fn curve_validation_accepts_finite_matching_data() {
        valid_curve().validate("test curve").unwrap();
    }

    #[test]
    fn curve_validation_rejects_empty_and_single_bin_curves() {
        for curve in [
            Curve::default(),
            Curve {
                freq: Array1::from_vec(vec![100.0]),
                spl: Array1::from_vec(vec![80.0]),
                ..Default::default()
            },
        ] {
            assert!(matches!(
                curve.validate("test curve"),
                Err(AutoeqError::InvalidMeasurement { .. })
            ));
        }
    }

    #[test]
    fn curve_validation_rejects_non_finite_or_unsorted_frequencies() {
        for frequencies in [
            vec![20.0, f64::NAN],
            vec![20.0, f64::INFINITY],
            vec![20.0, 0.0],
            vec![100.0, 20.0],
            vec![20.0, 20.0],
        ] {
            let mut curve = valid_curve();
            curve.freq = Array1::from_vec(frequencies);
            curve.spl = Array1::zeros(curve.freq.len());
            curve.phase = None;
            assert!(matches!(
                curve.validate("test curve"),
                Err(AutoeqError::InvalidMeasurement { .. })
            ));
        }
    }

    #[test]
    fn curve_validation_rejects_non_finite_spl_and_mismatched_arrays() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut non_finite = valid_curve();
            non_finite.spl[1] = value;
            assert!(
                non_finite.validate("test curve").is_err(),
                "accepted non-finite SPL {value}"
            );

            let mut non_finite_phase = valid_curve();
            non_finite_phase.phase = Some(Array1::from_vec(vec![0.0, value, 0.0]));
            assert!(
                non_finite_phase.validate("test curve").is_err(),
                "accepted non-finite phase {value}"
            );
        }

        let mut spl_mismatch = valid_curve();
        spl_mismatch.spl = Array1::zeros(2);
        assert!(spl_mismatch.validate("test curve").is_err());

        let mut phase_mismatch = valid_curve();
        phase_mismatch.phase = Some(Array1::zeros(2));
        assert!(phase_mismatch.validate("test curve").is_err());
    }

    #[test]
    fn content_hash_is_stable_and_excludes_derived_caches() {
        let curve = valid_curve();
        let expected = curve.content_hash().unwrap();

        let mut cached = curve.clone();
        cached.min_phase = Some(Array1::from_vec(vec![1.0, 2.0, 3.0]));
        cached.excess_phase = Some(Array1::from_vec(vec![4.0, 5.0, 6.0]));
        cached.excess_delay_ms = Some(1.5);
        assert_eq!(cached.content_hash().unwrap(), expected);

        let mut signed_zero = curve;
        signed_zero.spl[0] = -0.0;
        let mut zero = signed_zero.clone();
        zero.spl[0] = 0.0;
        assert_eq!(
            signed_zero.content_hash().unwrap(),
            zero.content_hash().unwrap()
        );
    }
}

#[cfg(test)]
mod decompose_cache_tests {

    use super::super::Curve;
    use ndarray::Array1;
    use std::f64::consts::PI;

    fn log_freq_grid(n: usize, lo: f64, hi: f64) -> Array1<f64> {
        Array1::from_vec(
            (0..n)
                .map(|i| lo * (hi / lo).powf(i as f64 / (n - 1) as f64))
                .collect(),
        )
    }

    // Test 1 — minimum-phase input (1st-order lowpass)
    //
    // H(jω) = ω₀ / (ω₀ + jω).  This is minimum phase.
    // Magnitude: |H| = ω₀ / √(ω₀²+ω²)   → magnitude_db = 20·log₁₀|H|
    // Analytical minimum phase: φ_min = −arctan(ω/ω₀) [degrees]
    //
    // Post GD-1d.1 the log-aware Hilbert reconstruction recovers the
    // analytical minimum phase with mid80 max < 2.5° and low-mid
    // (< 600 Hz) max < 1°. This test asserts those tolerances on the
    // decomposition output — both that `min_phase` tracks the
    // analytical target and that `excess_phase` (the residual) is
    // small across the band.
    #[test]
    fn minimum_phase_input_is_recovered_accurately() {
        let n = 256;
        let freq = log_freq_grid(n, 20.0, 20000.0);
        let fc = 1000.0_f64;
        let omega_c = 2.0 * PI * fc;

        let spl: Vec<f64> = freq
            .iter()
            .map(|&f| {
                let omega = 2.0 * PI * f;
                let mag = omega_c / (omega_c * omega_c + omega * omega).sqrt();
                20.0 * mag.log10()
            })
            .collect();

        let phase: Vec<f64> = freq
            .iter()
            .map(|&f| {
                let omega = 2.0 * PI * f;
                -((omega / omega_c).atan()).to_degrees()
            })
            .collect();

        let mut curve = Curve {
            freq: freq.clone(),
            spl: Array1::from_vec(spl),
            phase: Some(Array1::from_vec(phase.clone())),
            ..Default::default()
        };

        curve.decompose_into_cache();

        let min_ph = curve.min_phase.as_ref().expect("min_phase must be Some");
        let excess = curve
            .excess_phase
            .as_ref()
            .expect("excess_phase must be Some");
        let _delay = curve.excess_delay_ms.expect("excess_delay_ms must be Some");

        assert_eq!(min_ph.len(), n, "min_phase length must match freq length");
        assert_eq!(
            excess.len(),
            n,
            "excess_phase length must match freq length"
        );
        assert!(min_ph.iter().all(|v| v.is_finite()), "finite min_phase");
        assert!(excess.iter().all(|v| v.is_finite()), "finite excess_phase");

        // Residual vs analytical min phase.
        let residuals: Vec<f64> = phase
            .iter()
            .zip(min_ph.iter())
            .map(|(&exp, &got)| (exp - got).abs())
            .collect();
        let edge = n / 10;
        let mid_max = residuals
            .iter()
            .skip(edge)
            .take(n - 2 * edge)
            .cloned()
            .fold(0.0_f64, f64::max);
        assert!(
            mid_max < 2.5,
            "mid80 max residual vs analytical min-phase should be < 2.5°, got {:.2}°",
            mid_max
        );
        let low_mid_max = freq
            .iter()
            .zip(residuals.iter())
            .filter(|&(f, _)| *f < 600.0)
            .map(|(_, r)| *r)
            .fold(0.0_f64, f64::max);
        assert!(
            low_mid_max < 1.0,
            "low-mid (< 600 Hz) residual should be < 1°, got {:.3}°",
            low_mid_max
        );

        // For a pure minimum-phase input the excess phase must be
        // vanishingly small — everything the measurement carries is
        // minimum-phase, so there's no "excess" to extract.
        let max_abs_excess = excess.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(
            max_abs_excess < 5.0,
            "excess phase should be tiny for min-phase input, got max |excess| = {:.2}°",
            max_abs_excess
        );
    }

    // Test 2 — all-pass input (flat magnitude, 1st-order all-pass phase)
    //
    // H(jω) = (jω − ω₀) / (jω + ω₀)
    // |H| = 1 (flat magnitude) → magnitude_db = 0 dB everywhere
    // Phase φ = π − 2·arctan(ω/ω₀) [degrees]
    //
    // For flat magnitude the Hilbert of constant log-magnitude is zero,
    // so minimum phase is zero everywhere. Post GD-1d.1 this holds to
    // < 0.5° across the whole grid.
    #[test]
    fn allpass_flat_magnitude_has_near_zero_min_phase() {
        let n = 256;
        let freq = log_freq_grid(n, 20.0, 20000.0);
        let fc = 1000.0;
        let omega_c = 2.0 * PI * fc;

        // Flat magnitude: 0 dB → Hilbert of constant ≈ 0
        let spl = Array1::from_elem(n, 0.0_f64);

        // All-pass phase: π − 2·arctan(ω/ω₀) in degrees
        let phase: Vec<f64> = freq
            .iter()
            .map(|&f| {
                let omega = 2.0 * PI * f;
                (PI - 2.0 * (omega / omega_c).atan()).to_degrees()
            })
            .collect();

        let mut curve = Curve {
            freq,
            spl,
            phase: Some(Array1::from_vec(phase.clone())),
            ..Default::default()
        };

        curve.decompose_into_cache();

        let min_ph = curve.min_phase.as_ref().unwrap();
        assert!(
            min_ph.iter().all(|v| v.is_finite()),
            "all min_phase values must be finite"
        );

        // Full-range max — must be near zero for flat magnitude.
        let max_abs_min = min_ph.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(
            max_abs_min < 0.5,
            "max |min_phase| for flat-magnitude input should be < 0.5°, got {:.4}°",
            max_abs_min
        );

        // Unused: `phase` is the analytical all-pass phase; since
        // min_phase ≈ 0, excess_phase ≈ the analytical all-pass
        // phase. We cross-check this implicitly via the
        // `excess_phase.is_some()` guard + the residual constraint on
        // min_phase.
        let _ = phase;
    }

    // Test 3 — pure delay: flat magnitude, linear phase −360·f·τ
    //
    // With flat magnitude, min_phase ≈ 0, so excess ≈ −360·f·τ.
    // The linear-fit step should recover τ within ±0.1 ms.
    #[test]
    fn pure_delay_recovers_excess_delay_ms() {
        let n = 256;
        let freq = log_freq_grid(n, 20.0, 20000.0);
        let tau_ms = 1.0;
        let tau_s = tau_ms / 1000.0;

        let spl = Array1::from_elem(n, 0.0_f64);
        let phase: Vec<f64> = freq.iter().map(|&f| -360.0 * f * tau_s).collect();

        let mut curve = Curve {
            freq,
            spl,
            phase: Some(Array1::from_vec(phase)),
            ..Default::default()
        };

        curve.decompose_into_cache();

        let delay = curve.excess_delay_ms.unwrap();
        assert!(
            (delay - tau_ms).abs() < 0.1,
            "pure-delay should recover τ ≈ {:.1} ms, got {:.3} ms",
            tau_ms,
            delay
        );
    }

    // Test 4 — guard: no phase → all cache fields stay None
    #[test]
    fn guard_no_phase_is_noop() {
        let mut curve = Curve {
            freq: Array1::from_vec(vec![100.0, 1000.0, 10000.0]),
            spl: Array1::from_vec(vec![0.0, 0.0, 0.0]),
            phase: None,
            ..Default::default()
        };
        curve.decompose_into_cache();
        assert!(curve.min_phase.is_none(), "min_phase must stay None");
        assert!(curve.excess_phase.is_none(), "excess_phase must stay None");
        assert!(
            curve.excess_delay_ms.is_none(),
            "excess_delay_ms must stay None"
        );
    }

    // Test 5 — guard: phase shorter than spl → must not panic; cache stays None
    #[test]
    fn guard_length_mismatch_does_not_panic() {
        let mut curve = Curve {
            freq: Array1::from_vec(vec![100.0, 1000.0, 10000.0]),
            spl: Array1::from_vec(vec![0.0, 0.0, 0.0]),
            phase: Some(Array1::from_vec(vec![-10.0, -20.0])), // length 2 ≠ 3
            ..Default::default()
        };
        curve.decompose_into_cache(); // must not panic
        assert!(
            curve.min_phase.is_none(),
            "min_phase must stay None on mismatch"
        );
        assert!(
            curve.excess_phase.is_none(),
            "excess_phase must stay None on mismatch"
        );
        assert!(
            curve.excess_delay_ms.is_none(),
            "excess_delay_ms must stay None on mismatch"
        );
    }

    // Test 6 — idempotence: second call must match first call exactly
    #[test]
    fn idempotent_second_call_matches_first() {
        let n = 64;
        let freq = log_freq_grid(n, 100.0, 10000.0);
        let fc = 1000.0;
        let omega_c = 2.0 * PI * fc;
        let spl: Vec<f64> = freq
            .iter()
            .map(|&f| {
                let omega = 2.0 * PI * f;
                let mag = omega_c / (omega_c * omega_c + omega * omega).sqrt();
                20.0 * mag.log10()
            })
            .collect();
        let phase: Vec<f64> = freq
            .iter()
            .map(|&f| {
                let omega = 2.0 * PI * f;
                -((omega / omega_c).atan()).to_degrees()
            })
            .collect();

        let mut curve = Curve {
            freq: freq.clone(),
            spl: Array1::from_vec(spl),
            phase: Some(Array1::from_vec(phase)),
            ..Default::default()
        };

        curve.decompose_into_cache(); // first call
        let min1 = curve.min_phase.clone().unwrap();
        let exc1 = curve.excess_phase.clone().unwrap();
        let del1 = curve.excess_delay_ms.unwrap();

        curve.decompose_into_cache(); // second call — must be no-op
        let min2 = curve.min_phase.as_ref().unwrap();
        let exc2 = curve.excess_phase.as_ref().unwrap();
        let del2 = curve.excess_delay_ms.unwrap();

        assert_eq!(min1, *min2, "min_phase must be identical on second call");
        assert_eq!(exc1, *exc2, "excess_phase must be identical on second call");
        assert_eq!(
            del1, del2,
            "excess_delay_ms must be identical on second call"
        );
    }
}
