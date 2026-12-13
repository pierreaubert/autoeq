//! Spatial interpolation of audio measurements over a continuous listening area.
//!
//! Pairs with `math_audio_optimisation::continuous_area` to provide a
//! continuous-prior alternative to the discrete `MultiSeatMeasurements`.
//!
//! # Inputs
//!
//! - `K` calibration positions `p_k ∈ R^D` (typically D=2 for an MLP rectangle,
//!   D=1 for a couch line, D=3 for a head-volume sweep).
//! - One [`Curve`] per (subwoofer, position) pair. Each curve must carry phase.
//!
//! # Output
//!
//! At any query point `p` inside the listening area's bounding box, return one
//! [`Curve`] per sub representing the *spatially interpolated* response at `p`.
//!
//! # Method
//!
//! Inverse-distance weighting (IDW) on log-magnitude (dB SPL is already
//! log-magnitude) and permutation-invariant complex (phasor) averaging of
//! per-bin phase. IDW is parameter-light, basis-free, and well-conditioned
//! for K=4..16 scattered calibration points — the realistic regime for room
//! measurements. For tighter fits with smooth response fields, swap in
//! RBF / kriging here.
//!
//! Phase interpolation computes the weighted circular mean per bin: each
//! calibration phase θₖ contributes its unit phasor `wₖ·e^(iθₖ)` and the
//! interpolated phase is the argument of the weighted resultant. This is
//! invariant to calibration-point ordering (no arbitrary reference point)
//! and degrades gracefully for broad spreads: the resultant magnitude
//! `R ∈ [0, 1]` is reported as per-bin confidence (see
//! [`ListeningArea::interpolate_with_evidence`]). Bins with
//! `R < ambiguity_threshold` are flagged ambiguous — near-total phasor
//! cancellation means the mean angle is arbitrary under perturbation —
//! while SPL interpolation is unaffected.
//!
//! Queries outside the calibration bounding box are *out of support*.
//! [`ListeningArea::interpolate_at`] extrapolates there for backward
//! compatibility; new code should use [`ListeningArea::try_interpolate_at`]
//! or [`ListeningArea::interpolate_with_evidence`], which reject
//! non-finite and out-of-support queries.

use crate::analysis::Curve;
use crate::analysis::error::{AutoeqError, Result};
use crate::analysis::helmholtz_field::{
    DEFAULT_MEASURED_SUPPORT_RADIUS_M, HelmholtzField, classify_spatial_support,
};
use ndarray::Array1;

#[path = "listening_area/helpers.rs"]
mod helpers;
#[path = "listening_area/listening_area_interpolator_config.rs"]
mod listening_area_interpolator_config;
#[cfg(test)]
#[path = "listening_area/tests.rs"]
mod tests;
#[path = "listening_area/types.rs"]
mod types;

pub use helpers::*;
pub use listening_area_interpolator_config::*;
pub use types::*;

use helpers::wrap_degrees;

/// Calibration grid of measurements at K positions in R^D.
///
/// Use [`ListeningArea::interpolate_at`] to obtain virtual measurements at
/// any query point inside the bounding box of the calibration set.
#[derive(Debug, Clone)]
pub struct ListeningArea<const D: usize> {
    /// Calibration positions in R^D, indexed `[k]`.
    positions: Vec<[f64; D]>,
    /// Per-(sub, position) measurements, indexed `[sub][k]`.
    measurements: Vec<Vec<Curve>>,
    /// Number of subwoofers / drivers.
    num_subs: usize,
    /// Number of calibration positions K.
    num_positions: usize,
    /// Interpolator configuration.
    config: ListeningAreaInterpolatorConfig,
    /// Precomputed unit-phasor real parts, indexed `[sub][k]` per bin:
    /// `phasor_re[sub][k][bin] = cos(phase)`. Built once in `::new` so
    /// repeated queries (e.g. fixed quadrature points) do not redo the
    /// degree-to-radian plus cos/sin work per query.
    phasor_re: Vec<Vec<Array1<f64>>>,
    /// Precomputed unit-phasor imaginary parts (`sin(phase)`), same layout.
    phasor_im: Vec<Vec<Array1<f64>>>,
    /// Optional physics-informed Helmholtz GP (`20–300 Hz`) interpolator (§5.3).
    helmholtz: Option<HelmholtzField<D>>,
    /// When true, `interpolate_with_evidence` enforces convex-hull support rather than AABB.
    enforce_convex_hull_support: bool,
}

impl<const D: usize> ListeningArea<D> {
    /// Construct from a list of calibration positions and per-(sub, position)
    /// measurements.
    ///
    /// `measurements[sub_idx][pos_idx]` is the curve recorded by sub
    /// `sub_idx` at position `positions[pos_idx]`. All curves must:
    /// - share the same frequency grid,
    /// - carry phase data,
    /// - be aligned with the position list (same length per sub).
    pub fn new(
        positions: Vec<[f64; D]>,
        measurements: Vec<Vec<Curve>>,
        config: ListeningAreaInterpolatorConfig,
    ) -> Result<Self> {
        if measurements.is_empty() {
            return Err(AutoeqError::InvalidConfiguration {
                message: "ListeningArea requires at least one subwoofer".into(),
            });
        }
        let num_subs = measurements.len();
        let num_positions = measurements[0].len();
        if num_positions == 0 {
            return Err(AutoeqError::InvalidConfiguration {
                message: "ListeningArea requires at least one calibration position".into(),
            });
        }
        if positions.len() != num_positions {
            return Err(AutoeqError::InvalidConfiguration {
                message: format!(
                    "ListeningArea: {} positions but {} measurements per sub",
                    positions.len(),
                    num_positions
                ),
            });
        }
        if positions
            .iter()
            .flat_map(|position| position.iter())
            .any(|coordinate| !coordinate.is_finite())
        {
            return Err(AutoeqError::InvalidConfiguration {
                message: "ListeningArea calibration positions must be finite".into(),
            });
        }
        if !config.idw_power.is_finite() || config.idw_power <= 0.0 {
            return Err(AutoeqError::InvalidConfiguration {
                message: "ListeningArea idw_power must be finite and positive".into(),
            });
        }
        if !config.epsilon.is_finite() || config.epsilon < 0.0 {
            return Err(AutoeqError::InvalidConfiguration {
                message: "ListeningArea epsilon must be finite and non-negative".into(),
            });
        }
        if !config.ambiguity_threshold.is_finite() || config.ambiguity_threshold < 0.0 {
            return Err(AutoeqError::InvalidConfiguration {
                message: "ListeningArea ambiguity_threshold must be finite and non-negative".into(),
            });
        }

        // Validate all subs have the same number of positions and that all
        // curves carry phase data and share a frequency grid.
        let reference_freq = &measurements[0][0].freq;
        for (sub_idx, sub) in measurements.iter().enumerate() {
            if sub.len() != num_positions {
                return Err(AutoeqError::InvalidConfiguration {
                    message: format!(
                        "ListeningArea: sub {} has {} positions, expected {}",
                        sub_idx,
                        sub.len(),
                        num_positions
                    ),
                });
            }
            for (pos_idx, curve) in sub.iter().enumerate() {
                if curve.spl.len() != curve.freq.len() {
                    return Err(AutoeqError::InvalidMeasurement {
                        message: format!(
                            "ListeningArea: sub {} pos {} freq/spl length mismatch",
                            sub_idx, pos_idx
                        ),
                    });
                }
                if curve.phase.is_none() {
                    return Err(AutoeqError::InvalidMeasurement {
                        message: format!(
                            "ListeningArea: sub {} pos {} is missing phase data; \
                             complex spatial interpolation requires phase",
                            sub_idx, pos_idx
                        ),
                    });
                }
                if curve
                    .phase
                    .as_ref()
                    .is_some_and(|phase| phase.len() != curve.freq.len())
                {
                    return Err(AutoeqError::InvalidMeasurement {
                        message: format!(
                            "ListeningArea: sub {} pos {} freq/phase length mismatch",
                            sub_idx, pos_idx
                        ),
                    });
                }
                if !crate::analysis::frequency_grid::same_frequency_grid(
                    reference_freq,
                    &curve.freq,
                ) {
                    return Err(AutoeqError::InvalidMeasurement {
                        message: format!(
                            "ListeningArea: sub {} pos {} has a different frequency grid \
                             from the reference (sub 0, pos 0)",
                            sub_idx, pos_idx
                        ),
                    });
                }
                // Validate numeric content (finite SPL/phase/frequency values
                // and well-formed grids) via the shared curve contract.
                // Structural checks above run first so their specific error
                // messages are preserved.
                curve.validate(&format!("ListeningArea: sub {sub_idx} pos {pos_idx}"))?;
            }
        }

        // Precompute the unit-phasor representation once: phase presence and
        // numeric validity were established above, so the unwraps here are
        // safe. Per-query interpolation then only forms the weighted sum.
        let mut phasor_re = Vec::with_capacity(num_subs);
        let mut phasor_im = Vec::with_capacity(num_subs);
        for sub in &measurements {
            let mut sub_re = Vec::with_capacity(num_positions);
            let mut sub_im = Vec::with_capacity(num_positions);
            for curve in sub {
                let phase = curve.phase.as_ref().expect("validated above");
                sub_re.push(phase.mapv(|deg| deg.to_radians().cos()));
                sub_im.push(phase.mapv(|deg| deg.to_radians().sin()));
            }
            phasor_re.push(sub_re);
            phasor_im.push(sub_im);
        }

        Ok(Self {
            positions,
            measurements,
            num_subs,
            num_positions,
            config,
            phasor_re,
            phasor_im,
            helmholtz: None,
            enforce_convex_hull_support: false,
        })
    }

    /// Construct a physics-informed [`ListeningArea`] backed by a [`HelmholtzField`]
    /// (`20–300 Hz` Bessel/sinc wave kernel blending smoothly into IDW above `300 Hz`)
    /// and enforcing honest Delaunay / Quickhull convex-hull geometric support (§5.3).
    pub fn new_helmholtz(
        positions: Vec<[f64; D]>,
        measurements: Vec<Vec<Curve>>,
        config: ListeningAreaInterpolatorConfig,
        helmholtz_config: HelmholtzFieldConfig,
    ) -> Result<Self> {
        let mut area = Self::new(positions.clone(), measurements.clone(), config)?;
        area.helmholtz = Some(HelmholtzField::new(
            positions,
            measurements,
            helmholtz_config,
        )?);
        area.enforce_convex_hull_support = true;
        Ok(area)
    }

    /// Convenience constructor for [`Self::new_helmholtz`] with default configs.
    pub fn with_helmholtz_default(
        positions: Vec<[f64; D]>,
        measurements: Vec<Vec<Curve>>,
    ) -> Result<Self> {
        Self::new_helmholtz(
            positions,
            measurements,
            ListeningAreaInterpolatorConfig::default(),
            HelmholtzFieldConfig::default(),
        )
    }

    /// Number of subwoofers / drivers.
    pub fn num_subs(&self) -> usize {
        self.num_subs
    }

    /// Number of calibration positions K.
    pub fn num_positions(&self) -> usize {
        self.num_positions
    }

    /// Calibration positions, indexed `[k]`.
    pub fn positions(&self) -> &[[f64; D]] {
        &self.positions
    }

    /// Axis-aligned bounding box `(lo, hi)` per axis derived from the
    /// calibration positions. Useful as a default for prior bounds.
    pub fn bounding_box(&self) -> [(f64, f64); D] {
        let mut bounds = [(f64::INFINITY, f64::NEG_INFINITY); D];
        for p in &self.positions {
            for i in 0..D {
                if p[i] < bounds[i].0 {
                    bounds[i].0 = p[i];
                }
                if p[i] > bounds[i].1 {
                    bounds[i].1 = p[i];
                }
            }
        }
        bounds
    }

    /// Classify geometric support of `p` (`Measured`, `ConvexHullInterpolated`, or `Extrapolated`)
    /// using `math-delaunay` (2D) or `math-convex-hull` (3D) (§5.3.2.1).
    pub fn classify_support(&self, p: [f64; D]) -> SpatialSupportClass {
        if let Some(ref field) = self.helmholtz {
            field.classify_support(p)
        } else {
            classify_spatial_support(&self.positions, p, DEFAULT_MEASURED_SUPPORT_RADIUS_M)
        }
    }

    /// Returns `true` when `p` lies inside or on the boundary of the convex hull of measured mics.
    pub fn contains_convex_hull(&self, p: [f64; D]) -> bool {
        self.classify_support(p).is_in_hull()
    }

    /// Recommend the next microphone position maximizing ERB-weighted Helmholtz posterior variance
    /// over `band_hz` (e.g. `[20.0, 250.0]`) (§5.3.2.3).
    pub fn recommend_next_mic_position(
        &self,
        candidates: &[[f64; D]],
        band_hz: [f64; 2],
    ) -> Result<Option<HelmholtzNextMicRecommendation<D>>> {
        if let Some(ref field) = self.helmholtz {
            Ok(field.recommend_next_mic_position(candidates, band_hz))
        } else {
            let field = HelmholtzField::new(
                self.positions.clone(),
                self.measurements.clone(),
                HelmholtzFieldConfig::default(),
            )?;
            Ok(field.recommend_next_mic_position(candidates, band_hz))
        }
    }

    /// Returns true when `p` is a supported query: all coordinates finite
    /// and inside the calibration bounding box (inclusive).
    pub fn contains(&self, p: [f64; D]) -> bool {
        if p.iter().any(|coordinate| !coordinate.is_finite()) {
            return false;
        }
        self.bounding_box()
            .iter()
            .zip(p.iter())
            .all(|((lo, hi), x)| *x >= *lo && *x <= *hi)
    }

    /// Interpolate per-sub curves at a query position `p`.
    ///
    /// Uses inverse-distance weighting on log-magnitude (dB SPL is already
    /// log-magnitude) and permutation-invariant complex averaging of
    /// per-bin phase. Returns one [`Curve`] per sub.
    ///
    /// # Legacy support contract
    ///
    /// This method never fails: it panics on a non-finite query and
    /// *extrapolates* with IDW for out-of-support queries. New code should
    /// prefer [`Self::try_interpolate_at`] or
    /// [`Self::interpolate_with_evidence`], which reject non-finite and
    /// out-of-support queries and additionally report per-bin confidence.
    /// Kept infallible so existing downstream quadrature consumers
    /// (which may sample outside the calibration box) keep compiling and
    /// behaving as before.
    pub fn interpolate_at(&self, p: [f64; D]) -> Vec<Curve> {
        if p.iter().any(|coordinate| !coordinate.is_finite()) {
            panic!(
                "ListeningArea::interpolate_at query position must be finite; \
                 use try_interpolate_at for a fallible query"
            );
        }
        // For finite queries the fallible weight computation fails only on
        // numerically degenerate weight totals; collapse to the nearest
        // neighbour then. Out-of-support queries extrapolate with IDW
        // (legacy behavior).
        let weights = match self.idw_weights(p) {
            Ok(weights) => weights,
            Err(_) => self.nearest_weights(p),
        };
        if let Some(ref field) = self.helmholtz
            && let Ok(eval) = field.evaluate(p)
        {
            return eval.curves;
        }
        self.interpolate_core(p, &weights).curves
    }

    /// Fallible interpolation: like [`Self::interpolate_at`] but rejects
    /// non-finite queries and queries outside the calibration bounding box.
    pub fn try_interpolate_at(&self, p: [f64; D]) -> Result<Vec<Curve>> {
        self.interpolate_with_evidence(p)
            .map(|response| response.curves)
    }

    /// Fallible interpolation with support/confidence evidence.
    ///
    /// Returns the interpolated curves plus the IDW weights, the per-bin
    /// phasor resultant magnitude (`confidence`, in `[0, 1]`) and the
    /// per-bin ambiguity flags for every sub. Errors on non-finite or
    /// out-of-support queries.
    pub fn interpolate_with_evidence(&self, p: [f64; D]) -> Result<InterpolatedResponse> {
        if p.iter().any(|coordinate| !coordinate.is_finite()) {
            return Err(AutoeqError::InvalidMeasurement {
                message: "ListeningArea query position must be finite".into(),
            });
        }
        let support_class = self.classify_support(p);
        if self.enforce_convex_hull_support {
            if !support_class.is_in_hull() {
                return Err(AutoeqError::InvalidMeasurement {
                    message: format!(
                        "ListeningArea query position {p:?} is outside the measured convex hull \
                         (classified as {support_class:?}); use interpolate_at to extrapolate instead"
                    ),
                });
            }
        } else if !self.contains(p) {
            let bounds = self.bounding_box();
            return Err(AutoeqError::InvalidMeasurement {
                message: format!(
                    "ListeningArea query position {p:?} is outside the calibration \
                     support {bounds:?}; use interpolate_at to extrapolate instead"
                ),
            });
        }
        let weights = self.idw_weights(p)?;
        let mut resp = self.interpolate_core(p, &weights);
        if let Some(ref field) = self.helmholtz {
            let eval = field.evaluate(p)?;
            resp.curves = eval.curves;
            resp.support_class = eval.support_class;
            resp.helmholtz_variance = Some(eval.posterior_variance);
        }
        Ok(resp)
    }

    /// Shared interpolation core: weighted dB mean for SPL and weighted
    /// circular (complex) mean for phase, plus confidence evidence.
    fn interpolate_core(&self, query: [f64; D], weights: &[f64]) -> InterpolatedResponse {
        let reference_freq = self.measurements[0][0].freq.clone();
        let num_bins = reference_freq.len();
        let threshold = self.config.ambiguity_threshold;

        let mut curves: Vec<Curve> = Vec::with_capacity(self.num_subs);
        let mut confidence: Vec<Array1<f64>> = Vec::with_capacity(self.num_subs);
        let mut phase_ambiguous: Vec<Array1<bool>> = Vec::with_capacity(self.num_subs);
        for sub_idx in 0..self.num_subs {
            let mut spl = Array1::<f64>::zeros(num_bins);
            let mut phase = Array1::<f64>::zeros(num_bins);
            let mut conf = Array1::<f64>::zeros(num_bins);
            let mut ambiguous = Vec::with_capacity(num_bins);

            for bin in 0..num_bins {
                // SPL: weighted mean in dB.
                let mut spl_acc = 0.0_f64;
                for (k, &w) in weights.iter().enumerate() {
                    spl_acc += w * self.measurements[sub_idx][k].spl[bin];
                }
                spl[bin] = spl_acc;

                // Phase: weighted circular mean via the precomputed unit
                // phasors. The sum is order-independent, so no
                // calibration point is privileged as an unwrap reference.
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for (k, &w) in weights.iter().enumerate() {
                    re += w * self.phasor_re[sub_idx][k][bin];
                    im += w * self.phasor_im[sub_idx][k][bin];
                }
                let resultant = re.hypot(im);
                // atan2(0, 0) is defined as 0: deterministic under total
                // cancellation; the bin is flagged ambiguous below.
                phase[bin] = wrap_degrees(im.atan2(re).to_degrees());
                conf[bin] = resultant;
                ambiguous.push(resultant < threshold);
            }

            curves.push(Curve {
                freq: reference_freq.clone(),
                spl,
                phase: Some(phase),
                ..Default::default()
            });
            confidence.push(conf);
            phase_ambiguous.push(Array1::from_vec(ambiguous));
        }

        InterpolatedResponse {
            curves,
            weights: weights.to_vec(),
            confidence,
            phase_ambiguous,
            support_class: self.classify_support(query),
            helmholtz_variance: None,
        }
    }

    /// Fallible IDW weights: errors on non-finite queries and on
    /// numerically degenerate weight totals. Never falls back to uniform
    /// weights: every calibration point keeps its distance-derived share.
    fn idw_weights(&self, p: [f64; D]) -> Result<Vec<f64>> {
        if p.iter().any(|coordinate| !coordinate.is_finite()) {
            return Err(AutoeqError::InvalidMeasurement {
                message: "ListeningArea query position must be finite".into(),
            });
        }
        let weights = self.idw_weights_unchecked(p)?;
        Ok(weights)
    }

    /// Raw IDW weights for a finite query; errors only on a degenerate
    /// (non-finite or non-positive) weight total.
    fn idw_weights_unchecked(&self, p: [f64; D]) -> Result<Vec<f64>> {
        let eps = self.config.epsilon.max(0.0);
        let power = self.config.idw_power;
        let mut weights: Vec<f64> = Vec::with_capacity(self.num_positions);

        // If the query point is on a calibration point (within eps), collapse
        // to that point exactly to avoid floating-point noise.
        for pk in &self.positions {
            let mut d2 = 0.0_f64;
            for i in 0..D {
                let dx = pk[i] - p[i];
                d2 += dx * dx;
            }
            let d = d2.sqrt();
            if d <= eps {
                let mut w = vec![0.0_f64; self.num_positions];
                let idx = self
                    .positions
                    .iter()
                    .position(|q| q == pk)
                    .expect("pk is one of self.positions");
                w[idx] = 1.0;
                return Ok(w);
            }
            weights.push(1.0 / (d + eps).powf(power));
        }

        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(AutoeqError::InvalidMeasurement {
                message: "ListeningArea IDW weights are degenerate \
                          (non-finite or non-positive total)"
                    .into(),
            });
        }
        for w in weights.iter_mut() {
            *w /= total;
        }
        Ok(weights)
    }

    /// Deterministic last-resort weights: all mass on the nearest
    /// calibration point. Used only by the legacy infallible path when the
    /// weight total is numerically degenerate.
    fn nearest_weights(&self, p: [f64; D]) -> Vec<f64> {
        let mut best_idx = 0_usize;
        let mut best_d2 = f64::INFINITY;
        for (idx, pk) in self.positions.iter().enumerate() {
            let mut d2 = 0.0_f64;
            for i in 0..D {
                let dx = pk[i] - p[i];
                d2 += dx * dx;
            }
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = idx;
            }
        }
        let mut w = vec![0.0_f64; self.num_positions];
        w[best_idx] = 1.0;
        w
    }
}

impl ListeningArea<2> {
    /// Check whether a point lies in the convex hull of measured positions.
    ///
    /// This geometric check does not establish interpolation accuracy. The
    /// existing bounding-box interpolation policy remains unchanged.
    pub fn contains_measured_hull(&self, point: [f64; 2]) -> bool {
        contains_2d_calibration_hull(&self.positions, point)
    }
}

impl<const D: usize> ListeningArea<D> {
    /// Band-limited interpolation uncertainty at `p`: IDW-weighted SPL
    /// spread across calibration positions plus the ambiguous-bin
    /// fraction scaled by the same spread, plus an exploration term
    /// `exploration_slope_db_per_unit * distance to nearest measured
    /// position`. The exploration term is what sends the operator into
    /// regions where measured variation is locally flat but nothing has
    /// actually been measured; without it an unmeasured feature stays
    /// invisible to the selector. `None` outside support.
    fn band_uncertainty(
        &self,
        p: [f64; D],
        band_hz: [f64; 2],
        exploration_slope_db_per_unit: f64,
    ) -> Option<f64> {
        let evidence = self.interpolate_with_evidence(p).ok()?;
        let reference = &self.measurements[0][0].freq;
        let bins: Vec<usize> = (0..reference.len())
            .filter(|&i| reference[i] >= band_hz[0] && reference[i] <= band_hz[1])
            .collect();
        if bins.is_empty() {
            return None;
        }
        let mut total = 0.0;
        for sub in 0..self.num_subs {
            for &bin in &bins {
                let mean = evidence.curves[sub].spl[bin];
                let variance: f64 = evidence
                    .weights
                    .iter()
                    .enumerate()
                    .map(|(k, w)| w * (self.measurements[sub][k].spl[bin] - mean).powi(2))
                    .sum();
                let ambiguous = f64::from(u8::from(evidence.phase_ambiguous[sub][bin]));
                total += variance.sqrt() * (1.0 + ambiguous);
            }
        }
        let nearest = self
            .positions
            .iter()
            .map(|position| {
                position
                    .iter()
                    .zip(&p)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(f64::INFINITY, f64::min);
        Some(
            total / (self.num_subs * bins.len()) as f64
                + exploration_slope_db_per_unit.max(0.0) * nearest,
        )
    }

    /// Rank candidate next-microphone positions by expected uncertainty
    /// resolved per unit travel. Advisory only: the suggestion follows
    /// estimated interpolation uncertainty inside measured support, and
    /// candidates outside support are skipped rather than extrapolated.
    /// `travel_weight` trades sweep effort against travel (0 = ignore
    /// travel; larger values prefer nearer positions).
    /// `exploration_slope_db_per_unit` is the declared prior spatial
    /// variation (dB per position unit) used to price unmeasured space.
    pub fn rank_next_positions(
        &self,
        candidates: &[[f64; D]],
        current: [f64; D],
        band_hz: [f64; 2],
        travel_weight: f64,
        exploration_slope_db_per_unit: f64,
    ) -> Vec<NextPositionSuggestion<D>> {
        let mut ranked: Vec<_> = candidates
            .iter()
            .filter_map(|&position| {
                let uncertainty =
                    self.band_uncertainty(position, band_hz, exploration_slope_db_per_unit)?;
                let travel = position
                    .iter()
                    .zip(&current)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                Some(NextPositionSuggestion {
                    position,
                    uncertainty,
                    travel,
                    score: uncertainty / (1.0 + travel_weight.max(0.0) * travel),
                })
            })
            .collect();
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
        ranked
    }

    /// The single best next position, if any candidate is in support.
    pub fn suggest_next_position(
        &self,
        candidates: &[[f64; D]],
        current: [f64; D],
        band_hz: [f64; 2],
        travel_weight: f64,
        exploration_slope_db_per_unit: f64,
    ) -> Option<NextPositionSuggestion<D>> {
        self.rank_next_positions(
            candidates,
            current,
            band_hz,
            travel_weight,
            exploration_slope_db_per_unit,
        )
        .into_iter()
        .next()
    }
}
