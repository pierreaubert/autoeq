//! Physics-informed spatial sound-field interpolation & active next-mic guidance (§5.3).
//!
//! Models the low-frequency (`20–300 Hz`) complex acoustic pressure field
//! $p(\mathbf{r}, f) \in \mathbb{C}$ as a zero-mean Gaussian Process whose
//! covariance kernel satisfies the homogeneous Helmholtz equation
//! $\nabla^2 p + k^2 p = 0$ ($k = 2\pi f / c$):
//! - **2D**: $K_{\text{2D}}(\mathbf{r}, \mathbf{r}'; f) = J_0(k \|\mathbf{r} - \mathbf{r}'\|_2)$
//! - **3D** (and 1D line slices embedded in 3D rooms):
//!   $K_{\text{3D}}(\mathbf{r}, \mathbf{r}'; f) = \operatorname{sinc}\bigl(k \|\mathbf{r} - \mathbf{r}'\|_2 / \pi\bigr) = \frac{\sin(k d)}{k d}$
//!
//! Also provides honest geometric support classification
//! ([`SpatialSupportClass`]) over measured microphone coordinates via
//! `math-delaunay` (2D) and `math-convex-hull` (3D Quickhull, with automatic
//! coplanar plane-projection fallback when all 3D mics share ear height).

use crate::analysis::Curve;
use crate::analysis::error::{AutoeqError, Result};
use math_convex_hull::{ConvexHull3D, Vertex};
use math_delaunay::Delaunay;
use nalgebra::{Cholesky, DMatrix, DVector};
use ndarray::Array1;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Default radius (metres) within which a query seat is classified as directly [`SpatialSupportClass::Measured`].
pub const DEFAULT_MEASURED_SUPPORT_RADIUS_M: f64 = 0.05;

/// Default reference speed of sound at 20 °C (m/s).
pub const DEFAULT_HELMHOLTZ_SOUND_SPEED_M_S: f64 = 343.42;

/// Default normalized noise-to-signal ridge regularization $\sigma_n^2$ (`-40 dB`).
pub const DEFAULT_HELMHOLTZ_NOISE_VARIANCE: f64 = 1e-4;

/// Default upper frequency limit (Hz) for Helmholtz wave-kernel interpolation.
pub const DEFAULT_MAX_HELMHOLTZ_FREQ_HZ: f64 = 300.0;

/// Geometric support classification of a query point relative to measured microphones (§5.3.2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialSupportClass {
    /// Query lies within `measured_radius_m` (default `0.05 m`) of a measured microphone.
    Measured,
    /// Query lies inside or on the boundary of the 1D/2D/3D convex hull of measured microphones.
    ConvexHullInterpolated,
    /// Query lies outside the convex hull of measured microphones.
    Extrapolated,
}

impl SpatialSupportClass {
    /// Returns `true` when the point is supported without geometric extrapolation
    /// (`Measured` or `ConvexHullInterpolated`).
    #[must_use]
    pub fn is_in_hull(self) -> bool {
        matches!(self, Self::Measured | Self::ConvexHullInterpolated)
    }
}

/// Configuration for [`HelmholtzField`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HelmholtzFieldConfig {
    /// Speed of sound $c$ in m/s (default `343.42` at `20 °C`).
    pub sound_speed_m_s: f64,
    /// Normalized kernel ridge regularization $\sigma_n^2 > 0$ (default `1e-4`).
    pub noise_variance: f64,
    /// Upper frequency (Hz) of the Helmholtz wave regime (default `300.0`).
    pub max_helmholtz_freq_hz: f64,
    /// Half-width in octaves for smooth blending into IDW above `max_helmholtz_freq_hz`.
    pub transition_octaves: f64,
    /// Distance threshold (m) below which a query is classified [`SpatialSupportClass::Measured`].
    pub measured_radius_m: f64,
}

impl Default for HelmholtzFieldConfig {
    fn default() -> Self {
        Self {
            sound_speed_m_s: DEFAULT_HELMHOLTZ_SOUND_SPEED_M_S,
            noise_variance: DEFAULT_HELMHOLTZ_NOISE_VARIANCE,
            max_helmholtz_freq_hz: DEFAULT_MAX_HELMHOLTZ_FREQ_HZ,
            transition_octaves: 0.5,
            measured_radius_m: DEFAULT_MEASURED_SUPPORT_RADIUS_M,
        }
    }
}

/// Result of evaluating a [`HelmholtzField`] at a query location $\mathbf{r}_*$.
#[derive(Debug, Clone)]
pub struct HelmholtzEvaluation {
    /// Interpolated response curves (SPL dB + phase degrees), one per source/subwoofer.
    pub curves: Vec<Curve>,
    /// Dimensionless posterior spatial variance $\sigma_{\text{Helmholtz}}^2(\mathbf{r}_*, f) \in [0, 1]$ per frequency bin.
    pub posterior_variance: Array1<f64>,
    /// Geometric support class of $\mathbf{r}_*$ relative to the measured microphone array.
    pub support_class: SpatialSupportClass,
}

/// Active next-microphone placement recommendation (§5.3.2.3).
#[derive(Debug, Clone, PartialEq)]
pub struct HelmholtzNextMicRecommendation<const D: usize> {
    /// Candidate microphone position $\mathbf{r}_{\text{next}}$ maximizing ERB-weighted Helmholtz uncertainty.
    pub position: [f64; D],
    /// Integrated ERB-weighted posterior variance $\int w_{\text{ERB}}(f)\,\sigma_{\text{Helmholtz}}^2(\mathbf{r}, f)\,df$.
    pub erb_weighted_variance: f64,
    /// Geometric support class of this candidate relative to existing microphones.
    pub support_class: SpatialSupportClass,
}

/// Euclidean distance $\|\mathbf{a} - \mathbf{b}\|_2$ in $\mathbb{R}^D$.
#[inline]
fn euclidean_distance<const D: usize>(a: &[f64; D], b: &[f64; D]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for i in 0..D {
        let d = a[i] - b[i];
        sum_sq += d * d;
    }
    sum_sq.sqrt()
}

/// Homogeneous Helmholtz covariance kernel $K(\mathbf{r}, \mathbf{r}'; f) \in [-1, 1]$:
/// - For `D == 2`: cylindrical wave Bessel kernel $J_0(k d)$ (`libm::j0`)
/// - For `D != 2`: spherical 3D wave sinc kernel $\frac{\sin(k d)}{k d}$
#[inline]
#[must_use]
pub fn helmholtz_kernel_value<const D: usize>(distance_m: f64, wavenumber_rad_per_m: f64) -> f64 {
    let kd = (wavenumber_rad_per_m * distance_m).abs();
    if kd <= 1e-8 {
        // Taylor expansion:
        // J_0(x) ≈ 1 - x^2 / 4,  sin(x)/x ≈ 1 - x^2 / 6
        if D == 2 {
            1.0 - 0.25 * kd * kd
        } else {
            1.0 - (kd * kd) / 6.0
        }
    } else if D == 2 {
        libm::j0(kd)
    } else {
        kd.sin() / kd
    }
}

/// Check 2D convex-hull containment via `math_delaunay::Delaunay`.
#[must_use]
pub fn point_in_2d_delaunay_hull(points: &[(f64, f64)], query: (f64, f64)) -> bool {
    if !query.0.is_finite()
        || !query.1.is_finite()
        || points.is_empty()
        || points.iter().any(|(x, y)| !x.is_finite() || !y.is_finite())
    {
        return false;
    }
    if points.len() == 1 {
        return ((points[0].0 - query.0).hypot(points[0].1 - query.1)) <= 1e-12;
    }

    let scale = points
        .iter()
        .fold(1.0_f64, |acc, &(x, y)| acc.max(x.abs()).max(y.abs()))
        .max(query.0.abs())
        .max(query.1.abs());
    let eps = 1e-11 * scale * scale;

    let delaunay = Delaunay::from_points(points);
    let hull = delaunay.hull();

    // Collinear or 2-point degenerate hull: check bounding segment along collinear extremes.
    if !delaunay.collinear().is_empty() || hull.len() < 3 {
        let col = if !delaunay.collinear().is_empty() {
            delaunay.collinear()
        } else {
            hull
        };
        if col.is_empty() {
            return false;
        }
        let a = points[col[0]];
        let b = points[*col.last().unwrap_or(&col[0])];
        let cross = (b.0 - a.0) * (query.1 - a.1) - (b.1 - a.1) * (query.0 - a.0);
        let dot = (query.0 - a.0) * (query.0 - b.0) + (query.1 - a.1) * (query.1 - b.1);
        return cross.abs() <= eps && dot <= eps;
    }

    // Non-degenerate 2D convex polygon from `Delaunay::hull()`:
    // Query lies inside/on the convex hull iff all edge half-plane signs agree.
    let mut all_non_neg = true;
    let mut all_non_pos = true;
    for idx in 0..hull.len() {
        let a = points[hull[idx]];
        let b = points[hull[(idx + 1) % hull.len()]];
        let cross = (b.0 - a.0) * (query.1 - a.1) - (b.1 - a.1) * (query.0 - a.0);
        if cross < -eps {
            all_non_neg = false;
        }
        if cross > eps {
            all_non_pos = false;
        }
    }
    all_non_neg || all_non_pos
}

/// Check 3D convex-hull containment via `math_convex_hull::ConvexHull3D`,
/// falling back cleanly to coplanar plane projection + 2D `math_delaunay::Delaunay`
/// when all 3D microphone coordinates lie in a single plane (e.g. constant ear height).
#[must_use]
pub fn point_in_3d_convex_hull(
    positions: &[[f64; 3]],
    query: [f64; 3],
    planar_slab_tolerance_m: f64,
) -> bool {
    if query.iter().any(|c| !c.is_finite())
        || positions.is_empty()
        || positions.iter().flatten().any(|c| !c.is_finite())
    {
        return false;
    }
    let vertices: Vec<Vertex> = positions
        .iter()
        .map(|p| Vertex::new(p[0], p[1], p[2]))
        .collect();
    let qv = Vertex::new(query[0], query[1], query[2]);

    if let Ok(hull) = ConvexHull3D::build(&vertices) {
        let hull_verts = hull.vertices();
        let scale = hull_verts.iter().fold(1.0_f64, |acc, v| {
            acc.max(v.x.abs()).max(v.y.abs()).max(v.z.abs())
        });
        let eps = 1e-9 * scale;
        return !hull
            .faces()
            .iter()
            .any(|face| face.is_visible_from_with_epsilon(&qv, hull_verts, eps));
    }

    // Degenerate (coplanar, collinear, or < 4 points): eigendecompose the 3x3
    // covariance matrix (always 3 eigenvectors regardless of point count).
    let n = positions.len() as f64;
    let mut mean = [0.0_f64; 3];
    for p in positions {
        mean[0] += p[0] / n;
        mean[1] += p[1] / n;
        mean[2] += p[2] / n;
    }
    let mut cov = nalgebra::Matrix3::<f64>::zeros();
    for p in positions {
        let d = [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]];
        for r in 0..3 {
            for c in 0..3 {
                cov[(r, c)] += d[r] * d[c];
            }
        }
    }
    let eig = cov.symmetric_eigen();
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| eig.eigenvalues[b].total_cmp(&eig.eigenvalues[a]));
    let col_vec = |idx: usize| -> [f64; 3] {
        let c = eig.eigenvectors.column(idx);
        [c[0], c[1], c[2]]
    };
    let u1 = col_vec(order[0]);
    let u2 = col_vec(order[1]);
    let normal = col_vec(order[2]);

    let dq = [query[0] - mean[0], query[1] - mean[1], query[2] - mean[2]];
    let out_of_plane = (dq[0] * normal[0] + dq[1] * normal[1] + dq[2] * normal[2]).abs();
    if out_of_plane > planar_slab_tolerance_m.max(1e-6) {
        return false;
    }
    // When collinear (2nd eigenvalue ≈ 0), also bound distance along u2.
    if eig.eigenvalues[order[1]] <= 1e-18 {
        let perp2 = (dq[0] * u2[0] + dq[1] * u2[1] + dq[2] * u2[2]).abs();
        if perp2 > planar_slab_tolerance_m.max(1e-6) {
            return false;
        }
    }

    let proj_2d: Vec<(f64, f64)> = positions
        .iter()
        .map(|p| {
            let d = [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]];
            (
                d[0] * u1[0] + d[1] * u1[1] + d[2] * u1[2],
                d[0] * u2[0] + d[1] * u2[1] + d[2] * u2[2],
            )
        })
        .collect();
    let q_2d = (
        dq[0] * u1[0] + dq[1] * u1[1] + dq[2] * u1[2],
        dq[0] * u2[0] + dq[1] * u2[1] + dq[2] * u2[2],
    );
    point_in_2d_delaunay_hull(&proj_2d, q_2d)
}

/// Classify geometric support of `query` relative to measured microphone `positions` (§5.3.2.1).
#[must_use]
pub fn classify_spatial_support<const D: usize>(
    positions: &[[f64; D]],
    query: [f64; D],
    measured_radius_m: f64,
) -> SpatialSupportClass {
    if D == 0
        || positions.is_empty()
        || query.iter().any(|c| !c.is_finite())
        || positions.iter().flatten().any(|c| !c.is_finite())
    {
        return SpatialSupportClass::Extrapolated;
    }

    let radius = measured_radius_m.max(0.0);
    let min_dist = positions
        .iter()
        .map(|pos| euclidean_distance(pos, &query))
        .fold(f64::INFINITY, f64::min);
    if min_dist < radius || min_dist <= 1e-12 {
        return SpatialSupportClass::Measured;
    }

    let in_hull = match D {
        1 => {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for p in positions {
                lo = lo.min(p[0]);
                hi = hi.max(p[0]);
            }
            let eps = 1e-11 * lo.abs().max(hi.abs()).max(1.0);
            positions.len() >= 2 && query[0] >= lo - eps && query[0] <= hi + eps
        }
        2 => {
            let pts: Vec<(f64, f64)> = positions.iter().map(|p| (p[0], p[1])).collect();
            point_in_2d_delaunay_hull(&pts, (query[0], query[1]))
        }
        3 => {
            let pts: Vec<[f64; 3]> = positions.iter().map(|p| [p[0], p[1], p[2]]).collect();
            point_in_3d_convex_hull(&pts, [query[0], query[1], query[2]], radius.max(1e-3))
        }
        _ => {
            // Higher-D fallback: axis-aligned bounding hyper-box.
            (0..D).all(|axis| {
                let lo = positions
                    .iter()
                    .map(|p| p[axis])
                    .fold(f64::INFINITY, f64::min);
                let hi = positions
                    .iter()
                    .map(|p| p[axis])
                    .fold(f64::NEG_INFINITY, f64::max);
                query[axis] >= lo && query[axis] <= hi
            })
        }
    };

    if in_hull {
        SpatialSupportClass::ConvexHullInterpolated
    } else {
        SpatialSupportClass::Extrapolated
    }
}

/// Precomputed per-frequency Cholesky solver for $(\mathbf{K}(f_b) + \sigma_n^2 \mathbf{I})$.
#[derive(Debug, Clone)]
struct FrequencyBinGpSolver {
    wavenumber: f64,
    cholesky: Cholesky<f64, nalgebra::Dyn>,
    /// Dual weights $\boldsymbol{\alpha}_s = (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1} \mathbf{p}_s \in \mathbb{C}^M$ per source $s$.
    alpha_re: Vec<DVector<f64>>,
    alpha_im: Vec<DVector<f64>>,
}

/// Helmholtz-constrained Gaussian Process interpolator over $M$ microphone positions in $\mathbb{R}^D$.
#[derive(Debug, Clone)]
pub struct HelmholtzField<const D: usize> {
    positions: Vec<[f64; D]>,
    measurements: Vec<Vec<Curve>>,
    freqs: Array1<f64>,
    config: HelmholtzFieldConfig,
    bin_solvers: Vec<FrequencyBinGpSolver>,
}

impl<const D: usize> HelmholtzField<D> {
    /// Build and factorize a [`HelmholtzField`] from `positions` (`[M]`) and
    /// `measurements` (`[num_sources][M]`, each carrying SPL + phase on a shared grid).
    pub fn new(
        positions: Vec<[f64; D]>,
        measurements: Vec<Vec<Curve>>,
        config: HelmholtzFieldConfig,
    ) -> Result<Self> {
        if measurements.is_empty() {
            return Err(AutoeqError::InvalidConfiguration {
                message: "HelmholtzField requires at least one source".into(),
            });
        }
        let num_sources = measurements.len();
        let num_mics = positions.len();
        if num_mics == 0 {
            return Err(AutoeqError::InvalidConfiguration {
                message: "HelmholtzField requires at least one microphone position".into(),
            });
        }
        if positions.iter().flatten().any(|c| !c.is_finite()) {
            return Err(AutoeqError::InvalidConfiguration {
                message: "HelmholtzField microphone positions must be finite".into(),
            });
        }
        if !config.sound_speed_m_s.is_finite() || config.sound_speed_m_s <= 0.0 {
            return Err(AutoeqError::InvalidConfiguration {
                message: "HelmholtzField sound_speed_m_s must be positive and finite".into(),
            });
        }
        if !config.noise_variance.is_finite() || config.noise_variance <= 0.0 {
            return Err(AutoeqError::InvalidConfiguration {
                message: "HelmholtzField noise_variance must be positive and finite".into(),
            });
        }

        let freqs = measurements[0]
            .first()
            .ok_or_else(|| AutoeqError::InvalidConfiguration {
                message: "HelmholtzField source 0 has no microphone curves".into(),
            })?
            .freq
            .clone();
        let num_bins = freqs.len();

        for (src_idx, src_curves) in measurements.iter().enumerate() {
            if src_curves.len() != num_mics {
                return Err(AutoeqError::InvalidConfiguration {
                    message: format!(
                        "HelmholtzField: source {src_idx} has {} curves, expected {num_mics}",
                        src_curves.len()
                    ),
                });
            }
            for (mic_idx, curve) in src_curves.iter().enumerate() {
                curve.validate(&format!("HelmholtzField source {src_idx} mic {mic_idx}"))?;
                let Some(phase) = curve.phase.as_ref() else {
                    return Err(AutoeqError::InvalidMeasurement {
                        message: format!(
                            "HelmholtzField: source {src_idx} mic {mic_idx} is missing phase data"
                        ),
                    });
                };
                if phase.len() != num_bins
                    || !crate::analysis::frequency_grid::same_frequency_grid(&freqs, &curve.freq)
                {
                    return Err(AutoeqError::InvalidMeasurement {
                        message: format!(
                            "HelmholtzField: source {src_idx} mic {mic_idx} frequency/phase grid mismatch"
                        ),
                    });
                }
            }
        }

        // Precompute inter-mic distance matrix once.
        let mut dist_matrix = DMatrix::<f64>::zeros(num_mics, num_mics);
        for i in 0..num_mics {
            for j in (i + 1)..num_mics {
                let d = euclidean_distance(&positions[i], &positions[j]);
                dist_matrix[(i, j)] = d;
                dist_matrix[(j, i)] = d;
            }
        }

        // Factorize (K(f_b) + sigma_n^2 I) and solve dual weights per bin.
        let base_noise = config.noise_variance.max(1e-10);
        let mut bin_solvers = Vec::with_capacity(num_bins);
        for bin in 0..num_bins {
            let f = freqs[bin].max(1.0);
            let k_wave = TAU * f / config.sound_speed_m_s;
            let mut k_mat = DMatrix::<f64>::zeros(num_mics, num_mics);
            for i in 0..num_mics {
                k_mat[(i, i)] = 1.0;
                for j in (i + 1)..num_mics {
                    let val = helmholtz_kernel_value::<D>(dist_matrix[(i, j)], k_wave);
                    k_mat[(i, j)] = val;
                    k_mat[(j, i)] = val;
                }
            }

            // Escalate ridge jitter only if needed for numerical positive-definiteness.
            let mut jitter = base_noise;
            let cholesky = loop {
                let mut reg = k_mat.clone();
                for i in 0..num_mics {
                    reg[(i, i)] += jitter;
                }
                if let Some(chol) = Cholesky::new(reg) {
                    break chol;
                }
                jitter *= 10.0;
                if jitter > 1.0 {
                    let mut diag = DMatrix::<f64>::identity(num_mics, num_mics);
                    diag *= 1.0 + base_noise;
                    break Cholesky::new(diag).expect("scaled identity is SPD");
                }
            };

            let mut alpha_re = Vec::with_capacity(num_sources);
            let mut alpha_im = Vec::with_capacity(num_sources);
            for src_curves in &measurements {
                let mut p_re = DVector::<f64>::zeros(num_mics);
                let mut p_im = DVector::<f64>::zeros(num_mics);
                for (m, curve) in src_curves.iter().enumerate() {
                    let mag = 10.0_f64.powf(curve.spl[bin] / 20.0);
                    let phi = curve.phase.as_ref().expect("validated")[bin].to_radians();
                    p_re[m] = mag * phi.cos();
                    p_im[m] = mag * phi.sin();
                }
                alpha_re.push(cholesky.solve(&p_re));
                alpha_im.push(cholesky.solve(&p_im));
            }

            bin_solvers.push(FrequencyBinGpSolver {
                wavenumber: k_wave,
                cholesky,
                alpha_re,
                alpha_im,
            });
        }

        Ok(Self {
            positions,
            measurements,
            freqs,
            config,
            bin_solvers,
        })
    }

    /// Measured microphone positions.
    #[must_use]
    pub fn positions(&self) -> &[[f64; D]] {
        &self.positions
    }

    /// Frequency grid (Hz).
    #[must_use]
    pub fn frequencies(&self) -> &Array1<f64> {
        &self.freqs
    }

    /// Active configuration.
    #[must_use]
    pub fn config(&self) -> &HelmholtzFieldConfig {
        &self.config
    }

    /// Classify geometric support of `query` relative to this field's microphones.
    #[must_use]
    pub fn classify_support(&self, query: [f64; D]) -> SpatialSupportClass {
        classify_spatial_support(&self.positions, query, self.config.measured_radius_m)
    }

    /// Compute posterior spatial uncertainty $\sigma_{\text{Helmholtz}}^2(\mathbf{r}_*, f) \in [0, 1]$
    /// across all frequency bins at `query`.
    pub fn posterior_variance_spectrum(&self, query: [f64; D]) -> Result<Array1<f64>> {
        if query.iter().any(|c| !c.is_finite()) {
            return Err(AutoeqError::InvalidMeasurement {
                message: "HelmholtzField query position must be finite".into(),
            });
        }
        let num_mics = self.positions.len();
        let dists: Vec<f64> = self
            .positions
            .iter()
            .map(|pos| euclidean_distance(pos, &query))
            .collect();
        let mut k_star = DVector::<f64>::zeros(num_mics);
        let mut var = Array1::<f64>::zeros(self.freqs.len());

        for (bin, solver) in self.bin_solvers.iter().enumerate() {
            for m in 0..num_mics {
                k_star[m] = helmholtz_kernel_value::<D>(dists[m], solver.wavenumber);
            }
            // k_*^T (K + sigma_n^2 I)^{-1} k_* = || L^{-1} k_* ||_2^2
            let v = solver.cholesky.l().solve_lower_triangular(&k_star);
            let explained = v.map_or(0.0, |vec| vec.norm_squared());
            var[bin] = (1.0 - explained).clamp(0.0, 1.0);
        }
        Ok(var)
    }

    /// Evaluate the Helmholtz GP posterior mean complex pressure (converted to SPL dB + phase degrees)
    /// and posterior variance $\sigma_{\text{Helmholtz}}^2(\mathbf{r}_*, f)$ at `query`.
    ///
    /// Above `config.max_helmholtz_freq_hz`, smoothly transitions over `config.transition_octaves`
    /// into inverse-distance-weighted log-magnitude + circular-phasor interpolation so broadband
    /// curves remain well-behaved up to `20 kHz`.
    pub fn evaluate(&self, query: [f64; D]) -> Result<HelmholtzEvaluation> {
        if query.iter().any(|c| !c.is_finite()) {
            return Err(AutoeqError::InvalidMeasurement {
                message: "HelmholtzField query position must be finite".into(),
            });
        }
        let support_class = self.classify_support(query);
        let num_mics = self.positions.len();
        let num_sources = self.measurements.len();
        let num_bins = self.freqs.len();

        let dists: Vec<f64> = self
            .positions
            .iter()
            .map(|pos| euclidean_distance(pos, &query))
            .collect();

        // IDW weights for smooth high-frequency blend above max_helmholtz_freq_hz
        // (and fallback when complex cancellation hits numerical zero).
        let idw_weights: Vec<f64> = if let Some(exact_idx) = dists.iter().position(|&d| d <= 1e-9) {
            let mut w = vec![0.0; num_mics];
            w[exact_idx] = 1.0;
            w
        } else {
            let raw: Vec<f64> = dists.iter().map(|&d| 1.0 / (d + 1e-9).powi(2)).collect();
            let sum: f64 = raw.iter().sum();
            raw.into_iter().map(|w| w / sum.max(1e-30)).collect()
        };

        let mut k_star = DVector::<f64>::zeros(num_mics);
        let mut posterior_variance = Array1::<f64>::zeros(num_bins);
        let mut spl_out = vec![Array1::<f64>::zeros(num_bins); num_sources];
        let mut phase_out = vec![Array1::<f64>::zeros(num_bins); num_sources];

        let f_hi_start = self.config.max_helmholtz_freq_hz.max(20.0);
        let f_hi_end = f_hi_start * 2.0_f64.powf(self.config.transition_octaves.max(0.05));

        for (bin, solver) in self.bin_solvers.iter().enumerate() {
            let f = self.freqs[bin];
            for m in 0..num_mics {
                k_star[m] = helmholtz_kernel_value::<D>(dists[m], solver.wavenumber);
            }
            let v = solver.cholesky.l().solve_lower_triangular(&k_star);
            let explained = v.map_or(0.0, |vec| vec.norm_squared());
            posterior_variance[bin] = (1.0 - explained).clamp(0.0, 1.0);

            // Blend weight: 1.0 in Helmholtz regime (f <= f_hi_start), tapering to 0.0 by f_hi_end.
            let helmholtz_blend = if f <= f_hi_start {
                1.0
            } else if f >= f_hi_end {
                0.0
            } else {
                let t = (f.ln() - f_hi_start.ln()) / (f_hi_end.ln() - f_hi_start.ln());
                0.5 * (1.0 + (std::f64::consts::PI * t).cos())
            };

            for src in 0..num_sources {
                // IDW baseline
                let mut idw_spl = 0.0_f64;
                let mut idw_re = 0.0_f64;
                let mut idw_im = 0.0_f64;
                for (m, &w) in idw_weights.iter().enumerate() {
                    idw_spl += w * self.measurements[src][m].spl[bin];
                    let phi = self.measurements[src][m].phase.as_ref().expect("validated")[bin]
                        .to_radians();
                    idw_re += w * phi.cos();
                    idw_im += w * phi.sin();
                }
                let idw_phase_deg = wrap_deg(idw_im.atan2(idw_re).to_degrees());

                if helmholtz_blend <= 0.0 {
                    spl_out[src][bin] = idw_spl;
                    phase_out[src][bin] = idw_phase_deg;
                } else {
                    let p_hat = Complex64::new(
                        k_star.dot(&solver.alpha_re[src]),
                        k_star.dot(&solver.alpha_im[src]),
                    );
                    let mag = p_hat.norm();
                    // Floor deep destructive nulls at -40 dB below local IDW mean so log10 never underflows.
                    let min_mag = 10.0_f64.powf((idw_spl - 40.0) / 20.0).max(1e-12);
                    let gp_spl = 20.0 * mag.max(min_mag).log10();
                    let gp_phase_deg = if mag > 1e-12 {
                        wrap_deg(p_hat.im.atan2(p_hat.re).to_degrees())
                    } else {
                        idw_phase_deg
                    };

                    if helmholtz_blend >= 1.0 {
                        spl_out[src][bin] = gp_spl;
                        phase_out[src][bin] = gp_phase_deg;
                    } else {
                        spl_out[src][bin] =
                            helmholtz_blend * gp_spl + (1.0 - helmholtz_blend) * idw_spl;
                        let gp_rad = gp_phase_deg.to_radians();
                        let idw_rad = idw_phase_deg.to_radians();
                        let re = helmholtz_blend * gp_rad.cos()
                            + (1.0 - helmholtz_blend) * idw_rad.cos();
                        let im = helmholtz_blend * gp_rad.sin()
                            + (1.0 - helmholtz_blend) * idw_rad.sin();
                        phase_out[src][bin] = wrap_deg(im.atan2(re).to_degrees());
                    }
                }
            }
        }

        let curves = spl_out
            .into_iter()
            .zip(phase_out)
            .map(|(spl, phase)| Curve {
                freq: self.freqs.clone(),
                spl,
                phase: Some(phase),
                ..Default::default()
            })
            .collect();

        Ok(HelmholtzEvaluation {
            curves,
            posterior_variance,
            support_class,
        })
    }

    /// Compute ERB-weighted posterior spatial uncertainty
    /// $\int_{f_{\min}}^{f_{\max}} w_{\text{ERB}}(f)\,\sigma_{\text{Helmholtz}}^2(\mathbf{r}, f)\,df$
    /// at a candidate microphone location (§5.3.2.3).
    pub fn erb_weighted_uncertainty(&self, candidate: [f64; D], band_hz: [f64; 2]) -> Option<f64> {
        if band_hz[1] <= band_hz[0] || candidate.iter().any(|c| !c.is_finite()) {
            return None;
        }
        let var = self.posterior_variance_spectrum(candidate).ok()?;
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for i in 0..self.freqs.len() {
            let f = self.freqs[i];
            if f < band_hz[0] || f > band_hz[1] {
                continue;
            }
            let df = if self.freqs.len() == 1 {
                1.0
            } else if i == 0 {
                (self.freqs[1] - f).max(0.0)
            } else if i + 1 == self.freqs.len() {
                (f - self.freqs[i - 1]).max(0.0)
            } else {
                0.5 * (self.freqs[i + 1] - self.freqs[i - 1]).max(0.0)
            };
            // Glasberg & Moore (1990) ERB bandwidth: ERB(f) = 24.7 * (4.37 * f/1000 + 1)
            let erb_hz = 24.7 * (4.37 * f / 1000.0 + 1.0);
            let w_erb = df / erb_hz.max(1.0);
            num += w_erb * var[i];
            den += w_erb;
        }
        (den > 0.0).then_some(num / den)
    }

    /// Rank candidate next-microphone positions inside the user's declared listening zone $\mathcal{A}$
    /// by descending $\int_{f_{\min}}^{f_{\max}} w_{\text{ERB}}(f)\,\sigma_{\text{Helmholtz}}^2(\mathbf{r}, f)\,df$.
    #[must_use]
    pub fn rank_next_mic_positions(
        &self,
        candidates: &[[f64; D]],
        band_hz: [f64; 2],
    ) -> Vec<HelmholtzNextMicRecommendation<D>> {
        let mut ranked: Vec<_> = candidates
            .iter()
            .filter_map(|&position| {
                let erb_weighted_variance = self.erb_weighted_uncertainty(position, band_hz)?;
                let support_class = self.classify_support(position);
                Some(HelmholtzNextMicRecommendation {
                    position,
                    erb_weighted_variance,
                    support_class,
                })
            })
            .collect();
        ranked.sort_by(|a, b| b.erb_weighted_variance.total_cmp(&a.erb_weighted_variance));
        ranked
    }

    /// Recommend the single most informative next microphone coordinate $\mathbf{r}_{\text{next}} \in \mathcal{A}$
    /// maximizing $\int_{20}^{250} w_{\text{ERB}}(f)\,\sigma_{\text{Helmholtz}}^2(\mathbf{r}, f)\,df$ (§5.3.2.3).
    #[must_use]
    pub fn recommend_next_mic_position(
        &self,
        candidates: &[[f64; D]],
        band_hz: [f64; 2],
    ) -> Option<HelmholtzNextMicRecommendation<D>> {
        self.rank_next_mic_positions(candidates, band_hz)
            .into_iter()
            .next()
    }
}

#[inline]
fn wrap_deg(deg: f64) -> f64 {
    deg - 360.0 * (deg / 360.0).round()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::listening_area::{ListeningArea, ListeningAreaInterpolatorConfig};

    /// Analytical 3D rectangular-room modal Green's function for `(Lx, Ly, Lz)`
    /// driven by a corner subwoofer at `source_pos`.
    fn synthetic_3d_modal_curve(
        room_dims: [f64; 3],
        source_pos: [f64; 3],
        mic_pos: [f64; 3],
        freqs: &Array1<f64>,
        sound_speed: f64,
        damping: f64,
    ) -> Curve {
        let [lx, ly, lz] = room_dims;
        let [sx, sy, sz] = source_pos;
        let [x, y, z] = mic_pos;

        let mut modes = Vec::new();
        for nx in 0..=4 {
            let eps_x = if nx == 0 { 1.0 } else { 2.0 };
            let cx = (nx as f64 * std::f64::consts::PI * x / lx).cos()
                * (nx as f64 * std::f64::consts::PI * sx / lx).cos();
            for ny in 0..=4 {
                let eps_y = if ny == 0 { 1.0 } else { 2.0 };
                let cy = (ny as f64 * std::f64::consts::PI * y / ly).cos()
                    * (ny as f64 * std::f64::consts::PI * sy / ly).cos();
                for nz in 0..=2 {
                    if nx == 0 && ny == 0 && nz == 0 {
                        continue;
                    }
                    let eps_z = if nz == 0 { 1.0 } else { 2.0 };
                    let cz = (nz as f64 * std::f64::consts::PI * z / lz).cos()
                        * (nz as f64 * std::f64::consts::PI * sz / lz).cos();
                    let km = std::f64::consts::PI
                        * ((nx as f64 / lx).powi(2)
                            + (ny as f64 / ly).powi(2)
                            + (nz as f64 / lz).powi(2))
                        .sqrt();
                    modes.push((km, eps_x * eps_y * eps_z * cx * cy * cz));
                }
            }
        }

        let mut spl = Array1::<f64>::zeros(freqs.len());
        let mut phase = Array1::<f64>::zeros(freqs.len());
        for (i, &f) in freqs.iter().enumerate() {
            let k = TAU * f / sound_speed;
            let mut acc = Complex64::new(0.0, 0.0);
            for &(km, weight) in &modes {
                let denom = Complex64::new(km * km - k * k, -damping * km * k);
                acc += weight / denom;
            }
            spl[i] = 80.0 + 20.0 * acc.norm().max(1e-9).log10();
            phase[i] = wrap_deg(acc.im.atan2(acc.re).to_degrees());
        }

        Curve {
            freq: freqs.clone(),
            spl,
            phase: Some(phase),
            ..Default::default()
        }
    }

    #[test]
    fn spatial_support_classification_distinguishes_measured_hull_and_aabb_corners() {
        // Diamond microphone layout inside [0, 2] x [0, 2]:
        // AABB corners like (0.1, 0.1) lie inside the bounding box but OUTSIDE the convex hull!
        let mics_2d = vec![[1.0, 0.0], [2.0, 1.0], [1.0, 2.0], [0.0, 1.0]];
        assert_eq!(
            classify_spatial_support(&mics_2d, [1.02, 0.01], 0.05),
            SpatialSupportClass::Measured
        );
        assert_eq!(
            classify_spatial_support(&mics_2d, [1.0, 1.0], 0.05),
            SpatialSupportClass::ConvexHullInterpolated
        );
        assert_eq!(
            classify_spatial_support(&mics_2d, [0.1, 0.1], 0.05),
            SpatialSupportClass::Extrapolated
        );

        // 3D volumetric tetrahedron + coplanar 3D sofa plane
        let tetra_3d = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        assert_eq!(
            classify_spatial_support(&tetra_3d, [0.2, 0.2, 0.2], 0.05),
            SpatialSupportClass::ConvexHullInterpolated
        );
        assert_eq!(
            classify_spatial_support(&tetra_3d, [0.8, 0.8, 0.8], 0.05),
            SpatialSupportClass::Extrapolated
        );

        // Coplanar 3D sofa array at ear height z = 1.15 m
        let coplanar_3d = vec![
            [2.0, 1.0, 1.15],
            [3.0, 1.0, 1.15],
            [3.0, 2.0, 1.15],
            [2.0, 2.0, 1.15],
        ];
        assert_eq!(
            classify_spatial_support(&coplanar_3d, [2.5, 1.5, 1.16], 0.05),
            SpatialSupportClass::ConvexHullInterpolated
        );
        assert_eq!(
            classify_spatial_support(&coplanar_3d, [2.5, 1.5, 1.45], 0.05),
            SpatialSupportClass::Extrapolated
        );
    }

    #[test]
    fn helmholtz_gp_reconstructs_3d_modal_sofa_field_within_1_5db_and_guides_next_mic_monotonically()
     {
        // §5.3.4 verification gate:
        // 3D rectangular room (5.4 m x 4.2 m x 2.7 m) with sofa straddling the axial nodal
        // region around x = Lx / 2 = 2.7 m, y = Ly / 2 = 2.1 m across 20–200 Hz.
        let room = [5.4, 4.2, 2.7];
        let sub_pos = [0.35, 0.40, 0.35];
        let c = DEFAULT_HELMHOLTZ_SOUND_SPEED_M_S;
        let damping = 0.025; // lightly damped domestic room modes
        let freqs = Array1::linspace(20.0, 200.0, 73);

        // 5 calibration mics placed around the 3-seat sofa (`0.68 m x 0.44 m x 0.16 m`),
        // straddling the odd-mode pressure node along `x = 2.70 m, y = 2.10 m`:
        let mics_5 = vec![
            [2.36, 1.88, 1.06],
            [3.04, 1.88, 1.06],
            [3.04, 2.32, 1.22],
            [2.36, 2.32, 1.22],
            [2.52, 2.10, 1.14],
        ];
        let held_out_seats = vec![
            [2.70, 2.10, 1.14],
            [2.68, 2.04, 1.12],
            [2.72, 2.16, 1.16],
            [2.70, 2.18, 1.15],
        ];

        let mic_curves: Vec<Curve> = mics_5
            .iter()
            .map(|&pos| synthetic_3d_modal_curve(room, sub_pos, pos, &freqs, c, damping))
            .collect();

        let field = HelmholtzField::new(
            mics_5.clone(),
            vec![mic_curves.clone()],
            HelmholtzFieldConfig {
                sound_speed_m_s: c,
                noise_variance: 2e-5,
                ..Default::default()
            },
        )
        .expect("HelmholtzField builds");
        let idw_area = ListeningArea::new(
            mics_5.clone(),
            vec![mic_curves],
            ListeningAreaInterpolatorConfig::default(),
        )
        .expect("IDW ListeningArea builds");

        let mut gp_sq_errors = Vec::new();
        let mut idw_sq_errors = Vec::new();
        for &seat in &held_out_seats {
            assert_eq!(
                field.classify_support(seat),
                SpatialSupportClass::ConvexHullInterpolated
            );
            let truth = synthetic_3d_modal_curve(room, sub_pos, seat, &freqs, c, damping);
            let gp_eval = field.evaluate(seat).expect("GP evaluation");
            let idw_eval = idw_area.interpolate_at(seat);
            for bin in 0..freqs.len() {
                gp_sq_errors.push((gp_eval.curves[0].spl[bin] - truth.spl[bin]).powi(2));
                idw_sq_errors.push((idw_eval[0].spl[bin] - truth.spl[bin]).powi(2));
            }
        }
        let gp_rms_db = (gp_sq_errors.iter().sum::<f64>() / gp_sq_errors.len() as f64).sqrt();
        let idw_rms_db = (idw_sq_errors.iter().sum::<f64>() / idw_sq_errors.len() as f64).sqrt();

        assert!(
            gp_rms_db < 1.5,
            "5-mic Helmholtz GP should reconstruct held-out sofa seats within < 1.5 dB RMS below 200 Hz, got {gp_rms_db:.3} dB"
        );
        assert!(
            idw_rms_db > 4.5,
            "wave-blind IDW across standing-wave nodal zone should exceed 4.5 dB RMS, got {idw_rms_db:.3} dB"
        );

        // Part 2 of §5.3.4: Active next-mic guidance reduces worst-seat error monotonically
        // across candidate sofa seats as microphones are added one by one!
        let mut sofa_candidates = Vec::new();
        for ix in 0..=4 {
            for iy in 0..=2 {
                let x = 2.35 + 0.175 * ix as f64;
                let y = 1.90 + 0.20 * iy as f64;
                let z = 1.10 + 0.04 * iy as f64;
                sofa_candidates.push([x, y, z]);
            }
        }
        let candidate_truths: Vec<Curve> = sofa_candidates
            .iter()
            .map(|&p| synthetic_3d_modal_curve(room, sub_pos, p, &freqs, c, damping))
            .collect();

        // Start with 2 extreme corners of the sofa and actively add 4 guided mics.
        let mut active_mics = vec![sofa_candidates[0], *sofa_candidates.last().unwrap()];
        let mut prev_worst_rms = f64::INFINITY;
        for step in 0..4 {
            let curves: Vec<Curve> = active_mics
                .iter()
                .map(|&p| synthetic_3d_modal_curve(room, sub_pos, p, &freqs, c, damping))
                .collect();
            let active_field = HelmholtzField::new(
                active_mics.clone(),
                vec![curves],
                HelmholtzFieldConfig {
                    sound_speed_m_s: c,
                    noise_variance: 2e-5,
                    ..Default::default()
                },
            )
            .unwrap();

            let worst_rms = sofa_candidates
                .iter()
                .zip(candidate_truths.iter())
                .map(|(&seat, truth)| {
                    let pred = &active_field.evaluate(seat).unwrap().curves[0];
                    let mse = pred
                        .spl
                        .iter()
                        .zip(truth.spl.iter())
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        / freqs.len() as f64;
                    mse.sqrt()
                })
                .fold(0.0_f64, f64::max);

            assert!(
                worst_rms < prev_worst_rms,
                "active next-mic step {step} should reduce worst-seat RMS monotonically: prev={prev_worst_rms:.3} dB, now={worst_rms:.3} dB"
            );
            prev_worst_rms = worst_rms;

            let next = active_field
                .recommend_next_mic_position(&sofa_candidates, [20.0, 200.0])
                .expect("next mic recommendation");
            active_mics.push(next.position);
        }
    }
}
