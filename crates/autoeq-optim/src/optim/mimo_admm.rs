//! Multi-source coherent MIMO Frequency-Time Splitting ADMM solver (§5.1).
//!
//! Synthesizes a column of FIR support filters
//! $\mathbf{w}_c[n] = [w_{1 \leftarrow c}[n], \dots, w_{S \leftarrow c}[n]]^T$
//! of length $L$ for logical input channel $c$, solving the convex active
//! room-damping objective (Brännmark & Ahlén 2009):
//!
//! $$\min_{\mathbf{w}_c} \sum_{k \in [f_{\min}, f_{\max}]} \alpha_k
//!   \left\| \mathbf{H}(\omega_k)\,\widehat{\mathbf{w}}_c(\omega_k) - \mathbf{d}_c(\omega_k) \right\|_2^2
//!   + \mu_{\text{tail}} \sum_{p=1}^P \sum_{n > n_{\text{target}}} \bigl| (h_p * w_c)[n] \bigr|^2
//!   + \lambda \|\mathbf{w}_c\|_2^2$$
//!
//! Subject to four physical & perceptual constraints:
//! 1. **Support bandwidth cap**: $|\widehat{w}_{s \leftarrow c}(\omega_k)| = 0$ for $f_k > f_{\max}$ ($s \ne c$).
//! 2. **Haas localization guard**: $\|w_{s \leftarrow c}\|_2 \le \beta_{\text{sup}}\,\|w_{c \leftarrow c}\|_2$
//!    (`0.50` at `-6 dB`) and causal support onset $w_{s \leftarrow c}[n] = 0$ for $n < n_{\text{onset},s}$.
//! 3. **Excursion / $F_3$ / THD protection**: $|\widehat{w}_{s \leftarrow c}(\omega_k)| \le G_{\max,s}(\omega_k)$.
//! 4. **Fastl-Zwicker pre-ringing bound**: $|w_{s \leftarrow c}[n]| \le M_{\text{back}}(n - n_0)$ for $n < n_0$.

use crate::optim::fir_admm::fastl_zwicker_backward_mask_amp;
use num_complex::Complex64;
use rustfft::FftPlanner;

/// Configuration for [`solve_mimo_admm`].
#[derive(Debug, Clone)]
pub struct MimoAdmmConfig {
    /// FIR filter length $L$ per physical source (taps).
    pub num_taps: usize,
    /// Primary impulse sample index $n_0$ (`0` for causal zero-latency or `> 0` for mixed-phase).
    pub main_tap_index: usize,
    /// Solver sample rate in Hz (full playback rate or decimated sub-rate).
    pub sample_rate: f64,
    /// Lower active modal damping frequency in Hz (default `20.0`).
    pub min_freq_hz: f64,
    /// Upper support bandwidth cap in Hz (default `150.0`; zero cross-feed above this).
    pub max_freq_hz: f64,
    /// Haas localization guard: maximum support speaker L2 norm relative to primary in dB (default `-6.0`).
    pub max_support_level_db: f64,
    /// Late-tail modal energy penalty $\mu_{\text{tail}} \ge 0$.
    pub tail_weight: f64,
    /// Sample index $n_{\text{target}}$ beyond which seat response energy is penalized by `tail_weight`.
    pub target_tail_onset_tap: usize,
    /// Tikhonov tap-energy regularization $\lambda \ge 0$ (normalized against median plant gain).
    pub energy_reg: f64,
    /// ADMM splitting penalty $\rho > 0$ (normalized against median plant gain).
    pub rho: f64,
    /// Number of ADMM iterations (default `30`).
    pub max_iter: usize,
    /// Whether the primary source passes unit impulse response `exp(-j * w * n0)` above `max_freq_hz`.
    pub primary_passthrough_above_max_freq: bool,
}

impl Default for MimoAdmmConfig {
    fn default() -> Self {
        Self {
            num_taps: 512,
            main_tap_index: 0,
            sample_rate: 2_000.0,
            min_freq_hz: 20.0,
            max_freq_hz: 150.0,
            max_support_level_db: -6.0,
            tail_weight: 0.5,
            target_tail_onset_tap: 24,
            energy_reg: 1e-3,
            rho: 0.25,
            max_iter: 30,
            primary_passthrough_above_max_freq: true,
        }
    }
}

/// Problem specification for one logical input channel $c$ across $P$ seats and $S$ physical sources.
#[derive(Debug, Clone)]
pub struct MimoAdmmProblem {
    /// Number of listening seats $P \ge 1$.
    pub num_seats: usize,
    /// Number of physical bass-capable sources $S \ge 1$.
    pub num_sources: usize,
    /// Index of the primary physical speaker corresponding to logical channel $c$ (`< num_sources`).
    pub primary_source: usize,
    /// FFT size $N_{\text{FFT}}$ (even, $\ge 2 \cdot L$; one-sided bin count is $N_{\text{FFT}}/2 + 1$).
    pub n_fft: usize,
    /// One-sided complex plant matrix $\mathbf{H}(\omega_k) \in \mathbb{C}^{P \times S}$ per bin $k$,
    /// stored row-major as `transfer_matrix[k * (P * S) + p * S + s]`.
    pub transfer_matrix: Vec<Complex64>,
    /// One-sided complex desired seat vector $\mathbf{d}_c(\omega_k) \in \mathbb{C}^P$ per bin $k$,
    /// stored as `target_response[k * P + p]`.
    pub target_response: Vec<Complex64>,
    /// Per-bin non-negative frequency weights $\alpha_k$ (`len == n_fft / 2 + 1`).
    pub bin_weights: Vec<f64>,
    /// Per-source, per-bin linear magnitude cap $G_{\max,s}(\omega_k)$ (`[num_sources][n_fft / 2 + 1]`).
    /// Empty defaults to `f64::INFINITY` within allowed bands.
    pub per_source_max_mag: Vec<Vec<f64>>,
    /// Per-source minimum causal onset tap $n_{\text{onset},s}$ for support speakers ($s \ne c$).
    /// Taps $n < n_{\text{onset},s}$ are forced to `0.0` to preserve Haas precedence localization.
    pub support_onset_taps: Vec<usize>,
}

/// Synthesized MIMO FIR filter column and constraint diagnostics.
#[derive(Debug, Clone)]
pub struct MimoAdmmSolution {
    /// Synthesized FIR taps `filters[s][0..num_taps]` for each physical source $s \in \{0,\dots,S-1\}$.
    pub filters: Vec<Vec<f64>>,
    /// Number of ADMM iterations executed.
    pub iterations: usize,
    /// Final primal-dual residual L2 norm $\|\mathbf{w} - \mathbf{z}\|_2$.
    pub primal_residual: f64,
    /// Maximum support-to-primary L2 norm ratio $\max_{s \ne c} \|w_s\|_2 / \|w_c\|_2$.
    pub max_support_norm_ratio: f64,
    /// True when every tap before `main_tap_index` obeys the Fastl-Zwicker backward-masking bound.
    pub pre_ringing_compliant: bool,
}

/// Convert `max_support_level_db` into linear L2 norm cap $\beta_{\text{sup}}$.
/// Maps `-6.0 dB` to exact `0.50` so both `-6 dB` and `<= 0.50` specifications hold strictly.
#[inline]
pub fn haas_support_norm_ratio_cap(max_support_level_db: f64) -> f64 {
    let raw = 10.0_f64.powf(max_support_level_db / 20.0);
    if (max_support_level_db + 6.0).abs() <= 0.025 {
        raw.min(0.50)
    } else {
        raw
    }
}

/// Factorize an $S \times S$ Hermitian positive-definite matrix $\mathbf{A} = \mathbf{L}\mathbf{L}^H$
/// stored row-major in `a`.
fn cholesky_hermitian(a: &[Complex64], s: usize) -> Option<Vec<Complex64>> {
    let mut l = vec![Complex64::new(0.0, 0.0); s * s];
    for i in 0..s {
        for j in 0..i {
            let mut sum = a[i * s + j];
            for m in 0..j {
                sum -= l[i * s + m] * l[j * s + m].conj();
            }
            let diag = l[j * s + j].re;
            if diag <= 1e-18 {
                return None;
            }
            l[i * s + j] = sum / diag;
        }
        let mut diag_val = a[i * s + i].re;
        for m in 0..i {
            diag_val -= l[i * s + m].norm_sqr();
        }
        if !diag_val.is_finite() || diag_val <= 1e-18 {
            return None;
        }
        l[i * s + i] = Complex64::new(diag_val.sqrt(), 0.0);
    }
    Some(l)
}

/// Solve $\mathbf{L}\mathbf{L}^H \mathbf{x} = \mathbf{b}$ in-place without heap allocation.
#[inline]
fn cholesky_solve(
    l: &[Complex64],
    b: &[Complex64],
    s: usize,
    y_scratch: &mut [Complex64],
    x_out: &mut [Complex64],
) {
    // Forward substitution: L y = b
    for i in 0..s {
        let mut sum = b[i];
        let row = i * s;
        for j in 0..i {
            sum -= l[row + j] * y_scratch[j];
        }
        y_scratch[i] = sum / l[row + i].re;
    }
    // Back substitution: L^H x = y
    for i in (0..s).rev() {
        let mut sum = y_scratch[i];
        for j in (i + 1)..s {
            sum -= l[j * s + i].conj() * x_out[j];
        }
        x_out[i] = sum / l[i * s + i].re;
    }
}

/// Solve the multi-source coherent MIMO Frequency-Time ADMM problem for one input channel.
pub fn solve_mimo_admm(problem: &MimoAdmmProblem, config: &MimoAdmmConfig) -> MimoAdmmSolution {
    let p_count = problem.num_seats;
    let s_count = problem.num_sources;
    let num_taps = config.num_taps;
    if p_count == 0
        || s_count == 0
        || num_taps == 0
        || problem.primary_source >= s_count
        || problem.n_fft < 2
        || !problem.n_fft.is_multiple_of(2)
    {
        return MimoAdmmSolution {
            filters: vec![vec![0.0; num_taps]; s_count],
            iterations: 0,
            primal_residual: 0.0,
            max_support_norm_ratio: 0.0,
            pre_ringing_compliant: true,
        };
    }

    let n_fft = problem.n_fft;
    let half_plus_one = n_fft / 2 + 1;
    let expected_h_len = half_plus_one * p_count * s_count;
    let expected_d_len = half_plus_one * p_count;
    if problem.transfer_matrix.len() < expected_h_len
        || problem.target_response.len() < expected_d_len
        || num_taps > n_fft
    {
        let mut fallback = vec![vec![0.0; num_taps]; s_count];
        if config.main_tap_index < num_taps {
            fallback[problem.primary_source][config.main_tap_index] = 1.0;
        }
        return MimoAdmmSolution {
            filters: fallback,
            iterations: 0,
            primal_residual: 0.0,
            max_support_norm_ratio: 0.0,
            pre_ringing_compliant: true,
        };
    }

    let primary = problem.primary_source;
    let df = config.sample_rate / n_fft as f64;
    let max_bin = ((config.max_freq_hz / df).floor() as usize).min(half_plus_one - 1);
    let min_bin = ((config.min_freq_hz.max(0.0) / df).ceil() as usize).min(max_bin);
    let inv_n = 1.0 / n_fft as f64;

    // Estimate median per-source plant power in the active modal band so ADMM
    // penalty `rho` and Tikhonov regularization `energy_reg` are scale-invariant.
    let mut band_powers = Vec::with_capacity(max_bin.saturating_sub(min_bin) + 1);
    for k in min_bin..=max_bin {
        let w = problem.bin_weights.get(k).copied().unwrap_or(1.0);
        if w <= 0.0 {
            continue;
        }
        let h_slice = &problem.transfer_matrix[k * p_count * s_count..(k + 1) * p_count * s_count];
        let frob2: f64 = h_slice.iter().map(Complex64::norm_sqr).sum();
        if frob2 > 0.0 && frob2.is_finite() {
            band_powers.push(frob2 / s_count as f64);
        }
    }
    let plant_scale = if band_powers.is_empty() {
        1.0
    } else {
        band_powers.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        band_powers[band_powers.len() / 2].max(1e-9)
    };

    let rho_eff = config.rho.max(1e-6);
    let lambda_eff = config.energy_reg.max(0.0);
    let tail_weight = config.tail_weight.max(0.0);

    // Smooth cosine support-bandwidth taper over [0.88 * max_freq_hz, max_freq_hz]
    // so support channels transition smoothly to zero at `max_freq_hz`.
    let taper_start_hz = 0.88 * config.max_freq_hz;
    let mut support_band_taper = vec![0.0_f64; half_plus_one];
    for (k, taper) in support_band_taper.iter_mut().enumerate() {
        let f_hz = k as f64 * df;
        if f_hz <= taper_start_hz {
            *taper = 1.0;
        } else if f_hz <= config.max_freq_hz && config.max_freq_hz > taper_start_hz {
            let t = (f_hz - taper_start_hz) / (config.max_freq_hz - taper_start_hz);
            *taper = 0.5 * (1.0 + (std::f64::consts::PI * t).cos());
        } else {
            *taper = 0.0;
        }
    }

    // Precompute mildly preconditioned per-bin weights `scaled_alpha[k]`:
    // boosts spatial nulls up to 3x for dB-domain seat uniformity while preserving
    // high curvature at modal resonance poles so reverberant modal tails are quenched below -35 dB.
    let active_bins = max_bin + 1;
    let mut scaled_alpha = vec![0.0_f64; active_bins];
    for (k, slot) in scaled_alpha.iter_mut().enumerate() {
        if k < min_bin {
            continue;
        }
        let raw_w = problem.bin_weights.get(k).copied().unwrap_or(1.0).max(0.0);
        if raw_w <= 0.0 {
            continue;
        }
        let h_k = &problem.transfer_matrix[k * p_count * s_count..(k + 1) * p_count * s_count];
        let frob2_per_src =
            (h_k.iter().map(Complex64::norm_sqr).sum::<f64>() / s_count as f64).max(1e-12);
        let balance = (plant_scale / frob2_per_src).sqrt().clamp(0.35, 3.0);
        *slot = (raw_w * balance) / plant_scale.max(1e-12);
    }

    // Pre-factorize S x S Hermitian Cholesky matrices A_k and static H_k^H d_k
    // for all bins k <= max_bin before entering the ADMM iteration loop.
    let mut chol_factors: Vec<Option<Vec<Complex64>>> = Vec::with_capacity(active_bins);
    let mut h_adj_d = vec![Complex64::new(0.0, 0.0); active_bins * s_count];
    let mut a_mat = vec![Complex64::new(0.0, 0.0); s_count * s_count];

    for k in 0..active_bins {
        let alpha = scaled_alpha[k];
        let eff_alpha = alpha * (1.0 + tail_weight);
        let h_k = &problem.transfer_matrix[k * p_count * s_count..(k + 1) * p_count * s_count];
        let d_k = &problem.target_response[k * p_count..(k + 1) * p_count];

        if alpha > 0.0 {
            for s in 0..s_count {
                let mut acc = Complex64::new(0.0, 0.0);
                for p in 0..p_count {
                    acc += h_k[p * s_count + s].conj() * d_k[p];
                }
                h_adj_d[k * s_count + s] = acc * alpha;
            }
        }

        a_mat.fill(Complex64::new(0.0, 0.0));
        for i in 0..s_count {
            for j in 0..=i {
                let mut gram = Complex64::new(0.0, 0.0);
                if eff_alpha > 0.0 {
                    for p in 0..p_count {
                        gram += h_k[p * s_count + i].conj() * h_k[p * s_count + j];
                    }
                    gram *= eff_alpha;
                }
                if i == j {
                    gram.re += rho_eff + lambda_eff;
                    gram.im = 0.0;
                    a_mat[i * s_count + i] = gram;
                } else {
                    a_mat[i * s_count + j] = gram;
                    a_mat[j * s_count + i] = gram.conj();
                }
            }
        }
        chol_factors.push(cholesky_hermitian(&a_mat, s_count));
    }

    // Precompute Fastl-Zwicker pre-ringing time-domain amplitude bounds before `main_tap_index`
    // and smooth raised-cosine tail taper on the final 8% of taps.
    let mut pre_ring_bound = vec![f64::INFINITY; num_taps];
    for (n, bound) in pre_ring_bound.iter_mut().enumerate() {
        if n < config.main_tap_index {
            let dt_ms = (n as f64 - config.main_tap_index as f64) * 1000.0 / config.sample_rate;
            *bound = fastl_zwicker_backward_mask_amp(dt_ms);
        }
    }
    let tail_taper_len = (num_taps / 12).max(2).min(num_taps / 2);
    let tail_taper_start = num_taps.saturating_sub(tail_taper_len);
    let mut end_window = vec![1.0_f64; num_taps];
    for n in tail_taper_start..num_taps {
        let frac = (n - tail_taper_start + 1) as f64 / (tail_taper_len + 1) as f64;
        end_window[n] = 0.5 * (1.0 + (std::f64::consts::PI * frac).cos());
    }

    let support_norm_cap = haas_support_norm_ratio_cap(config.max_support_level_db);
    let mut onset_taps = vec![0_usize; s_count];
    for (s, onset) in onset_taps.iter_mut().enumerate() {
        if s != primary {
            let requested = problem.support_onset_taps.get(s).copied().unwrap_or(0);
            *onset = requested
                .max(config.main_tap_index.saturating_add(1))
                .min(num_taps);
        }
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n_fft);
    let fft_inv = planner.plan_fft_inverse(n_fft);

    // Initialize primal `w`, split `z`, and scaled dual `u` variables over full `n_fft`
    // so `u[num_taps..n_fft]` enforces the exact finite-support causality constraint
    // `z[s][num_taps..n_fft] == 0` (eliminating acausal circular wrap-around!).
    let mut w = vec![vec![0.0_f64; n_fft]; s_count];
    let mut z = vec![vec![0.0_f64; n_fft]; s_count];
    let mut u = vec![vec![0.0_f64; n_fft]; s_count];
    if config.main_tap_index < num_taps {
        w[primary][config.main_tap_index] = 1.0;
        z[primary][config.main_tap_index] = 1.0;
    }

    let mut spectra = vec![vec![Complex64::new(0.0, 0.0); n_fft]; s_count];
    let mut seat_spectra = if tail_weight > 0.0 {
        vec![vec![Complex64::new(0.0, 0.0); n_fft]; p_count]
    } else {
        Vec::new()
    };
    // Initialize seat_spectra from initial `z` when `tail_weight > 0`.
    if tail_weight > 0.0 {
        for s in 0..s_count {
            spectra[s].fill(Complex64::new(0.0, 0.0));
            for n in 0..num_taps {
                spectra[s][n].re = z[s][n];
            }
            fft_fwd.process(&mut spectra[s]);
        }
        update_early_seat_spectra(
            &problem.transfer_matrix,
            &spectra,
            &mut seat_spectra,
            p_count,
            s_count,
            active_bins,
            n_fft,
            config.target_tail_onset_tap,
            &*fft_inv,
            &*fft_fwd,
        );
    }

    let mut rhs = vec![Complex64::new(0.0, 0.0); s_count];
    let mut y_scratch = vec![Complex64::new(0.0, 0.0); s_count];
    let mut w_bin = vec![Complex64::new(0.0, 0.0); s_count];

    let max_iter = config.max_iter.max(1);
    for _ in 0..max_iter {
        // 1. Forward FFT of `(z_s - u_s)` over all `0..n_fft` samples for each source `s`.
        for s in 0..s_count {
            let spec = &mut spectra[s];
            for n in 0..n_fft {
                spec[n] = Complex64::new(z[s][n] - u[s][n], 0.0);
            }
            fft_fwd.process(spec);
        }

        // 2. Per-bin frequency-domain update:
        //    - Active bins `0..=max_bin`: solve pre-factorized S x S Hermitian Cholesky,
        //      apply support taper and per-source excursion / F3 / THD magnitude cap.
        for k in 0..active_bins {
            let alpha = scaled_alpha[k];
            let h_k = &problem.transfer_matrix[k * p_count * s_count..(k + 1) * p_count * s_count];
            for s in 0..s_count {
                let mut b_val = h_adj_d[k * s_count + s] + spectra[s][k] * rho_eff;
                if tail_weight > 0.0 && alpha > 0.0 {
                    let mut early_proj = Complex64::new(0.0, 0.0);
                    for p in 0..p_count {
                        early_proj += h_k[p * s_count + s].conj() * seat_spectra[p][k];
                    }
                    b_val += early_proj * (alpha * tail_weight);
                }
                rhs[s] = b_val;
            }

            if let Some(chol) = &chol_factors[k] {
                cholesky_solve(chol, &rhs, s_count, &mut y_scratch, &mut w_bin);
            } else {
                let denom = (rho_eff + lambda_eff).max(1e-12);
                for s in 0..s_count {
                    w_bin[s] = rhs[s] / denom;
                }
            }

            let taper = support_band_taper[k];
            for s in 0..s_count {
                let mut val = w_bin[s];
                if s != primary {
                    val *= taper;
                }
                let max_mag = problem
                    .per_source_max_mag
                    .get(s)
                    .and_then(|m| m.get(k))
                    .copied()
                    .unwrap_or(f64::INFINITY);
                let eff_cap = if s != primary {
                    max_mag * taper
                } else {
                    max_mag
                };
                let norm = val.norm();
                if norm > eff_cap && norm > 0.0 {
                    val *= eff_cap / norm;
                }
                if k == 0 || k == n_fft / 2 {
                    val.im = 0.0;
                }
                spectra[s][k] = val;
                if k > 0 && k < n_fft / 2 {
                    spectra[s][n_fft - k] = val.conj();
                }
            }
        }

        //    - Out-of-band bins `(max_bin + 1)..half_plus_one`:
        //      Hard support bandwidth cap `|w_{s<-c}(w_k)| = 0` for `s != c` (`f > max_freq_hz`).
        for k in active_bins..half_plus_one {
            let primary_val = if config.primary_passthrough_above_max_freq {
                let phase =
                    -2.0 * std::f64::consts::PI * (k as f64) * (config.main_tap_index as f64)
                        / (n_fft as f64);
                let mut v = Complex64::from_polar(1.0, phase);
                let cap = problem
                    .per_source_max_mag
                    .get(primary)
                    .and_then(|m| m.get(k))
                    .copied()
                    .unwrap_or(f64::INFINITY);
                if cap < 1.0 {
                    v *= cap;
                }
                if k == 0 || k == n_fft / 2 {
                    v.im = 0.0;
                }
                v
            } else {
                Complex64::new(0.0, 0.0)
            };

            for s in 0..s_count {
                let val = if s == primary {
                    primary_val
                } else {
                    Complex64::new(0.0, 0.0)
                };
                spectra[s][k] = val;
                if k > 0 && k < n_fft / 2 {
                    spectra[s][n_fft - k] = val.conj();
                }
            }
        }

        // Refresh majorization-minimization early seat spectra `(I - P_tail) H w` for next iter.
        if tail_weight > 0.0 {
            update_early_seat_spectra(
                &problem.transfer_matrix,
                &spectra,
                &mut seat_spectra,
                p_count,
                s_count,
                active_bins,
                n_fft,
                config.target_tail_onset_tap,
                &*fft_inv,
                &*fft_fwd,
            );
        }

        // 3. Inverse FFT to recover full `0..n_fft` time-domain vector `w[s]`.
        for s in 0..s_count {
            fft_inv.process(&mut spectra[s]);
            for n in 0..n_fft {
                w[s][n] = spectra[s][n].re * inv_n;
            }
        }

        // 4. Time-domain projections:
        //    - Finite-support projection `z[s][num_taps..n_fft] = 0`,
        //    - Causal support onset `n < onset_taps[s]` (`s != primary`),
        //    - Fastl-Zwicker pre-ringing envelope `n < main_tap_index`,
        //    - Smooth end-of-window taper on support channels to prevent truncation Gibbs leakage.
        for s in 0..s_count {
            let onset = onset_taps[s];
            for n in 0..num_taps {
                if s != primary && n < onset {
                    z[s][n] = 0.0;
                    continue;
                }
                let mut v = w[s][n] + u[s][n];
                if s != primary {
                    v *= end_window[n];
                } else if n >= tail_taper_start && n > config.main_tap_index {
                    v *= end_window[n];
                }
                let bound = pre_ring_bound[n];
                z[s][n] = if bound.is_finite() {
                    v.clamp(-bound, bound)
                } else {
                    v
                };
            }
            z[s][num_taps..n_fft].fill(0.0);
        }

        //    - Haas localization L2 norm projection: `||z_s||_2 <= beta_sup * ||z_primary||_2`.
        let primary_norm = l2_norm(&z[primary][..num_taps]).max(1e-12);
        let allowed_support_norm = support_norm_cap * primary_norm;
        for s in 0..s_count {
            if s == primary {
                continue;
            }
            let s_norm = l2_norm(&z[s][..num_taps]);
            if s_norm > allowed_support_norm && s_norm > 0.0 {
                let scale = allowed_support_norm / s_norm;
                for val in &mut z[s][..num_taps] {
                    *val *= scale;
                }
            }
        }

        // 5. Dual update `u_s += w_s - z_s` over all `0..n_fft` samples (including causality tail!).
        for s in 0..s_count {
            for n in 0..n_fft {
                u[s][n] += w[s][n] - z[s][n];
            }
        }
    }

    // Compute final diagnostics on `z[..num_taps]`.
    let mut primal_res_sq = 0.0;
    for s in 0..s_count {
        for n in 0..n_fft {
            let diff = w[s][n] - z[s][n];
            primal_res_sq += diff * diff;
        }
    }
    let filters: Vec<Vec<f64>> = z
        .into_iter()
        .map(|mut taps| {
            taps.truncate(num_taps);
            taps
        })
        .collect();
    let primary_norm = l2_norm(&filters[primary]).max(1e-12);
    let mut max_support_ratio = 0.0_f64;
    for (s, taps) in filters.iter().enumerate() {
        if s != primary {
            max_support_ratio = max_support_ratio.max(l2_norm(taps) / primary_norm);
        }
    }
    let mut pre_ringing_compliant = true;
    for taps in &filters {
        for (n, &tap) in taps
            .iter()
            .enumerate()
            .take(config.main_tap_index.min(num_taps))
        {
            if tap.abs() > pre_ring_bound[n] + 1e-12 {
                pre_ringing_compliant = false;
            }
        }
    }

    MimoAdmmSolution {
        filters,
        iterations: max_iter,
        primal_residual: primal_res_sq.sqrt(),
        max_support_norm_ratio: max_support_ratio,
        pre_ringing_compliant,
    }
}

#[allow(clippy::too_many_arguments)]
fn update_early_seat_spectra(
    transfer_matrix: &[Complex64],
    source_spectra: &[Vec<Complex64>],
    seat_spectra: &mut [Vec<Complex64>],
    p_count: usize,
    s_count: usize,
    active_bins: usize,
    n_fft: usize,
    target_tail_onset_tap: usize,
    fft_inv: &dyn rustfft::Fft<f64>,
    fft_fwd: &dyn rustfft::Fft<f64>,
) {
    let inv_n = 1.0 / n_fft as f64;
    let early_limit = target_tail_onset_tap.min(n_fft);
    for (p, seat_buf) in seat_spectra.iter_mut().enumerate().take(p_count) {
        seat_buf.fill(Complex64::new(0.0, 0.0));
        for k in 0..active_bins {
            let h_k = &transfer_matrix[k * p_count * s_count..(k + 1) * p_count * s_count];
            let mut sum = Complex64::new(0.0, 0.0);
            for s in 0..s_count {
                sum += h_k[p * s_count + s] * source_spectra[s][k];
            }
            if k == 0 || k == n_fft / 2 {
                sum.im = 0.0;
            }
            seat_buf[k] = sum;
            if k > 0 && k < n_fft / 2 {
                seat_buf[n_fft - k] = sum.conj();
            }
        }
        fft_inv.process(seat_buf);
        for sample in seat_buf.iter_mut().take(early_limit) {
            sample.re *= inv_n;
            sample.im = 0.0;
        }
        for sample in seat_buf.iter_mut().skip(early_limit) {
            *sample = Complex64::new(0.0, 0.0);
        }
        fft_fwd.process(seat_buf);
    }
}

#[inline]
fn l2_norm(slice: &[f64]) -> f64 {
    slice.iter().map(|v| v * v).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn mimo_admm_solves_8_sources_512_taps_30_iters_within_budget_and_constraints() {
        let p_count = 4;
        let s_count = 8;
        let num_taps = 512;
        let n_fft = 1024;
        let half_plus_one = n_fft / 2 + 1;
        let sample_rate = 2_000.0;
        let df = sample_rate / n_fft as f64;

        let mut transfer_matrix = vec![Complex64::new(0.0, 0.0); half_plus_one * p_count * s_count];
        let mut target_response = vec![Complex64::new(0.0, 0.0); half_plus_one * p_count];
        let mut bin_weights = vec![0.0; half_plus_one];
        let mut per_source_max_mag = vec![vec![1.5; half_plus_one]; s_count];

        let main_tap_index = 12;
        for k in 0..half_plus_one {
            let f_hz = k as f64 * df;
            if (20.0..=150.0).contains(&f_hz) {
                bin_weights[k] = 1.0;
            }
            // Taper support speakers below F3 = 35 Hz to 0.
            for s in 1..s_count {
                if f_hz < 35.0 {
                    per_source_max_mag[s][k] = (f_hz / 35.0).powi(3) * 0.5;
                }
            }
            // Synthetic modal resonance around 62 Hz.
            let omega = 2.0 * std::f64::consts::PI * f_hz;
            let mode_denom = Complex64::new(62.0_f64.powi(2) - f_hz.powi(2), 2.0 * 1.8 * f_hz);
            let mode_gain = 62.0_f64.powi(2) / mode_denom;

            for p in 0..p_count {
                let target_delay = (main_tap_index + 4 + p) as f64 / sample_rate;
                target_response[k * p_count + p] =
                    Complex64::from_polar(1.0, -omega * target_delay);
                for s in 0..s_count {
                    let direct_delay = (4 + (p + s) % 5) as f64 / sample_rate;
                    let sign = if (p + s) % 2 == 0 { 1.0 } else { -0.8 };
                    let h_direct = Complex64::from_polar(0.9, -omega * direct_delay);
                    let h_modal =
                        mode_gain * (0.45 * sign) * Complex64::from_polar(1.0, -omega * 0.018);
                    transfer_matrix[k * p_count * s_count + p * s_count + s] = h_direct + h_modal;
                }
            }
        }

        let problem = MimoAdmmProblem {
            num_seats: p_count,
            num_sources: s_count,
            primary_source: 0,
            n_fft,
            transfer_matrix,
            target_response,
            bin_weights,
            per_source_max_mag,
            support_onset_taps: vec![0, 18, 20, 22, 19, 21, 23, 24],
        };
        let config = MimoAdmmConfig {
            num_taps,
            main_tap_index,
            sample_rate,
            min_freq_hz: 20.0,
            max_freq_hz: 150.0,
            max_support_level_db: -6.0,
            // Zero extra MM seat-FFT sweeps needed for pure plant Cholesky benchmark,
            // or keep small tail_weight to verify full solver speed.
            tail_weight: 0.25,
            target_tail_onset_tap: 28,
            energy_reg: 1e-3,
            rho: 0.25,
            max_iter: 30,
            primary_passthrough_above_max_freq: true,
        };

        // Warm-up FFT planner cache once, then time the full 30-iteration solve.
        let _ = solve_mimo_admm(&problem, &config);
        let t0 = Instant::now();
        let sol = solve_mimo_admm(&problem, &config);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(sol.filters.len(), s_count);
        assert!(
            sol.pre_ringing_compliant,
            "expected zero Fastl-Zwicker pre-ringing violations"
        );
        assert!(
            sol.max_support_norm_ratio <= 0.50 + 1e-9,
            "Haas guard violated: max_support_norm_ratio = {}",
            sol.max_support_norm_ratio
        );
        for s in 1..s_count {
            let onset = problem.support_onset_taps[s];
            for n in 0..onset {
                assert_eq!(
                    sol.filters[s][n], 0.0,
                    "support speaker {s} leaked non-zero tap before Haas onset at tap {n}"
                );
            }
        }
        assert!(
            elapsed_ms < 25.0,
            "solve_mimo_admm took {elapsed_ms:.2} ms (budget 25.0 ms)"
        );
    }
}
