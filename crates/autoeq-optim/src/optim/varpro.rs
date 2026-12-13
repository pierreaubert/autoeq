//! Variable Projection (Golub-Pereyra VarPro) bounded gain solver for PEQ cascades.
//!
//! For fixed filter center frequencies and Q factors `{(f_k, Q_k)}`, each
//! peaking filter's dB magnitude response is approximately linear in its gain
//! `g_k` around moderate gains (`|g_k| <= 12 dB`). Solving the small `K x K`
//! box-constrained quadratic program `min_g ||A g - d||_W^2` via projected
//! damped Cholesky/coordinate descent in `< 20 us` breaks the `g_k = 0 =>
//! grad_{f,Q} H = 0` saddle trap and seeds exact initial gains without cold
//! scratch restarts.

use autoeq_core::x2peq::{PrecomputedFreqGrid, biquad_mag_sq_coeffs};
use math_audio_iir_fir::{Biquad, BiquadFilterType};

/// Solve for optimal bounded peaking-filter gains `g_k in [min_db, max_db]`
/// given fixed `(freq_hz, q)` pairs, a target deviation `target_db`, and
/// non-negative per-bin weights `weights`.
///
/// Uses unit-gain basis linearization (`+1 dB` peaking response per band) +
/// projected Gauss-Seidel on the `K x K` normal equations `(A^T W A + reg I) g = A^T W d`.
pub fn varpro_optimal_gains(
    freqs: &[f64],
    target_db: &[f64],
    weights: &[f64],
    poles: &[(f64, f64)],
    sample_rate: f64,
    min_db: f64,
    max_db: f64,
) -> Vec<f64> {
    let grid = PrecomputedFreqGrid::new(
        &freqs[..freqs.len().min(target_db.len()).min(weights.len())],
        sample_rate,
    );
    varpro_optimal_gains_precomputed(
        &grid,
        target_db,
        weights,
        poles,
        sample_rate,
        min_db,
        max_db,
    )
}

pub(crate) fn varpro_optimal_gains_precomputed(
    grid: &PrecomputedFreqGrid,
    target_db: &[f64],
    weights: &[f64],
    poles: &[(f64, f64)],
    sample_rate: f64,
    min_db: f64,
    max_db: f64,
) -> Vec<f64> {
    let k = poles.len();
    let n = grid.len().min(target_db.len()).min(weights.len());
    if k == 0 || n == 0 {
        return vec![0.0; k];
    }

    // Build N x K unit-gain basis columns (response of a +1 dB peaking filter).
    let db_scale = 10.0 / std::f64::consts::LN_10;
    let mut basis = vec![vec![0.0_f64; n]; k];
    for (j, &(f0, q)) in poles.iter().enumerate() {
        let bq = Biquad::new(BiquadFilterType::Peak, f0, sample_rate, q.max(0.1), 1.0);
        let c = biquad_mag_sq_coeffs(&bq);
        for (i, (&p, &p2)) in grid.phi[..n].iter().zip(&grid.phi2[..n]).enumerate() {
            let num = c[0] + c[1] * p + c[2] * p2;
            let den = c[3] + c[4] * p + c[5] * p2;
            let db = if den > 1e-30 && num > 1e-30 {
                db_scale * (num / den).ln()
            } else {
                0.0
            };
            basis[j][i] = if db.is_finite() { db } else { 0.0 };
        }
    }

    // Form normal equations H = A^T W A + reg I, b = A^T W d.
    let mut h = vec![vec![0.0_f64; k]; k];
    let mut rhs = vec![0.0_f64; k];
    for i in 0..n {
        let w = weights[i];
        if w <= 0.0 || !target_db[i].is_finite() {
            continue;
        }
        let d = target_db[i];
        for r in 0..k {
            let wr = w * basis[r][i];
            rhs[r] += wr * d;
            for c in r..k {
                h[r][c] += wr * basis[c][i];
            }
        }
    }
    for r in 0..k {
        h[r][r] += 1e-6;
        for c in (r + 1)..k {
            h[c][r] = h[r][c];
        }
    }

    // Projected Gauss-Seidel over [min_db, max_db] (guaranteed monotone descent
    // on the strictly convex box-constrained QP).
    let mut g = vec![0.0_f64; k];
    for _ in 0..40 {
        let mut max_delta = 0.0_f64;
        for r in 0..k {
            let mut acc = rhs[r];
            for c in 0..k {
                if c != r {
                    acc -= h[r][c] * g[c];
                }
            }
            let updated = (acc / h[r][r]).clamp(min_db, max_db);
            max_delta = max_delta.max((updated - g[r]).abs());
            g[r] = updated;
        }
        if max_delta < 1e-7 {
            break;
        }
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varpro_recovers_multi_band_peq_gains_within_bounds() {
        let sr = 48_000.0;
        let freqs: Vec<f64> = (0..200)
            .map(|i| 20.0 * (1000.0_f64).powf(i as f64 / 199.0))
            .collect();
        let poles = [(60.0, 3.0), (200.0, 2.0), (1500.0, 1.5)];
        let true_gains = [-6.0, 3.5, -2.5];
        let mut target = vec![0.0_f64; freqs.len()];
        for (&(f0, q), &g) in poles.iter().zip(true_gains.iter()) {
            let bq = Biquad::new(BiquadFilterType::Peak, f0, sr, q, g);
            for (dst, &f) in target.iter_mut().zip(freqs.iter()) {
                *dst += bq.log_result(f);
            }
        }
        let weights = vec![1.0; freqs.len()];
        let est = varpro_optimal_gains(&freqs, &target, &weights, &poles, sr, -12.0, 6.0);
        for (&e, &t) in est.iter().zip(true_gains.iter()) {
            assert!(
                (e - t).abs() < 0.35,
                "expected gain ~{t:.2} dB, got {e:.2} dB"
            );
        }
    }
}
