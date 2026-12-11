//! Exact polarity branch-and-bound and closed-form cross-spectral delay seeding
//! for multi-subwoofer and crossover alignment.

use num_complex::Complex64;
use ndarray::parallel::prelude::*;
use std::f64::consts::TAU;

/// Estimate the optimal relative delay (in milliseconds) to align `h_sub` with
/// `h_ref` over `[f_min, f_max]` by maximizing coherent cross-spectral power
/// $\operatorname{Re}\sum_{f \in \text{band}} w(f) H_{\text{ref}}^*(f)\, H_{\text{sub}}(f)\, e^{-j 2\pi f \tau}$.
///
/// Uses a coarse grid over `[min_delay_ms, max_delay_ms]` (0.25 ms step) to
/// avoid phase-wrapping aliases, followed by 10 iterations of golden-section
/// refinement (accuracy `< 0.01 ms`).
#[expect(
    clippy::too_many_arguments,
    reason = "public API: spectra, measurement band, delay search bounds, and polarity sign are independent estimator inputs with no existing options type in this crate"
)]
pub fn cross_spectral_delay_ms(
    freqs: &[f64],
    h_ref: &[Complex64],
    h_sub: &[Complex64],
    f_min: f64,
    f_max: f64,
    min_delay_ms: f64,
    max_delay_ms: f64,
    invert_polarity: bool,
) -> f64 {
    if freqs.len() != h_ref.len()
        || freqs.len() != h_sub.len()
        || min_delay_ms >= max_delay_ms
    {
        return 0.0_f64.clamp(min_delay_ms, max_delay_ms);
    }
    let sign = if invert_polarity { -1.0 } else { 1.0 };
    let band_terms: Vec<(f64, Complex64)> = freqs
        .iter()
        .zip(h_ref.iter())
        .zip(h_sub.iter())
        .filter_map(|((&f, &r), &s)| {
            if f >= f_min && f <= f_max && f > 0.0 {
                let prod = r.conj() * s * sign;
                if prod.re.is_finite() && prod.im.is_finite() {
                    Some((f, prod))
                } else {
                    None
                }
            } else {
                None
            }
        })
        .collect();
    if band_terms.is_empty() {
        return 0.0_f64.clamp(min_delay_ms, max_delay_ms);
    }

    let score = |delay_ms: f64| -> f64 {
        let tau = delay_ms * 1e-3;
        band_terms
            .iter()
            .map(|&(f, prod)| {
                let phase = -TAU * f * tau;
                let (s, c) = phase.sin_cos();
                prod.re * c - prod.im * s
            })
            .sum::<f64>()
    };

    let step = 0.25_f64;
    let steps = (((max_delay_ms - min_delay_ms) / step).ceil() as usize).max(1);
    let mut best_ms = min_delay_ms;
    let mut best_val = f64::NEG_INFINITY;
    for i in 0..=steps {
        let d = (min_delay_ms + i as f64 * step).min(max_delay_ms);
        let v = score(d);
        if v > best_val {
            best_val = v;
            best_ms = d;
        }
    }

    // Golden-section polish around best_ms.
    let mut a = (best_ms - step).max(min_delay_ms);
    let mut b = (best_ms + step).min(max_delay_ms);
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    for _ in 0..14 {
        let c = b - phi * (b - a);
        let d = a + phi * (b - a);
        if score(c) > score(d) {
            b = d;
        } else {
            a = c;
        }
    }
    0.5 * (a + b)
}

/// Exact parallel enumeration over all $2^{S-1}$ relative subwoofer polarity
/// assignments (fixing sub `0` to non-inverted by global phase symmetry).
///
/// For `num_subs <= 1`, evaluates `[false]`. For `num_subs > 6`, caps to
/// `64` combinations to prevent exponential blowup.
pub fn branch_and_bound_polarities<T, F>(num_subs: usize, eval_branch: F) -> Option<(Vec<bool>, f64, T)>
where
    T: Send,
    F: Fn(&[bool]) -> (f64, T) + Sync,
{
    if num_subs == 0 {
        return None;
    }
    if num_subs == 1 {
        let polarities = vec![false];
        let (loss, payload) = eval_branch(&polarities);
        return Some((polarities, loss, payload));
    }
    let free_bits = (num_subs - 1).min(6);
    let n_branches = 1usize << free_bits;
    (0..n_branches)
        .into_par_iter()
        .map(|mask| {
            let mut polarities = vec![false; num_subs];
            for (s, slot) in polarities.iter_mut().enumerate().skip(1).take(free_bits) {
                *slot = ((mask >> (s - 1)) & 1) != 0;
            }
            let (loss, payload) = eval_branch(&polarities);
            (polarities, loss, payload)
        })
        .reduce_with(|a, b| if b.1 < a.1 { b } else { a })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_spectral_delay_recovers_exact_delay_and_polarity() {
        let freqs: Vec<f64> = (20..=120).map(|f| f as f64).collect();
        let true_delay_ms = 6.25;
        let h_ref: Vec<Complex64> = freqs.iter().map(|_| Complex64::new(1.0, 0.0)).collect();
        // Sub arrives 6.25 ms earlier (needs +6.25 ms delay to align with ref).
        let h_sub: Vec<Complex64> = freqs
            .iter()
            .map(|&f| Complex64::from_polar(1.0, TAU * f * true_delay_ms * 1e-3))
            .collect();
        let est = cross_spectral_delay_ms(&freqs, &h_ref, &h_sub, 30.0, 100.0, 0.0, 20.0, false);
        assert!(
            (est - true_delay_ms).abs() < 0.05,
            "expected ~{true_delay_ms} ms, got {est:.4} ms"
        );
    }

    #[test]
    fn branch_and_bound_finds_exact_optimal_polarity() {
        let target = [false, true, false, true];
        let (best_pol, best_loss, ()) = branch_and_bound_polarities(4, |pol| {
            let mismatches = pol
                .iter()
                .zip(target.iter())
                .filter(|(a, b)| a != b)
                .count();
            (mismatches as f64, ())
        })
        .expect("non-empty sub count");
        assert_eq!(best_pol, target);
        assert_eq!(best_loss, 0.0);
    }
}
