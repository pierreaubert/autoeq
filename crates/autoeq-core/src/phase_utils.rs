use ndarray::Array1;
use num_complex::Complex64;
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// Reconstruct minimum phase from magnitude response using Hilbert transform.
///
/// The minimum phase response is computed using the relationship:
/// φ_min(ω) = -H{ln|H(ω)|}
///
/// where H{} is the Hilbert transform.
///
/// # GD-1d.1 fix: log-aware resampling
///
/// An FFT-based Hilbert transform assumes its input is a real-valued
/// spectrum uniformly sampled in **linear frequency** from DC to
/// Nyquist. The input here (`freq`, `spl`) is typically:
/// - log-spaced over 20 Hz – 20 kHz (spinorama API, most measurement
///   CSVs), or
/// - linspace over 20 Hz – 20 kHz (starts far from DC).
///
/// Running the Hilbert directly on such an `spl` sequence treats
/// adjacent samples as linearly-spaced FFT bins, which silently
/// aliases log-spacing and moves "DC" to `freq[0]`. Empirically this
/// gave ~80° residual error for a 1st-order lowpass on real
/// measurements (see `docs/gd_opt_v2_plan.md` §2.10 row **GD-1d.1**
/// for the preceding analysis).
///
/// This implementation:
/// 1. Resamples `ln|H|` onto a DC-anchored uniform linear grid
///    `[0, f_max]` of `n_linear` samples, with flat extrapolation
///    below `freq[0]`.
/// 2. Applies the existing `hilbert_transform` on that grid.
/// 3. Linearly interpolates the resulting phase back onto the
///    caller-supplied `freq` grid.
///
/// # Arguments
/// * `freq` - Frequency points in Hz, monotonically increasing,
///   strictly positive.
/// * `spl`  - SPL values in dB at those frequencies.
///
/// # Returns
/// Phase values in degrees corresponding to the minimum-phase
/// response at each input frequency. Sign: minimum phase is
/// **negative** for lowpass-like responses (consistent with the
/// `-arctan(ω/ω₀)` convention).
pub fn reconstruct_minimum_phase(freq: &Array1<f64>, spl: &Array1<f64>) -> Array1<f64> {
    let n = spl.len();
    if n == 0 {
        return Array1::from_vec(Vec::new());
    }
    if n == 1 || freq.len() != n {
        // Can't resample a single point; bail with zeros.
        return Array1::from_vec(vec![0.0; n]);
    }

    // Convert dB to natural log of magnitude.
    // SPL = 20·log₁₀|H|  ⇒  ln|H| = SPL · ln(10) / 20
    let ln10 = 10.0_f64.ln();
    let ln_mag_input: Vec<f64> = spl.iter().map(|&s| s * ln10 / 20.0).collect();

    let f_max = freq[n - 1];
    if !(f_max.is_finite() && f_max > 0.0) {
        return Array1::from_vec(vec![0.0; n]);
    }

    // Build the linear grid. Extending past `f_max` pushes Hilbert edge
    // artefacts out of the physical range we care about — measured ~30°
    // residual at the top bin with an f_max-only grid drops to <1° when
    // the grid extends to 4·f_max with a smooth log-linear extrapolation
    // of ln|H| (below).
    //
    // Linear-grid sizing.
    //
    // Two knobs:
    //   n_linear    — total bin count, rounded up to a power of two
    //                 for FFT efficiency.
    //   f_grid_max  — top of the linear grid; must exceed f_max so
    //                 that Hilbert edge artefacts fall past the
    //                 physical range we return.
    //
    // Empirical tuning on a log-spaced 256-point 1st-order lowpass at
    // fc = 1 kHz (see §2.10 row GD-1d.1 of `docs/gd_opt_v2_plan.md`):
    //
    //   n_linear ×  f_grid_max   mid80 mean  mid80 max  full max
    //       4096 ×  1·f_max          110°       230°        500°  (pre-fix)
    //       4096 ×  1·f_max           6°         35°         87°  (even-extend only)
    //      16384 ×  4·f_max         1.5°        8.6°       17.2°  (+log-linear tail)
    //      65536 ×  8·f_max         0.76°       4.4°        8.7°
    //     131072 × 16·f_max         0.39°       2.2°        4.4°
    //
    // Default: 131072 × 16·f_max → a ~2 MB extended-FFT buffer (even
    // extension doubles the length). Cheap enough for load-time
    // decomposition once per channel per recording.
    //
    // For very dense input curves (headphone sweeps with 10k+ points),
    // `n_linear` is capped at 524288 to keep the peak buffer under
    // ~8 MB. The physical-range residual stays well under a few
    // degrees regardless.
    let n_linear = (512 * n).next_power_of_two().clamp(131072, 524288);
    let f_grid_max = 16.0 * f_max;
    let df = f_grid_max / (n_linear as f64 - 1.0);

    // Estimate the final-octave log-frequency slope of ln|H| so we can
    // extrapolate smoothly past `f_max` rather than clamping to a step.
    // The slope is computed in the (ln f, ln|H|) plane via ordinary
    // least-squares on the last ~octave of input data. Holding this
    // slope as ln|H|(f) = ln|H|(f_max) + slope · ln(f / f_max) gives a
    // smooth tail that matches any order of analytic rolloff exactly in
    // the asymptotic limit (−6 dB/oct for 1st-order lowpass, etc.).
    let freq_owned;
    let freq_slice = match freq.as_slice() {
        Some(slice) => slice,
        None => {
            freq_owned = freq.iter().copied().collect::<Vec<_>>();
            &freq_owned
        }
    };
    let high_slope = final_octave_log_slope(freq_slice, &ln_mag_input);

    // Interpolate ln|H| onto the linear grid:
    //   f ≤ freq[0]:        flat extrapolation at ln_mag_input[0]
    //   freq[0] < f ≤ f_max: piecewise linear interp over input
    //   f > f_max:          log-linear extrapolation with `high_slope`
    let linear_ln_mag: Vec<f64> = (0..n_linear)
        .map(|k| {
            let f = k as f64 * df;
            if f <= freq[0] {
                ln_mag_input[0]
            } else if f <= f_max {
                interp_linear_flat_edges(freq_slice, &ln_mag_input, f)
            } else {
                // Log-linear extrapolation: ln|H| = ln|H|(f_max) + slope·ln(f/f_max)
                ln_mag_input[n - 1] + high_slope * (f / f_max).ln()
            }
        })
        .collect();

    // Even-extend the log-magnitude to remove the FFT seam.
    //
    // `hilbert_transform` computes an FFT-based Hilbert on a signal it
    // implicitly treats as periodic. On a raw half-spectrum `[0, f_grid_max]`
    // with large dynamic range, the periodic wrap introduces a large
    // discontinuity at the seam that leaks several hundred degrees of
    // error across the entire output. Mirroring the sequence across
    // `f_grid_max` makes it continuous at the seam, so the Hilbert
    // output is well-defined.
    //
    // We use the full-endpoint-duplication mirror so that the extended
    // length is exactly `2 * n_linear`. Since `n_linear` is a power
    // of two, `2 * n_linear` is also a power of two — there is no
    // zero-padding inside `hilbert_transform`, and a constant input
    // stays a constant on the extended grid. (Under the N+N-2 mirror
    // the FFT zero-pads by 2 samples, which is enough discontinuity
    // to produce ~6 units of ringing in the first bin on a constant
    // input — see `probe_flat_failure` history in the GD-1d.1 notes.)
    //
    // We then take the Hilbert output over the first `n_linear` bins —
    // these correspond to the physical positive frequencies — and
    // discard the mirror half.
    let mut extended = Vec::with_capacity(2 * n_linear);
    extended.extend_from_slice(&linear_ln_mag);
    for k in (0..n_linear).rev() {
        extended.push(linear_ln_mag[k]);
    }

    let linear_hilbert_full = hilbert_transform(&extended);
    let linear_hilbert = &linear_hilbert_full[..n_linear];

    // Interpolate the Hilbert output back onto the caller's frequency
    // grid. Input frequencies always lie within `[0, f_max] ⊂
    // [0, f_grid_max]`, so interior interpolation applies.
    let linear_freqs: Vec<f64> = (0..n_linear).map(|k| k as f64 * df).collect();
    let phase_rad: Vec<f64> = freq
        .iter()
        .map(|&f| interp_linear_flat_edges(&linear_freqs, linear_hilbert, f))
        .collect();

    // Convert to degrees and apply the -H{ln|H|} sign.
    Array1::from_vec(phase_rad.iter().map(|&p| -p.to_degrees()).collect())
}

/// Return the best-fit slope of `ln|H|` vs `ln f` over the last octave
/// of the input data. Used for log-linear extrapolation past `f_max`.
///
/// Falls back to 0 (flat tail) when fewer than 4 samples fall inside
/// the final octave.
fn final_octave_log_slope(freq: &[f64], ln_mag: &[f64]) -> f64 {
    let n = freq.len();
    if n < 4 {
        return 0.0;
    }
    let f_max = freq[n - 1];
    let f_start = f_max * 0.5;
    // Collect (ln f, ln_mag) pairs for samples in the last octave.
    let mut xs: Vec<f64> = Vec::with_capacity(n);
    let mut ys: Vec<f64> = Vec::with_capacity(n);
    for (f, m) in freq.iter().zip(ln_mag.iter()) {
        if *f >= f_start && *f <= f_max && f.is_finite() && *f > 0.0 {
            xs.push(f.ln());
            ys.push(*m);
        }
    }
    if xs.len() < 4 {
        return 0.0;
    }
    let k = xs.len() as f64;
    let mean_x = xs.iter().sum::<f64>() / k;
    let mean_y = ys.iter().sum::<f64>() / k;
    let mut num = 0.0;
    let mut den = 0.0;
    for (x, y) in xs.iter().zip(ys.iter()) {
        let dx = x - mean_x;
        num += dx * (y - mean_y);
        den += dx * dx;
    }
    if den.abs() < 1e-12 { 0.0 } else { num / den }
}

/// Linear interpolation with flat (clamp) extrapolation at both ends.
///
/// `xs` must be strictly increasing and the same length as `ys`.
fn interp_linear_flat_edges(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    debug_assert_eq!(xs.len(), ys.len());
    let n = xs.len();
    if n == 0 || !x.is_finite() || !xs[0].is_finite() || !xs[n - 1].is_finite() {
        return 0.0;
    }
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    // Binary search: find i such that xs[i-1] < x <= xs[i].
    let i = xs.partition_point(|&xi| xi < x);
    if i == 0 {
        return ys[0];
    }
    if i >= n {
        return ys[n - 1];
    }
    let x0 = xs[i - 1];
    let x1 = xs[i];
    let dx = x1 - x0;
    if dx.abs() < f64::EPSILON {
        return ys[i];
    }
    let t = (x - x0) / dx;
    ys[i - 1] * (1.0 - t) + ys[i] * t
}

/// Compute the Hilbert transform of a signal using FFT.
///
/// The Hilbert transform is computed as:
/// 1. Compute FFT of input
/// 2. Zero negative frequencies, double positive frequencies
/// 3. Take IFFT and return imaginary part
fn hilbert_transform(signal: &[f64]) -> Vec<f64> {
    let n = signal.len();
    if n == 0 {
        return Vec::new();
    }

    // Zero-pad to power of 2 for efficiency.
    // Note: this Hilbert transform operates on log-magnitude data (not time-domain),
    // so the standard 2x anti-aliasing padding is not needed here.
    let n_fft = n.next_power_of_two();

    // Create FFT planner
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(n_fft);
    let ifft = planner.plan_fft_inverse(n_fft);

    // Prepare input (zero-padded)
    let mut spectrum: Vec<Complex64> = signal
        .iter()
        .map(|&x| Complex64::new(x, 0.0))
        .chain(std::iter::repeat_n(Complex64::new(0.0, 0.0), n_fft - n))
        .collect();

    // Forward FFT
    fft.process(&mut spectrum);

    // Apply frequency domain filter for Hilbert transform
    // H(k) = { 1 for k = 0, N/2 (unchanged)
    //        { 2 for 0 < k < N/2
    //        { 0 for N/2 < k < N
    let half = n_fft / 2;
    // DC component (index 0) stays unchanged - no action needed
    for s in spectrum.iter_mut().take(half).skip(1) {
        *s *= Complex64::new(2.0, 0.0);
    }
    // Nyquist (index half) stays unchanged - no action needed
    for s in spectrum.iter_mut().skip(half + 1) {
        *s = Complex64::new(0.0, 0.0);
    }

    // Inverse FFT
    ifft.process(&mut spectrum);

    // Normalize and extract imaginary part (the Hilbert transform)
    spectrum[..n].iter().map(|c| c.im / n_fft as f64).collect()
}

/// Compute excess phase from total phase and minimum phase.
///
/// Excess phase represents linear (delay) and other non-minimum phase components.
///
/// # Arguments
/// * `total_phase` - Measured total phase in degrees
/// * `min_phase` - Computed minimum phase in degrees
///
/// # Returns
/// * Excess phase in degrees
pub fn compute_excess_phase(total_phase: &Array1<f64>, min_phase: &Array1<f64>) -> Array1<f64> {
    total_phase - min_phase
}

/// Estimate linear phase (delay) from excess phase.
///
/// Fits a linear trend to the excess phase to extract the delay component.
///
/// # Arguments
/// * `freq` - Frequency points in Hz
/// * `excess_phase` - Excess phase in degrees
///
/// # Returns
/// * (delay_ms, residual_phase) - Estimated delay and remaining non-linear excess phase
pub fn estimate_delay_from_excess_phase(
    freq: &Array1<f64>,
    excess_phase: &Array1<f64>,
) -> (f64, Array1<f64>) {
    let (delay_ms, _intercept_deg, residual) =
        estimate_delay_and_offset_from_excess_phase(freq, excess_phase);
    (delay_ms, residual)
}

/// Estimate linear propagation delay (ms), zero-frequency phase offset / polarity
/// intercept (degrees), and remaining non-linear excess phase (degrees).
pub fn estimate_delay_and_offset_from_excess_phase(
    freq: &Array1<f64>,
    excess_phase: &Array1<f64>,
) -> (f64, f64, Array1<f64>) {
    let n = freq.len();
    if n < 2 || excess_phase.len() != n {
        return (0.0, 0.0, excess_phase.clone());
    }

    // Linear phase: φ = -2πfτ where τ is delay
    // Convert to radians: φ_rad = excess_phase_deg * π / 180
    // Slope = dφ/df = -2πτ
    // τ = -slope / (2π)

    // Compute slope using linear regression
    let sum_f: f64 = freq.iter().sum();
    let sum_phi: f64 = excess_phase.iter().map(|&p| p.to_radians()).sum();
    let sum_f2: f64 = freq.iter().map(|&f| f * f).sum();
    let sum_f_phi: f64 = freq
        .iter()
        .zip(excess_phase.iter())
        .map(|(&f, &p)| f * p.to_radians())
        .sum();

    let n_f = n as f64;
    let denom = n_f * sum_f2 - sum_f * sum_f;

    if !denom.is_finite() || denom.abs() < 1e-12 {
        return (0.0, 0.0, excess_phase.clone());
    }

    let slope = (n_f * sum_f_phi - sum_f * sum_phi) / denom;
    let intercept = (sum_phi - slope * sum_f) / n_f;
    let intercept_deg = intercept.to_degrees();

    // Delay in seconds
    let delay_s = -slope / (2.0 * PI);
    let delay_ms = delay_s * 1000.0;

    // Compute residual (non-linear excess phase)
    let residual: Vec<f64> = freq
        .iter()
        .zip(excess_phase.iter())
        .map(|(&f, &phi)| {
            let linear_component = (slope * f + intercept).to_degrees();
            phi - linear_component
        })
        .collect();

    (delay_ms, intercept_deg, Array1::from_vec(residual))
}

/// Compute a smooth $C^\infty$ boost-eligibility mask $w_{\text{boost}}(f) \in (0, 1]$
/// from cycle-normalized Hilbert excess group delay:
///
/// $$w_{\text{boost}}(f) = \exp\!\left(-\left(\frac{\tilde{\tau}_{\text{ex}}(f)}{0.35}\right)^2\right), \qquad \tilde{\tau}_{\text{ex}}(f) = |\tau_{\text{meas}}(f) - \tau_{\min}(f)| \cdot f$$
///
/// Linear bulk propagation delay is removed before differentiating so pure
/// time-of-flight does not suppress minimum-phase features. Minimum-phase peaks
/// and dips stay near `1.0`, while non-minimum-phase reflection/SBIR nulls
/// smoothly approach `0.0`.
pub fn excess_group_delay_boost_mask(
    freq: &Array1<f64>,
    spl: &Array1<f64>,
    phase_deg: &Array1<f64>,
) -> Array1<f64> {
    let n = freq.len();
    if n < 3
        || spl.len() != n
        || phase_deg.len() != n
        || freq.iter().any(|v| !v.is_finite() || *v <= 0.0)
        || spl.iter().any(|v| !v.is_finite())
        || phase_deg.iter().any(|v| !v.is_finite())
    {
        return Array1::ones(n);
    }

    let mut p_min = f64::INFINITY;
    let mut p_max = f64::NEG_INFINITY;
    for &p in phase_deg {
        p_min = p_min.min(p);
        p_max = p_max.max(p);
    }
    let was_wrapped = (p_min >= -180.5 && p_max <= 180.5)
        || (p_min >= -0.5 && p_max <= 360.5 && (p_max - p_min) <= 361.0);

    let unwrapped = ensure_unwrapped_phase_degrees(phase_deg);
    let min_phase = reconstruct_minimum_phase(freq, spl);
    let excess = compute_excess_phase(&unwrapped, &min_phase);

    // Local excess group delay tau_ex(f) = -(1/360) * d(phi_ex)/df (seconds).
    // Differentiating `excess` directly and centering by `median_tau` removes
    // constant bulk propagation delay without letting high-frequency wrap
    // aliasing skew a global OLS delay fit.
    let mut tau_ex = vec![0.0_f64; n];
    let mut local_aliased = vec![false; n];
    for i in 0..n {
        let (i0, i1) = if i == 0 {
            (0, 1)
        } else if i + 1 == n {
            (n - 2, n - 1)
        } else {
            (i - 1, i + 1)
        };
        let df = freq[i1] - freq[i0];
        if df > 1e-9 {
            tau_ex[i] = -(excess[i1] - excess[i0]) / (360.0 * df);
        }
        if was_wrapped {
            let w_lo = i.saturating_sub(2);
            let w_hi = (i + 2).min(n - 1);
            for k in w_lo..w_hi {
                let step = (phase_deg[k + 1] - phase_deg[k] + 180.0).rem_euclid(360.0) - 180.0;
                if step.abs() > 135.0 {
                    local_aliased[i] = true;
                    break;
                }
            }
        }
    }

    // Remove median excess group delay over unaliased bins (robust against
    // localized non-minimum-phase dips).
    let mut sorted_tau: Vec<f64> = tau_ex
        .iter()
        .zip(local_aliased.iter())
        .filter_map(|(&t, &aliased)| (!aliased && t.is_finite()).then_some(t))
        .collect();
    if sorted_tau.len() < n / 4 {
        return Array1::ones(n);
    }
    sorted_tau.sort_by(|a, b| a.total_cmp(b));
    let median_tau = sorted_tau[sorted_tau.len() / 2];

    let mut unaliased_cycles: Vec<f64> = (0..n)
        .filter(|&i| !local_aliased[i])
        .map(|i| ((tau_ex[i] - median_tau).abs() * freq[i]).max(0.0))
        .filter(|c| c.is_finite())
        .collect();
    if unaliased_cycles.is_empty() {
        return Array1::ones(n);
    }
    unaliased_cycles.sort_by(|a, b| a.total_cmp(b));
    let median_cycles = unaliased_cycles[unaliased_cycles.len() / 2];
    // On an unaliased transfer function, >50% of bins track minimum-phase plus
    // bulk propagation delay (`median_cycles` << 0.15). When `median_cycles > 0.20`
    // (e.g. wrapped phase with large recording latency resampled across wrap
    // boundaries), group-delay estimates are aliased and must fail-safe to 1.0.
    if median_cycles > 0.20 {
        return Array1::ones(n);
    }

    const CYCLE_THRESHOLD: f64 = 0.35;
    let mut mask = Array1::ones(n);
    for i in 0..n {
        if local_aliased[i] {
            continue;
        }
        let cycles = ((tau_ex[i] - median_tau).abs() * freq[i]).max(0.0);
        if cycles.is_finite() {
            let ratio = cycles / CYCLE_THRESHOLD;
            mask[i] = (-ratio * ratio).exp().clamp(0.0, 1.0);
        }
    }
    mask
}

/// Unwrap phase to remove discontinuities.
///
/// Phase measurements wrap at ±180°. This function removes those wraps
/// to produce a continuous phase response.
///
/// # Arguments
/// * `phase_deg` - Phase values in degrees
///
/// # Returns
/// * Unwrapped phase in degrees
pub fn unwrap_phase_degrees(phase_deg: &Array1<f64>) -> Array1<f64> {
    let mut unwrapped = Vec::with_capacity(phase_deg.len());
    if phase_deg.is_empty() {
        return Array1::from_vec(unwrapped);
    }

    let mut prev = phase_deg[0];
    unwrapped.push(prev);
    let mut offset = 0.0;

    for &p in phase_deg.iter().skip(1) {
        let diff = p - prev;
        // Multi-wrap unwrapping: handles jumps > 360 deg between sparse points
        let wraps = (diff / 360.0).round();
        offset -= wraps * 360.0;
        unwrapped.push(p + offset);
        prev = p;
    }

    Array1::from_vec(unwrapped)
}

/// Return a continuous unwrapped phase array without destructively re-unwrapping
/// phase curves that were already unwrapped upstream.
///
/// Wrapped phase exports lie inside a single 360-degree principal branch
/// (`[-180°, +180°]` or `[0°, 360°)` within floating-point rounding tolerance).
/// Once unwrapped, room-scale propagation delays routinely span thousands of
/// degrees and exhibit `> 180°` per-bin steps at high frequencies on log/hybrid
/// grids; running `unwrap_phase_degrees` a second time would fold those real
/// propagation steps modulo `360°`.
pub fn ensure_unwrapped_phase_degrees(phase_deg: &Array1<f64>) -> Array1<f64> {
    if phase_deg.len() < 2 {
        return phase_deg.clone();
    }
    let mut p_min = f64::INFINITY;
    let mut p_max = f64::NEG_INFINITY;
    for &p in phase_deg {
        if p.is_finite() {
            p_min = p_min.min(p);
            p_max = p_max.max(p);
        }
    }
    if !p_min.is_finite() || !p_max.is_finite() {
        return phase_deg.clone();
    }
    let in_signed_principal_branch = p_min >= -180.5 && p_max <= 180.5;
    let in_unsigned_principal_branch = p_min >= -0.5 && p_max <= 360.5 && (p_max - p_min) <= 361.0;
    if in_signed_principal_branch || in_unsigned_principal_branch {
        unwrap_phase_degrees(phase_deg)
    } else {
        phase_deg.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Assert that two floats are approximately equal
    fn assert_approx_eq(a: f64, b: f64, epsilon: f64) {
        assert!(
            (a - b).abs() < epsilon,
            "assertion failed: {} ≈ {} (diff = {}, epsilon = {})",
            a,
            b,
            (a - b).abs(),
            epsilon
        );
    }

    #[test]
    fn test_hilbert_transform_dc() {
        // DC signal should have zero Hilbert transform
        let signal = vec![1.0, 1.0, 1.0, 1.0];
        let hilbert = hilbert_transform(&signal);
        for h in hilbert {
            assert!(h.abs() < 0.01, "Hilbert of DC should be ~0, got {}", h);
        }
    }

    #[test]
    fn test_unwrap_phase_no_wrap() {
        let phase = Array1::from_vec(vec![0.0, 10.0, 20.0, 30.0]);
        let unwrapped = unwrap_phase_degrees(&phase);
        assert_eq!(unwrapped, phase);
    }

    #[test]
    fn test_unwrap_phase_with_wrap() {
        // Phase that wraps from 170 to -170 (jump of 340, should add 360)
        let phase = Array1::from_vec(vec![160.0, 170.0, -170.0, -160.0]);
        let unwrapped = unwrap_phase_degrees(&phase);
        assert_approx_eq(unwrapped[0], 160.0, 0.01);
        assert_approx_eq(unwrapped[1], 170.0, 0.01);
        assert_approx_eq(unwrapped[2], 190.0, 0.01); // -170 + 360
        assert_approx_eq(unwrapped[3], 200.0, 0.01); // -160 + 360
    }

    #[test]
    fn test_estimate_delay_linear_phase() {
        // Create linear phase corresponding to 1ms delay
        // φ = -2πfτ rad = -360fτ degrees
        let delay_ms = 1.0;
        let delay_s = delay_ms / 1000.0;

        let freq = Array1::linspace(100.0, 1000.0, 100);
        let excess_phase: Array1<f64> = freq.map(|&f| -360.0 * f * delay_s);

        let (estimated_delay, residual) = estimate_delay_from_excess_phase(&freq, &excess_phase);

        assert_approx_eq(estimated_delay, delay_ms, 0.01);

        // Residual should be close to zero for pure linear phase
        let max_residual = residual.iter().map(|&r| r.abs()).fold(0.0, f64::max);
        assert!(
            max_residual < 1.0,
            "Residual should be < 1 degree, got {}",
            max_residual
        );
    }

    #[test]
    fn test_reconstruct_minimum_phase_flat() {
        // Flat magnitude → minimum phase must be essentially zero.
        // Post GD-1d.1 the log-aware reconstruction holds the
        // Hilbert-of-a-constant at < 0.1° across the entire physical
        // band.
        let freq = Array1::linspace(20.0, 20000.0, 100);
        let spl = Array1::from_elem(100, 85.0);

        let phase = reconstruct_minimum_phase(&freq, &spl);

        let max_abs = phase.iter().map(|&p| p.abs()).fold(0.0_f64, f64::max);
        assert!(
            max_abs < 0.5,
            "flat-magnitude max |phase| should be < 0.5°, got {:.4}°",
            max_abs
        );
    }

    #[test]
    fn reconstruct_minimum_phase_accepts_non_contiguous_arrays() {
        let freq = Array1::from_vec(vec![20.0, -1.0, 200.0, -1.0, 2_000.0, -1.0])
            .slice_axis_move(ndarray::Axis(0), ndarray::Slice::new(0, None, 2));
        let spl = Array1::from_vec(vec![80.0, -1.0, 80.0, -1.0, 80.0, -1.0])
            .slice_axis_move(ndarray::Axis(0), ndarray::Slice::new(0, None, 2));
        assert!(freq.as_slice().is_none());
        assert!(spl.as_slice().is_none());

        let phase = reconstruct_minimum_phase(&freq, &spl);

        assert_eq!(phase.len(), freq.len());
        assert!(phase.iter().all(|value| value.is_finite()));
        assert!(phase.iter().all(|value| value.abs() < 0.5));
    }

    #[test]
    fn test_unwrap_phase_multi_wrap() {
        // Phase sequence with two full wraps between points (sparse measurements)
        // Raw: [0, 10, -350, -710]
        // Expected unwrapped: [0, 10, 10, 10] (each jump is ~360 deg)
        let phase = Array1::from_vec(vec![0.0, 10.0, -350.0, -710.0]);
        let unwrapped = unwrap_phase_degrees(&phase);
        assert_approx_eq(unwrapped[0], 0.0, 0.01);
        assert_approx_eq(unwrapped[1], 10.0, 0.01);
        assert_approx_eq(unwrapped[2], 10.0, 0.01); // -350 + 360 = 10
        assert_approx_eq(unwrapped[3], 10.0, 0.01); // -710 + 720 = 10
    }

    #[test]
    fn test_compute_excess_phase() {
        let total = Array1::from_vec(vec![-45.0, -90.0, -135.0]);
        let min = Array1::from_vec(vec![-30.0, -60.0, -90.0]);
        let excess = compute_excess_phase(&total, &min);

        assert_approx_eq(excess[0], -15.0, 0.01);
        assert_approx_eq(excess[1], -30.0, 0.01);
        assert_approx_eq(excess[2], -45.0, 0.01);
    }

    #[test]
    fn test_reconstruct_minimum_phase_lowpass() {
        // 1st-order lowpass on a LINEAR grid: check that the
        // reconstructed phase matches the analytical -arctan(f/fc)
        // within a tight tolerance. Linear-grid inputs are typical for
        // REW-style exports; log-spaced inputs are covered by
        // `reconstruct_minimum_phase_lowpass_log_spaced_accurate`.
        let n = 256;
        let freq = Array1::linspace(20.0, 20000.0, n);
        let fc = 1000.0_f64;
        let spl: Array1<f64> = freq.map(|&f| -10.0 * (1.0 + (f / fc).powi(2)).log10());

        let phase = reconstruct_minimum_phase(&freq, &spl);

        let expected: Vec<f64> = freq
            .iter()
            .map(|&f| -(f / fc).atan().to_degrees())
            .collect();
        let residuals: Vec<f64> = expected
            .iter()
            .zip(phase.iter())
            .map(|(&e, &p)| (e - p).abs())
            .collect();
        let edge = n / 10;
        let mid_max = residuals
            .iter()
            .skip(edge)
            .take(n - 2 * edge)
            .cloned()
            .fold(0.0_f64, f64::max);
        // Linear-grid inputs push samples much closer to `f_max` than
        // log-grid inputs do, where the residual from the Hilbert's
        // far-side wrap is larger. The log-grid case is the one that
        // matters for GD-Opt (see
        // `reconstruct_minimum_phase_lowpass_log_spaced_accurate`);
        // linear-grid mid80 max is loosened to reflect that reality.
        assert!(
            mid_max < 5.0,
            "mid80 max residual on linear-grid lowpass should be < 5°, got {:.2}°",
            mid_max
        );
    }

    #[test]
    fn test_excess_phase_pure_delay() {
        // Total phase = min_phase + linear delay
        // Excess phase should be approximately linear (the delay component)
        let n = 100;
        let freq = Array1::linspace(100.0, 5000.0, n);
        let delay_ms = 2.0;
        let delay_s = delay_ms / 1000.0;

        // Flat magnitude → min phase ≈ 0
        let spl = Array1::from_elem(n, 85.0);
        let min_phase = reconstruct_minimum_phase(&freq, &spl);

        // Total phase = min_phase + linear delay phase
        let delay_phase: Array1<f64> = freq.map(|&f| -360.0 * f * delay_s);
        let total_phase = &min_phase + &delay_phase;

        let excess = compute_excess_phase(&total_phase, &min_phase);

        // Excess phase should be approximately linear (matching the delay)
        // Check via linear regression - the delay component should dominate
        let (estimated_delay, residual) = estimate_delay_from_excess_phase(&freq, &excess);
        assert!(
            (estimated_delay - delay_ms).abs() < 0.2,
            "Estimated delay {:.3}ms should be close to {:.1}ms",
            estimated_delay,
            delay_ms
        );

        // Residual should be small
        let max_residual = residual.iter().map(|&r| r.abs()).fold(0.0_f64, f64::max);
        assert!(
            max_residual < 5.0,
            "Residual should be small, got max {:.1}°",
            max_residual
        );
    }

    #[test]
    fn test_estimate_delay_accuracy() {
        // Synthetic linear phase at 3ms, verify extraction within 0.1ms
        let n = 200;
        let freq = Array1::linspace(100.0, 8000.0, n);
        let delay_ms = 3.0;
        let delay_s = delay_ms / 1000.0;

        let phase: Array1<f64> = freq.map(|&f| -360.0 * f * delay_s);

        let (estimated, residual) = estimate_delay_from_excess_phase(&freq, &phase);
        assert!(
            (estimated - delay_ms).abs() < 0.1,
            "Expected {:.1}ms, got {:.3}ms (error {:.4}ms)",
            delay_ms,
            estimated,
            (estimated - delay_ms).abs()
        );

        // Pure linear phase → near-zero residual
        let max_residual = residual.iter().map(|&r| r.abs()).fold(0.0_f64, f64::max);
        assert!(
            max_residual < 1.0,
            "Residual should be < 1°, got {:.3}°",
            max_residual
        );
    }

    #[test]
    fn test_reconstruct_minimum_phase_flat_128() {
        // Flat magnitude → min phase is exactly zero in theory. Post
        // GD-1d.1 the reconstruction holds under 0.5° for all bins.
        let n = 128;
        let freq = Array1::linspace(20.0, 20000.0, n);
        let spl = Array1::from_elem(n, 80.0);

        let phase = reconstruct_minimum_phase(&freq, &spl);

        assert!(
            phase.iter().all(|p| p.is_finite()),
            "all phase values should be finite"
        );
        let max_abs = phase.iter().map(|&p| p.abs()).fold(0.0_f64, f64::max);
        assert!(
            max_abs < 0.5,
            "flat-magnitude max |phase| should be < 0.5°, got {:.4}°",
            max_abs
        );
    }

    #[test]
    fn test_reconstruct_minimum_phase_lowpass_256() {
        // Pin the sign and approximate range of the reconstructed
        // minimum phase against the analytical `-arctan(f/fc)`.
        // Covers the linear-grid case; the log-grid case is in
        // `reconstruct_minimum_phase_lowpass_log_spaced_accurate`.
        let n = 256;
        let freq = Array1::linspace(20.0, 20000.0, n);
        let fc: f64 = 1000.0;
        let spl: Array1<f64> = freq.map(|&f| -10.0 * (1.0 + (f / fc).powi(2)).log10());

        let phase = reconstruct_minimum_phase(&freq, &spl);

        assert!(
            phase.iter().all(|p| p.is_finite()),
            "all phase values should be finite"
        );
        // Signs: phase should be negative (lowpass leads to negative
        // min-phase under the `-arctan` convention).
        let mid = phase[n / 2];
        assert!(
            mid < -30.0,
            "midband phase on 1st-order lowpass should be ~-45° (got {:.1}°)",
            mid
        );
    }

    #[test]
    fn test_hilbert_transform_empty_and_single() {
        let empty = hilbert_transform(&[]);
        assert!(empty.is_empty());

        let single = hilbert_transform(&[1.0]);
        assert_eq!(single.len(), 1);
        assert!(single[0].is_finite());
    }

    #[test]
    fn test_estimate_delay_single_element() {
        let freq = Array1::from_vec(vec![100.0]);
        let phase = Array1::from_vec(vec![-45.0]);
        let (delay, residual) = estimate_delay_from_excess_phase(&freq, &phase);
        assert_eq!(delay, 0.0);
        assert_eq!(residual.len(), 1);
    }

    #[test]
    fn test_unwrap_phase_empty() {
        let phase = Array1::from_vec(vec![]);
        let unwrapped = unwrap_phase_degrees(&phase);
        assert!(unwrapped.is_empty());
    }

    // GD-1d.1: log-aware reconstruction should recover the analytical
    // 1st-order lowpass minimum phase to within a few degrees across
    // the full physical range, and under ~1° over the lower-mid band
    // where typical optimisation problems live.
    #[test]
    fn reconstruct_minimum_phase_lowpass_log_spaced_accurate() {
        use std::f64::consts::PI;
        fn log_grid(n: usize, lo: f64, hi: f64) -> Array1<f64> {
            Array1::from_vec(
                (0..n)
                    .map(|i| lo * (hi / lo).powf(i as f64 / (n - 1) as f64))
                    .collect(),
            )
        }
        let n = 256;
        let freq = log_grid(n, 20.0, 20000.0);
        let fc = 1000.0_f64;
        let omega_c = 2.0 * PI * fc;
        let spl = Array1::from_vec(
            freq.iter()
                .map(|&f| {
                    let omega = 2.0 * PI * f;
                    let mag = omega_c / (omega_c * omega_c + omega * omega).sqrt();
                    20.0 * mag.log10()
                })
                .collect::<Vec<f64>>(),
        );
        let expected: Vec<f64> = freq
            .iter()
            .map(|&f| {
                let omega = 2.0 * PI * f;
                -((omega / omega_c).atan()).to_degrees()
            })
            .collect();

        let recon = reconstruct_minimum_phase(&freq, &spl);
        let residuals: Vec<f64> = expected
            .iter()
            .zip(recon.iter())
            .map(|(&e, &r)| (e - r).abs())
            .collect();

        // Full-range max: pinned to the worst bin near f_max seen on
        // this setup (~4.4°) with a small margin.
        let full_max = residuals.iter().cloned().fold(0.0_f64, f64::max);
        assert!(
            full_max < 5.0,
            "full-range max residual should be < 5°, got {:.2}°",
            full_max
        );

        // Mid-80% (exclude outer 10% on each side) where GD-Opt
        // actually operates — tighter tolerance applies here.
        let edge = n / 10;
        let mid_max = residuals
            .iter()
            .skip(edge)
            .take(n - 2 * edge)
            .cloned()
            .fold(0.0_f64, f64::max);
        assert!(
            mid_max < 2.5,
            "mid80 max residual should be < 2.5°, got {:.2}°",
            mid_max
        );

        // Low-mid (up to ~600 Hz) must be sub-degree — this is where
        // room modes live and the GD objective is most sensitive.
        let low_mid_max = freq
            .iter()
            .zip(residuals.iter())
            .filter(|&(f, _)| *f < 600.0)
            .map(|(_, r)| *r)
            .fold(0.0_f64, f64::max);
        assert!(
            low_mid_max < 1.0,
            "residual below 600 Hz should be < 1°, got {:.3}°",
            low_mid_max
        );
    }

    #[test]
    fn excess_group_delay_boost_mask_separates_minimum_phase_from_allpass_null() {
        let n = 400usize;
        let log_min = 20.0_f64.log10();
        let log_max = 10_000.0_f64.log10();
        let freq = Array1::from_vec(
            (0..n)
                .map(|i| {
                    10.0_f64.powf(log_min + (log_max - log_min) * (i as f64) / ((n - 1) as f64))
                })
                .collect(),
        );
        // Minimum-phase 1st-order lowpass at 500 Hz + 5 ms bulk propagation delay.
        let omega_c = 2.0 * PI * 500.0;
        let delay_s = 0.005;
        let spl = Array1::from_vec(
            freq.iter()
                .map(|&f| {
                    let w = 2.0 * PI * f;
                    20.0 * (1.0 / (1.0 + (w / omega_c).powi(2)).sqrt()).log10()
                })
                .collect(),
        );
        let mp_phase_with_delay = Array1::from_vec(
            freq.iter()
                .map(|&f| {
                    let w = 2.0 * PI * f;
                    -(w / omega_c).atan().to_degrees() - 360.0 * f * delay_s
                })
                .collect(),
        );
        let mp_mask = excess_group_delay_boost_mask(&freq, &spl, &mp_phase_with_delay);
        let min_mid_mp = freq
            .iter()
            .zip(mp_mask.iter())
            .filter(|&(&f, _)| (40.0..=2000.0).contains(&f))
            .map(|(_, &m)| m)
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_mid_mp > 0.85,
            "pure minimum-phase + bulk delay must stay boost-eligible (>0.85), got {min_mid_mp:.4}"
        );

        // Add a non-minimum-phase 2nd-order all-pass phase shift centered at 200 Hz (Q=3).
        // Continuous all-pass H(s) = (s^2 - (w0/Q)s + w0^2)/(s^2 + (w0/Q)s + w0^2)
        // has flat magnitude (0 dB) and phase -2 * atan2((w0/Q)*w, w0^2 - w^2).
        let w0 = 2.0 * PI * 200.0;
        let q = 3.0;
        let nmp_phase = Array1::from_vec(
            freq.iter()
                .zip(mp_phase_with_delay.iter())
                .map(|(&f, &p)| {
                    let w = 2.0 * PI * f;
                    let allpass_deg = -2.0 * ((w0 / q) * w).atan2(w0 * w0 - w * w).to_degrees();
                    p + allpass_deg
                })
                .collect(),
        );
        let nmp_mask = excess_group_delay_boost_mask(&freq, &spl, &nmp_phase);
        let at_200 = freq
            .iter()
            .zip(nmp_mask.iter())
            .min_by(|a, b| (*a.0 - 200.0).abs().total_cmp(&(*b.0 - 200.0).abs()))
            .map(|(_, &m)| m)
            .unwrap();
        assert!(
            at_200 < 0.2,
            "non-minimum-phase all-pass region at 200 Hz must suppress boost (<0.2), got {at_200:.4}"
        );
    }

    #[test]
    fn ensure_unwrapped_phase_unwraps_principal_branches_without_refolding_room_delay() {
        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 200);
        // 3 m room propagation delay (~8.75 ms): HF log-spaced step exceeds 180 deg!
        let delay_s = 3.0 / 343.0;
        let true_unwrapped = freq.mapv(|f| -360.0 * f * delay_s);

        // Already-unwrapped curve must NOT be destructively folded back by >180 deg HF steps.
        let preserved = ensure_unwrapped_phase_degrees(&true_unwrapped);
        for (&a, &b) in preserved.iter().zip(true_unwrapped.iter()) {
            assert!(
                (a - b).abs() < 1e-12,
                "already-unwrapped room delay phase was corrupted: {a} vs {b}"
            );
        }

        // Signed [-180, 180] wrapped curve (with slight float overshoot +-180.02) on dense grid
        let dense_freq = Array1::linspace(20.0, 4000.0, 400);
        let dense_true = dense_freq.mapv(|f| -360.0 * f * 0.002);
        let mut signed_wrapped = dense_true.mapv(|p: f64| (p + 180.0).rem_euclid(360.0) - 180.0);
        signed_wrapped[10] = -180.02;
        let unwrapped_signed = ensure_unwrapped_phase_degrees(&signed_wrapped);
        assert!((unwrapped_signed[399] - dense_true[399]).abs() < 1.0);

        // Unsigned [0, 360) wrapped curve
        let unsigned_wrapped = dense_true.mapv(|p: f64| p.rem_euclid(360.0));
        let unwrapped_unsigned = ensure_unwrapped_phase_degrees(&unsigned_wrapped);
        let delta = unwrapped_unsigned[399] - unwrapped_unsigned[0];
        let expected_delta = dense_true[399] - dense_true[0];
        assert!((delta - expected_delta).abs() < 1e-9);
    }

    #[test]
    fn estimate_delay_and_offset_preserves_polarity_intercept() {
        let freq = Array1::linspace(50.0, 500.0, 50);
        // Inverted polarity (+180 deg) plus 2.5 ms excess delay.
        let excess = freq.mapv(|f| 180.0 - 360.0 * f * 0.0025);
        let (delay_ms, intercept_deg, residual) =
            estimate_delay_and_offset_from_excess_phase(&freq, &excess);
        assert!((delay_ms - 2.5).abs() < 1e-9, "delay_ms={delay_ms}");
        assert!(
            (intercept_deg - 180.0).abs() < 1e-9,
            "intercept_deg={intercept_deg}"
        );
        for &r in residual.iter() {
            assert!(r.abs() < 1e-9, "non-zero residual {r}");
        }
    }

    #[test]
    fn excess_group_delay_boost_mask_fails_safe_on_aliased_wrapped_phase() {
        // 830 ms un-windowed sweep latency wrapped on a 200-point log grid
        // (>180 deg/bin starting at 20 Hz), both raw and resampled onto a
        // 500-point grid, is Nyquist-aliased and must fail safe to 1.0.
        let coarse_freq = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 200);
        let coarse_spl = Array1::zeros(200);
        let coarse_wrapped =
            coarse_freq.mapv(|f: f64| (-360.0 * f * 0.83 + 180.0).rem_euclid(360.0) - 180.0);
        let raw_mask = excess_group_delay_boost_mask(&coarse_freq, &coarse_spl, &coarse_wrapped);
        assert!(
            raw_mask.iter().all(|&m| (m - 1.0).abs() < 1e-12),
            "raw aliased wrapped phase must fail safe to 1.0"
        );

        let curve = crate::Curve {
            freq: coarse_freq,
            spl: coarse_spl,
            phase: Some(coarse_wrapped),
            ..Default::default()
        };
        let dense_freq = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 500);
        let resampled = crate::interpolate_log_space(&dense_freq, &curve);
        let resampled_mask = excess_group_delay_boost_mask(
            &resampled.freq,
            &resampled.spl,
            resampled.phase.as_ref().unwrap(),
        );
        assert!(
            resampled_mask.iter().all(|&m| (m - 1.0).abs() < 1e-12),
            "resampled aliased wrapped phase must fail safe to 1.0"
        );
    }
}
