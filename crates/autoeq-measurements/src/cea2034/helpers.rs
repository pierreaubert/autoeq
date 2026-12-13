use ndarray::{Array1, Array2, Axis, Slice};

/// Convert SPL values to pressure values
///
/// # Arguments
/// * `spl` - Array of SPL values
///
/// # Returns
/// * Array of pressure values
///
/// # Formula
/// pressure = 10^((spl-105)/20)
pub(super) fn spl2pressure(spl: &Array1<f64>) -> Array1<f64> {
    // 10^((spl-105)/20)
    spl.mapv(|v| 10f64.powf((v - 105.0) / 20.0))
}

/// Convert pressure values to SPL values
///
/// # Arguments
/// * `p` - Array of pressure values
///
/// # Returns
/// * Array of SPL values
///
/// # Formula
/// spl = 20*log10(p) + 105
pub(super) fn pressure2spl(p: &Array1<f64>) -> Array1<f64> {
    // 20*log10(p) + 105
    p.mapv(|v| 20.0 * v.log10() + 105.0)
}

/// Convert SPL values to squared pressure values
///
/// # Arguments
/// * `spl` - 2D array of SPL values
///
/// # Returns
/// * 2D array of squared pressure values
///
/// # Details
/// Computes pressure values from SPL and then squares them using vectorized operations
pub(super) fn spl2pressure2(spl: &Array2<f64>) -> Array2<f64> {
    // Vectorized: 10^((spl-105)/20) then square
    spl.mapv(|v| {
        let p = 10f64.powf((v - 105.0) / 20.0);
        p * p
    })
}

/// Compute Mean Absolute Deviation (MAD) for a slice of SPL values
///
/// # Arguments
/// * `spl` - Array of SPL values
/// * `imin` - Start index (inclusive)
/// * `imax` - End index (exclusive)
///
/// # Returns
/// * Mean absolute deviation value
///
/// # Formula
/// mad = mean(|x - mean(x)|)
pub(super) fn mad(spl: &Array1<f64>, imin: usize, imax: usize) -> f64 {
    if imin >= imax || imax > spl.len() {
        return 0.0;
    }
    let slice = spl.slice_axis(Axis(0), Slice::from(imin..imax));
    let count = slice.len() as f64;
    let m = slice.iter().copied().sum::<f64>() / count;
    let mad_sum: f64 = slice.iter().map(|&v| (v - m).abs()).sum();
    mad_sum / count
}

/// Generate octave band frequencies
///
/// # Arguments
/// * `count` - Number of bands per octave
///
/// # Returns
/// * Vector of tuples representing (low, center, high) frequencies for each band
///
/// # Panics
/// * If count is less than 2
pub fn octave(count: usize) -> Vec<(f64, f64, f64)> {
    assert!(count >= 2, "count (N) must be >= 2");
    let reference = 1290.0_f64;
    let p = 2.0_f64.powf(1.0 / count as f64);
    let p_band = 2.0_f64.powf(1.0 / (2.0 * count as f64));
    let o_iter: i32 = (count as i32 * 10 + 1) / 2;
    let mut centers: Vec<f64> = Vec::with_capacity((o_iter as usize) * 2 + 1);
    for i in (1..=o_iter).rev() {
        centers.push(reference / p.powi(i));
    }
    centers.push(reference);
    for i in 1..=o_iter {
        let center = reference * p.powi(i);
        if (center / p_band) <= 20000.0 {
            centers.push(reference * p.powi(i));
        }
    }
    centers
        .into_iter()
        .map(|c| (c / p_band, c, c * p_band))
        .collect()
}

/// Compute octave band intervals for a given frequency array
///
/// # Arguments
/// * `count` - Number of bands per octave
/// * `freq` - Array of frequencies
///
/// # Returns
/// * Vector of tuples representing (start_index, end_index) for each band
pub fn octave_intervals(count: usize, freq: &Array1<f64>) -> Vec<(usize, usize)> {
    let bands = octave(count);

    // Python logic: band_min_freq = max(100, min_freq)
    let min_freq = freq[0];
    let band_min_freq = 100.0_f64.max(min_freq);

    let mut out = Vec::new();
    for (low, center, high) in bands.into_iter() {
        if center < band_min_freq || center > 12000.0 {
            continue; // skip bands outside desired range
        }
        // Match Python: dfu.loc[(dfu.Freq >= band_min) & (dfu.Freq <= band_max)]
        // Python uses inclusive bounds on both ends
        let imin = freq.iter().position(|&f| f >= low).unwrap_or(freq.len());
        let imax = freq.iter().position(|&f| f > high).unwrap_or(freq.len());
        if imin < imax {
            out.push((imin, imax));
        }
    }
    out
}

/// Compute the Narrow Band Deviation (NBD) metric
///
/// # Arguments
/// * `intervals` - Vector of (start_index, end_index) tuples for frequency bands
/// * `spl` - SPL measurements
///
/// # Returns
/// * NBD value as f64
pub fn nbd(intervals: &[(usize, usize)], spl: &Array1<f64>) -> f64 {
    let mut sum = 0.0;
    let mut cnt = 0.0;
    for &(imin, imax) in intervals.iter() {
        if imin >= imax {
            continue; // skip empty bands
        }
        let v = mad(spl, imin, imax);
        if v.is_finite() {
            sum += v;
            cnt += 1.0;
        }
    }
    if cnt == 0.0 { f64::NAN } else { sum / cnt }
}

/// Compute the Low Frequency Extension (LFX) metric
///
/// # Arguments
/// * `freq` - Frequency array
/// * `lw` - Listening window SPL measurements
/// * `sp` - Sound power SPL measurements
///
/// # Returns
/// * LFX value as f64 (log10 of the frequency)
pub fn lfx(freq: &Array1<f64>, lw: &Array1<f64>, sp: &Array1<f64>) -> f64 {
    // Match Python behavior:
    // LW reference is mean(LW) over [300 Hz, 10 kHz], inclusive on both ends.
    // Implemented by indices: [first f >= 300] .. [first f > 10000]
    let lw_min = freq.iter().position(|&f| f >= 300.0).unwrap_or(freq.len());
    let lw_max = freq.iter().position(|&f| f > 10000.0).unwrap_or(freq.len());
    if lw_min >= lw_max {
        return (300.0_f64).log10();
    }
    let lw_ref = lw
        .slice_axis(Axis(0), Slice::from(lw_min..lw_max))
        .mean()
        .unwrap_or(0.0)
        - 6.0;
    // Collect indices where freq <= 300 Hz AND SP <= (LW_ref)
    let mut indices: Vec<usize> = Vec::new();
    for (i, (&f, &spv)) in freq.iter().zip(sp.iter()).enumerate() {
        if f <= 300.0 && spv <= lw_ref {
            indices.push(i);
        }
    }
    if indices.is_empty() {
        // No frequency bin meets the -6 dB criterion → fall back to lowest frequency
        return freq[0].log10();
    }

    // Identify the first contiguous group of indices (as in Python implementation)
    let mut last_idx = indices[0];
    for &idx in indices.iter().skip(1) {
        if idx == last_idx + 1 {
            last_idx = idx;
        } else {
            break; // stop at the end of the first consecutive block
        }
    }

    // Use the next frequency bin (pos + 1) to align with Python behavior
    let next_idx = last_idx + 1;
    if next_idx < freq.len() {
        freq[next_idx].log10()
    } else {
        // Some measurements might end at/below 300 Hz, use default per Python
        (300.0_f64).log10()
    }
}

/// Smooth, non-gameable Low Frequency Extension ($\widehat{\text{LFX}}$) metric
/// (Wave 3, B16).
///
/// Integrates the downward cumulative survival probability of Sound Power staying
/// above the `-6 dB` Listening Window reference from `300 Hz` down to `20 Hz`:
///
/// $$\widehat{\text{LFX}} = \log_{10} 300 - \int_{\log_{10} 20}^{\log_{10} 300} \prod_{u=\xi}^{\log_{10} 300} \sigma\!\left(\frac{\text{SP}(10^u) - \text{LW}_{\text{ref}}}{0.75}\right)\, d\xi$$
///
/// Unlike the discontinuous first-contiguous-block `lfx`, an isolated narrow
/// sub-bass spike below a rolled-off region cannot game $\widehat{\text{LFX}}$
/// because the downward cumulative product from `300 Hz` decays to `0` across
/// the roll-off before reaching the spike.
pub fn lfx_smooth(freq: &Array1<f64>, lw: &Array1<f64>, sp: &Array1<f64>) -> f64 {
    let lw_min = freq.iter().position(|&f| f >= 300.0).unwrap_or(freq.len());
    let lw_max = freq.iter().position(|&f| f > 10000.0).unwrap_or(freq.len());
    if lw_min >= lw_max || freq.len() != sp.len() {
        return 300.0_f64.log10();
    }
    let lw_ref = lw
        .slice_axis(Axis(0), Slice::from(lw_min..lw_max))
        .mean()
        .unwrap_or(0.0)
        - 6.0;

    // Retain all finite positive points so interpolation spans [20 Hz, 300 Hz]
    // accurately even when a grid (such as standard ISO 1/3-octave: 250 -> 315 Hz)
    // has no bin at exactly 300 Hz.
    let pts: Vec<(f64, f64)> = freq
        .iter()
        .zip(sp.iter())
        .filter_map(|(&f, &s)| (f.is_finite() && f > 0.0 && s.is_finite()).then_some((f.log10(), s)))
        .collect();
    if pts.len() < 2 {
        return 300.0_f64.log10();
    }

    // Evaluate downward from 300 Hz toward 20 Hz on a uniform log10 quadrature grid
    // (grid-density invariant!) using a running log-survival product weighted by
    // step width so resampling does not change the product decay rate.
    const STEPS: usize = 128;
    const SCALE_DB: f64 = 0.75;
    const DECAY_RATE_PER_DECADE: f64 = 48.0;

    let x_lo = pts.first().unwrap().0.max(20.0_f64.log10());
    let x_hi = pts.last().unwrap().0.min(300.0_f64.log10());
    if x_hi <= x_lo {
        return 300.0_f64.log10();
    }
    let dx = (x_hi - x_lo) / STEPS as f64;

    let interp_sp = |x: f64| -> f64 {
        let idx = pts.partition_point(|&(px, _)| px < x);
        if idx == 0 {
            pts[0].1
        } else if idx >= pts.len() {
            pts[pts.len() - 1].1
        } else {
            let (x0, y0) = pts[idx - 1];
            let (x1, y1) = pts[idx];
            let t = ((x - x0) / (x1 - x0).max(1e-12)).clamp(0.0, 1.0);
            y0 * (1.0 - t) + y1 * t
        }
    };

    let mut log_survival = 0.0_f64;
    let mut integral = 0.0_f64;
    for k in (0..STEPS).rev() {
        let x_mid = x_lo + (k as f64 + 0.5) * dx;
        let sp_val = interp_sp(x_mid);
        let z = ((sp_val - lw_ref) / SCALE_DB).clamp(-40.0, 40.0);
        let sig = 1.0 / (1.0 + (-z).exp());
        // Continuous-grid equivalent of product_{u >= xi} sigma(u):
        // survival(xi) = exp(integral_{xi}^{x_hi} ln(sigma(u)) * rate du)
        log_survival += sig.max(1e-15).ln() * (DECAY_RATE_PER_DECADE * dx);
        integral += log_survival.exp() * dx;
    }
    (300.0_f64.log10() - integral).clamp(x_lo, 300.0_f64.log10())
}

/// Compute the Smoothness Metric (SM)
///
/// # Arguments
/// * `freq` - Frequency array
/// * `spl` - SPL measurements
///
/// # Returns
/// * SM value as f64 (R-squared value)
pub fn sm(freq: &Array1<f64>, spl: &Array1<f64>) -> f64 {
    // Inclusive [100, 16000] Hz band, as in spinorama's score filter.
    let f_min = freq.iter().position(|&f| f >= 100.0).unwrap_or(freq.len());
    let f_max = freq.iter().position(|&f| f > 16000.0).unwrap_or(freq.len());
    if f_min >= f_max {
        return f64::NAN;
    }
    let x: Array1<f64> = freq
        .slice_axis(Axis(0), Slice::from(f_min..f_max))
        .mapv(|v| v.log10());
    let y: Array1<f64> = spl
        .slice_axis(Axis(0), Slice::from(f_min..f_max))
        .to_owned();
    normalized_smoothness(&x, &y)
}

/// Smoothness (SM) as in spinorama's `compute_smoothness_regression`:
/// normalize the response to the VituixCAD reference slope of -1
/// against ln(f) (i.e. `-ln(10)` dB per decade on a log10 axis), then
/// take the R² of the regression of the normalized response, clamped
/// to `[0, 1]`. Plain Pearson R² of the raw response is *not*
/// equivalent: the shear changes the correlation.
fn normalized_smoothness(x: &Array1<f64>, y: &Array1<f64>) -> f64 {
    let mx = x.mean().unwrap_or(0.0);
    let my = y.mean().unwrap_or(0.0);
    let dx = x.mapv(|v| v - mx);
    let dy = y.mapv(|v| v - my);
    let ss_xx = (&dx * &dx).sum();
    let ss_yy = (&dy * &dy).sum();
    if ss_xx == 0.0 || ss_yy == 0.0 {
        // Degenerate case: perfectly flat or single-point response.
        return 1.0;
    }
    let slope = (&dx * &dy).sum() / ss_xx;
    // Reference slope of -1 against ln(f) is -ln(10) per decade.
    let reference = -std::f64::consts::LN_10;
    let normalized = y + &x.mapv(|v| v * (reference - slope));
    let ny_mean = normalized.mean().unwrap_or(0.0);
    let dn = &normalized - ny_mean;
    let nss_yy = (&dn * &dn).sum();
    if nss_yy == 0.0 {
        return 1.0;
    }
    let n_slope = (&dx * &dn).sum() / ss_xx;
    let n_intercept = ny_mean - n_slope * mx;
    let ss_res = normalized
        .iter()
        .zip(x.iter())
        .map(|(yv, xv)| (yv - (n_intercept + n_slope * xv)).powi(2))
        .sum::<f64>();
    (1.0 - ss_res / nss_yy).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm_matches_spinorama_normalized_smoothness() {
        // Same synthetic curve as the Python reference
        // (spinorama.compute.smoothness): 64 log-spaced points,
        // expected smoothness 0.9371650338627349.
        let freq: Array1<f64> =
            Array1::from_iter((0..64).map(|i| 100.0 * (160.0_f64).powf(f64::from(i) / 63.0)));
        let spl: Array1<f64> = freq.mapv(|f| {
            -0.8 * (f / 1000.0).log10()
                + 0.6 * (2.0 * std::f64::consts::PI * (f / 100.0).log10() / 1.5).sin()
                - 0.02 * (f / 1000.0)
        });
        let value = sm(&freq, &spl);
        assert!(
            (value - 0.937_165_033_862_734_9).abs() < 1e-9,
            "normalized smoothness {value} differs from Python reference"
        );
    }

    #[test]
    fn sm_is_one_for_a_perfect_line() {
        let freq: Array1<f64> = Array1::from_iter((0..32).map(|i| 100.0 * 2.0_f64.powi(i)));
        let spl: Array1<f64> = freq.mapv(|f| -3.0 * (f / 1000.0).log10() + 85.0);
        assert!((sm(&freq, &spl) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn lfx_smooth_tracks_real_rolloff_and_rejects_isolated_sub_bass_spike() {
        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 12_000.0_f64.log10(), 256);
        let lw = Array1::from_elem(freq.len(), 80.0);
        // 2nd-order sealed roll-off with -6 dB knee near 60 Hz.
        let sp_clean = freq.mapv(|f| {
            let ratio = f / 60.0;
            80.0 - 6.0 / (ratio * ratio)
        });
        let lfx_clean = 10.0_f64.powf(lfx_smooth(&freq, &lw, &sp_clean));
        assert!(
            (45.0..=80.0).contains(&lfx_clean),
            "clean rolloff LFX should be near 60 Hz, got {lfx_clean:.1} Hz"
        );

        // Inject an isolated +20 dB spike at 28 Hz while 35..55 Hz remains rolled off.
        let mut sp_spiked = sp_clean.clone();
        for (i, &f) in freq.iter().enumerate() {
            if (26.0..=30.0).contains(&f) {
                sp_spiked[i] = 85.0;
            }
        }
        let lfx_spiked = 10.0_f64.powf(lfx_smooth(&freq, &lw, &sp_spiked));
        assert!(
            (lfx_spiked - lfx_clean).abs() < 1.5,
            "isolated 28 Hz spike must not game lfx_smooth: clean={lfx_clean:.1} Hz, spiked={lfx_spiked:.1} Hz"
        );
    }
}
