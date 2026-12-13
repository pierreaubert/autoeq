//! Core supporting-source filter computation.

use super::{SupportingSourceFilter, generate_velvet_noise};
use crate::Curve;
use crate::error::{AutoeqError, Result};
use ndarray::Array1;
use num_complex::Complex64;
use roomeq_model::{PrecedenceLimitBand, SupportingSourceConfig, SupportingSourceDecorrelation};
use rustfft::FftPlanner;

/// Maximum allowed supporting-source gain relative to the primary, in dB.
/// This is a safety clamp to prevent the filter from requesting absurd
/// headroom when the support measurement is weak or noisy.
const MAX_SUPPORT_GAIN_DB: f64 = 24.0;
/// Target mean inter-impulse interval for velvet decorrelation. This is the
/// 3–5 ms range used by the supporting-source design, centred at 4 ms.
const VELVET_MEAN_SPACING_MS: f64 = 4.0;

/// Compute the supporting-source filter from averaged magnitude responses.
pub fn compute_supporting_source_filter(
    primary: &Curve,
    support: &Curve,
    target: &Curve,
    config: &SupportingSourceConfig,
    sample_rate: f64,
) -> Result<SupportingSourceFilter> {
    // 1. Build a common log-frequency grid covering the union of all three curves.
    let common_freq = common_frequency_grid(&primary.freq, &support.freq, &target.freq)?;

    // 2. Interpolate all curves onto the common grid.
    let primary_i = autoeq_core::interpolate_log_space(&common_freq, primary);
    let support_i = autoeq_core::interpolate_log_space(&common_freq, support);
    let target_i = autoeq_core::interpolate_log_space(&common_freq, target);

    // 3. Smooth to 1/3-octave.
    let primary_smooth = smooth_one_third_octave(&primary_i)?;
    let support_smooth = smooth_one_third_octave(&support_i)?;
    let target_smooth = smooth_one_third_octave(&target_i)?;

    // 4. Constrain the target.
    let (constrained_spl, precedence_hits) = constrain_target(
        &target_smooth.spl,
        &primary_smooth.spl,
        &config.precedence_limits,
        &common_freq,
    );

    // 5. Compute supporting-source gain in dB and linear magnitude.
    let support_gain_db =
        compute_support_gain_db(&constrained_spl, &primary_smooth.spl, &support_smooth.spl);

    // 6. Zero the gain outside the trustworthy support: the configured
    // compensation band intersected with the measured primary/support overlap
    // (F09). A parametric target may extend beyond measured data, but a
    // measured speaker transfer must not become an invertible endpoint
    // plateau where no measurement exists.
    let measured_lo = primary.freq[0].max(support.freq[0]);
    let measured_hi =
        primary.freq[primary.freq.len() - 1].min(support.freq[support.freq.len() - 1]);
    let mut windowed_gain_db = support_gain_db.clone();
    for (i, &f) in common_freq.iter().enumerate() {
        if f < config.freq_range_hz.0
            || f > config.freq_range_hz.1
            || f < measured_lo
            || f > measured_hi
        {
            windowed_gain_db[i] = f64::NEG_INFINITY;
        }
    }

    // 7. Build a Curve with the windowed gain so we can extract minimum phase.
    let mut gain_curve = Curve {
        freq: common_freq.clone(),
        spl: Array1::from(windowed_gain_db.clone()),
        ..Default::default()
    };

    // Replace -inf with a very low value for phase extraction.
    let finite_gain_db: Vec<f64> = gain_curve
        .spl
        .iter()
        .map(|&v| if v.is_finite() { v } else { -120.0 })
        .collect();
    gain_curve.spl = Array1::from(finite_gain_db);

    // 8. Build the FIR using minimum-phase extraction.
    let gain_db: Vec<f64> = gain_curve.spl.iter().copied().collect();
    let mut taps = minimum_phase_fir(&common_freq, &gain_db, config.fir_taps, sample_rate)?;

    // 11. Optional velvet-noise decorrelation (pre-convolved into FIR).
    if config.decorrelation == SupportingSourceDecorrelation::VelvetNoise
        && config.velvet_noise_taps > 0
    {
        let target_spacing_samples = (sample_rate * VELVET_MEAN_SPACING_MS / 1_000.0).max(1.0);
        // The generator samples uniformly from [1, 1/density], so its mean
        // spacing is approximately (1 + 1/density) / 2.
        let density = 1.0 / (2.0 * target_spacing_samples - 1.0);
        let mut velvet = generate_velvet_noise(config.velvet_noise_taps, density, 0xdeadbeef);
        // The raw velvet sequence contains one unit-amplitude impulse per
        // event.  Convolution would otherwise add roughly 10*log10(N) dB of
        // broadband energy, defeating the support-gain limit.  Preserve unit
        // energy before folding it into the designed FIR.
        let energy = velvet.iter().map(|tap| tap * tap).sum::<f64>().sqrt();
        if energy > 0.0 {
            for tap in &mut velvet {
                *tap /= energy;
            }
        }
        taps = convolve_fir(&taps, &velvet);
        truncate_preserving_energy(&mut taps, config.fir_taps);
    }

    // 12. Keep exported convolution IRs peak-bounded, while returning the
    // removed level for an explicit gain stage in the deployed graph.
    let max_abs = taps.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let normalization_gain_db = if max_abs > 0.0 {
        for tap in &mut taps {
            *tap /= max_abs;
        }
        20.0 * max_abs.log10()
    } else {
        0.0
    };

    // 13. Enforce the precedence limit on the realized filter (F08).
    // Decorrelation, truncation, and peak normalization reshape the response
    // after the design-time constraint, so re-evaluate taps + gain against
    // the same bands and scale broadband when the ceiling is breached. The
    // reported gain is updated to the realized response so downstream curves
    // describe the deployed filter, not the pre-realization design.
    let realized_gain_db = enforce_realized_precedence_limit(
        &mut taps,
        normalization_gain_db,
        &primary_smooth.spl,
        &support_smooth.spl,
        &config.precedence_limits,
        &common_freq,
        config.freq_range_hz,
        sample_rate,
    );
    gain_curve.spl = Array1::from(realized_gain_db);

    // A magnitude response has no direct/late time split. Do not manufacture
    // an absolute DRR by assigning a fixed fraction of the same response to
    // both fields: that makes the reported pre-compensation value tautological.
    // Populate these only when the supporting-source input contract carries
    // time-gated impulse evidence.
    let drr_before_db = None;
    let drr_after_db = None;

    let constrained_target = Curve {
        freq: common_freq,
        spl: constrained_spl,
        ..Default::default()
    };

    Ok(SupportingSourceFilter {
        taps,
        normalization_gain_db,
        constrained_target,
        // Report the same finite, band-windowed response used to design the
        // deployed FIR. Its frequency grid is `constrained_target.freq`.
        support_gain_db: gain_curve.spl.to_vec(),
        drr_before_db,
        drr_after_db,
        precedence_limit_hits: precedence_hits,
    })
}

/// Build a common log-frequency grid from three frequency vectors.
fn common_frequency_grid(a: &Array1<f64>, b: &Array1<f64>, c: &Array1<f64>) -> Result<Array1<f64>> {
    if a.is_empty() || b.is_empty() || c.is_empty() {
        return Err(AutoeqError::InvalidMeasurement {
            message: "Cannot build common grid from empty curve".to_string(),
        });
    }
    let lo = a[0].min(b[0]).min(c[0]).max(1.0);
    let hi = a[a.len() - 1].max(b[b.len() - 1]).max(c[c.len() - 1]);
    if !(lo.is_finite() && hi.is_finite() && lo < hi) {
        return Err(AutoeqError::InvalidMeasurement {
            message: "Invalid frequency range for common grid".to_string(),
        });
    }

    // Use the finest resolution among the three inputs, capped at a reasonable
    // number of points for FFT-based processing.
    let n = (a.len().max(b.len()).max(c.len()) * 2).clamp(256, 4096);
    let log_lo = lo.log10();
    let log_hi = hi.log10();
    Ok(Array1::from_vec(
        (0..n)
            .map(|i| 10.0_f64.powf(log_lo + (log_hi - log_lo) * i as f64 / (n - 1) as f64))
            .collect(),
    ))
}

/// Smooth a curve to 1/3-octave resolution.
fn smooth_one_third_octave(curve: &Curve) -> Result<Curve> {
    Ok(autoeq_core::smooth_one_over_n_octave(curve, 3))
}

/// Apply no-cancellation floor and precedence ceiling.
fn constrain_target(
    target: &Array1<f64>,
    primary: &Array1<f64>,
    limits: &[PrecedenceLimitBand],
    freq: &Array1<f64>,
) -> (Array1<f64>, usize) {
    let mut d_mod = target.clone();
    let mut hits = 0_usize;

    for i in 0..freq.len() {
        // No-cancellation floor.
        if d_mod[i] < primary[i] {
            d_mod[i] = primary[i];
        }

        // Precedence ceiling.
        if let Some(limit_db) = limit_at_freq(freq[i], limits) {
            // The configured limit applies to the lagging support source, while
            // `d_mod` is the incoherent primary+support total. Convert the
            // support-to-primary energy ratio into the corresponding total.
            let total_limit_db = 10.0 * (1.0 + 10.0_f64.powf(limit_db / 10.0)).log10();
            let ceiling = primary[i] + total_limit_db;
            if d_mod[i] > ceiling {
                d_mod[i] = ceiling;
                hits += 1;
            }
        }
    }

    (d_mod, hits)
}

fn limit_at_freq(f: f64, limits: &[PrecedenceLimitBand]) -> Option<f64> {
    for band in limits {
        if f >= band.low_hz && f <= band.high_hz {
            return Some(band.limit_db);
        }
    }
    None
}

/// Realized-response ripple tolerated before the precedence ceiling is
/// re-enforced. Below this the FIR already honours the design limit and no
/// broadband scaling is applied.
const REALIZED_LIMIT_TOLERANCE_DB: f64 = 0.5;
/// Floor reported for realized filter gain, matching the design mute level.
const REALIZED_GAIN_FLOOR_DB: f64 = -120.0;

/// Enforce precedence bands on the delivered filter.
///
/// Returns the realized filter gain (taps + normalization gain) on
/// `common_freq` for reporting. When the realized support/primary ratio
/// breaches a band ceiling beyond tolerance, the taps are scaled down
/// broadband so the worst bin meets the limit.
#[allow(clippy::too_many_arguments)]
fn enforce_realized_precedence_limit(
    taps: &mut [f64],
    normalization_gain_db: f64,
    primary_smooth_db: &Array1<f64>,
    support_smooth_db: &Array1<f64>,
    limits: &[PrecedenceLimitBand],
    common_freq: &Array1<f64>,
    compensation_band_hz: (f64, f64),
    sample_rate: f64,
) -> Vec<f64> {
    let realized_filter_db =
        realized_filter_gain_db(taps, normalization_gain_db, common_freq, sample_rate);
    if taps.is_empty() {
        return realized_filter_db;
    }
    let mut worst_excess_db: f64 = 0.0;
    for (i, &frequency) in common_freq.iter().enumerate() {
        if frequency < compensation_band_hz.0 || frequency > compensation_band_hz.1 {
            continue;
        }
        let Some(limit_db) = limit_at_freq(frequency, limits) else {
            continue;
        };
        let realized_ratio_db = realized_filter_db[i] + support_smooth_db[i] - primary_smooth_db[i];
        worst_excess_db = worst_excess_db.max(realized_ratio_db - limit_db);
    }
    if worst_excess_db > REALIZED_LIMIT_TOLERANCE_DB {
        let scale = 10.0_f64.powf(-worst_excess_db / 20.0);
        for tap in taps.iter_mut() {
            *tap *= scale;
        }
        return realized_filter_gain_db(taps, normalization_gain_db, common_freq, sample_rate);
    }
    realized_filter_db
}

/// Realized filter gain in dB (taps plus normalization gain) on `freq`.
fn realized_filter_gain_db(
    taps: &[f64],
    normalization_gain_db: f64,
    freq: &Array1<f64>,
    sample_rate: f64,
) -> Vec<f64> {
    if taps.is_empty() {
        return vec![REALIZED_GAIN_FLOOR_DB; freq.len()];
    }
    crate::response::compute_fir_complex_response(taps, freq, sample_rate)
        .iter()
        .map(|h| {
            let gain = 20.0 * h.norm().log10() + normalization_gain_db;
            if gain.is_finite() {
                gain.max(REALIZED_GAIN_FLOOR_DB)
            } else {
                REALIZED_GAIN_FLOOR_DB
            }
        })
        .collect()
}

/// Compute supporting-source gain in dB: sqrt(d² - p²) / s.
fn compute_support_gain_db(
    constrained_target: &Array1<f64>,
    primary: &Array1<f64>,
    support: &Array1<f64>,
) -> Vec<f64> {
    constrained_target
        .iter()
        .zip(primary.iter())
        .zip(support.iter())
        .map(|((&d_db, &p_db), &s_db)| {
            let d_lin = 10.0_f64.powf(d_db / 20.0);
            let p_lin = 10.0_f64.powf(p_db / 20.0);
            let s_lin = 10.0_f64.powf(s_db / 20.0).max(1e-12);
            let w_lin2 = (d_lin * d_lin - p_lin * p_lin).max(0.0);
            let w_lin = w_lin2.sqrt() / s_lin;
            let w_db = 20.0 * w_lin.max(1e-12).log10();
            w_db.min(MAX_SUPPORT_GAIN_DB)
        })
        .collect()
}

/// Build a minimum-phase FIR from a log-frequency magnitude response.
///
/// 1. Reconstruct minimum phase from the log-magnitude via Hilbert transform.
/// 2. Build a complex frequency response on the log grid.
/// 3. Interpolate magnitude and phase to a uniform linear grid.
/// 4. IFFT to obtain a causal minimum-phase impulse response.
fn minimum_phase_fir(
    freq: &Array1<f64>,
    mag_db: &[f64],
    n_taps: usize,
    sample_rate: f64,
) -> Result<Vec<f64>> {
    if n_taps == 0 {
        return Ok(Vec::new());
    }
    if !n_taps.is_multiple_of(2) {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!("FIR tap count must be even, got {}", n_taps),
        });
    }

    // Build a curve from the gain response and extract minimum phase.
    let gain_curve = Curve {
        freq: freq.clone(),
        spl: Array1::from(mag_db.to_vec()),
        ..Default::default()
    };
    let min_phase_deg =
        autoeq_core::phase_utils::reconstruct_minimum_phase(&gain_curve.freq, &gain_curve.spl);

    let fft_size = (n_taps * 8).max(1024).next_power_of_two();
    let n_bins = fft_size / 2 + 1;
    let df = sample_rate / fft_size as f64;
    let linear_freqs: Vec<f64> = (0..n_bins).map(|i| i as f64 * df).collect();

    // Interpolate magnitude and phase to a uniform linear grid.
    let mag_db_lin = interpolate_log_space_scalar(freq, mag_db, &linear_freqs);
    let phase_deg_lin =
        interpolate_log_space_scalar(freq, min_phase_deg.as_slice().unwrap(), &linear_freqs);

    // Build complex spectrum with conjugate symmetry.
    let mut spectrum: Vec<Complex64> = linear_freqs
        .iter()
        .zip(mag_db_lin.iter())
        .zip(phase_deg_lin.iter())
        .map(|((&_f, &db), &phase)| {
            let mag = 10.0_f64.powf(db / 20.0);
            Complex64::from_polar(mag, phase.to_radians())
        })
        .collect();

    // DC and Nyquist must be real.
    spectrum[0] = Complex64::new(spectrum[0].norm(), 0.0);
    if n_bins > 1 {
        spectrum[n_bins - 1] = Complex64::new(spectrum[n_bins - 1].norm(), 0.0);
    }

    // Mirror spectrum.
    let mut full_spectrum: Vec<Complex64> = Vec::with_capacity(fft_size);
    full_spectrum.extend_from_slice(&spectrum);
    for i in (1..n_bins - 1).rev() {
        full_spectrum.push(spectrum[i].conj());
    }

    // IFFT.
    let mut planner = FftPlanner::new();
    let ifft = planner.plan_fft_inverse(fft_size);
    ifft.process(&mut full_spectrum);

    let ir: Vec<f64> = full_spectrum
        .iter()
        .map(|c| c.re / fft_size as f64)
        .collect();

    // Take first n_taps. For a minimum-phase design we avoid a window that
    // zeros the first sample (e.g. Hann); truncation artifacts are mild for
    // the long FIR lengths used here.
    let taps: Vec<f64> = ir.iter().take(n_taps).copied().collect();

    Ok(taps)
}

/// Log-space interpolation of a scalar curve onto a new frequency grid.
fn interpolate_log_space_scalar(
    freq_in: &Array1<f64>,
    val_in: &[f64],
    freq_out: &[f64],
) -> Vec<f64> {
    let n_in = freq_in.len().min(val_in.len());
    if n_in == 0 {
        return vec![0.0; freq_out.len()];
    }
    if n_in == 1 {
        return vec![val_in[0]; freq_out.len()];
    }
    let mut out = Vec::with_capacity(freq_out.len());
    let mut cursor = 1usize;
    for &f in freq_out {
        if f <= freq_in[0] {
            out.push(val_in[0]);
            continue;
        }
        if f >= freq_in[n_in - 1] {
            out.push(val_in[n_in - 1]);
            continue;
        }
        // Maintain monotonic cursor for O(N_in + N_out) traversal on sorted grids,
        // resetting safely if freq_out is non-monotonic.
        if freq_in[cursor - 1] > f {
            cursor = 1;
        }
        while cursor < n_in && freq_in[cursor] < f {
            cursor += 1;
        }
        let f0 = freq_in[cursor - 1];
        let f1 = freq_in[cursor];
        let v0 = val_in[cursor - 1];
        let v1 = val_in[cursor];
        let denom = (f1 / f0).ln();
        let t = if denom.abs() <= f64::EPSILON {
            0.0
        } else {
            ((f / f0).ln() / denom).clamp(0.0, 1.0)
        };
        out.push(v0 + t * (v1 - v0));
    }
    out
}

/// Convolve two FIRs, switching to O(N log N) FFT convolution for longer taps.
fn convolve_fir(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let n = a.len() + b.len() - 1;
    if a.len().min(b.len()) <= 64 {
        let mut out = vec![0.0; n];
        for (i, &av) in a.iter().enumerate() {
            for (j, &bv) in b.iter().enumerate() {
                out[i + j] += av * bv;
            }
        }
        return out;
    }

    let fft_size = n.next_power_of_two();
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let ifft = planner.plan_fft_inverse(fft_size);
    let mut fa = vec![Complex64::new(0.0, 0.0); fft_size];
    let mut fb = vec![Complex64::new(0.0, 0.0); fft_size];
    for (dst, &v) in fa.iter_mut().zip(a.iter()) {
        dst.re = v;
    }
    for (dst, &v) in fb.iter_mut().zip(b.iter()) {
        dst.re = v;
    }
    fft.process(&mut fa);
    fft.process(&mut fb);
    for (x, y) in fa.iter_mut().zip(fb.iter()) {
        *x *= *y;
    }
    ifft.process(&mut fa);
    let scale = 1.0 / fft_size as f64;
    fa.into_iter().take(n).map(|c| c.re * scale).collect()
}

fn truncate_preserving_energy(taps: &mut Vec<f64>, retained_len: usize) {
    if taps.len() <= retained_len {
        return;
    }
    let full_energy = taps.iter().map(|tap| tap * tap).sum::<f64>().sqrt();
    taps.truncate(retained_len);
    let retained_energy = taps.iter().map(|tap| tap * tap).sum::<f64>().sqrt();
    if full_energy > 0.0 && retained_energy > 0.0 {
        let compensation = full_energy / retained_energy;
        for tap in taps {
            *tap *= compensation;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    fn flat_curve(freq: &[f64], spl: f64) -> Curve {
        Curve {
            freq: Array1::from(freq.to_vec()),
            spl: Array1::from_elem(freq.len(), spl),
            ..Default::default()
        }
    }

    #[test]
    fn constrain_target_floor_and_ceiling() {
        let freq = Array1::from_vec(vec![100.0, 1000.0, 10000.0]);
        let primary = Array1::from_vec(vec![0.0, 0.0, 0.0]);
        let target = Array1::from_vec(vec![-5.0, 20.0, 5.0]);
        let limits = vec![
            PrecedenceLimitBand {
                low_hz: 50.0,
                high_hz: 500.0,
                limit_db: 10.0,
            },
            PrecedenceLimitBand {
                low_hz: 500.0,
                high_hz: 20000.0,
                limit_db: 6.0,
            },
        ];
        let (d_mod, hits) = constrain_target(&target, &primary, &limits, &freq);
        assert_eq!(d_mod[0], 0.0, "floor should lift -5 dB to 0 dB");
        let expected_total_for_support_plus_6_db = 10.0 * (1.0 + 10.0_f64.powf(6.0 / 10.0)).log10();
        assert!(
            (d_mod[1] - expected_total_for_support_plus_6_db).abs() < 1.0e-12,
            "total should be capped so the support itself is +6 dB"
        );
        assert_eq!(d_mod[2], 5.0, "within limits");
        assert_eq!(hits, 1);
    }

    #[test]
    fn uncovered_precedence_frequencies_are_not_clamped_or_counted() {
        let target = Array1::from_vec(vec![90.0, 90.0]);
        let primary = Array1::from_vec(vec![80.0, 80.0]);
        let freq = Array1::from_vec(vec![50.0, 1_000.0]);
        let limits = vec![PrecedenceLimitBand {
            low_hz: 100.0,
            high_hz: 500.0,
            limit_db: 3.0,
        }];
        let (constrained, hits) = constrain_target(&target, &primary, &limits, &freq);
        assert_eq!(constrained, target);
        assert_eq!(hits, 0);
    }

    #[test]
    fn support_gain_fills_primary_notch() {
        let freq = Array1::logspace(10.0, f64::log10(100.0), f64::log10(10000.0), 100);
        let mut primary_spl = Array1::from_elem(100, 0.0);
        let notch_idx = 50;
        primary_spl[notch_idx] = -10.0;
        let primary = Curve {
            freq: freq.clone(),
            spl: primary_spl,
            ..Default::default()
        };
        let support = flat_curve(freq.as_slice().unwrap(), 0.0);
        let target = flat_curve(freq.as_slice().unwrap(), 0.0);
        let config = SupportingSourceConfig::default();
        let result =
            compute_supporting_source_filter(&primary, &support, &target, &config, 48000.0)
                .expect("filter computation should succeed");
        assert!(!result.taps.is_empty());
        assert!(result.taps.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn filter_is_causal_and_has_early_energy() {
        let freq = Array1::logspace(10.0, f64::log10(100.0), f64::log10(10000.0), 100);
        let primary = flat_curve(freq.as_slice().unwrap(), 0.0);
        let support = flat_curve(freq.as_slice().unwrap(), 0.0);
        let mut target = primary.clone();
        target.spl += 3.0; // need 3 dB more energy everywhere
        let config = SupportingSourceConfig {
            decorrelation: SupportingSourceDecorrelation::None,
            ..Default::default()
        };
        let result =
            compute_supporting_source_filter(&primary, &support, &target, &config, 48000.0)
                .unwrap();
        // A minimum-phase +3 dB shelf should have its largest tap at or very
        // near the beginning.
        let peak_idx = result
            .taps
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert!(
            peak_idx <= result.taps.len() / 8,
            "minimum-phase peak should be early, got index {} of {}",
            peak_idx,
            result.taps.len()
        );
    }

    #[test]
    fn realized_filter_honours_precedence_limit() {
        // F08: the delivered FIR + normalization gain must satisfy the same
        // support/primary limit used to justify the design (6 dB above
        // 500 Hz), not just the pre-realization target.
        let freq = vec![20.0, 100.0, 1000.0, 20000.0];
        let primary = flat_curve(&freq, 80.0);
        let support = flat_curve(&freq, 75.0);
        let target = flat_curve(&freq, 100.0);
        let config = SupportingSourceConfig::default();
        let result =
            compute_supporting_source_filter(&primary, &support, &target, &config, 48_000.0)
                .expect("filter computation should succeed");
        let grid: Vec<f64> = (0..200)
            .map(|i| 600.0 * (18000.0_f64 / 600.0).powf(i as f64 / 199.0))
            .collect();
        let grid_array = Array1::from(grid);
        let response =
            crate::response::compute_fir_complex_response(&result.taps, &grid_array, 48_000.0);
        let norm_linear = 10.0_f64.powf(result.normalization_gain_db / 20.0);
        let worst = response
            .iter()
            .map(|h| 20.0 * (h.norm() * norm_linear).log10() + 75.0 - 80.0)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            worst <= 7.0,
            "realized support/primary reaches {worst:.2} dB above 500 Hz (limit 6 dB)"
        );
    }

    #[test]
    fn no_gain_outside_measured_support() {
        // F09: support measured only 100–1000 Hz must not produce an
        // invertible +5 dB plateau in the unmeasured 2–10 kHz region.
        let primary = flat_curve(&[20.0, 100.0, 1000.0, 20000.0], 80.0);
        let support = flat_curve(&[100.0, 200.0, 500.0, 1000.0], 75.0);
        let target = flat_curve(&[20.0, 100.0, 1000.0, 20000.0], 83.0);
        let config = SupportingSourceConfig {
            decorrelation: SupportingSourceDecorrelation::None,
            ..SupportingSourceConfig::default()
        };
        let result =
            compute_supporting_source_filter(&primary, &support, &target, &config, 48_000.0)
                .expect("filter computation should succeed");
        let grid = &result.constrained_target.freq;
        let gain = &result.support_gain_db;
        assert_eq!(grid.len(), gain.len());
        for (i, &f) in grid.iter().enumerate() {
            if (400.0..=600.0).contains(&f) {
                assert!(
                    gain[i] > 0.0,
                    "in-band support gain should be positive near 500 Hz, got {} dB",
                    gain[i]
                );
            }
            if (2000.0..=10000.0).contains(&f) {
                // Muted means filter stopband (tens of dB down), not an
                // invertible +5 dB plateau; the first octave above the mute
                // edge still shows the FIR transition slope.
                assert!(
                    gain[i] < -40.0,
                    "unmeasured region must stay muted, got {} dB at {f:.0} Hz",
                    gain[i]
                );
            }
        }
    }

    #[test]
    fn no_nan_or_inf_outputs() {
        let freq = Array1::logspace(10.0, f64::log10(100.0), f64::log10(10000.0), 100);
        let primary = flat_curve(freq.as_slice().unwrap(), 0.0);
        let support = flat_curve(freq.as_slice().unwrap(), -3.0);
        let target = flat_curve(freq.as_slice().unwrap(), 1.0);
        let config = SupportingSourceConfig::default();
        let result =
            compute_supporting_source_filter(&primary, &support, &target, &config, 48000.0)
                .unwrap();
        assert!(result.taps.iter().all(|v| v.is_finite()));
        assert!(result.support_gain_db.iter().all(|v| v.is_finite()));
        assert!(result.drr_before_db.is_none());
        assert!(result.drr_after_db.is_none());
    }

    #[test]
    fn normalization_gain_roundtrip_restores_designed_response() {
        // The deployed graph convolves with the peak-normalized taps and
        // applies `normalization_gain_db` as a separate gain stage. The
        // product must reproduce the designed filter magnitude
        // (`support_gain_db`) at every in-band frequency bin.
        let freq = Array1::logspace(10.0, f64::log10(100.0), f64::log10(10000.0), 100);
        let primary = flat_curve(freq.as_slice().unwrap(), 0.0);
        let support = flat_curve(freq.as_slice().unwrap(), 0.0);
        let mut target = primary.clone();
        target.spl += 6.0;
        let config = SupportingSourceConfig {
            decorrelation: SupportingSourceDecorrelation::None,
            ..Default::default()
        };
        let result =
            compute_supporting_source_filter(&primary, &support, &target, &config, 48000.0)
                .unwrap();

        // Exported taps are peak-normalized; the removed level is exported as
        // a finite dB gain for the deployed graph's gain stage.
        let max_abs = result.taps.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(
            (max_abs - 1.0).abs() < 1e-12,
            "taps must be peak-normalized, max_abs={max_abs}"
        );
        assert!(result.normalization_gain_db.is_finite());

        assert_eq!(
            result.support_gain_db.len(),
            result.constrained_target.freq.len()
        );
        assert!(
            result
                .constrained_target
                .freq
                .iter()
                .zip(&result.support_gain_db)
                .filter(|(frequency, _)| {
                    **frequency < config.freq_range_hz.0 || **frequency > config.freq_range_hz.1
                })
                .all(|(_, gain)| (*gain + 120.0).abs() < 1e-12)
        );

        // Numerically evaluate the deployed chain: gain stage x normalized FIR.
        let sample_rate = 48000.0;
        let mut worst_err_db = 0.0_f64;
        for (i, &f) in result.constrained_target.freq.iter().enumerate() {
            if f < config.freq_range_hz.0 || f > config.freq_range_hz.1 {
                continue;
            }
            let omega = 2.0 * std::f64::consts::PI * f / sample_rate;
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (t, &tap) in result.taps.iter().enumerate() {
                re += tap * (omega * t as f64).cos();
                im -= tap * (omega * t as f64).sin();
            }
            let deployed_db =
                20.0 * (re * re + im * im).sqrt().max(1e-12).log10() + result.normalization_gain_db;
            worst_err_db = worst_err_db.max((deployed_db - result.support_gain_db[i]).abs());
        }
        assert!(
            worst_err_db < 0.5,
            "gain stage x normalized FIR must reproduce the designed support gain; \
             worst error {worst_err_db:.3} dB (normalization_gain_db={:.2} dB)",
            result.normalization_gain_db
        );
    }

    #[test]
    fn velvet_convolution_truncation_preserves_designed_energy() {
        let mut taps = vec![1.0, 1.0, 1.0, 1.0];
        let original_energy = taps.iter().map(|tap| tap * tap).sum::<f64>().sqrt();

        truncate_preserving_energy(&mut taps, 2);

        let retained_energy = taps.iter().map(|tap| tap * tap).sum::<f64>().sqrt();
        assert_eq!(taps.len(), 2);
        assert!((retained_energy - original_energy).abs() <= 1e-12);
        assert!(
            taps.iter()
                .all(|tap| (*tap - 2.0_f64.sqrt()).abs() <= 1e-12)
        );
    }
}
