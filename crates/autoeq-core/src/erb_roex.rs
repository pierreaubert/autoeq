//! Sparse asymmetric Glasberg-Moore ERB rounded-exponential (`roex`) auditory
//! filterbank and generalized power-mean aggregation ($\alpha = 1.5$).
//!
//! Operating in cochlear power rather than decibels eliminates null-depth
//! hypersensitivity (where a `-20 dB` vs `-45 dB` phase cancellation shifts a
//! dB-smoothed curve by >10 dB despite carrying <0.02 dB of acoustic energy),
//! while $\alpha = 1.5 > 1$ preserves Bücklein's (1981) asymmetry that spectral
//! peaks are far more audible than narrow dips.

use crate::Curve;
use crate::auditory_frequency::erb_rate;
use ndarray::Array1;

/// Default ERB channel count spanning 20 Hz to 20 kHz (~0.62 ERB spacing).
pub const DEFAULT_ERB_ROEX_CHANNELS: usize = 64;

/// Default generalized power-mean exponent ($\alpha = 1.5 > 1$ emphasizes peaks
/// over dips while remaining immune to deep narrow acoustic nulls).
pub const DEFAULT_ERB_POWER_ALPHA: f64 = 1.5;

/// Sparse $M \times N$ asymmetric $\mathrm{roex}(p_l, p_u)$ auditory filterbank
/// compiled once for a fixed frequency grid.
#[derive(Debug, Clone)]
pub struct ErbRoexFilterbank {
    /// Center frequencies of the $M$ auditory channels (Hz).
    pub center_freqs_hz: Vec<f64>,
    /// ERB-rate positions of the $M$ channel centers.
    pub center_erb_rates: Vec<f64>,
    /// Sparse normalized weights `(input_bin_index, weight)` per channel.
    rows: Vec<Vec<(usize, f64)>>,
    input_len: usize,
}

/// Glasberg & Moore (1990) Equivalent Rectangular Bandwidth in Hz.
#[inline]
pub fn erb_hz(freq_hz: f64) -> f64 {
    24.7 * (4.37 * (freq_hz.max(1.0) / 1000.0) + 1.0)
}

/// Inverse of [`erb_rate`]: convert ERB-rate number back to frequency in Hz.
#[inline]
pub fn freq_from_erb_rate(erb_n: f64) -> f64 {
    (10.0_f64.powf(erb_n / 21.4) - 1.0) / 0.00437
}

impl ErbRoexFilterbank {
    /// Compile a sparse $M$-channel asymmetric `roex` filterbank for `freqs`.
    ///
    /// Channels are distributed uniformly on the Glasberg-Moore ERB-rate scale
    /// across the measured grid's range intersected with `[20, 20_000] Hz`.
    /// Each filter uses asymmetric rounded-exponential skirts ($p_u = 0.72\,p_l$
    /// modeling upward spread of masking) weighted by log-frequency quadrature
    /// so non-uniform grids integrate identically to uniform grids.
    pub fn new(freqs: &[f64], num_channels: usize) -> Self {
        let m = num_channels.max(1);
        let n = freqs.len();
        if n == 0 {
            return Self {
                center_freqs_hz: Vec::new(),
                center_erb_rates: Vec::new(),
                rows: Vec::new(),
                input_len: 0,
            };
        }

        let valid_lo = freqs
            .iter()
            .copied()
            .filter(|f| f.is_finite() && *f > 0.0)
            .fold(f64::INFINITY, f64::min);
        let valid_lo = if valid_lo.is_finite() {
            valid_lo.max(1.0)
        } else {
            20.0
        };
        let valid_hi = freqs
            .iter()
            .copied()
            .filter(|f| f.is_finite() && *f > 0.0)
            .fold(0.0_f64, f64::max)
            .max(valid_lo);

        let erb_lo = erb_rate(valid_lo);
        let erb_hi = erb_rate(valid_hi);

        // Log-frequency trapezoidal cell widths for grid-density invariance.
        let mut cell_w = vec![1.0_f64; n];
        if n >= 2 {
            let logs: Vec<f64> = freqs.iter().map(|f| f.max(1e-6).ln()).collect();
            cell_w[0] = (0.5 * (logs[1] - logs[0])).max(1e-9);
            cell_w[n - 1] = (0.5 * (logs[n - 1] - logs[n - 2])).max(1e-9);
            for i in 1..(n - 1) {
                cell_w[i] = (0.5 * (logs[i + 1] - logs[i - 1])).max(1e-9);
            }
        }

        let mut center_freqs_hz = Vec::with_capacity(m);
        let mut center_erb_rates = Vec::with_capacity(m);
        let mut rows = Vec::with_capacity(m);

        const UPWARD_SPREAD_RATIO: f64 = 0.72;
        const TRUNCATION_THRESHOLD: f64 = 1e-4;

        for ch in 0..m {
            let frac = if m == 1 {
                0.5
            } else {
                ch as f64 / (m - 1) as f64
            };
            let e_c = erb_lo + frac * (erb_hi - erb_lo);
            let f_c = freq_from_erb_rate(e_c).clamp(valid_lo, valid_hi);
            center_erb_rates.push(e_c);
            center_freqs_hz.push(f_c);

            // Standard roex(p): p_l = 4 * f_c / ERB(f_c); broader upper skirt
            // p_u = 0.72 * p_l captures upward spread of masking.
            let p_lower = (4.0 * f_c / erb_hz(f_c)).clamp(1.0, 60.0);
            let p_upper = p_lower * UPWARD_SPREAD_RATIO;

            let mut row = Vec::new();
            let mut weight_sum = 0.0_f64;
            let mut best_idx = 0usize;
            let mut best_dist = f64::INFINITY;

            for (i, &f_i) in freqs.iter().enumerate() {
                if !f_i.is_finite() || f_i <= 0.0 {
                    continue;
                }
                let dist = (f_i - f_c).abs();
                if dist < best_dist {
                    best_dist = dist;
                    best_idx = i;
                }
                let g = dist / f_c;
                // A tone at f_i < f_c excites channel f_c via the channel's
                // lower skirt (which corresponds to upward spread of masking
                // from lower-frequency maskers onto f_c), so lower side uses
                // the broader slope p_upper and upper side uses p_lower.
                let p = if f_i <= f_c { p_upper } else { p_lower };
                let pg = p * g;
                if pg > 12.0 {
                    continue;
                }
                let kernel = (1.0 + pg) * (-pg).exp();
                if kernel >= TRUNCATION_THRESHOLD {
                    let w = kernel * cell_w[i];
                    row.push((i, w));
                    weight_sum += w;
                }
            }

            if weight_sum > 0.0 {
                for (_, w) in &mut row {
                    *w /= weight_sum;
                }
            } else {
                row.push((best_idx, 1.0));
            }
            rows.push(row);
        }

        Self {
            center_freqs_hz,
            center_erb_rates,
            rows,
            input_len: n,
        }
    }

    /// Number of auditory channels $M$.
    pub fn num_channels(&self) -> usize {
        self.rows.len()
    }

    /// Expected input spectrum length $N$.
    pub fn input_len(&self) -> usize {
        self.input_len
    }

    /// Aggregate a dB spectrum into $M$ ERB-channel levels using the
    /// generalized power mean with exponent `alpha` (default `1.5`):
    /// $\tilde{L}_m = \frac{10}{\alpha} \log_{10}(\sum_i W_{m,i} P_i^\alpha)$.
    ///
    /// Writes into caller-owned `out` (`out.len() == self.num_channels()`).
    pub fn aggregate_power_mean_into(&self, spl_db: &[f64], alpha: f64, out: &mut [f64]) {
        assert_eq!(spl_db.len(), self.input_len);
        assert_eq!(out.len(), self.rows.len());
        let alpha = alpha.max(1e-3);
        let scale = alpha / 10.0;
        let inv_scale = 10.0 / alpha;

        for (dst, row) in out.iter_mut().zip(&self.rows) {
            // Log-sum-exp stabilization: subtract row max dB before 10^(...).
            let mut max_db = f64::NEG_INFINITY;
            for &(idx, _) in row {
                let v = spl_db[idx];
                if v.is_finite() && v > max_db {
                    max_db = v;
                }
            }
            if !max_db.is_finite() {
                *dst = f64::NAN;
                continue;
            }
            let mut sum = 0.0_f64;
            for &(idx, w) in row {
                let v = spl_db[idx];
                if v.is_finite() {
                    let delta = (v - max_db) * scale;
                    // Guard underflow cleanly: 10^(-30) is negligible.
                    if delta > -30.0 {
                        sum += w * 10.0_f64.powf(delta);
                    }
                }
            }
            *dst = if sum > 0.0 {
                max_db + inv_scale * sum.log10()
            } else {
                max_db
            };
        }
    }

    /// Allocating convenience wrapper around [`Self::aggregate_power_mean_into`].
    pub fn aggregate_power_mean(&self, spl_db: &[f64], alpha: f64) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.num_channels()];
        self.aggregate_power_mean_into(spl_db, alpha, &mut out);
        out
    }

    /// Project the $M$ channel levels back onto arbitrary frequencies via
    /// piecewise-linear interpolation in ERB-rate space.
    pub fn interpolate_to_freqs(&self, channel_levels_db: &[f64], freqs: &[f64]) -> Vec<f64> {
        let m = self.center_erb_rates.len();
        if m == 0 || channel_levels_db.len() != m {
            return vec![0.0; freqs.len()];
        }
        if m == 1 {
            return vec![channel_levels_db[0]; freqs.len()];
        }
        let mut out = Vec::with_capacity(freqs.len());
        let mut cursor = 0usize;
        for &f in freqs {
            let e = erb_rate(f.max(1e-6));
            if e <= self.center_erb_rates[0] {
                out.push(channel_levels_db[0]);
                continue;
            }
            if e >= self.center_erb_rates[m - 1] {
                out.push(channel_levels_db[m - 1]);
                continue;
            }
            if e < self.center_erb_rates[cursor] {
                cursor = self
                    .center_erb_rates
                    .partition_point(|&c| c <= e)
                    .saturating_sub(1)
                    .min(m - 2);
            } else {
                while cursor + 1 < m - 1 && self.center_erb_rates[cursor + 1] <= e {
                    cursor += 1;
                }
            }
            let e0 = self.center_erb_rates[cursor];
            let e1 = self.center_erb_rates[cursor + 1];
            let t = if e1 > e0 { (e - e0) / (e1 - e0) } else { 0.0 };
            out.push(
                channel_levels_db[cursor]
                    + t * (channel_levels_db[cursor + 1] - channel_levels_db[cursor]),
            );
        }
        out
    }
}

/// Equivalent octave width of one Glasberg-Moore ERB channel centered at `freq_hz`.
#[inline]
pub fn erb_width_octaves(freq_hz: f64) -> f64 {
    let f = freq_hz.max(1.0);
    let half_erb = 0.5 * erb_hz(f);
    let lo = (f - half_erb).max(0.25 * f);
    let hi = f + half_erb;
    ((hi / lo).log2()).max(1.0 / 96.0)
}

/// Smooth a [`Curve`] using a precompiled [`ErbRoexFilterbank`] (avoiding
/// repeated filterbank construction across multi-seat or bootstrap curves that
/// share a frequency grid) and record the ERB smoothing bandwidth in `resolution`.
pub fn smooth_erb_power_curve_with_filterbank(
    curve: &Curve,
    fb: &ErbRoexFilterbank,
    alpha: f64,
) -> Curve {
    let freqs_owned;
    let freqs = match curve.freq.as_slice() {
        Some(slice) => slice,
        None => {
            freqs_owned = curve.freq.to_vec();
            &freqs_owned
        }
    };
    let spl_owned;
    let spl = match curve.spl.as_slice() {
        Some(slice) => slice,
        None => {
            spl_owned = curve.spl.to_vec();
            &spl_owned
        }
    };
    if freqs.is_empty() || fb.input_len() != spl.len() {
        return curve.clone();
    }
    let band_levels = fb.aggregate_power_mean(spl, alpha);
    let smoothed = fb.interpolate_to_freqs(&band_levels, freqs);
    let resolution = Some(
        curve
            .retained_resolution()
            .with_smoothing(
                freqs
                    .iter()
                    .copied()
                    .filter(|f| f.is_finite() && *f > 0.0)
                    .map(|f| (f, erb_width_octaves(f)))
                    .collect(),
            )
            .unwrap_or_else(|| {
                std::sync::Arc::new(crate::resolution::MeasurementResolution::unsupported())
            }),
    );
    Curve {
        freq: curve.freq.clone(),
        spl: Array1::from(smoothed),
        phase: curve.phase.clone(),
        coherence: curve.coherence.clone(),
        noise_floor_db: curve.noise_floor_db.clone(),
        thd_db: curve.thd_db.clone(),
        compression_db: curve.compression_db.clone(),
        resolution,
        ..Default::default()
    }
}

/// Smooth a [`Curve`] using the 64-band sparse asymmetric `roex` ERB
/// generalized power-mean operator ($\alpha = 1.5$ recommended).
pub fn smooth_erb_power_curve(curve: &Curve, alpha: f64) -> Curve {
    let freqs_owned;
    let freqs = match curve.freq.as_slice() {
        Some(slice) => slice,
        None => {
            freqs_owned = curve.freq.to_vec();
            &freqs_owned
        }
    };
    if freqs.is_empty() {
        return curve.clone();
    }
    let fb = ErbRoexFilterbank::new(freqs, DEFAULT_ERB_ROEX_CHANNELS);
    smooth_erb_power_curve_with_filterbank(curve, &fb, alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve_transforms::{PsychoacousticSmoothingConfig, smooth_psychoacoustic};

    #[test]
    fn roex_filterbank_preserves_flat_spectrum_exactly() {
        let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 300);
        let spl = Array1::from_elem(freqs.len(), 78.5);
        let fb = ErbRoexFilterbank::new(freqs.as_slice().unwrap(), DEFAULT_ERB_ROEX_CHANNELS);
        let bands = fb.aggregate_power_mean(spl.as_slice().unwrap(), DEFAULT_ERB_POWER_ALPHA);
        for &level in &bands {
            assert!((level - 78.5).abs() < 1e-10, "flat drift: {level}");
        }
    }

    #[test]
    fn null_perturbation_from_minus20_to_minus45_db_moves_erb_power_under_0_2_db() {
        // Wave 3 exit criterion: perturbing a physical 2-path acoustic
        // cancellation null |1 - r * exp(-j 2 pi f tau)| at 250 Hz from -20 dB
        // (r = 0.90) to -45 dB (r = 0.9944) must move the ERB power-domain
        // curve by < 0.2 dB, whereas legacy dB-domain smoothing swings strongly.
        let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 400);
        let tau = 1.0 / 250.0; // first cancellation at 250 Hz (half-wave at 125 Hz? no, 1 - r e^{-j 2pi f tau} = 0 at f = 1/tau = 250 Hz)
        let make_curve = |null_depth_db: f64| {
            let r = 1.0 - 10.0_f64.powf(-null_depth_db / 20.0);
            let spl = freqs.mapv(|f| {
                // Localize the reflection null to the 180-350 Hz neighborhood.
                let oct = (f / 250.0).log2();
                let window = (-0.5 * (oct / 0.18).powi(2)).exp();
                let angle = 2.0 * std::f64::consts::PI * f * tau;
                let mag = ((1.0 - r * angle.cos()).powi(2) + (r * angle.sin()).powi(2)).sqrt();
                let null_db = 20.0 * mag.max(1e-6).log10();
                80.0 + window * null_db.min(0.0)
            });
            Curve {
                freq: freqs.clone(),
                spl,
                ..Default::default()
            }
        };

        let c20 = make_curve(20.0);
        let c45 = make_curve(45.0);

        let erb20 = smooth_erb_power_curve(&c20, DEFAULT_ERB_POWER_ALPHA);
        let erb45 = smooth_erb_power_curve(&c45, DEFAULT_ERB_POWER_ALPHA);
        let max_erb_shift = erb20
            .spl
            .iter()
            .zip(erb45.spl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        let legacy20 = smooth_psychoacoustic(&c20, &PsychoacousticSmoothingConfig::default());
        let legacy45 = smooth_psychoacoustic(&c45, &PsychoacousticSmoothingConfig::default());
        let max_legacy_shift = legacy20
            .spl
            .iter()
            .zip(legacy45.spl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            max_erb_shift < 0.2,
            "ERB power filterbank shifted by {max_erb_shift:.4} dB (>= 0.2 dB) under -20 -> -45 dB null change"
        );
        assert!(
            max_legacy_shift > 5.0 * max_erb_shift,
            "expected ERB power smoothing ({max_erb_shift:.4} dB) to be far less null-sensitive than dB smoothing ({max_legacy_shift:.4} dB)"
        );
    }

    #[test]
    fn alpha_1_5_weights_peaks_more_strongly_than_equal_width_dips() {
        let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 400);
        let peak = Curve {
            freq: freqs.clone(),
            spl: freqs.mapv(|f| 80.0 + 8.0 * (-0.5 * ((f / 1000.0).log2() / 0.08).powi(2)).exp()),
            ..Default::default()
        };
        let dip = Curve {
            freq: freqs.clone(),
            spl: freqs.mapv(|f| 80.0 - 8.0 * (-0.5 * ((f / 1000.0).log2() / 0.08).powi(2)).exp()),
            ..Default::default()
        };

        let s_peak = smooth_erb_power_curve(&peak, DEFAULT_ERB_POWER_ALPHA);
        let s_dip = smooth_erb_power_curve(&dip, DEFAULT_ERB_POWER_ALPHA);
        let peak_excursion = s_peak
            .spl
            .iter()
            .map(|&v| (v - 80.0).abs())
            .fold(0.0_f64, f64::max);
        let dip_excursion = s_dip
            .spl
            .iter()
            .map(|&v| (v - 80.0).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            peak_excursion > dip_excursion * 1.5,
            "peaks ({peak_excursion:.2} dB) should be weighted significantly above equal dips ({dip_excursion:.2} dB)"
        );
    }

    #[test]
    fn smooth_erb_power_curve_updates_resolution_and_handles_sub_20hz() {
        let freqs = Array1::logspace(10.0, 10.0_f64.log10(), 200.0_f64.log10(), 64);
        let spl = freqs.mapv(|f| 80.0 + 6.0 * (f / 10.0).log2());
        let curve = Curve {
            freq: freqs,
            spl,
            ..Default::default()
        };
        let smoothed = smooth_erb_power_curve(&curve, DEFAULT_ERB_POWER_ALPHA);
        assert!(
            smoothed.resolution.is_some(),
            "ERB smoothing must record smoothing resolution metadata"
        );
        // Sub-20 Hz octave (10 Hz -> 20 Hz) must vary smoothly rather than clamping flat at 20 Hz.
        let idx_20hz = smoothed
            .freq
            .iter()
            .position(|&f| f >= 20.0)
            .expect("20 Hz bin");
        assert!(
            smoothed.spl[idx_20hz] > smoothed.spl[0] + 1.0,
            "10..20 Hz region should not be collapsed to a flat constant: {} vs {}",
            smoothed.spl[0],
            smoothed.spl[idx_20hz]
        );
    }
}
