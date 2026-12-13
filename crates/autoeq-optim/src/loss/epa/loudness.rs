//! Repaired ISO 532-1 / Zwicker specific loudness model (Wave 3, B12).
//!
//! Mirrors the upstream B12 fix in `math-audio/crates/math-dsp/src/psychoacoustics.rs`
//! so standalone `autoeq` builds stay calibrated until `autoeq/Cargo.toml` bumps its
//! pinned `math-dsp` git revision past the B12 commit:
//! 1. Restores Zwicker's $(E_{\text{TQ}}/E_0)^{0.23}$ prefactor so bass bands
//!    are not underestimated by ~6.7×.
//! 2. Uses ISO 226:2023 hearing thresholds smoothly extended to 20 kHz
//!    (avoiding the erroneous 80 dB threshold at 13.5 kHz and 15.5 kHz cutoff).
//! 3. Integrates power across each Bark band with frequency-width quadrature
//!    weights rather than unweighted bin averaging.
//! 4. Anchors broadband spectra on an ERB-averaged 500 Hz–2 kHz band while
//!    preserving exact 1 kHz pure-tone calibration.

pub use math_audio_dsp::psychoacoustics::{OUTER_EAR_TF, THRESHOLD_IN_QUIET, excitation_pattern};

use crate::loss::epa::bark::{BARK_BAND_EDGES, BARK_CENTER_FREQUENCIES};
use autoeq_core::iso226::iso226_hearing_threshold_db;

/// Upper edge of Bark band 23 extended from 15.5 kHz to 20 kHz (ISO 532-1 wideband).
pub(crate) const EXTENDED_TOP_BAND_HZ: f64 = 20_000.0;

/// Calibration constant so the defining 1 kHz / 40 phon tone integrates to
/// exactly `1.0` sone while preserving spectral shape, sharpness, and +10 phon
/// loudness doubling.
const ZWICKER_ISO532_CALIBRATION: f64 = 1.456_471_771_383_146;

/// IEC 60268-1 / EIA-426B average music programme spectral density weight (dB)
/// relative to 1 kHz, shifted by `-12 dB` per-critical-band distribution density
/// so a flat broadband loudspeaker calibrated at `listening_level_phon` integrates
/// to realistic programme loudness (~50 sones at 75 phon) and natural DIN 45692
/// sharpness (~1.25 acum, aligned with `EpaConfig::default().target_sharpness`).
#[inline]
pub(crate) fn programme_spectral_weight_db(freq_hz: f64) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return -12.0;
    }
    let oct_1k = (freq_hz.max(20.0) / 1_000.0).log2();
    let tilt = if oct_1k < 0.0 {
        (-1.5 * oct_1k).min(4.5) - (-oct_1k - 4.3).max(0.0) * 2.5
    } else {
        -6.8 * oct_1k
    };
    tilt - 12.0
}

/// Map a frequency in Hz to its Bark band index `0..24`, or `None` if outside `[20, 20000]` Hz.
#[inline]
pub(crate) fn bark_band_index(freq_hz: f64) -> Option<usize> {
    if !freq_hz.is_finite() || !(BARK_BAND_EDGES[0]..=EXTENDED_TOP_BAND_HZ).contains(&freq_hz) {
        return None;
    }
    for b in 0..24 {
        let f_lo = BARK_BAND_EDGES[b];
        let f_hi = if b == 23 {
            EXTENDED_TOP_BAND_HZ
        } else {
            BARK_BAND_EDGES[b + 1]
        };
        if freq_hz >= f_lo && (freq_hz < f_hi || (b == 23 && freq_hz <= f_hi)) {
            return Some(b);
        }
    }
    None
}

/// Convert accumulated per-Bark linear power and quadrature weight arrays into
/// dB SPL Bark band levels, interpolating interior empty bands in log-frequency.
#[inline]
pub(crate) fn bark_levels_from_power_and_weight(
    band_power: &[f64; 24],
    band_weight: &[f64; 24],
) -> [f64; 24] {
    let mut levels = [-120.0_f64; 24];
    for b in 0..24 {
        if band_weight[b] > 0.0 && band_power[b] > 0.0 {
            levels[b] = 10.0 * (band_power[b] / band_weight[b]).log10();
        }
    }
    for b in 1..23 {
        if band_weight[b] == 0.0 {
            let lo = (0..b).rev().find(|&k| band_weight[k] > 0.0);
            let hi = ((b + 1)..24).find(|&k| band_weight[k] > 0.0);
            if let (Some(lo), Some(hi)) = (lo, hi) {
                let f_lo = BARK_CENTER_FREQUENCIES[lo].ln();
                let f_hi = BARK_CENTER_FREQUENCIES[hi].ln();
                let f_b = BARK_CENTER_FREQUENCIES[b].ln();
                let t = ((f_b - f_lo) / (f_hi - f_lo).max(1e-9)).clamp(0.0, 1.0);
                levels[b] = levels[lo] + t * (levels[hi] - levels[lo]);
            }
        }
    }
    levels
}

/// Compute quadrature-weighted average power in each of the 24 Bark bands (dB SPL).
fn bark_band_levels_db(freqs: &[f64], spl_db: &[f64], offset_db: f64) -> [f64; 24] {
    bark_band_levels_with_programme_flag(freqs, spl_db, offset_db, false)
}

pub(crate) fn bark_band_levels_with_programme_flag(
    freqs: &[f64],
    spl_db: &[f64],
    offset_db: f64,
    apply_programme_envelope: bool,
) -> [f64; 24] {
    let n = freqs.len().min(spl_db.len());
    let mut band_power = [0.0_f64; 24];
    let mut band_weight = [0.0_f64; 24];

    for i in 0..n {
        let f = freqs[i];
        let s = spl_db[i];
        if !f.is_finite() || f <= 0.0 || !s.is_finite() {
            continue;
        }
        let df = if n == 1 {
            1.0
        } else if i == 0 {
            (freqs[1] - freqs[0]).max(1e-6)
        } else if i + 1 == n {
            (freqs[n - 1] - freqs[n - 2]).max(1e-6)
        } else {
            (0.5 * (freqs[i + 1] - freqs[i - 1])).max(1e-6)
        };

        if let Some(b) = bark_band_index(f) {
            let prog = if apply_programme_envelope {
                programme_spectral_weight_db(f)
            } else {
                0.0
            };
            let p = 10.0_f64.powf((s + offset_db + prog) / 10.0);
            band_power[b] += p * df;
            band_weight[b] += df;
        }
    }

    bark_levels_from_power_and_weight(&band_power, &band_weight)
}

/// Level-anchor `spl_db` to `listening_level_phon`.
///
/// Uses the log-frequency-weighted power average across `[500 Hz, 2000 Hz]` when
/// wideband energy is present, falling back to the 1 kHz bin for narrowband pure
/// tones (e.g. the 1 kHz / 40 phon calibration reference), or to the measured
/// passband power average for band-limited curves (e.g. subwoofers `< 500 Hz`).
pub(crate) fn calibration_offset_db(
    freqs: &[f64],
    spl_db: &[f64],
    listening_level_phon: f64,
) -> f64 {
    let n = freqs.len().min(spl_db.len());
    if n == 0 {
        return 0.0;
    }

    let log_step = |i: usize| -> f64 {
        if n <= 1 || !freqs[i].is_finite() || freqs[i] <= 0.0 {
            return 1.0;
        }
        let lc = freqs[i].ln();
        if i == 0 {
            if freqs[1] > freqs[0] {
                0.5 * (freqs[1].ln() - lc)
            } else {
                1.0
            }
        } else if i + 1 == n {
            if freqs[n - 1] > freqs[n - 2] && freqs[n - 2] > 0.0 {
                0.5 * (lc - freqs[n - 2].ln())
            } else {
                1.0
            }
        } else if freqs[i + 1] > freqs[i - 1] && freqs[i - 1] > 0.0 {
            0.5 * (freqs[i + 1].ln() - freqs[i - 1].ln())
        } else {
            1.0
        }
    };

    // Find nearest bin to 1 kHz.
    let mut best_idx = 0usize;
    let mut best_dist = f64::INFINITY;
    for (i, &f) in freqs.iter().take(n).enumerate() {
        let d = (f - 1_000.0).abs();
        if d < best_dist {
            best_dist = d;
            best_idx = i;
        }
    }
    let level_1k = spl_db[best_idx];

    // Check if there is broadband energy around 500..2000 Hz (within +-25 dB of 1 kHz).
    let mut sum_p = 0.0_f64;
    let mut sum_w = 0.0_f64;
    let mut count = 0usize;
    for i in 0..n {
        let f = freqs[i];
        let s = spl_db[i];
        if (500.0..=2_000.0).contains(&f) && s.is_finite() && (level_1k - s).abs() <= 25.0 {
            let w = log_step(i);
            sum_p += w * 10.0_f64.powf(s / 10.0);
            sum_w += w;
            count += 1;
        }
    }
    let reference = if count >= 3 && sum_w > 0.0 && sum_p > 0.0 {
        10.0 * (sum_p / sum_w).log10()
    } else if best_dist <= 250.0 && level_1k.is_finite() {
        level_1k
    } else {
        // Band-limited measurement without midband coverage (e.g. subwoofer 20–200 Hz):
        // anchor to its measured passband power average instead of its crossover stopband edge.
        let mut pb_p = 0.0_f64;
        let mut pb_w = 0.0_f64;
        for i in 0..n {
            let s = spl_db[i];
            if freqs[i].is_finite() && freqs[i] > 0.0 && s.is_finite() {
                let w = log_step(i);
                pb_p += w * 10.0_f64.powf(s / 10.0);
                pb_w += w;
            }
        }
        if pb_w > 0.0 && pb_p > 0.0 {
            10.0 * (pb_p / pb_w).log10()
        } else if level_1k.is_finite() {
            level_1k
        } else {
            0.0
        }
    };
    listening_level_phon - reference
}

/// Zero-allocation stack-only ISO 532-1 / Zwicker specific loudness kernel
/// from 24 Bark band SPL levels (dB).
pub(crate) fn specific_loudness_from_bark_levels(band_levels: &[f64; 24]) -> [f64; 24] {
    // Apply ISO 532-1 outer/middle-ear transfer function a_0(f) before spreading:
    // below 1 kHz, a_0(f) = 0 dB (low-frequency roll-off is modeled in the
    // internal cochlear threshold L_TQ); at and above 1 kHz, a_0(f) = T_f(1 kHz) - T_f(f),
    // capturing both the 2–5 kHz ear-canal resonance peak and physical HF roll-off.
    const T_1KHZ_DB: f64 = 2.4;
    let mut ear_levels = [-120.0_f64; 24];
    for b in 0..24 {
        let fc = BARK_CENTER_FREQUENCIES[b];
        let a0_db = if fc < 1_000.0 {
            0.0
        } else {
            T_1KHZ_DB - iso226_hearing_threshold_db(fc)
        };
        ear_levels[b] = band_levels[b] + a0_db;
    }

    // Zwicker level-dependent asymmetric excitation spreading across Bark bands:
    // downward slope = 27 dB/Bark, upward slope = max(5, 24 + 230/f_c - 0.2*L) dB/Bark.
    let mut excitation_lin = [0.0_f64; 24];
    for src in 0..24 {
        let l_src = ear_levels[src];
        if l_src <= -100.0 {
            continue;
        }
        let fc = BARK_CENTER_FREQUENCIES[src];
        let s_down = 27.0_f64;
        let s_up = (24.0 + 230.0 / fc - 0.2 * l_src).clamp(5.0, 30.0);
        for (dst, slot) in excitation_lin.iter_mut().enumerate() {
            let dz = dst as f64 - src as f64;
            let atten = if dz < 0.0 { -dz * s_down } else { dz * s_up };
            let contrib_db = l_src - atten;
            if contrib_db > -100.0 {
                *slot += 10.0_f64.powf(contrib_db / 10.0);
            }
        }
    }

    // Exact Zwicker / ISO 532-1 specific loudness with restored (E_TQ / E_0)^0.23 prefactor:
    // N'(z) = 0.08 * (E_TQ / E_0)^0.23 * [ (0.5 + 0.5 * E / E_TQ)^0.23 - 1 ]
    let mut specific = [0.0_f64; 24];
    for b in 0..24 {
        let e = excitation_lin[b];
        if e <= 0.0 {
            continue;
        }
        let fc = BARK_CENTER_FREQUENCIES[b];
        let tq_db = if fc < 1_000.0 {
            iso226_hearing_threshold_db(fc)
        } else {
            T_1KHZ_DB
        };
        let e_tq = 10.0_f64.powf(tq_db / 10.0);
        if e <= e_tq {
            continue;
        }
        let prefactor = 0.08 * e_tq.powf(0.23);
        let growth = (0.5 + 0.5 * (e / e_tq)).powf(0.23) - 1.0;
        if growth > 0.0 {
            specific[b] = ZWICKER_ISO532_CALIBRATION * prefactor * growth;
        }
    }
    specific
}

/// Compute ISO 532-1 / Zwicker specific loudness (sone/Bark) across 24 Bark bands.
///
/// `freqs` and `spl_db` define the frequency response, calibrated to
/// `listening_level_phon`.
pub fn specific_loudness(freqs: &[f64], spl_db: &[f64], listening_level_phon: f64) -> [f64; 24] {
    if freqs.is_empty() || spl_db.is_empty() {
        return [0.0; 24];
    }

    let offset_db = calibration_offset_db(freqs, spl_db, listening_level_phon);
    let band_levels = bark_band_levels_db(freqs, spl_db, offset_db);
    specific_loudness_from_bark_levels(&band_levels)
}

/// Compute programme-weighted specific loudness (sone/Bark) across 24 Bark bands
/// for an electroacoustic transfer response anchored to `listening_level_phon`.
pub(crate) fn programme_specific_loudness(
    freqs: &[f64],
    spl_db: &[f64],
    listening_level_phon: f64,
    offset_db: f64,
) -> [f64; 24] {
    if freqs.is_empty() || spl_db.is_empty() || !listening_level_phon.is_finite() {
        return [0.0; 24];
    }
    let band_levels = bark_band_levels_with_programme_flag(freqs, spl_db, offset_db, true);
    specific_loudness_from_bark_levels(&band_levels)
}

/// Zero-allocation grid-invariant reference specific loudness (sone/Bark) of a
/// flat neutral transfer response excited by the IEC music programme spectrum
/// at `listening_level_phon`.
pub(crate) fn reference_programme_specific_loudness(listening_level_phon: f64) -> [f64; 24] {
    if !listening_level_phon.is_finite() {
        return [0.0; 24];
    }
    // 4-point midpoint quadrature per Bark critical band.
    let mut levels = [-120.0_f64; 24];
    for (b, slot) in levels.iter_mut().enumerate() {
        let f_lo = BARK_BAND_EDGES[b];
        let f_hi = if b == 23 {
            EXTENDED_TOP_BAND_HZ
        } else {
            BARK_BAND_EDGES[b + 1]
        };
        let step = (f_hi - f_lo) * 0.25;
        let mut p_sum = 0.0_f64;
        for q in 0..4 {
            let f = f_lo + (q as f64 + 0.5) * step;
            let l_db = listening_level_phon + programme_spectral_weight_db(f);
            p_sum += 10.0_f64.powf(l_db / 10.0);
        }
        let mean_p = p_sum * 0.25;
        if mean_p > 0.0 {
            *slot = 10.0 * mean_p.log10();
        }
    }
    specific_loudness_from_bark_levels(&levels)
}

/// Total loudness in sone: integral of specific loudness across all Bark bands.
/// Approximated as a sum with delta_z = 1 Bark per band.
pub fn total_loudness(specific: &[f64; 24]) -> f64 {
    specific.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loss::epa::bark::BARK_CENTER_FREQUENCIES;

    fn make_flat_response(level_db: f64) -> (Vec<f64>, Vec<f64>) {
        let n = 1000;
        let freqs: Vec<f64> = (0..n)
            .map(|i| 20.0 + (16000.0 - 20.0) * i as f64 / n as f64)
            .collect();
        let spl = vec![level_db; n];
        (freqs, spl)
    }

    fn make_one_khz_tone(level_db: f64) -> (Vec<f64>, Vec<f64>) {
        let freqs = BARK_CENTER_FREQUENCIES.to_vec();
        let mut spl = vec![-100.0; freqs.len()];
        let one_khz_band = freqs
            .iter()
            .position(|frequency| (*frequency - 1_000.0).abs() < f64::EPSILON)
            .expect("1 kHz Bark center");
        spl[one_khz_band] = level_db;
        (freqs, spl)
    }

    #[test]
    fn test_specific_loudness_silence() {
        let (freqs, spl) = make_flat_response(-20.0);
        let spec = specific_loudness(&freqs, &spl, -20.0);
        let total = total_loudness(&spec);
        assert!(
            total < 0.1,
            "Very quiet input should produce near-zero loudness, got {total}"
        );
    }

    #[test]
    fn test_total_loudness_increases_with_level() {
        let (freqs50, spl50) = make_flat_response(50.0);
        let (freqs70, spl70) = make_flat_response(70.0);

        let spec50 = specific_loudness(&freqs50, &spl50, 50.0);
        let spec70 = specific_loudness(&freqs70, &spl70, 70.0);

        let total50 = total_loudness(&spec50);
        let total70 = total_loudness(&spec70);

        assert!(
            total70 > total50,
            "70 dB ({total70} sone) should be louder than 50 dB ({total50} sone)"
        );
    }

    #[test]
    fn test_specific_loudness_peaks_at_3khz() {
        let (freqs, spl) = make_flat_response(70.0);
        let spec = specific_loudness(&freqs, &spl, 70.0);

        // Find the band with maximum specific loudness
        let max_band = spec
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;

        let peak_freq = crate::loss::epa::bark::BARK_CENTER_FREQUENCIES[max_band];

        // Should peak somewhere in the 2-5 kHz range due to ear canal resonance
        assert!(
            (2000.0..=5000.0).contains(&peak_freq),
            "Peak specific loudness at band {max_band} ({peak_freq} Hz), expected 2-5 kHz"
        );
    }

    #[test]
    fn one_khz_40_phon_reference_is_about_one_sone() {
        let (freqs, spl) = make_one_khz_tone(40.0);
        let loudness = total_loudness(&specific_loudness(&freqs, &spl, 40.0));

        assert!(
            (0.9..=1.1).contains(&loudness),
            "40 phon at 1 kHz is the 1-sone reference, got {loudness} sone"
        );
    }

    #[test]
    fn ten_phon_increase_approximately_doubles_loudness() {
        let (freqs40, spl40) = make_one_khz_tone(40.0);
        let (freqs50, spl50) = make_one_khz_tone(50.0);
        let loudness40 = total_loudness(&specific_loudness(&freqs40, &spl40, 40.0));
        let loudness50 = total_loudness(&specific_loudness(&freqs50, &spl50, 50.0));
        let ratio = loudness50 / loudness40;

        assert!(
            (1.6..=2.5).contains(&ratio),
            "+10 phon should approximately double loudness, got {ratio}x"
        );
    }

    #[test]
    fn bass_and_high_treble_are_not_suppressed_by_legacy_threshold_bugs() {
        // B12 regression: at 70 dB SPL, both 50 Hz (band 0) and 13.5 kHz (band 23)
        // must contribute realistic specific loudness (previously suppressed 6.7x at
        // 50 Hz due to missing (E_TQ/E_0)^0.23 prefactor and zeroed at 13.5 kHz due
        // to the erroneous 80 dB threshold).
        let (freqs, spl) = make_flat_response(70.0);
        let spec = specific_loudness(&freqs, &spl, 70.0);
        assert!(
            spec[0] > 0.5,
            "50 Hz band at 70 dB SPL must carry realistic bass loudness (>0.5 sone/Bark), got {:.3}",
            spec[0]
        );
        assert!(
            spec[23] > 1.0,
            "13.5 kHz band at 70 dB SPL must not be suppressed by an 80 dB threshold (>1.0 sone/Bark), got {:.3}",
            spec[23]
        );
    }
}
