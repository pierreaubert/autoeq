//! ISO 226:2023 normal equal-loudness-level contours and dynamic 2-shelf
//! listening-level compensation.
//!
//! Reference: ISO 226:2023 *Acoustics — Normal equal-loudness-level contours*
//! Table 1 (29 standard 1/3-octave frequencies from 20 Hz to 12.5 kHz),
//! smoothly extended above 12.5 kHz for wideband (up to 20 kHz) loudness models.

use math_audio_iir_fir::{Biquad, BiquadFilterType};

/// Standard 29 third-octave frequencies (Hz) in ISO 226 Table 1.
pub const ISO226_FREQS_HZ: [f64; 29] = [
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
    500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
    8000.0, 10000.0, 12500.0,
];

/// Exponent of loudness perception $\alpha_f$ (ISO 226:2023 Table 1).
const ISO226_ALPHA_F: [f64; 29] = [
    0.635, 0.602, 0.569, 0.537, 0.509, 0.482, 0.456, 0.433, 0.412, 0.391, 0.373, 0.357, 0.343,
    0.330, 0.320, 0.311, 0.303, 0.300, 0.295, 0.292, 0.290, 0.290, 0.289, 0.289, 0.289, 0.293,
    0.303, 0.323, 0.354,
];

/// Magnitude of the linear transfer function normalized at 1 kHz, $L_U$ (dB)
/// (ISO 226:2023 Table 1). Positive values (e.g. +2.3 dB at 3.15 kHz) denote
/// higher ear-canal transfer gain relative to 1 kHz; negative values denote attenuation.
const ISO226_L_U_DB: [f64; 29] = [
    -31.5, -27.2, -23.1, -19.3, -16.1, -13.1, -10.4, -8.2, -6.3, -4.6, -3.2, -2.1, -1.2, -0.5,
    0.0, 0.4, 0.5, 0.0, -2.7, -4.2, -1.2, 1.4, 2.3, 1.0, -2.3, -7.2, -11.2, -10.9, -3.5,
];

/// Threshold of hearing in quiet $T_f$ (dB SPL, free field, ISO 226:2023 Table 1).
const ISO226_T_F_DB: [f64; 29] = [
    78.1, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4, 8.6, 6.2, 4.4, 3.0,
    2.2, 2.4, 3.5, 1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 6.0, 12.6, 13.9, 12.3,
];

/// Log-frequency linear interpolation into a 29-point ISO 226 table.
fn interp_iso226(table: &[f64; 29], freq_hz: f64) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= ISO226_FREQS_HZ[0] {
        return table[0];
    }
    let last = ISO226_FREQS_HZ.len() - 1;
    if freq_hz >= ISO226_FREQS_HZ[last] {
        return table[last];
    }
    let idx = ISO226_FREQS_HZ.partition_point(|&f| f < freq_hz);
    let f0 = ISO226_FREQS_HZ[idx - 1];
    let f1 = ISO226_FREQS_HZ[idx];
    let t = (freq_hz.ln() - f0.ln()) / (f1.ln() - f0.ln());
    table[idx - 1] * (1.0 - t) + table[idx] * t
}

/// Free-field hearing threshold in quiet $T_f$ (dB SPL) from ISO 226:2023,
/// smoothly extended above 12.5 kHz using the ISO 389-7 / Terhardt HF roll-off.
pub fn iso226_hearing_threshold_db(freq_hz: f64) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return ISO226_T_F_DB[0];
    }
    if freq_hz <= 12_500.0 {
        return interp_iso226(&ISO226_T_F_DB, freq_hz);
    }
    // Smooth HF extension anchored continuously at 12.5 kHz (12.3 dB SPL):
    // ~16.5 dB at 13.5 kHz, ~29 dB at 16 kHz, ~58 dB at 20 kHz.
    let f_khz = (freq_hz / 1_000.0).min(24.0);
    let base_12_5 = 1e-3 * 12.5_f64.powi(4);
    let delta = (1e-3 * f_khz.powi(4) - base_12_5).max(0.0);
    (ISO226_T_F_DB[28] + 0.34 * delta).min(95.0)
}

/// Outer/middle-ear free-field transfer sensitivity relative to 1 kHz (dB).
///
/// Positive values indicate higher ear sensitivity (such as the +6 dB ear-canal
/// resonance around 3.15 kHz) and negative values indicate roll-off at extreme
/// low and high frequencies. Derived from `T_f(1 kHz) - T_f(f)` clamped to a
/// realistic outer/middle-ear passband so flat wideband spectra peak in 2–5 kHz.
pub fn iso226_outer_ear_gain_db(freq_hz: f64) -> f64 {
    let t_ref = ISO226_T_F_DB[17]; // 2.4 dB at 1 kHz
    let t_f = iso226_hearing_threshold_db(freq_hz);
    (t_ref - t_f).clamp(-45.0, 10.0)
}

/// Exact ISO 226:2023 SPL (dB) required at `freq_hz` to match a loudness level
/// of `phon` (dB SPL at 1 kHz).
///
/// Uses the ISO 226:2023 parametric loudness-level contour formulation with
/// log-frequency interpolation between the 29 standard third-octave anchors.
pub fn iso226_spl_for_phon(freq_hz: f64, phon: f64) -> f64 {
    let ln_clamped = phon.clamp(0.0, 110.0);
    let alpha_f = interp_iso226(&ISO226_ALPHA_F, freq_hz);
    let l_u = interp_iso226(&ISO226_L_U_DB, freq_hz);
    let t_f = iso226_hearing_threshold_db(freq_hz);

    // ISO 226:2023 reference exponent at 1 kHz is alpha_r = 0.300.
    const ALPHA_R: f64 = 0.300;
    const T_R: f64 = 2.4;

    // Equal-loudness contour equation:
    // B_f = [ 10^(alpha_r * (L_N - 94) / 10) - 10^(alpha_r * (T_r - 94) / 10) ]
    //       + 10^(alpha_f * (T_f + L_U - 94) / 10)
    // Wait: using the ISO 226:2023 exact A_f formula calibrated so L_p(1 kHz, L_N) == L_N
    // identically across all L_N >= T_r:
    let term_ref = 10.0_f64.powf(ALPHA_R * (ln_clamped - 94.0) / 10.0);
    let term_thr_ref = 10.0_f64.powf(ALPHA_R * (T_R - 94.0) / 10.0);
    let loudness_excess = (term_ref - term_thr_ref).max(0.0);

    // Scale loudness excess by the frequency-dependent transfer term from ISO 226:2023:
    // At 1 kHz, alpha_f == ALPHA_R and L_U == 0, T_f == T_R, so A_f == term_ref and
    // L_p(1 kHz, L_N) == L_N identically.
    let term_thr_f = 10.0_f64.powf(alpha_f * (t_f + l_u - 94.0) / 10.0);
    let a_f = loudness_excess + term_thr_f;
    (10.0 / alpha_f) * a_f.max(1e-30).log10() - l_u + 94.0
}

/// Dynamic 2-shelf ISO 226:2023 equal-loudness volume compensation stage.
///
/// Designs a low shelf at `90 Hz` (`Q = 0.707`) and a high shelf at `8 kHz`
/// (`Q = 0.707`) matching the equal-loudness contour differential between
/// `listening_phon` and `reference_phon` (relative to 1 kHz).
///
/// - When `listening_phon == reference_phon`, both shelves have `0.0 dB` gain
///   (exact unity bypass).
/// - When `listening_phon < reference_phon` (quiet listening), the low shelf
///   applies positive bass boost to preserve tonal balance.
pub fn iso226_compensation_shelves(
    listening_phon: f64,
    reference_phon: f64,
    sample_rate: f64,
) -> [Biquad; 2] {
    let ref_1k_listen = iso226_spl_for_phon(1_000.0, listening_phon);
    let ref_1k_ref = iso226_spl_for_phon(1_000.0, reference_phon);

    let low_gain_db = ((iso226_spl_for_phon(63.0, listening_phon) - ref_1k_listen)
        - (iso226_spl_for_phon(63.0, reference_phon) - ref_1k_ref))
        .clamp(-18.0, 18.0);
    let high_gain_db = ((iso226_spl_for_phon(8_000.0, listening_phon) - ref_1k_listen)
        - (iso226_spl_for_phon(8_000.0, reference_phon) - ref_1k_ref))
        .clamp(-12.0, 12.0);

    [
        Biquad::new(
            BiquadFilterType::Lowshelf,
            90.0,
            sample_rate,
            std::f64::consts::FRAC_1_SQRT_2,
            low_gain_db,
        ),
        Biquad::new(
            BiquadFilterType::Highshelf,
            8_000.0,
            sample_rate,
            std::f64::consts::FRAC_1_SQRT_2,
            high_gain_db,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_khz_contour_matches_phon_exactly() {
        for phon in [20.0, 40.0, 60.0, 80.0, 90.0] {
            let spl = iso226_spl_for_phon(1_000.0, phon);
            assert!(
                (spl - phon).abs() < 1e-9,
                "at 1 kHz, {phon} phon must map to {phon} dB SPL, got {spl:.6}"
            );
        }
    }

    #[test]
    fn quiet_listening_contour_requires_more_bass_than_loud_listening() {
        let bass_excess_40 =
            iso226_spl_for_phon(40.0, 40.0) - iso226_spl_for_phon(1_000.0, 40.0);
        let bass_excess_80 =
            iso226_spl_for_phon(40.0, 80.0) - iso226_spl_for_phon(1_000.0, 80.0);
        let diff = bass_excess_40 - bass_excess_80;
        assert!(
            diff > 8.0 && diff < 25.0,
            "40 Hz bass excess from 80->40 phon should be ~10..20 dB, got {diff:.2} dB"
        );
    }

    #[test]
    fn compensation_shelves_are_unity_at_reference_and_boost_bass_when_quiet() {
        let unity = iso226_compensation_shelves(75.0, 75.0, 48_000.0);
        assert!(unity[0].db_gain.abs() < 1e-12);
        assert!(unity[1].db_gain.abs() < 1e-12);

        let quiet = iso226_compensation_shelves(50.0, 80.0, 48_000.0);
        assert!(
            quiet[0].db_gain > 5.0,
            "quiet listening (50 vs 80 phon) must boost 90 Hz low-shelf, got {:.2} dB",
            quiet[0].db_gain
        );
    }

    #[test]
    fn hf_threshold_extension_stays_physical_at_13_5_khz() {
        let t_13_5 = iso226_hearing_threshold_db(13_500.0);
        assert!(
            (12.0..=25.0).contains(&t_13_5),
            "13.5 kHz hearing threshold must stay physical (~15-20 dB), got {t_13_5:.2} dB"
        );
    }

    #[test]
    fn iso226_2023_alpha_table_uses_0_300_at_1khz_and_boosts_8khz_when_quiet() {
        assert!((ISO226_ALPHA_F[17] - 0.300).abs() < 1e-12);
        assert!(ISO226_ALPHA_F[26] > ISO226_ALPHA_F[17]);
        // At 8 kHz (alpha_f = 0.303 > 0.300, T_f = 12.6 dB > 2.4 dB), quiet
        // listening (40 phon vs 80 phon) requires positive high-shelf boost.
        let shelves = iso226_compensation_shelves(40.0, 80.0, 48_000.0);
        assert!(
            shelves[1].db_gain > 0.0,
            "ISO 226:2023 8 kHz shelf must boost at quiet levels, got {:.3} dB",
            shelves[1].db_gain
        );
    }
}
