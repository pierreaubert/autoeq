//! Next-generation level-matched composite perceptual room score
//! (`PerceptualRoomScore v2`).
//!
//! Evaluates four peer-reviewed psychoacoustic dimensions at a matched
//! reference listening level (default 78 phon, LTASS pink-music excitation):
//!
//! 1. **Spectral Excitation Coloration ($\mathcal{E}_{\text{ISO532-2}}$)**:
//!    Bark-band specific-loudness difference under LTASS music excitation
//!    (`math_audio_dsp::psychoacoustics::specific_loudness_ltass`), plus an
//!    optional Haas first-arrival direct-sound coloration penalty above $f_S$.
//! 2. **Temporal Overhang ($\mathcal{E}_{\text{modal-ring}}$)**:
//!    Excess low-frequency modal decay ($T_{30,\text{post}}$) above Fazenda
//!    et al. (2015) music-masked $T_{60}(f)$ thresholds (`32–250 Hz`).
//! 3. **Phase / Transient Transparency ($\mathcal{E}_{\text{GD/pre-echo}}$)**:
//!    Excess group-delay excursion outside the Blauert-Laws (1978) /
//!    Liski-Välimäki (2021) room-listening JND envelope plus Fastl-Zwicker
//!    backward-masking pre-ringing violations.
//! 4. **Binaural Imaging Coherence ($\mathcal{E}_{\text{binaural}}$)**:
//!    Inter-channel $\Delta\text{ILD}(f)$ RMS (`400 Hz–8 kHz`, beyond the
//!    `±0.75 dB` JND corridor) and inter-channel $\Delta\text{ITD}$ excess
//!    beyond `0.5 ms`.

use math_audio_dsp::psychoacoustics::specific_loudness_ltass;
use serde::{Deserialize, Serialize};

/// Reference listening level in phon for level-matched LTASS evaluation.
pub const DEFAULT_REFERENCE_PHON: f64 = 78.0;

/// Dimension weights for [`PerceptualRoomScoreV2`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PerceptualScoreWeights {
    pub timbre: f64,
    pub modal_decay: f64,
    pub transient: f64,
    pub binaural: f64,
}

impl Default for PerceptualScoreWeights {
    fn default() -> Self {
        Self {
            timbre: 28.0,
            modal_decay: 8.0,
            transient: 12.0,
            binaural: 10.0,
        }
    }
}

/// Optional modal decay measurement `(frequency_hz, post_t30_seconds)` below 250 Hz.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ModalDecayObservation {
    pub freq_hz: f64,
    pub t30_seconds: f64,
}

/// Inputs for computing [`PerceptualRoomScoreV2`].
#[derive(Debug, Clone)]
pub struct PerceptualRoomScoreInput<'a> {
    pub freqs_hz: &'a [f64],
    pub post_spl_db: &'a [f64],
    pub target_spl_db: &'a [f64],
    /// Optional FDW direct-arrival SPL above Schroeder (dB) to guard Haas timbre.
    pub direct_fdw_post_spl_db: Option<&'a [f64]>,
    pub schroeder_hz: f64,
    pub listening_level_phon: f64,
    /// Optional low-frequency modal decay observations (`<= 250 Hz`).
    pub modal_decays: &'a [ModalDecayObservation],
    /// Optional excess group delay in milliseconds aligned with `freqs_hz`.
    pub excess_group_delay_ms: Option<&'a [f64]>,
    /// Maximum Fastl-Zwicker pre-ringing exceedance in dB (`0.0` when masked).
    pub pre_ringing_exceedance_db: f64,
    /// Optional inter-channel ILD deviation curve in dB (`L - R`) aligned with `freqs_hz`.
    pub inter_channel_ild_db: Option<&'a [f64]>,
    /// Absolute inter-channel arrival time asymmetry in ms (`0.0` for mono).
    pub inter_channel_itd_ms: f64,
    /// Optional 24-Bark ISO 532-2 virtual binaural specific loudness (`post`, §5.4).
    pub binaural_specific_loudness_post: Option<&'a [f64]>,
    /// Optional 24-Bark ISO 532-2 virtual binaural specific loudness (`target`, §5.4).
    pub binaural_specific_loudness_target: Option<&'a [f64]>,
    /// Optional early interaural cross-correlation $\text{IACC}_{E3} \in [0, 1]$ (`0–80 ms`, `500 Hz–4 kHz`, §5.4).
    pub early_iacc_e3: Option<f64>,
    pub weights: PerceptualScoreWeights,
}

/// Decomposed `PerceptualRoomScore v2` output (`0..=100`, higher is better).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PerceptualRoomScoreV2 {
    /// Composite score in `[0.0, 100.0]`.
    pub composite: f64,
    /// LTASS ISO 532-2 specific-loudness coloration error (0 = perfect match).
    pub timbre_error: f64,
    /// Haas direct-arrival brightness exceedance above Schroeder (0 = clean).
    pub haas_direct_error: f64,
    /// Excess modal decay overhang above Fazenda et al. (2015) threshold.
    pub modal_decay_error: f64,
    /// Excess group-delay & pre-ringing transient transparency error.
    pub transient_error: f64,
    /// Binaural ILD/ITD imaging coherence error.
    pub binaural_error: f64,
}

/// Fazenda, Stephenson & Goldberg (2015) music-masked LF modal $T_{60}$
/// audibility threshold in seconds (`32–250 Hz`, log-frequency interpolated).
pub fn fazenda_music_t60_threshold_s(freq_hz: f64) -> f64 {
    const TABLE: [(f64, f64); 5] = [
        (32.0, 0.75),
        (63.0, 0.51),
        (125.0, 0.22),
        (200.0, 0.14),
        (250.0, 0.12),
    ];
    let f = freq_hz.clamp(TABLE[0].0, TABLE[TABLE.len() - 1].0);
    for pair in TABLE.windows(2) {
        let (f0, t0) = pair[0];
        let (f1, t1) = pair[1];
        if f >= f0 && f <= f1 {
            let alpha = (f.ln() - f0.ln()) / (f1.ln() - f0.ln());
            return t0 + alpha * (t1 - t0);
        }
    }
    TABLE[TABLE.len() - 1].1
}

/// Blauert & Laws (1978) / Liski, Mäkivirta & Välimäki (2021) room-listening
/// group-delay audibility threshold in milliseconds:
/// $\tau_{\text{room}}(f) = \sqrt{(1.5\text{ ms})^2 + (1800 / f)^2}$.
pub fn room_group_delay_jnd_ms(freq_hz: f64) -> f64 {
    let f = freq_hz.max(10.0);
    let mid_ms = 1.5_f64;
    let lf_ms = 1_800.0 / f; // 1.8 wave cycles in ms
    (mid_ms * mid_ms + lf_ms * lf_ms).sqrt()
}

fn log_freq_step(freqs: &[f64], i: usize) -> f64 {
    let n = freqs.len();
    if n <= 1 || !freqs[i].is_finite() || freqs[i] <= 0.0 {
        return 1.0;
    }
    let ln_c = freqs[i].ln();
    if i == 0 {
        if freqs[1] > freqs[0] {
            0.5 * (freqs[1].ln() - ln_c)
        } else {
            1.0
        }
    } else if i + 1 == n {
        if freqs[n - 1] > freqs[n - 2] && freqs[n - 2] > 0.0 {
            0.5 * (ln_c - freqs[n - 2].ln())
        } else {
            1.0
        }
    } else if freqs[i + 1] > freqs[i - 1] && freqs[i - 1] > 0.0 {
        0.5 * (freqs[i + 1].ln() - freqs[i - 1].ln())
    } else {
        1.0
    }
}

fn log_band_mean_db(freqs: &[f64], spl: &[f64], lo_hz: f64, hi_hz: f64) -> Option<f64> {
    let mut w_sum = 0.0_f64;
    let mut v_sum = 0.0_f64;
    for i in 0..freqs.len().min(spl.len()) {
        let f = freqs[i];
        let s = spl[i];
        if f.is_finite() && s.is_finite() && f >= lo_hz && f <= hi_hz && f > 0.0 {
            let w = log_freq_step(freqs, i);
            w_sum += w;
            v_sum += w * s;
        }
    }
    (w_sum > 0.0).then_some(v_sum / w_sum)
}

/// Compute `PerceptualRoomScore v2` at a level-matched reference loudness.
pub fn compute_perceptual_room_score_v2(
    input: &PerceptualRoomScoreInput<'_>,
) -> PerceptualRoomScoreV2 {
    let phon = if input.listening_level_phon.is_finite() && input.listening_level_phon > 20.0 {
        input.listening_level_phon
    } else {
        DEFAULT_REFERENCE_PHON
    };

    // 1. Level-matched LTASS specific-loudness coloration error (24 Bark bands).
    //    When virtual binaural specific loudness (with ISO 532-2 contralateral inhibition)
    //    is supplied (§5.4), evaluate Bark-band coloration directly on the binaural ear signals.
    let (n_post_vec, n_target_vec): (Vec<f64>, Vec<f64>) = match (
        input.binaural_specific_loudness_post,
        input.binaural_specific_loudness_target,
    ) {
        (Some(bp), Some(bt)) if bp.len() == bt.len() && !bp.is_empty() => {
            (bp.to_vec(), bt.to_vec())
        }
        _ => (
            specific_loudness_ltass(input.freqs_hz, input.post_spl_db, phon).to_vec(),
            specific_loudness_ltass(input.freqs_hz, input.target_spl_db, phon).to_vec(),
        ),
    };
    let target_norm = n_target_vec
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(1e-6);
    let diff_norm = n_post_vec
        .iter()
        .zip(n_target_vec.iter())
        .map(|(&p, &t)| {
            let d = p - t;
            d * d
        })
        .sum::<f64>()
        .sqrt();
    let timbre_error = diff_norm / target_norm;

    // Optional Haas first-arrival direct-sound glare guard above Schroeder
    // (level-matched over the 500–2000 Hz anchor band so global SPL offsets are invariant).
    let haas_direct_error = match input.direct_fdw_post_spl_db {
        Some(direct)
            if direct.len() == input.freqs_hz.len()
                && direct.len() == input.target_spl_db.len() =>
        {
            let anchor_lo = input.schroeder_hz.max(500.0);
            let anchor_hi = 2_000.0_f64.max(anchor_lo * 1.25);
            let level_shift = log_band_mean_db(input.freqs_hz, direct, anchor_lo, anchor_hi)
                .zip(log_band_mean_db(
                    input.freqs_hz,
                    input.target_spl_db,
                    anchor_lo,
                    anchor_hi,
                ))
                .or_else(|| {
                    log_band_mean_db(
                        input.freqs_hz,
                        direct,
                        input.schroeder_hz.max(20.0),
                        20_000.0,
                    )
                    .zip(log_band_mean_db(
                        input.freqs_hz,
                        input.target_spl_db,
                        input.schroeder_hz.max(20.0),
                        20_000.0,
                    ))
                })
                .map_or(0.0, |(d_mean, t_mean)| d_mean - t_mean);

            let mut sum_sq = 0.0_f64;
            let mut w_sum = 0.0_f64;
            for i in 0..input.freqs_hz.len() {
                let f = input.freqs_hz[i];
                let d = direct[i];
                let t = input.target_spl_db[i];
                if f > input.schroeder_hz && d.is_finite() && t.is_finite() {
                    let excess = ((d - level_shift) - t - 1.0).max(0.0);
                    let w = log_freq_step(input.freqs_hz, i);
                    sum_sq += w * excess * excess;
                    w_sum += w;
                }
            }
            if w_sum > 0.0 {
                (sum_sq / w_sum).sqrt() / 6.0
            } else {
                0.0
            }
        }
        _ => 0.0,
    };

    // 2. Excess LF modal decay above Fazenda et al. (2015) music threshold.
    let modal_decay_error = input
        .modal_decays
        .iter()
        .filter(|m| {
            m.freq_hz <= 250.0
                && m.freq_hz >= 20.0
                && m.t30_seconds.is_finite()
                && m.t30_seconds > 0.0
        })
        .map(|m| {
            let thresh = fazenda_music_t60_threshold_s(m.freq_hz);
            (20.0 * (m.t30_seconds / thresh).log10()).max(0.0) / 6.0
        })
        .sum::<f64>();

    // 3. Transient transparency: excess group delay outside room JND + pre-ringing.
    let gd_error = match input.excess_group_delay_ms {
        Some(gd) if gd.len() == input.freqs_hz.len() => gd
            .iter()
            .zip(input.freqs_hz.iter())
            .filter(|&(&g, &f)| g.is_finite() && (20.0..=20_000.0).contains(&f))
            .map(|(&g, &f)| {
                let ratio = g.abs() / room_group_delay_jnd_ms(f);
                (ratio - 1.0).max(0.0)
            })
            .fold(0.0_f64, f64::max),
        _ => 0.0,
    };
    let pre_echo_error = (input.pre_ringing_exceedance_db.max(0.0)) / 6.0;
    let transient_error = gd_error + pre_echo_error;

    // 4. Binaural coherence: log-frequency quadrature ILD RMS above +/-0.75 dB (400 Hz - 8 kHz) + ITD > 0.5 ms.
    let ild_error = match input.inter_channel_ild_db {
        Some(ild) if ild.len() == input.freqs_hz.len() => {
            let mut sum_sq = 0.0_f64;
            let mut w_sum = 0.0_f64;
            for i in 0..input.freqs_hz.len() {
                let f = input.freqs_hz[i];
                let d = ild[i];
                if (400.0..=8_000.0).contains(&f) && d.is_finite() {
                    let excess = (d.abs() - 0.75).max(0.0);
                    let w = log_freq_step(input.freqs_hz, i);
                    sum_sq += w * excess * excess;
                    w_sum += w;
                }
            }
            if w_sum > 0.0 {
                (sum_sq / w_sum).sqrt() / 2.0
            } else {
                0.0
            }
        }
        _ => 0.0,
    };
    let itd_error = ((input.inter_channel_itd_ms.abs() - 0.5).max(0.0)) / 1.0;
    // Virtual binaural early IACC_E3 (`0-80 ms`, `500 Hz-4 kHz`, §5.4):
    // Lateral reflections lower IACC_E3 into the spaciousness corridor `[0.45, 0.88]`,
    // whereas median-plane desk/ceiling reflections keep IACC_E3 pinned near `1.0`
    // (zero Apparent Source Width benefit) and overly diffuse phasey smear drops `< 0.35`.
    let iacc_error = match input.early_iacc_e3 {
        Some(iacc) if iacc.is_finite() => {
            let clamped = iacc.clamp(0.0, 1.0);
            let lack_of_asw = ((clamped - 0.88).max(0.0) / 0.12) * 0.45;
            let excess_decorr = ((0.35 - clamped).max(0.0) / 0.35) * 0.60;
            lack_of_asw + excess_decorr
        }
        _ => 0.0,
    };
    let binaural_error = ild_error + itd_error + iacc_error;

    let penalty = input.weights.timbre * (timbre_error + haas_direct_error)
        + input.weights.modal_decay * modal_decay_error
        + input.weights.transient * transient_error
        + input.weights.binaural * binaural_error;
    let composite = (100.0 - penalty).clamp(0.0, 100.0);

    PerceptualRoomScoreV2 {
        composite,
        timbre_error,
        haas_direct_error,
        modal_decay_error,
        transient_error,
        binaural_error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_post_and_target_scores_100_and_is_level_invariant() {
        let freqs: Vec<f64> = (0..100)
            .map(|i| 20.0 * (1000.0_f64).powf(i as f64 / 99.0))
            .collect();
        let target: Vec<f64> = freqs.iter().map(|_| 75.0).collect();
        // Level-shifted by +12 dB: level-matched score must remain 100.
        let post: Vec<f64> = freqs.iter().map(|_| 87.0).collect();
        let score = compute_perceptual_room_score_v2(&PerceptualRoomScoreInput {
            freqs_hz: &freqs,
            post_spl_db: &post,
            target_spl_db: &target,
            direct_fdw_post_spl_db: None,
            schroeder_hz: 250.0,
            listening_level_phon: 78.0,
            modal_decays: &[ModalDecayObservation {
                freq_hz: 63.0,
                t30_seconds: 0.40, // below Fazenda 0.51 s threshold
            }],
            excess_group_delay_ms: Some(&vec![0.5; freqs.len()]),
            pre_ringing_exceedance_db: 0.0,
            inter_channel_ild_db: Some(&vec![0.3; freqs.len()]),
            inter_channel_itd_ms: 0.2,
            binaural_specific_loudness_post: None,
            binaural_specific_loudness_target: None,
            early_iacc_e3: None,
            weights: PerceptualScoreWeights::default(),
        });
        assert!(
            score.composite > 99.5,
            "expected ~100 for level-matched flat match, got {}",
            score.composite
        );
        assert_eq!(score.modal_decay_error, 0.0);
        assert_eq!(score.transient_error, 0.0);
        assert_eq!(score.binaural_error, 0.0);
    }

    #[test]
    fn ringing_mode_and_binaural_ild_mismatch_reduce_score() {
        let freqs: Vec<f64> = (0..100)
            .map(|i| 20.0 * (1000.0_f64).powf(i as f64 / 99.0))
            .collect();
        let flat = vec![75.0; freqs.len()];
        let score = compute_perceptual_room_score_v2(&PerceptualRoomScoreInput {
            freqs_hz: &freqs,
            post_spl_db: &flat,
            target_spl_db: &flat,
            direct_fdw_post_spl_db: None,
            schroeder_hz: 250.0,
            listening_level_phon: 78.0,
            modal_decays: &[ModalDecayObservation {
                freq_hz: 63.0,
                t30_seconds: 1.02, // 2x Fazenda 0.51 s threshold (+6 dB)
            }],
            excess_group_delay_ms: None,
            pre_ringing_exceedance_db: 0.0,
            inter_channel_ild_db: Some(&vec![2.75; freqs.len()]), // 2.0 dB over 0.75 dB JND
            inter_channel_itd_ms: 1.5,                            // 1.0 ms over 0.5 ms JND
            binaural_specific_loudness_post: None,
            binaural_specific_loudness_target: None,
            early_iacc_e3: None,
            weights: PerceptualScoreWeights::default(),
        });
        assert!(score.modal_decay_error > 0.9);
        assert!(score.binaural_error > 1.9);
        assert!(score.composite < 75.0);
    }

    #[test]
    fn haas_direct_error_is_invariant_to_global_spl_offset() {
        let freqs: Vec<f64> = (0..100)
            .map(|i| 20.0 * (1000.0_f64).powf(i as f64 / 99.0))
            .collect();
        let target = vec![75.0; freqs.len()];
        let post = vec![87.0; freqs.len()]; // +12 dB global offset, identical flat shape
        let score = compute_perceptual_room_score_v2(&PerceptualRoomScoreInput {
            freqs_hz: &freqs,
            post_spl_db: &post,
            target_spl_db: &target,
            direct_fdw_post_spl_db: Some(&post),
            schroeder_hz: 250.0,
            listening_level_phon: 78.0,
            modal_decays: &[],
            excess_group_delay_ms: None,
            pre_ringing_exceedance_db: 0.0,
            inter_channel_ild_db: None,
            inter_channel_itd_ms: 0.0,
            binaural_specific_loudness_post: None,
            binaural_specific_loudness_target: None,
            early_iacc_e3: None,
            weights: PerceptualScoreWeights::default(),
        });
        assert_eq!(score.haas_direct_error, 0.0);
    }
}
