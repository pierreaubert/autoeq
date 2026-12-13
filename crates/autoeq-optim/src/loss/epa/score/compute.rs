use super::super::{loudness, roughness, sharpness};
use super::epa::epa_channel_energy_weight;
use super::epa_config::EpaConfig;
use super::helpers::denormalize_spl;
use super::types::EpaChannelRole;
use super::types::EpaScore;

/// Combine level-relative channel spectra into one BS.1770-style EPA score.
///
/// Inputs are normalized room-EQ SPL curves. Each channel is first lifted to
/// `config.listening_level_phon`, then channel energies are summed with
/// BS.1770-style role weights. The aggregate curve is evaluated at its own
/// 1 kHz level so the diagnostic preserves the +3 dB energy effect of two
/// equal transfer-response channels instead of re-normalizing it away. This is
/// not a programme loudness prediction without calibrated stimulus audio.
pub fn compute_epa_multichannel_normalized(
    freqs: &[f64],
    channel_spl_rel: &[(&[f64], EpaChannelRole)],
    config: &EpaConfig,
) -> Option<EpaScore> {
    if freqs.is_empty() || channel_spl_rel.is_empty() {
        return None;
    }

    if !channel_spl_rel.iter().any(|(spl_rel, role)| {
        spl_rel.len() == freqs.len() && epa_channel_energy_weight(*role) > 0.0
    }) {
        return None;
    }

    let aggregate_spl: Vec<f64> = (0..freqs.len())
        .map(|idx| {
            let mut energy_sum = 0.0;
            for &(spl_rel, role) in channel_spl_rel {
                if spl_rel.len() != freqs.len() {
                    continue;
                }
                let weight = epa_channel_energy_weight(role);
                if weight <= 0.0 {
                    continue;
                }
                energy_sum +=
                    weight * 10.0_f64.powf((spl_rel[idx] + config.listening_level_phon) / 10.0);
            }
            if energy_sum > 0.0 {
                10.0 * energy_sum.log10()
            } else {
                -100.0
            }
        })
        .collect();

    // Match specific_loudness's exact anchor reference so `calibration_offset_db`
    // evaluates to 0.0 on `aggregate_spl`, preserving the true BS.1770 energy sum
    // (+3 dB for two equal channels) on non-flat as well as flat spectra.
    let aggregate_reference_phon = config.listening_level_phon
        - loudness::calibration_offset_db(freqs, &aggregate_spl, config.listening_level_phon);
    let mut aggregate_config = config.clone();
    aggregate_config.listening_level_phon = aggregate_reference_phon;
    Some(compute_epa(freqs, &aggregate_spl, &aggregate_config))
}

/// Compute EPA score from a frequency response.
///
/// Shifts the transfer response so its reference band level equals
/// `config.listening_level_phon` and weights the transfer curve by an
/// IEC 60268-1 music-programme spectral envelope so broadband sone loudness
/// (~50 sones at 75 phon), DIN 45692 sharpness (~1.25 acum on neutral tilt),
/// and Bark-band loudness balance reflect programme playback rather than raw
/// unweighted white-noise transfer excitation.
pub fn compute_epa(freqs: &[f64], spl_db: &[f64], config: &EpaConfig) -> EpaScore {
    let n = freqs.len().min(spl_db.len());
    // 1. Compute programme-weighted specific loudness across 24 Bark bands
    let offset_db = loudness::calibration_offset_db(freqs, spl_db, config.listening_level_phon);
    let specific = loudness::programme_specific_loudness(
        freqs,
        spl_db,
        config.listening_level_phon,
        offset_db,
    );
    let ref_specific = loudness::reference_programme_specific_loudness(config.listening_level_phon);
    let total_loud = loudness::total_loudness(&specific);

    // 2. Compute DIN 45692 sharpness (in acum)
    let sharp = sharpness::sharpness(&specific);

    // 3. Determine active Bark span covered by `freqs` so band-limited channels
    // (e.g. subwoofers < 250 Hz) are evaluated over their actual Bark support.
    let (b_lo, b_hi) = if n > 0 {
        let first_f = freqs[0];
        let last_f = freqs[n - 1];
        let lo = loudness::bark_band_index(first_f.max(20.0)).unwrap_or(0);
        let hi = loudness::bark_band_index(last_f.min(20_000.0))
            .unwrap_or(23)
            .max(lo);
        (lo, hi)
    } else {
        (0, 23)
    };
    let active_bands = (b_hi - b_lo + 1) as f64;
    let active_loud: f64 = specific[b_lo..=b_hi].iter().sum();
    let active_ref_loud: f64 = ref_specific[b_lo..=b_hi].iter().sum();

    // 4. Compute Bark-contour loudness balance and local 5-Bark modal/comb jaggedness
    let (balance, bark_rough) = if active_loud <= 1e-6 || active_ref_loud <= 1e-6 {
        (1.0, 0.0)
    } else {
        let mean_s = (active_loud / active_bands).max(1e-6);
        let mut jagged_sq = 0.0_f64;
        let mut contour_var = 0.0_f64;
        for b in b_lo..=b_hi {
            let w_start = b.saturating_sub(2).max(b_lo);
            let w_end = (b + 2).min(b_hi);
            let win_len = (w_end - w_start + 1) as f64;
            let loc_mean = specific[w_start..=w_end].iter().sum::<f64>() / win_len;
            let diff = (specific[b] - loc_mean) / mean_s;
            // Protruding resonant Bark peaks color perception ~2.5x more than masked dips.
            let sign_w = if diff > 0.0 { 2.0 } else { 0.7 };
            jagged_sq += sign_w * diff * diff;

            let norm_s = (specific[b] / active_loud) * active_bands;
            let norm_ref = (ref_specific[b] / active_ref_loud) * active_bands;
            let c_diff = norm_s - norm_ref;
            contour_var += c_diff * c_diff;
        }
        let b_rough = (jagged_sq / active_bands).sqrt();
        let c_std = (contour_var / active_bands).sqrt();
        let bal = 1.0 / (1.0 + c_std + 1.5 * b_rough);
        (bal, b_rough)
    };

    // Combine narrow critical-band peak-pair roughness with Bark-scale modal jaggedness
    let calibrated_spl: Vec<f64> = spl_db.iter().take(n).map(|&s| s + offset_db).collect();
    let fine_rough = roughness::roughness_from_spectrum(&freqs[..n], &calibrated_spl);
    let rough = (0.5 * fine_rough + 0.5 * bark_rough).clamp(0.0, 2.0);

    // 5. Map to EPA dimensions (0-10 scale)
    // For narrowband subwoofer curves (< 500 Hz), sharpness is intrinsically low (~0.1-0.25 acum)
    // so only full-band curves (>= 2 kHz) are scored against broadband `target_sharpness`.
    let has_treble_support = n > 0 && freqs[n - 1] >= 2_000.0;
    let sharpness_error = if has_treble_support && total_loud > 1e-6 {
        (sharp - config.target_sharpness).abs()
    } else {
        0.0
    };
    let evaluation = (10.0 - 2.5 * sharpness_error - 4.5 * (1.0 - balance)).clamp(0.0, 10.0);

    // Potency: perceived programme loudness (~50 sone -> 5.0 at 75 phon, ~100 sone -> 10.0)
    let potency = (total_loud / 10.0).clamp(0.0, 10.0);

    // Activity: combined critical-band beating and Bark-band modal/comb roughness
    let activity = (rough * 4.0).clamp(0.0, 10.0);

    // 6. Composite preference: high E, moderate P (penalizing excess resonant boom inflation
    // above the neutral programme loudness at `listening_level_phon`), low A.
    let p_ref = (active_ref_loud / 10.0).clamp(0.0, 10.0);
    let moderated_potency = if potency <= p_ref {
        potency
    } else {
        (p_ref - 0.5 * (potency - p_ref)).max(0.0)
    };
    let preference = config.evaluation_weight * evaluation
        + config.potency_weight * moderated_potency
        - config.activity_weight * activity;

    EpaScore {
        evaluation,
        potency,
        activity,
        preference,
        sharpness_acum: sharp,
        roughness: rough,
        total_loudness_sone: total_loud,
        loudness_balance: balance,
    }
}

/// Like [`compute_epa`] but for level-relative (mean-subtracted) input curves.
///
/// The input is denormalized by adding `config.listening_level_phon` before
/// evaluation. See [`denormalize_spl`] for the calibration rationale.
pub fn compute_epa_normalized(freqs: &[f64], spl_rel: &[f64], config: &EpaConfig) -> EpaScore {
    let spl_abs = denormalize_spl(spl_rel, config.listening_level_phon);
    compute_epa(freqs, &spl_abs, config)
}
