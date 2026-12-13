use super::epa_config::EpaConfig;
use super::types::EpaChannelRole;

/// BS.1770-style channel energy weight for a coarse EPA role.
pub fn epa_channel_energy_weight(role: EpaChannelRole) -> f64 {
    match role {
        EpaChannelRole::Main => 1.0,
        EpaChannelRole::Surround => 1.41,
        EpaChannelRole::Lfe => 0.0,
    }
}

/// EPA optimizer loss combining ERB/band spectral flatness with Zwicker
/// programme-loudness preference deficit and excess roughness penalties.
pub fn epa_loss(freqs: &[f64], spl_db: &[f64], config: &EpaConfig, flatness_loss: f64) -> f64 {
    let n = freqs.len().min(spl_db.len());
    if n == 0 || !flatness_loss.is_finite() {
        return flatness_loss;
    }
    let score = super::compute::compute_epa(&freqs[..n], &spl_db[..n], config);
    let neutral_spl = vec![config.listening_level_phon; n];
    let neutral_score = super::compute::compute_epa(&freqs[..n], &neutral_spl, config);
    let pref_deficit = (neutral_score.preference - score.preference).max(0.0);
    let rough_excess = (score.roughness - config.max_roughness).max(0.0);
    flatness_loss + 0.35 * pref_deficit + 0.5 * config.activity_weight.max(0.0) * rough_excess
}

/// Level-relative counterpart of [`epa_loss`].
pub fn epa_loss_normalized(
    freqs: &[f64],
    spl_rel: &[f64],
    config: &EpaConfig,
    flatness_loss: f64,
) -> f64 {
    let spl_abs = super::helpers::denormalize_spl(spl_rel, config.listening_level_phon);
    epa_loss(freqs, &spl_abs, config, flatness_loss)
}

/// Compute the configured EPA spectral-flatness component.
///
/// Frequencies outside `[min_freq, max_freq]` are excluded. Returns
/// `f64::INFINITY` when the active range contains no samples.
pub fn epa_flatness(
    freqs: &ndarray::Array1<f64>,
    error: &ndarray::Array1<f64>,
    min_freq: f64,
    max_freq: f64,
    config: &EpaConfig,
) -> f64 {
    use crate::loss::enhanced_weights::combined_weighted_loss;

    let mut active_frequencies = Vec::new();
    let mut active_error = Vec::new();
    for (&frequency, &value) in freqs.iter().zip(error.iter()) {
        if frequency >= min_freq && frequency <= max_freq {
            active_frequencies.push(frequency);
            active_error.push(value);
        }
    }
    if active_frequencies.is_empty() {
        return f64::INFINITY;
    }

    combined_weighted_loss(
        &ndarray::Array1::from(active_frequencies),
        &ndarray::Array1::from(active_error),
        &config.flatness_band_weights,
        config.flatness_erb_weight,
        config.flatness_band_weight,
    )
}
