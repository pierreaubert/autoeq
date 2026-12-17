//! Adapters from stable RoomEQ model settings to runtime backend settings.

use autoeq_core::Curve;
use autoeq_optim::optim::rme_adi2::{adi2_dac_profile_5band, adi2_dac_profile_7band};
use autoeq_optim::optim::rme_totalmix::totalmix_roomeq_profile;
use autoeq_optim::{LossType, OptimParams, PeqModel, SmoothnessPenaltyConfig};
use roomeq_model::{HardwareTargetConfig, MultiMeasurementStrategy, OptimizerConfig};

/// Runtime projection of a neutral [`OptimizerConfig`].
pub trait OptimizerConfigExt {
    fn to_optim_params(&self, sample_rate: f64) -> OptimParams;
}

/// Maps a base Pk layout plus an enabled tilt stage to the PkLsHs layout.
///
/// Takes base values (not already-mapped ones), so repeated application stays
/// idempotent. Non-Pk bases are left untouched: validation rejects them before
/// optimization, and silently reinterpreting another layout here would hide
/// the misconfiguration.
pub(crate) fn apply_tilt_stage(
    base: PeqModel,
    base_num_filters: usize,
    tilt: Option<roomeq_model::TiltStageConfig>,
) -> (PeqModel, usize, Option<autoeq_optim::TiltBandsHz>) {
    let Some(tilt) = tilt.filter(|tilt| tilt.enabled) else {
        return (base, base_num_filters, None);
    };
    if base != PeqModel::Pk {
        debug_assert!(false, "tilt_stage requires peq_model pk");
        return (base, base_num_filters, None);
    }
    let bands = autoeq_optim::TiltBandsHz {
        ls: tilt.ls_band_hz,
        hs: tilt.hs_band_hz,
    };
    (PeqModel::PkLsHs, base_num_filters + 2, Some(bands))
}

impl OptimizerConfigExt for OptimizerConfig {
    fn to_optim_params(&self, sample_rate: f64) -> OptimParams {
        let base_model = self.peq_model.parse::<PeqModel>().unwrap_or(PeqModel::Pk);
        let (mut peq_model, mut num_filters, mut tilt_bands_hz) =
            apply_tilt_stage(base_model, self.num_filters, self.tilt_stage);
        let [mut active_min_freq, mut active_max_freq] = self.active_correction_band();
        let mut min_q = self.min_q;
        let mut max_q = self.max_q;
        let mut min_db = self.min_db;
        let mut max_db = self.max_db;
        let hardware_eq = match self.hardware_target.as_ref() {
            Some(target) if target.is_adi2() => {
                let (dual_eq, use_bass_treble) = target.adi2_settings().unwrap();
                active_min_freq = active_min_freq.max(20.0);
                active_max_freq = active_max_freq.min(20_000.0).max(active_min_freq);
                min_q = min_q.max(0.5);
                max_q = max_q.min(9.9).max(min_q);
                min_db = min_db.max(-12.0);
                max_db = max_db.min(12.0).max(min_db);
                tilt_bands_hz = None;
                if !dual_eq && use_bass_treble {
                    peq_model = PeqModel::PkLsHs;
                    num_filters = self.num_filters.clamp(3, 7);
                    let mut profile = adi2_dac_profile_7band();
                    if num_filters < 7 {
                        let n_peq = num_filters - 2;
                        let mut bands = profile.bands[..n_peq].to_vec();
                        bands.push(profile.bands[5].clone());
                        bands.push(profile.bands[6].clone());
                        profile.bands = bands;
                    }
                    Some(profile)
                } else {
                    let chosen_model = if adi2_dac_profile_5band(base_model).is_ok() {
                        base_model
                    } else {
                        PeqModel::Pk
                    };
                    peq_model = chosen_model;
                    num_filters = self.num_filters.clamp(1, 5);
                    let mut profile = adi2_dac_profile_5band(chosen_model)
                        .expect("validated ADI-2 5-band model");
                    if num_filters < 5 {
                        if matches!(chosen_model, PeqModel::LsPkHs | PeqModel::HpPkLp)
                            && num_filters >= 2
                        {
                            let mut bands = profile.bands[..num_filters - 1].to_vec();
                            bands.push(profile.bands[4].clone());
                            profile.bands = bands;
                        } else {
                            profile.bands.truncate(num_filters);
                        }
                    }
                    Some(profile)
                }
            }
            Some(HardwareTargetConfig::RmeTotalMix { .. }) => {
                active_min_freq = active_min_freq.max(20.0);
                active_max_freq = active_max_freq.min(20_000.0).max(active_min_freq);
                min_q = min_q.max(0.4);
                max_q = max_q.min(9.9).max(min_q);
                min_db = min_db.max(-20.0);
                max_db = max_db.min(20.0).max(min_db);
                tilt_bands_hz = None;
                let n = self.num_filters.clamp(1, 9);
                let chosen_model = if totalmix_roomeq_profile(base_model, n).is_ok() {
                    base_model
                } else {
                    PeqModel::Pk
                };
                peq_model = chosen_model;
                num_filters = n;
                Some(
                    totalmix_roomeq_profile(chosen_model, n)
                        .expect("validated TotalMix FX 9-band model"),
                )
            }
            _ => None,
        };
        let loss = match self.loss_type.as_str() {
            "flat" if self.asymmetric_loss => LossType::SpeakerFlatAsymmetric,
            "flat" => LossType::SpeakerFlat,
            "headphone_flat" => LossType::HeadphoneFlat,
            "score" => LossType::SpeakerScore,
            "epa" => LossType::Epa,
            _ => LossType::SpeakerFlat,
        };
        let smoothness_penalty = self.smoothness_penalty.as_ref().map(|value| {
            let mut runtime = SmoothnessPenaltyConfig {
                tv2_weight: value.tv2_weight,
                schroeder_hz: value.schroeder_hz,
                modal_weight_scale: value.modal_weight_scale,
                exponent: value.exponent,
            };
            if runtime.schroeder_hz.is_none()
                && let Some(split) = self.schroeder_split.as_ref().filter(|split| split.enabled)
            {
                runtime.schroeder_hz = Some(
                    split
                        .room_dimensions
                        .as_ref()
                        .map(|dimensions| dimensions.schroeder_frequency())
                        .unwrap_or(split.schroeder_freq),
                );
            }
            runtime
        });
        let audibility_deadband = self.audibility_deadband_config();
        let frequency_q_policy = {
            let transition = self
                .schroeder_split
                .as_ref()
                .filter(|split| split.enabled)
                .map(|split| {
                    (
                        split
                            .room_dimensions
                            .as_ref()
                            .map(|dimensions| dimensions.schroeder_frequency())
                            .unwrap_or(split.schroeder_freq),
                        split.low_freq_config.max_q,
                    )
                });
            let high = self
                .high_frequency_correction
                .filter(|config| config.enabled)
                .map(|config| (config.start_hz, config.max_q));
            match (transition, high) {
                (None, None) => None,
                (transition, high) => Some(autoeq_optim::FrequencyQPolicy {
                    schroeder_hz: transition.map(|(frequency, _)| frequency),
                    low_max_q: transition.map(|(_, max_q)| max_q),
                    high_start_hz: high.map(|(frequency, _)| frequency),
                    high_max_q: high.map(|(_, max_q)| max_q),
                }),
            }
        };

        OptimParams {
            num_filters,
            peq_model,
            sample_rate,
            tilt_bands_hz,
            min_freq: active_min_freq,
            max_freq: active_max_freq,
            min_q,
            max_q,
            min_db,
            max_db,
            loss,
            smooth: true,
            smooth_n: self.smooth_n,
            min_spacing_oct: 0.2,
            spacing_weight: 20.0,
            smoothness_penalty,
            audibility_deadband,
            frequency_q_policy,
            hardware_eq,
            algo: self.algorithm.clone(),
            population: self.population,
            maxeval: self.max_iter,
            search_budget: self.resolved_search_budget(),
            de_seed_quota: 1,
            plateau_window: None,
            refine: self.refine,
            local_algo: self.local_algo.clone(),
            bo_initial_samples: self.bo_initial_samples.unwrap_or(0),
            bo_batch_size: self.bo_batch_size.unwrap_or(0),
            bo_posterior_std_threshold: self.bo_posterior_std_threshold.unwrap_or(0.0),
            bo_acquisition: self
                .bo_acquisition
                .clone()
                .unwrap_or_else(|| "qei".to_string()),
            bo_ehvi: self.bo_ehvi.unwrap_or(false),
            strategy: self.strategy.clone(),
            tolerance: self.tolerance,
            atolerance: self.atolerance,
            recombination: 0.9,
            adaptive_weight_f: 0.9,
            adaptive_weight_cr: 0.9,
            no_parallel: false,
            parallel_threads: self.parallel_threads.unwrap_or_else(num_cpus::get),
            seed: self.seed,
            quiet: false,
        }
    }
}

pub fn to_optimizer_multi_measurement(
    value: MultiMeasurementStrategy,
) -> autoeq_optim::roomeq::MultiMeasurementStrategy {
    match value {
        // Direct per-seat dB-domain loss with an explicit variance risk term
        // replaces the former linear-power curve collapse.
        MultiMeasurementStrategy::SpatialRobustness => MultiMeasurementStrategy::VariancePenalized,
        other => other,
    }
}

/// Upper edge for sub alignment/shared EQ, using the final useful response
/// before the measured stopband. Internal room nulls do not end the passband.
pub(crate) fn bounded_sub_eq_max(combined: &Curve, config: &OptimizerConfig) -> f64 {
    // A room null is not the end of a sub's passband. Find the last useful
    // measured output before the final stopband, rather than the first
    // threshold crossing after a room-mode peak. Keep native samples intact.
    let peak = combined
        .freq
        .iter()
        .zip(&combined.spl)
        .filter(|(frequency, level)| {
            **frequency >= config.min_freq && **frequency <= config.max_freq && level.is_finite()
        })
        .map(|(_, level)| *level)
        .fold(f64::NEG_INFINITY, f64::max);
    combined
        .freq
        .iter()
        .zip(&combined.spl)
        .filter(|(frequency, level)| {
            frequency.is_finite()
                && **frequency > config.min_freq
                && level.is_finite()
                && **level >= peak - 20.0
        })
        .map(|(frequency, _)| *frequency)
        .next_back()
        .unwrap_or(config.max_freq)
        .min(config.max_freq)
}

/// Shared trustworthy-band policy for sub alignment and EQ. Mains retain their
/// own measurement range; a short sub measurement never clips a main grid.
pub fn sub_optimizer_config(curves: &[Curve], config: &OptimizerConfig) -> OptimizerConfig {
    let mut bounded = config.clone();
    for curve in curves {
        if let (Some(&low), Some(&high)) = (curve.freq.first(), curve.freq.last()) {
            bounded.min_freq = bounded.min_freq.max(low);
            bounded.max_freq = bounded
                .max_freq
                .min(high)
                .min(bounded_sub_eq_max(curve, config));
        }
    }
    bounded
}

#[cfg(test)]
mod tests {
    use super::*;
    use roomeq_model::{RoomDimensions, SchroederSplitConfig, SmoothnessPenaltyConfigSerde};

    #[test]
    fn adapter_publishes_resolved_search_budget_from_legacy_fields() {
        let config = OptimizerConfig::default();
        let params = config.to_optim_params(48_000.0);
        let resolved = params.search_budget.expect("resolved budget published");
        assert_eq!(resolved.policy.search_evaluations.get(), config.max_iter);
        assert_eq!(resolved.policy.rel_tolerance, config.tolerance);
        assert_eq!(resolved.policy.abs_tolerance, config.atolerance);
        assert_eq!(format!("{:?}", resolved.policy.scope), "Channel");
        assert_eq!(resolved, config.resolved_search_budget().expect("resolves"));
    }

    #[test]
    fn spatial_robustness_maps_to_direct_per_seat_variance_risk() {
        assert_eq!(
            to_optimizer_multi_measurement(MultiMeasurementStrategy::SpatialRobustness),
            autoeq_optim::roomeq::MultiMeasurementStrategy::VariancePenalized
        );
    }

    fn smoothness_config(schroeder_hz: Option<f64>) -> SmoothnessPenaltyConfigSerde {
        SmoothnessPenaltyConfigSerde {
            tv2_weight: 0.05,
            schroeder_hz,
            modal_weight_scale: 0.1,
            exponent: 1.0,
        }
    }

    #[test]
    fn optimizer_adapter_maps_tilt_stage_to_trailing_pair() {
        let config = OptimizerConfig {
            num_filters: 3,
            tilt_stage: Some(roomeq_model::TiltStageConfig {
                ls_band_hz: Some([20.0, 500.0]),
                hs_band_hz: None,
                ..Default::default()
            }),
            ..Default::default()
        };
        let params = config.to_optim_params(48_000.0);
        assert_eq!(params.peq_model, PeqModel::PkLsHs);
        assert_eq!(params.num_filters, 5);
        let bands = params.tilt_bands_hz.expect("tilt bands pass through");
        assert_eq!(bands.ls, Some([20.0, 500.0]));
        assert_eq!(bands.hs, None);
    }

    #[test]
    fn optimizer_adapter_leaves_layout_without_tilt_stage() {
        let config = OptimizerConfig {
            num_filters: 3,
            ..Default::default()
        };
        let params = config.to_optim_params(48_000.0);
        assert_eq!(params.peq_model, PeqModel::Pk);
        assert_eq!(params.num_filters, 3);
        assert!(params.tilt_bands_hz.is_none());

        let mut disabled = config.clone();
        disabled.tilt_stage = Some(roomeq_model::TiltStageConfig {
            enabled: false,
            ..Default::default()
        });
        let params = disabled.to_optim_params(48_000.0);
        assert_eq!(params.peq_model, PeqModel::Pk);
        assert_eq!(params.num_filters, 3);
        assert!(params.tilt_bands_hz.is_none());
    }

    #[test]
    fn optimizer_adapter_uses_required_sample_rate() {
        let config = OptimizerConfig::default();
        for sample_rate in [44_100.0, 48_000.0, 96_000.0, 192_000.0] {
            assert_eq!(config.to_optim_params(sample_rate).sample_rate, sample_rate);
        }
    }

    #[test]
    fn optimizer_adapter_preserves_headphone_flat_loss() {
        let config = OptimizerConfig {
            loss_type: "headphone_flat".to_string(),
            ..Default::default()
        };
        assert_eq!(
            config.to_optim_params(48_000.0).loss,
            LossType::HeadphoneFlat
        );
    }

    #[test]
    fn optimizer_adapter_resolves_schroeder_frequency_and_bo_options() {
        let config = OptimizerConfig {
            smoothness_penalty: Some(smoothness_config(None)),
            schroeder_split: Some(SchroederSplitConfig {
                enabled: true,
                schroeder_freq: 280.0,
                room_dimensions: Some(RoomDimensions {
                    length: 4.0,
                    width: 3.0,
                    height: 2.5,
                }),
                ..Default::default()
            }),
            bo_initial_samples: Some(24),
            bo_batch_size: Some(4),
            bo_posterior_std_threshold: Some(0.02),
            bo_acquisition: Some("ei".to_string()),
            bo_ehvi: Some(true),
            ..Default::default()
        };

        let params = config.to_optim_params(48_000.0);
        let expected = config
            .schroeder_split
            .as_ref()
            .unwrap()
            .room_dimensions
            .as_ref()
            .unwrap()
            .schroeder_frequency();
        assert_eq!(
            params.smoothness_penalty.unwrap().schroeder_hz,
            Some(expected)
        );
        assert_eq!(params.bo_initial_samples, 24);
        assert_eq!(params.bo_batch_size, 4);
        assert_eq!(params.bo_posterior_std_threshold, 0.02);
        assert_eq!(params.bo_acquisition, "ei");
        assert!(params.bo_ehvi);
    }

    #[test]
    fn optimizer_adapter_carries_frequency_q_policy() {
        let high = roomeq_model::HighFrequencyCorrectionConfig {
            start_hz: 1_600.0,
            max_q: 0.8,
            ..Default::default()
        };
        let config = OptimizerConfig {
            high_frequency_correction: Some(high),
            ..Default::default()
        };
        let params = config.to_optim_params(48_000.0);
        let policy = params
            .frequency_q_policy
            .expect("HF policy should be present");
        assert_eq!(policy.high_start_hz, Some(1_600.0));
        assert_eq!(policy.high_max_q, Some(0.8));
    }

    #[test]
    fn optimizer_adapter_uses_explicit_correction_band() {
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 20_000.0,
            correction_band: Some(roomeq_model::CorrectionBandPolicy {
                min_hz: 40.0,
                max_hz: 16_000.0,
                allow_natural_rolloff: true,
            }),
            ..OptimizerConfig::default()
        };
        let params = config.to_optim_params(48_000.0);
        assert_eq!(params.min_freq, 40.0);
        assert_eq!(params.max_freq, 16_000.0);
    }
}
