//! Adapters from stable RoomEQ model settings to runtime backend settings.

use autoeq_core::Curve;
use autoeq_optim::{LossType, OptimParams, PeqModel, SmoothnessPenaltyConfig};
use roomeq_model::{
    AsymmetricLossConfig, EpaConfig, FrequencyBandWeights, MultiMeasurementStrategy,
    OptimizerConfig, PsychoacousticSmoothingConfig, TemporalMaskingConfig, TemporalMaskingProfile,
};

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
        let (peq_model, num_filters, tilt_bands_hz) =
            apply_tilt_stage(base_model, self.num_filters, self.tilt_stage);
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
        let audibility_deadband = self.audibility_deadband_config().map(|value| {
            autoeq_optim::roomeq::AudibilityDeadbandConfig {
                enabled: value.enabled,
                bass_db: value.bass_db,
                mid_db: value.mid_db,
                treble_db: value.treble_db,
                bass_mid_hz: value.bass_mid_hz,
                mid_treble_hz: value.mid_treble_hz,
                disable_below_schroeder: value.disable_below_schroeder,
                schroeder_hz: value.schroeder_hz,
            }
        });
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

        let [active_min_freq, active_max_freq] = self.active_correction_band();
        OptimParams {
            num_filters,
            peq_model,
            sample_rate,
            tilt_bands_hz,
            min_freq: active_min_freq,
            max_freq: active_max_freq,
            min_q: self.min_q,
            max_q: self.max_q,
            min_db: self.min_db,
            max_db: self.max_db,
            loss,
            smooth: true,
            smooth_n: self.smooth_n,
            min_spacing_oct: 0.2,
            spacing_weight: 20.0,
            smoothness_penalty,
            audibility_deadband,
            frequency_q_policy,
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

pub fn to_measurement_smoothing(
    value: PsychoacousticSmoothingConfig,
) -> autoeq_core::PsychoacousticSmoothingConfig {
    autoeq_core::PsychoacousticSmoothingConfig {
        low_freq_n: value.low_freq_n,
        high_freq_n: value.high_freq_n,
        low_freq: value.low_freq,
        high_freq: value.high_freq,
    }
}

pub fn to_optimizer_asymmetric_loss(
    value: AsymmetricLossConfig,
) -> autoeq_optim::loss::AsymmetricLossConfig {
    autoeq_optim::loss::AsymmetricLossConfig {
        peak_weight: value.peak_weight,
        dip_weight: value.dip_weight,
        bass_peak_weight: value.bass_peak_weight,
        bass_dip_weight: value.bass_dip_weight,
        transition_freq: value.transition_freq,
    }
}

fn to_optimizer_band_weights(
    value: &FrequencyBandWeights,
) -> autoeq_optim::loss::enhanced_weights::FrequencyBandWeights {
    autoeq_optim::loss::enhanced_weights::FrequencyBandWeights {
        bass_min: value.bass_min,
        bass_max: value.bass_max,
        mid_min: value.mid_min,
        mid_max: value.mid_max,
        treble_min: value.treble_min,
        treble_max: value.treble_max,
        bass_weight: value.bass_weight,
        mid_weight: value.mid_weight,
        treble_weight: value.treble_weight,
    }
}

fn to_optimizer_temporal_masking(
    value: &TemporalMaskingConfig,
) -> autoeq_optim::loss::epa::score::TemporalMaskingConfig {
    use autoeq_optim::loss::epa::score::TemporalMaskingProfile as RuntimeProfile;
    autoeq_optim::loss::epa::score::TemporalMaskingConfig {
        enabled: value.enabled,
        weight: value.weight,
        profile: match value.profile {
            TemporalMaskingProfile::Transient => RuntimeProfile::Transient,
            TemporalMaskingProfile::Mixed => RuntimeProfile::Mixed,
            TemporalMaskingProfile::Sustained => RuntimeProfile::Sustained,
        },
        ir_enabled: value.ir_enabled,
        ir_weight: value.ir_weight,
        pre_mask_ms: value.pre_mask_ms,
        post_mask_ms: value.post_mask_ms,
        pre_ringing_weight: value.pre_ringing_weight,
        post_ringing_weight: value.post_ringing_weight,
        ir_audibility_threshold_db: value.ir_audibility_threshold_db,
    }
}

pub fn to_optimizer_epa(value: &EpaConfig) -> autoeq_optim::loss::epa::score::EpaConfig {
    autoeq_optim::loss::epa::score::EpaConfig {
        listening_level_phon: value.listening_level_phon,
        target_sharpness: value.target_sharpness,
        max_roughness: value.max_roughness,
        evaluation_weight: value.evaluation_weight,
        potency_weight: value.potency_weight,
        activity_weight: value.activity_weight,
        flatness_band_weights: to_optimizer_band_weights(&value.flatness_band_weights),
        flatness_erb_weight: value.flatness_erb_weight,
        flatness_band_weight: value.flatness_band_weight,
        temporal_masking: to_optimizer_temporal_masking(&value.temporal_masking),
    }
}

pub fn to_optimizer_multi_measurement(
    value: MultiMeasurementStrategy,
) -> autoeq_optim::roomeq::MultiMeasurementStrategy {
    match value {
        MultiMeasurementStrategy::Average => {
            autoeq_optim::roomeq::MultiMeasurementStrategy::Average
        }
        MultiMeasurementStrategy::WeightedSum => {
            autoeq_optim::roomeq::MultiMeasurementStrategy::WeightedSum
        }
        MultiMeasurementStrategy::Minimax => {
            autoeq_optim::roomeq::MultiMeasurementStrategy::Minimax
        }
        MultiMeasurementStrategy::VariancePenalized => {
            autoeq_optim::roomeq::MultiMeasurementStrategy::VariancePenalized
        }
        MultiMeasurementStrategy::SpatialRobustness => {
            // Direct per-seat dB-domain loss with an explicit variance risk
            // term replaces the former linear-power curve collapse.
            autoeq_optim::roomeq::MultiMeasurementStrategy::VariancePenalized
        }
        MultiMeasurementStrategy::MinimaxUncertainty => {
            autoeq_optim::roomeq::MultiMeasurementStrategy::MinimaxUncertainty
        }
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
