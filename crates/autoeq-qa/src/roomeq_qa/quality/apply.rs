use super::consts::qa_seed;
use super::group::group_delay_qa_config;
use super::group_delay_qa_profile::GroupDelayQaProfile;
use super::mutation::Mutation;
use super::option_override::OptionOverride;
use roomeq_model::{
    CrossoverConfig, DecomposedCorrectionSerdeConfig, ExcursionProtectionConfig, FirConfig,
    HighFreqFilterConfig, InterChannelTimbreMatchingConfig, LowFreqFilterConfig,
    MixedPhaseSerdeConfig, MultiMeasurementConfig, MultiMeasurementStrategy, MultiSeatConfig,
    MultiSeatStrategy, PhaseAlignmentConfig, PreRingingSerdeConfig, ProcessingMode, RoomConfig,
    SchroederSplitConfig, SpatialRobustnessSerdeConfig, TargetShape,
};
use std::collections::HashMap;

pub(super) fn apply_qa_overrides(config: &mut RoomConfig, seed_label: &str, maxeval: usize) {
    config.optimizer.algorithm = "autoeq:cmaes".to_string();
    config.optimizer.max_iter = maxeval;
    config.optimizer.population = 20;
    config.optimizer.num_filters = 5;
    config.optimizer.tolerance = 1e-3;
    config.optimizer.atolerance = 1e-3;
    config.optimizer.refine = true;
    config.optimizer.seed = Some(qa_seed(seed_label));
    config.optimizer.min_filter_improvement = 0.0; // Disable adaptive filter selection to use full budget
}

/// Strict measured cases preserve every checked-in production setting except
/// for the caller-provided evaluation ceiling.
pub(super) fn clamp_strict_measured_maxeval(config: &mut RoomConfig, maxeval: usize) {
    config.optimizer.max_iter = config.optimizer.max_iter.min(maxeval);
}

pub(super) fn apply_mutation(config: &mut RoomConfig, mutation: Mutation) {
    match mutation {
        Mutation::Baseline => {}
        Mutation::MoreFilters => {
            config.optimizer.num_filters =
                (config.optimizer.num_filters as f64 * 1.5).ceil() as usize;
        }
        Mutation::WiderQ => {
            config.optimizer.max_q *= 1.5;
        }
        Mutation::WiderDb => {
            config.optimizer.min_db *= 1.5; // e.g. -12 -> -18
            config.optimizer.max_db *= 1.5; // e.g.   6 ->   9
        }
        Mutation::MoreFirTaps => {
            if let Some(ref mut fir) = config.optimizer.fir {
                fir.taps *= 2; // e.g. 4096 -> 8192
            }
        }
    }
}

/// Apply option override to config. Also disables the option for baseline configs.
pub(super) fn apply_option_override(config: &mut RoomConfig, option: &OptionOverride) {
    match option {
        OptionOverride::TargetTilt {
            slope_db_per_octave,
        } => {
            let existing = config
                .optimizer
                .target_response
                .get_or_insert_with(Default::default);
            existing.shape = TargetShape::Custom;
            existing.slope_db_per_octave = *slope_db_per_octave;
        }
        OptionOverride::ExcursionProtection => {
            config.optimizer.excursion_protection = Some(ExcursionProtectionConfig {
                enabled: true,
                auto_detect_f3: true,
                manual_f3_hz: None,
                f3_reference_min_hz: 100.0,
                f3_reference_max_hz: 200.0,
                filter_order: 4,
                filter_type: Default::default(),
                margin_octaves: 0.25,
            });
        }
        OptionOverride::SchroederSplit {
            schroeder_freq,
            low_max_q,
            high_max_q,
        } => {
            config.optimizer.schroeder_split = Some(SchroederSplitConfig {
                enabled: true,
                schroeder_freq: *schroeder_freq,
                room_dimensions: None,
                low_freq_config: LowFreqFilterConfig {
                    max_q: *low_max_q,
                    ..Default::default()
                },
                high_freq_config: HighFreqFilterConfig {
                    max_q: *high_max_q,
                    ..Default::default()
                },
            });
        }
        OptionOverride::AsymmetricLoss => {
            config.optimizer.asymmetric_loss = true;
        }
        OptionOverride::Psychoacoustic => {
            config.optimizer.psychoacoustic = true;
        }
        OptionOverride::BroadbandTargetMatching => {
            let existing = config
                .optimizer
                .target_response
                .get_or_insert_with(Default::default);
            existing.broadband_precorrection = true;
        }
        OptionOverride::PhaseAlignment => {
            config.optimizer.phase_alignment = Some(PhaseAlignmentConfig::default());
            config.optimizer.allow_delay = Some(true);
        }
        OptionOverride::MultiMeasurementMinimax => {
            config.optimizer.multi_measurement = Some(MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::Minimax,
                ..Default::default()
            });
        }
        OptionOverride::MultiMeasurementVariancePenalized { variance_lambda } => {
            config.optimizer.multi_measurement = Some(MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::VariancePenalized,
                variance_lambda: *variance_lambda,
                ..Default::default()
            });
        }
        OptionOverride::ProductionMultiSubMultiSeat => {
            config.optimizer.multi_seat = Some(MultiSeatConfig {
                enabled: true,
                strategy: MultiSeatStrategy::MinimizeVariance,
                optimize_polarity: true,
                allpass_filters_per_sub: 0,
                per_sub_peq: true,
                global_eq: true,
                ..Default::default()
            });
        }
        OptionOverride::InterChannelTimbreMatching { reference_channel } => {
            config.optimizer.inter_channel_timbre_matching =
                Some(InterChannelTimbreMatchingConfig {
                    enabled: true,
                    reference_channel: reference_channel.clone(),
                    ..Default::default()
                });
        }
        OptionOverride::SpatialRobustness => {
            config.optimizer.multi_measurement = Some(MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::SpatialRobustness,
                spatial_robustness: Some(SpatialRobustnessSerdeConfig {
                    variance_threshold_db: 3.0,
                    transition_width_db: 2.0,
                    min_correction_depth: 0.1,
                    mask_smoothing_octaves: 1.0 / 6.0,
                }),
                ..Default::default()
            });
        }
        OptionOverride::PreRinging => {
            // Enable FIR mode with pre-ringing control
            config.optimizer.processing_mode = ProcessingMode::PhaseLinear;
            if config.optimizer.fir.is_none() {
                config.optimizer.fir = Some(FirConfig {
                    placement: Default::default(),
                    taps: 2048,
                    phase: "kirkeby".to_string(),
                    correct_excess_phase: false,
                    phase_smoothing: 0.167,
                    pre_ringing: Some(PreRingingSerdeConfig {
                        threshold_db: -30.0,
                        max_time_s: 0.005,
                    }),
                    max_boost_db: None,
                });
            } else if let Some(ref mut fir) = config.optimizer.fir {
                fir.pre_ringing = Some(PreRingingSerdeConfig {
                    threshold_db: -30.0,
                    max_time_s: 0.005,
                });
            }
        }
        OptionOverride::MixedPhaseMode => {
            config.optimizer.processing_mode = ProcessingMode::MixedPhase;
            config.optimizer.mixed_phase = Some(MixedPhaseSerdeConfig {
                max_fir_length_ms: 10.0,
                pre_ringing_threshold_db: -30.0,
                min_spatial_depth: 0.5,
                phase_smoothing_octaves: 1.0 / 6.0,
                assessment: Default::default(),
                max_correction_latency_ms: None,
            });
        }
        OptionOverride::DecomposedCorrection => {
            config.optimizer.decomposed_correction = Some(DecomposedCorrectionSerdeConfig {
                enabled: true,
                schroeder_freq: 200.0,
                room_dimensions: None,
                min_mode_q: 3.0,
                min_mode_prominence_db: 3.0,
                mode_correction_weight: 1.0,
                early_reflection_weight: 0.3,
                steady_state_weight: 0.5,
                ..Default::default()
            });
        }
        OptionOverride::GroupDelay { profile } => {
            config.optimizer.group_delay = Some(group_delay_qa_config(*profile));
            match profile {
                GroupDelayQaProfile::PhaseLinearFir => {
                    config.optimizer.processing_mode = ProcessingMode::PhaseLinear;
                    config.optimizer.max_freq = config.optimizer.max_freq.min(1_500.0);
                    config.optimizer.fir = Some(FirConfig {
                        placement: Default::default(),
                        taps: 2048,
                        phase: "linear".to_string(),
                        correct_excess_phase: false,
                        phase_smoothing: 0.167,
                        pre_ringing: None,
                        max_boost_db: None,
                    });
                }
                GroupDelayQaProfile::MixedPhase => {
                    config.optimizer.processing_mode = ProcessingMode::MixedPhase;
                    config.optimizer.fir = Some(FirConfig {
                        placement: Default::default(),
                        taps: 2048,
                        phase: "kirkeby".to_string(),
                        correct_excess_phase: false,
                        phase_smoothing: 0.167,
                        pre_ringing: None,
                        max_boost_db: None,
                    });
                    config.optimizer.mixed_phase = Some(MixedPhaseSerdeConfig {
                        max_fir_length_ms: 10.0,
                        pre_ringing_threshold_db: -30.0,
                        min_spatial_depth: 0.5,
                        phase_smoothing_octaves: 1.0 / 6.0,
                        assessment: Default::default(),
                        max_correction_latency_ms: None,
                    });
                }
                _ => {}
            }
        }
    }
}

/// Disable the option in config to create a clean baseline
pub(super) fn disable_option(config: &mut RoomConfig, option: &OptionOverride) {
    match option {
        OptionOverride::TargetTilt { .. } => {
            config.optimizer.target_response = None;
        }
        OptionOverride::ExcursionProtection => {
            config.optimizer.excursion_protection = None;
        }
        OptionOverride::SchroederSplit { .. } => {
            config.optimizer.schroeder_split = None;
        }
        OptionOverride::AsymmetricLoss => {
            config.optimizer.asymmetric_loss = false;
        }
        OptionOverride::Psychoacoustic => {
            config.optimizer.psychoacoustic = false;
        }
        OptionOverride::BroadbandTargetMatching => {
            if let Some(ref mut tr) = config.optimizer.target_response {
                tr.broadband_precorrection = false;
            }
        }
        OptionOverride::PhaseAlignment => {
            config.optimizer.phase_alignment = None;
            config.optimizer.allow_delay = Some(false);
        }
        OptionOverride::MultiMeasurementMinimax
        | OptionOverride::MultiMeasurementVariancePenalized { .. } => {
            config.optimizer.multi_measurement = Some(MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::Average,
                ..Default::default()
            });
        }
        OptionOverride::ProductionMultiSubMultiSeat => {
            config.optimizer.multi_seat = None;
        }
        OptionOverride::InterChannelTimbreMatching { .. } => {
            config.optimizer.inter_channel_timbre_matching = None;
        }
        OptionOverride::SpatialRobustness => {
            config.optimizer.multi_measurement = Some(MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::Average,
                ..Default::default()
            });
        }
        OptionOverride::PreRinging => {
            if let Some(ref mut fir) = config.optimizer.fir {
                fir.pre_ringing = None;
            }
        }
        OptionOverride::MixedPhaseMode => {
            config.optimizer.processing_mode = ProcessingMode::LowLatency;
            config.optimizer.mixed_phase = None;
        }
        OptionOverride::DecomposedCorrection => {
            config.optimizer.decomposed_correction = None;
        }
        OptionOverride::GroupDelay { profile } => {
            config.optimizer.group_delay = None;
            match profile {
                GroupDelayQaProfile::PhaseLinearFir => {
                    config.optimizer.processing_mode = ProcessingMode::LowLatency;
                    config.optimizer.fir = None;
                }
                GroupDelayQaProfile::MixedPhase => {
                    config.optimizer.processing_mode = ProcessingMode::LowLatency;
                    config.optimizer.mixed_phase = None;
                }
                _ => {}
            }
        }
    }
}

pub(super) fn apply_group_delay_qa_passthrough_eq(config: &mut RoomConfig) {
    config.optimizer.num_filters = 1;
    config.optimizer.min_db = 0.0;
    config.optimizer.max_db = 0.0;
    config.optimizer.min_filter_improvement = 0.0;
    config.optimizer.refine = false;
    config.crossovers = Some(HashMap::from([(
        "gd_qa".to_string(),
        CrossoverConfig {
            crossover_type: "LR24".to_string(),
            frequency: Some(150.0),
            frequencies: None,
            frequency_range: None,
        },
    )]));
}
