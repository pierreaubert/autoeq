use super::cardioid_config::CardioidConfig;
use super::ctc_config::CtcConfig;
use super::ctc_hrtf_config::CtcHrtfConfig;
use super::ctc_measurement_config::CtcMeasurementConfig;
use super::dbaconfig::DBAConfig;
use super::default::default_config_version;
use super::default::validate_config_version;
use super::multi_sub_group::MultiSubGroup;
use super::optimizer_config::OptimizerConfig;
use super::policy::{
    policy_asymmetric_loss, policy_audibility_deadband, policy_decomposed_correction,
    policy_early_late_correction, policy_high_frequency_guard, policy_multi_measurement,
    policy_psychoacoustic_smoothing, policy_smoothness_penalty, policy_target_response,
};
use super::room_config::RoomConfig;
use super::speaker_config::SpeakerConfig;
use super::speaker_group::SpeakerGroup;
use super::speaker_topology::{
    DriverCrossoverBand, ParallelDriverGroup, SpeakerDriver, SpeakerDriverRole, SpeakerTopology,
};
use super::types::{
    CrossoverConfig, CtcHeadPositionConfig, CtcHrtfSpeakerConfig, CtcMeasurementFileConfig,
    MultiMeasurementStrategy, PerceptualPolicyPreset, ProcessingMode, RecordingConfiguration,
    SubwooferCrossoverRef, SubwooferStrategy, SubwooferSystemConfig, SystemConfig, SystemModel,
    TargetCurveConfig, TargetShape,
};
use crate::{AsymmetricLossConfig, EpaConfig, PsychoacousticSmoothingConfig};
use crate::{MeasurementRef, MeasurementSingle, MeasurementSource};
use std::collections::HashMap;
use std::path::PathBuf;

include!("tests/core.rs");
include!("tests/roundtrip.rs");
include!("tests/policies.rs");
