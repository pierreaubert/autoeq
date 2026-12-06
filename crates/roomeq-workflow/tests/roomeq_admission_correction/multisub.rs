
use super::helpers::phased_curve;
use super::helpers::tiny_optimizer;
use roomeq_model::{MeasurementSource, RoomConfig, default_config_version};
use std::collections::HashMap;

pub(super) fn multisub_group(joint: bool) -> roomeq_model::MultiSubGroup {
    roomeq_model::MultiSubGroup {
        name: "subs".to_string(),
        speaker_name: None,
        subwoofers: vec![
            MeasurementSource::InMemory(phased_curve(80.0, 0.0)),
            MeasurementSource::InMemory(phased_curve(78.0, 0.001)),
        ],
        allpass_optimization: false,
        joint_optimization: joint,
    }
}

pub(super) fn multisub_room_config() -> RoomConfig {
    RoomConfig {
        version: default_config_version(),
        system: None,
        speakers: HashMap::new(),
        crossovers: None,
        target_curve: None,
        optimizer: tiny_optimizer(),
        provenance: Default::default(),
        recording_config: None,
        ctc: None,
        reporting: None,
        cea2034_cache: None,
        measured_impulse_responses: Default::default(),
    }
}
