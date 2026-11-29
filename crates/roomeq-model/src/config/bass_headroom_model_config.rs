use super::default::default_lcr_correlation;
use super::default::default_lr_correlation;
use super::default::default_surround_height_correlation;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum BassHeadroomModelKind {
    CinemaCorrelated,
}

pub(super) fn default_bass_headroom_model_kind() -> BassHeadroomModelKind {
    BassHeadroomModelKind::CinemaCorrelated
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct BassHeadroomModelConfig {
    #[serde(default = "default_bass_headroom_model_kind")]
    pub model: BassHeadroomModelKind,
    #[serde(default = "default_lr_correlation")]
    pub lr_correlation: f64,
    #[serde(default = "default_lcr_correlation")]
    pub lcr_correlation: f64,
    #[serde(default = "default_surround_height_correlation")]
    pub surround_height_correlation: f64,
}

impl Default for BassHeadroomModelConfig {
    fn default() -> Self {
        Self {
            model: default_bass_headroom_model_kind(),
            lr_correlation: default_lr_correlation(),
            lcr_correlation: default_lcr_correlation(),
            surround_height_correlation: default_surround_height_correlation(),
        }
    }
}
