use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

fn default_totalmix_max_channels() -> usize {
    20
}

/// Optional external hardware EQ target that constrains filter topology,
/// per-band parameter ranges, and discrete wire quantization during RoomEQ optimization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "device", rename_all = "snake_case")]
pub enum HardwareTargetConfig {
    /// RME ADI-2 DAC (`DeviceID = 0x71`, asymmetric 5-band PEQ per channel + optional shared stereo Bass/Treble shelves).
    RmeAdi2Dac {
        /// Optimize independent Left and Right 5-band PEQ channels (Dual EQ mode). Defaults to `true`.
        #[serde(default = "default_true")]
        dual_eq: bool,
        /// Jointly fit the shared stereo Bass (20–150 Hz) and Treble (3–10 kHz) shelves. Defaults to `true`.
        #[serde(default = "default_true")]
        use_bass_treble: bool,
    },
    /// RME ADI-2 Pro / Pro FS / Pro FS R / Pro EX (`DeviceID = 0x72`, identical EQ engine to ADI-2 DAC).
    RmeAdi2Pro {
        /// Optimize independent Left and Right 5-band PEQ channels (Dual EQ mode). Defaults to `true`.
        #[serde(default = "default_true")]
        dual_eq: bool,
        /// Jointly fit the shared stereo Bass (20–150 Hz) and Treble (3–10 kHz) shelves. Defaults to `true`.
        #[serde(default = "default_true")]
        use_bass_treble: bool,
    },
    /// RME ADI-2/4 Pro SE / EX (`DeviceID = 0x73`, identical EQ engine to ADI-2 DAC).
    #[serde(rename = "rme_adi2_4_pro")]
    RmeAdi24Pro {
        /// Optimize independent Left and Right 5-band PEQ channels (Dual EQ mode). Defaults to `true`.
        #[serde(default = "default_true")]
        dual_eq: bool,
        /// Jointly fit the shared stereo Bass (20–150 Hz) and Treble (3–10 kHz) shelves. Defaults to `true`.
        #[serde(default = "default_true")]
        use_bass_treble: bool,
    },
    /// RME TotalMix FX Room EQ (Fireface UFX+, UFX II, UFX III, UCX II, 802 FS, MADIface XT II, HDSPe MADI FX v2):
    /// 9-band PEQ per output channel, 0–42 ms delay, -24..+3 dB volume calibration, up to 20 mono channels.
    #[serde(rename = "rme_totalmix")]
    RmeTotalMix {
        /// Maximum simultaneous mono output channels with Room EQ enabled (`1..=20`, default `20`).
        #[serde(default = "default_totalmix_max_channels")]
        max_channels: usize,
    },
}

impl HardwareTargetConfig {
    /// Return `(dual_eq, use_bass_treble)` for any RME ADI-2 family variant (`DAC`, `Pro`, `2/4 Pro`).
    #[must_use]
    pub fn adi2_settings(&self) -> Option<(bool, bool)> {
        match *self {
            Self::RmeAdi2Dac {
                dual_eq,
                use_bass_treble,
            }
            | Self::RmeAdi2Pro {
                dual_eq,
                use_bass_treble,
            }
            | Self::RmeAdi24Pro {
                dual_eq,
                use_bass_treble,
            } => Some((dual_eq, use_bass_treble)),
            Self::RmeTotalMix { .. } => None,
        }
    }

    /// Return a new config with `dual_eq` overridden for ADI-2 family targets (no-op for others).
    #[must_use]
    pub fn with_adi2_dual_eq(&self, new_dual_eq: bool) -> Self {
        match *self {
            Self::RmeAdi2Dac {
                use_bass_treble, ..
            } => Self::RmeAdi2Dac {
                dual_eq: new_dual_eq,
                use_bass_treble,
            },
            Self::RmeAdi2Pro {
                use_bass_treble, ..
            } => Self::RmeAdi2Pro {
                dual_eq: new_dual_eq,
                use_bass_treble,
            },
            Self::RmeAdi24Pro {
                use_bass_treble, ..
            } => Self::RmeAdi24Pro {
                dual_eq: new_dual_eq,
                use_bass_treble,
            },
            Self::RmeTotalMix { max_channels } => Self::RmeTotalMix { max_channels },
        }
    }

    #[must_use]
    pub fn is_adi2(&self) -> bool {
        self.adi2_settings().is_some()
    }

    #[must_use]
    pub fn is_totalmix(&self) -> bool {
        matches!(self, Self::RmeTotalMix { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::HardwareTargetConfig;

    #[test]
    fn rme_hardware_targets_serde_roundtrip() {
        let dac: HardwareTargetConfig =
            serde_json::from_str(r#"{"device":"rme_adi2_dac"}"#).unwrap();
        assert_eq!(dac.adi2_settings(), Some((true, true)));

        let pro: HardwareTargetConfig =
            serde_json::from_str(r#"{"device":"rme_adi2_pro","dual_eq":false}"#).unwrap();
        assert_eq!(pro.adi2_settings(), Some((false, true)));

        let pro24: HardwareTargetConfig =
            serde_json::from_str(r#"{"device":"rme_adi2_4_pro","use_bass_treble":false}"#).unwrap();
        assert_eq!(pro24.adi2_settings(), Some((true, false)));

        let tm: HardwareTargetConfig =
            serde_json::from_str(r#"{"device":"rme_totalmix"}"#).unwrap();
        assert_eq!(tm, HardwareTargetConfig::RmeTotalMix { max_channels: 20 });
        assert!(tm.is_totalmix());
        assert!(!tm.is_adi2());

        let json = serde_json::to_string(&tm).unwrap();
        assert_eq!(serde_json::from_str::<HardwareTargetConfig>(&json).unwrap(), tm);
    }
}
