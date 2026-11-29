#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GroupDelayQaProfile {
    MissingCoherenceDelayOnly,
    TrustedDelayOnly,
    FixedAllPass,
    AdaptiveAllPass,
    PhaseLinearFir,
    MixedPhase,
}

impl GroupDelayQaProfile {
    pub(super) fn label(self) -> &'static str {
        match self {
            GroupDelayQaProfile::MissingCoherenceDelayOnly => "missing_coherence_delay_only",
            GroupDelayQaProfile::TrustedDelayOnly => "trusted_delay_only",
            GroupDelayQaProfile::FixedAllPass => "fixed_allpass",
            GroupDelayQaProfile::AdaptiveAllPass => "adaptive_allpass",
            GroupDelayQaProfile::PhaseLinearFir => "phase_linear_fir",
            GroupDelayQaProfile::MixedPhase => "mixed_phase",
        }
    }

    pub(super) fn needs_trusted_measurements(self) -> bool {
        !matches!(self, GroupDelayQaProfile::MissingCoherenceDelayOnly)
    }

    pub(super) fn needs_multi_measurement_paths(self) -> bool {
        matches!(self, GroupDelayQaProfile::AdaptiveAllPass)
    }
}
