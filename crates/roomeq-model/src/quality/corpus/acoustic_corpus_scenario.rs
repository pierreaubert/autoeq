
use super::super::QaTier;
use super::corpus_provenance::CorpusProvenance;
use super::held_out_evidence_status::HeldOutEvidenceStatus;
use super::helpers::resolve;
use super::helpers::response_content_hash;
use super::types::CorpusRobustnessConfig;
use super::types::HeldOutEvidenceClass;
use super::types::HeldOutMeasurement;
use super::types::QualityGateMode;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AcousticCorpusScenario {
    pub id: String,
    pub tier: QaTier,
    pub provenance: CorpusProvenance,
    pub topology: String,
    /// Routed result channels included in the scorecard. Empty means all.
    #[serde(default)]
    pub channels: Vec<String>,
    pub sample_rate: f64,
    pub config: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_config: Option<PathBuf>,
    /// Optional matched algorithm/objective candidate. The corpus evaluator
    /// runs this against the same measurements, seed, band, and held-out data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_override_config: Option<PathBuf>,
    pub evaluation_band_hz: [f64; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schroeder_hz: Option<f64>,
    #[serde(default)]
    pub held_out: Vec<HeldOutMeasurement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub robustness: Option<CorpusRobustnessConfig>,
    #[serde(default)]
    pub gate_mode: QualityGateMode,
}

impl AcousticCorpusScenario {
    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() {
            return Err("acoustic corpus scenario id must not be empty".to_string());
        }
        if !self.sample_rate.is_finite() || self.sample_rate <= 0.0 {
            return Err(format!("scenario '{}' has invalid sample rate", self.id));
        }
        let [low, high] = self.evaluation_band_hz;
        if !low.is_finite() || !high.is_finite() || low <= 0.0 || high <= low {
            return Err(format!(
                "scenario '{}' has an invalid evaluation band",
                self.id
            ));
        }
        if self
            .schroeder_hz
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(format!(
                "scenario '{}' has an invalid Schroeder frequency",
                self.id
            ));
        }
        if !self.config.is_file() {
            return Err(format!(
                "scenario '{}' config does not exist: {}",
                self.id,
                self.config.display()
            ));
        }
        if let Some(path) = &self.override_config
            && !path.is_file()
        {
            return Err(format!(
                "scenario '{}' override does not exist: {}",
                self.id,
                path.display()
            ));
        }
        if let Some(path) = &self.candidate_override_config
            && !path.is_file()
        {
            return Err(format!(
                "scenario '{}' candidate override does not exist: {}",
                self.id,
                path.display()
            ));
        }
        let evidence_class = self
            .held_out
            .first()
            .map(|measurement| measurement.evidence_class);
        if evidence_class.is_some_and(|class| {
            self.held_out
                .iter()
                .any(|measurement| measurement.evidence_class != class)
        }) {
            return Err(format!(
                "scenario '{}' mixes held-out evidence classes; split evidence domains into separate scenarios",
                self.id
            ));
        }

        for measurement in &self.held_out {
            if measurement.channel.trim().is_empty() || !measurement.path.is_file() {
                return Err(format!(
                    "scenario '{}' has invalid held-out measurement '{}': {}",
                    self.id,
                    measurement.channel,
                    measurement.path.display()
                ));
            }
            if measurement
                .seat_id
                .as_ref()
                .is_some_and(|id| id.trim().is_empty())
            {
                return Err(format!(
                    "scenario '{}' held-out channel '{}' has an empty seat identity",
                    self.id, measurement.channel
                ));
            }
        }

        match evidence_class.unwrap_or(HeldOutEvidenceClass::Unknown) {
            HeldOutEvidenceClass::Unknown => {}
            HeldOutEvidenceClass::IndependentRealMeasurement => {
                if self.provenance != CorpusProvenance::RealMeasurement {
                    return Err(format!(
                        "scenario '{}' declares independent measured held-outs but its source provenance is not real_measurement",
                        self.id
                    ));
                }
                for measurement in &self.held_out {
                    let Some(seat_id) = measurement.seat_id.as_deref() else {
                        return Err(format!(
                            "scenario '{}' declares independent measured held-outs but channel '{}' has no explicit seat_id",
                            self.id, measurement.channel
                        ));
                    };
                    if seat_id.trim().is_empty() || seat_id.trim() != seat_id {
                        return Err(format!(
                            "scenario '{}' declares an empty or whitespace-padded independent seat_id for channel '{}'",
                            self.id, measurement.channel
                        ));
                    }
                }
                for channel in self.held_out_channels() {
                    let mut seat_ids = std::collections::HashSet::new();
                    let mut response_paths = std::collections::HashSet::new();
                    let mut response_digests = std::collections::HashSet::new();
                    for measurement in self
                        .held_out
                        .iter()
                        .filter(|measurement| measurement.channel == channel)
                    {
                        let seat_id = measurement.seat_id.as_deref().unwrap_or_default();
                        if !seat_ids.insert(seat_id) {
                            return Err(format!(
                                "scenario '{}' repeats independent held-out seat '{}' for channel '{}'",
                                self.id, seat_id, channel
                            ));
                        }
                        let response_path = measurement.path.canonicalize().map_err(|error| {
                            format!(
                                "scenario '{}' cannot resolve independent held-out response '{}': {error}",
                                self.id,
                                measurement.path.display()
                            )
                        })?;
                        if !response_paths.insert(response_path) {
                            return Err(format!(
                                "scenario '{}' reuses an independent held-out response path for channel '{}'; distinct seat IDs need distinct response files",
                                self.id, channel
                            ));
                        }
                        let digest = response_content_hash(&measurement.path).map_err(|error| {
                            format!(
                                "cannot read independent response '{}': {error}",
                                measurement.path.display()
                            )
                        })?;
                        if !response_digests.insert(digest) {
                            return Err(format!(
                                "scenario '{}' repeats independent response content for channel '{}' at seat '{}'",
                                self.id, channel, seat_id
                            ));
                        }
                    }
                    if seat_ids.is_empty() {
                        return Err(format!(
                            "scenario '{}' declares independent measured evidence but channel '{}' has no held-out response",
                            self.id, channel
                        ));
                    }
                    if self.gate_mode == QualityGateMode::Enforce && seat_ids.len() < 2 {
                        return Err(format!(
                            "scenario '{}' cannot enforce measured generalization: channel '{}' needs two distinct independent seat IDs",
                            self.id, channel
                        ));
                    }
                }
            }
            HeldOutEvidenceClass::DeterministicPerturbation
                if self.provenance != CorpusProvenance::RealMeasurement =>
            {
                return Err(format!(
                    "scenario '{}' declares deterministic perturbations but its source provenance is not real_measurement",
                    self.id
                ));
            }
            HeldOutEvidenceClass::FemGenerated if self.provenance != CorpusProvenance::Fem => {
                return Err(format!(
                    "scenario '{}' declares fem_generated held-outs but its source provenance is not fem",
                    self.id
                ));
            }
            HeldOutEvidenceClass::SyntheticControl
                if self.provenance != CorpusProvenance::Synthetic =>
            {
                return Err(format!(
                    "scenario '{}' declares synthetic_control held-outs but its source provenance is not synthetic",
                    self.id
                ));
            }
            HeldOutEvidenceClass::DeterministicPerturbation
            | HeldOutEvidenceClass::FemGenerated
            | HeldOutEvidenceClass::SyntheticControl => {}
        }

        if let Some(robustness) = &self.robustness
            && (robustness.seeds.is_empty()
                || !robustness.noise_peak_db.is_finite()
                || robustness.noise_peak_db < 0.0
                || !robustness.coherence_floor.is_finite()
                || !(0.0..=1.0).contains(&robustness.coherence_floor)
                || robustness
                    .level_calibration_error_db
                    .is_some_and(|value| !value.is_finite() || value < 0.0)
                || robustness
                    .seat_dropout_fraction
                    .is_some_and(|value| !value.is_finite() || !(0.0..1.0).contains(&value))
                || robustness
                    .head_position
                    .as_ref()
                    .is_some_and(|value| value.validate().is_err()))
        {
            return Err(format!(
                "scenario '{}' has an invalid robustness configuration",
                self.id
            ));
        }
        // Enforce applies numeric thresholds to the declared held-out evidence.
        // Only explicitly classified independent measured seats can authorize
        // a measured-generalization claim.
        if self.gate_mode == QualityGateMode::Enforce {
            if self.held_out.len() < 2 {
                return Err(format!(
                    "scenario '{}' is enforced but provides fewer than two held-out measurements; add a second seat or downgrade to report-only",
                    self.id
                ));
            }
            if !self.channels.is_empty() {
                for channel in &self.channels {
                    if !self
                        .held_out
                        .iter()
                        .any(|measurement| &measurement.channel == channel)
                    {
                        return Err(format!(
                            "scenario '{}' is enforced but scored channel '{channel}' has no held-out measurement",
                            self.id
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Classifies the strongest held-out evidence declared for this scenario.
    ///
    /// The result depends on explicit evidence classes, seat IDs, unique
    /// response-file identities, source provenance, and gate mode. Independent
    /// evidence is revalidated before it can authorize a measured claim.
    /// Scenario IDs and file names never imply a physical measurement or seat.
    pub fn held_out_evidence_status(&self) -> HeldOutEvidenceStatus {
        let Some(first) = self.held_out.first() else {
            return HeldOutEvidenceStatus::NoHeldOutMeasurements;
        };
        if self
            .held_out
            .iter()
            .any(|measurement| measurement.evidence_class != first.evidence_class)
        {
            return HeldOutEvidenceStatus::MixedEvidenceClasses;
        }
        match first.evidence_class {
            HeldOutEvidenceClass::Unknown => {
                HeldOutEvidenceStatus::UnknownEvidenceNotAuthorizingGeneralization
            }
            HeldOutEvidenceClass::DeterministicPerturbation => {
                HeldOutEvidenceStatus::DeterministicPerturbationRobustnessOnly
            }
            HeldOutEvidenceClass::FemGenerated => HeldOutEvidenceStatus::FemGeneratedModelSpaceOnly,
            HeldOutEvidenceClass::SyntheticControl => HeldOutEvidenceStatus::SyntheticControlOnly,
            HeldOutEvidenceClass::IndependentRealMeasurement => {
                if self.validate().is_err() {
                    HeldOutEvidenceStatus::IndependentMeasuredSeatsIncomplete
                } else if self.gate_mode == QualityGateMode::Enforce {
                    HeldOutEvidenceStatus::IndependentMeasuredSeatsEnforced
                } else {
                    HeldOutEvidenceStatus::IndependentMeasuredSeatsReportOnly
                }
            }
        }
    }

    pub(super) fn held_out_channels(&self) -> std::collections::BTreeSet<&str> {
        self.channels
            .iter()
            .map(String::as_str)
            .chain(
                self.held_out
                    .iter()
                    .map(|measurement| measurement.channel.as_str()),
            )
            .collect()
    }

    pub(super) fn resolve_paths(&mut self, base: &Path) {
        self.config = resolve(base, &self.config);
        self.override_config = self
            .override_config
            .as_ref()
            .map(|path| resolve(base, path));
        self.candidate_override_config = self
            .candidate_override_config
            .as_ref()
            .map(|path| resolve(base, path));
        for measurement in &mut self.held_out {
            measurement.path = resolve(base, &measurement.path);
        }
    }
}
