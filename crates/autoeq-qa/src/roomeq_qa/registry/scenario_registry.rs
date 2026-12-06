
use super::decision_case_kind::DecisionCaseKind;
use super::helpers::valid_sha256;
use super::qa_tier::QaTier;
use super::types::DecisionCaseSpec;
use super::types::HomeCinemaSpec;
use super::types::PublicWorkflowCaseSpec;
use super::types::PublicWorkflowKind;
use super::types::QaGatePurpose;
use super::types::QualityCaseKind;
use super::types::QualityCaseSpec;
use super::types::ScenarioFamily;
use super::types::SuiteSpec;
use super::types::WorkflowEvidenceClass;
use anyhow::{Result, bail};
use serde::Deserialize;
use std::collections::HashSet;

#[derive(Debug, Clone, Deserialize)]
pub struct ScenarioRegistry {
    pub version: u32,
    pub families: Vec<ScenarioFamily>,
    pub home_cinema: Vec<HomeCinemaSpec>,
    pub quality_cases: Vec<QualityCaseSpec>,
    #[serde(default)]
    pub decision_cases: Vec<DecisionCaseSpec>,
    #[serde(default)]
    pub public_workflow_cases: Vec<PublicWorkflowCaseSpec>,
    pub suites: Vec<SuiteSpec>,
}

pub fn load_registry() -> Result<ScenarioRegistry> {
    let registry: ScenarioRegistry = serde_json::from_str(include_str!("../registry.json"))?;
    registry.validate()?;
    Ok(registry)
}

impl ScenarioRegistry {
    pub fn validate(&self) -> Result<()> {
        if self.version != 1 {
            bail!("unsupported RoomEQ QA registry version {}", self.version);
        }
        let mut ids = HashSet::new();
        for (id, claims, expect) in self
            .families
            .iter()
            .map(|entry| (&entry.id, &entry.claims, entry.expect))
            .chain(
                self.home_cinema
                    .iter()
                    .map(|entry| (&entry.id, &entry.claims, entry.expect)),
            )
        {
            if !ids.insert(id) {
                bail!("duplicate RoomEQ QA registry id '{id}'");
            }
            if claims.is_empty() {
                bail!("RoomEQ QA registry entry '{id}' has no claims");
            }
            if !expect.improvement_min_pct.is_finite()
                || expect.improvement_min_pct <= 0.0
                || !expect.max_post_score.is_finite()
                || expect.max_post_score <= 0.0
                || !expect.max_boost_db.is_finite()
                || expect.max_boost_db <= 0.0
            {
                bail!("RoomEQ QA registry entry '{id}' has an invalid expect block");
            }
            if expect.allow_safe_revert != (expect.gate_purpose == QaGatePurpose::Safety) {
                bail!(
                    "RoomEQ QA registry entry '{id}' must allow safe reversion exactly when gate_purpose is safety"
                );
            }
        }

        for family in &self.families {
            if family.expect.gate_purpose != QaGatePurpose::Quality {
                bail!("RoomEQ QA family '{}' must use a quality gate", family.id);
            }
            if family.modes.is_empty() {
                bail!("RoomEQ QA registry family '{}' has no modes", family.id);
            }
            if !matches!(family.solver.as_str(), "fem" | "fast-hybrid") {
                bail!(
                    "RoomEQ QA registry family '{}' has unsupported solver '{}'",
                    family.id,
                    family.solver
                );
            }
            for mode in &family.modes {
                if !matches!(mode.as_str(), "iir" | "fir" | "mixed" | "mixed_phase") {
                    bail!(
                        "RoomEQ QA registry family '{}' has unsupported mode '{}'",
                        family.id,
                        mode
                    );
                }
            }
            for mode in &family.safety_modes {
                if !family.modes.contains(mode) {
                    bail!(
                        "RoomEQ QA registry family '{}' safety mode '{}' is not in its mode matrix",
                        family.id,
                        mode
                    );
                }
            }
        }
        for case in &self.home_cinema {
            if !matches!(
                case.expect.gate_purpose,
                QaGatePurpose::Functional | QaGatePurpose::Safety
            ) {
                bail!(
                    "RoomEQ QA home-cinema case '{}' must use a functional or safety gate",
                    case.id
                );
            }
            if !matches!(case.solver.as_str(), "fem" | "fast-hybrid") {
                bail!(
                    "RoomEQ QA registry case '{}' has unsupported solver '{}'",
                    case.id,
                    case.solver
                );
            }
            if !matches!(case.mode.as_str(), "iir" | "fir" | "mixed" | "mixed_phase") {
                bail!(
                    "RoomEQ QA registry case '{}' has unsupported mode '{}'",
                    case.id,
                    case.mode
                );
            }
            if case.override_config.trim().is_empty() {
                bail!("RoomEQ QA registry case '{}' has no override", case.id);
            }
        }
        for case in &self.quality_cases {
            if !ids.insert(&case.id) {
                bail!("duplicate RoomEQ QA registry id '{}'", case.id);
            }
            if case.claims.is_empty() {
                bail!("quality case '{}' has no claims", case.id);
            }
            let expect = case.expect;
            if !expect.improvement_min_pct.is_finite()
                || expect.improvement_min_pct <= 0.0
                || !expect.max_post_score.is_finite()
                || expect.max_post_score <= 0.0
                || !expect.max_boost_db.is_finite()
                || expect.max_boost_db <= 0.0
            {
                bail!("quality case '{}' has an invalid expect block", case.id);
            }
            if expect.allow_safe_revert != (expect.gate_purpose == QaGatePurpose::Safety) {
                bail!(
                    "quality case '{}' must allow safe reversion exactly when gate_purpose is safety",
                    case.id
                );
            }
            if matches!(case.kind, QualityCaseKind::CrossModeConvergence)
                && expect.gate_purpose != QaGatePurpose::Functional
            {
                bail!(
                    "cross-mode quality case '{}' must use a functional gate",
                    case.id
                );
            }
            if matches!(case.kind, QualityCaseKind::OptionEffect) && case.options.is_empty() {
                bail!("quality option-effect case '{}' has no options", case.id);
            }
            if !matches!(case.kind, QualityCaseKind::OptionEffect) && !case.options.is_empty() {
                bail!("non-option quality case '{}' declares options", case.id);
            }
            let has_schroeder_split = case
                .options
                .iter()
                .any(|option| option == "schroeder_split");
            let has_multi_measurement = case.options.iter().any(|option| {
                matches!(
                    option.as_str(),
                    "multi_measurement_minimax"
                        | "multi_measurement_variance_low"
                        | "multi_measurement_variance"
                        | "spatial_robustness"
                        | "gd_adaptive_allpass"
                )
            });
            if has_schroeder_split && has_multi_measurement {
                bail!(
                    "quality option-effect case '{}' combines schroeder_split with multi-measurement optimization",
                    case.id
                );
            }
            if case.config_path.is_some() != case.override_dir.is_some() {
                bail!(
                    "quality case '{}' must specify config_path and override_dir together",
                    case.id
                );
            }
            if (case.preserve_system || case.strict_cross_mode)
                && !matches!(case.kind, QualityCaseKind::CrossModeConvergence)
            {
                bail!(
                    "quality case '{}' enables cross-mode-only controls for a non-cross-mode kind",
                    case.id
                );
            }
            for claim in &case.claims {
                let active = match claim.as_str() {
                    "workflow" => matches!(case.kind, QualityCaseKind::Workflow),
                    "generic_modes" => matches!(case.kind, QualityCaseKind::Generic),
                    "cross_mode" => {
                        matches!(case.kind, QualityCaseKind::CrossModeConvergence)
                    }
                    "functional_artifact" => {
                        matches!(case.kind, QualityCaseKind::CrossModeConvergence)
                            && case.strict_cross_mode
                    }
                    "option_effect" => matches!(case.kind, QualityCaseKind::OptionEffect),
                    option => {
                        matches!(case.kind, QualityCaseKind::OptionEffect)
                            && case.options.iter().any(|configured| configured == option)
                    }
                };
                if !active {
                    bail!(
                        "quality case '{}' claim '{}' is not activated by its kind/options",
                        case.id,
                        claim
                    );
                }
            }
        }
        for case in &self.decision_cases {
            if !ids.insert(&case.id) {
                bail!("duplicate RoomEQ QA registry id '{}'", case.id);
            }
            if case.claims.is_empty() {
                bail!("decision case '{}' has no claims", case.id);
            }
            let expect = case.expect;
            if !expect.improvement_min_pct.is_finite()
                || expect.improvement_min_pct <= 0.0
                || !expect.max_post_score.is_finite()
                || expect.max_post_score <= 0.0
                || !expect.max_boost_db.is_finite()
                || expect.max_boost_db <= 0.0
            {
                bail!("decision case '{}' has an invalid expect block", case.id);
            }
            if expect.allow_safe_revert != (expect.gate_purpose == QaGatePurpose::Safety) {
                bail!(
                    "decision case '{}' must allow safe reversion exactly when gate_purpose is safety",
                    case.id
                );
            }
            let allowed = case.kind.allowed_claims();
            for claim in &case.claims {
                if !allowed.contains(&claim.as_str()) {
                    bail!(
                        "decision case '{}' claim '{}' is not exercised by its {:?} test",
                        case.id,
                        claim,
                        case.kind
                    );
                }
            }
            match case.kind {
                DecisionCaseKind::Nsga2Decision
                | DecisionCaseKind::Nsga3Decision
                | DecisionCaseKind::ParetoFront => {
                    if case.population < 4 || case.maxeval < case.population {
                        bail!(
                            "decision case '{}' needs population >= 4 and maxeval >= population",
                            case.id
                        );
                    }
                }
                DecisionCaseKind::ContinuousExpected
                | DecisionCaseKind::ContinuousCvar
                | DecisionCaseKind::ContinuousWorstCase => {
                    if case.outer_points < 4 {
                        bail!(
                            "decision case '{}' needs at least 4 quadrature points",
                            case.id
                        );
                    }
                    if case.seats < 1 || case.subs < 1 {
                        bail!(
                            "decision case '{}' needs at least 1 seat and 1 sub",
                            case.id
                        );
                    }
                }
                DecisionCaseKind::PhasePermutation | DecisionCaseKind::ModalPhase => {
                    if case.seats < 2 || case.subs < 2 {
                        bail!(
                            "decision case '{}' needs at least 2 seats and 2 subs",
                            case.id
                        );
                    }
                }
                DecisionCaseKind::MeasuredSupport | DecisionCaseKind::InvalidFront => {}
            }
            if case.kind == DecisionCaseKind::ContinuousCvar {
                match case.cvar_alpha {
                    Some(alpha) if alpha.is_finite() && alpha > 0.0 && alpha <= 1.0 => {}
                    _ => bail!("decision case '{}' needs a cvar_alpha in (0, 1]", case.id),
                }
            }
            if case.kind == DecisionCaseKind::ContinuousWorstCase
                && (case.timeout_ms == 0 || case.inner_maxiter == 0)
            {
                bail!(
                    "decision case '{}' needs a timeout_ms and inner_maxiter budget",
                    case.id
                );
            }
        }
        let expected_workflow_kinds = [
            PublicWorkflowKind::Ctc,
            PublicWorkflowKind::Dba,
            PublicWorkflowKind::SupportingSource,
            PublicWorkflowKind::Multiway,
        ];
        if self.public_workflow_cases.len() != expected_workflow_kinds.len() {
            bail!(
                "RoomEQ QA registry needs exactly {} public workflow contract cases",
                expected_workflow_kinds.len()
            );
        }
        let mut workflow_kinds = HashSet::new();
        for case in &self.public_workflow_cases {
            if !ids.insert(&case.id) {
                bail!("duplicate RoomEQ QA registry id '{}'", case.id);
            }
            if !workflow_kinds.insert(case.kind) {
                bail!("duplicate public workflow contract kind '{:?}'", case.kind);
            }
            if case.id.trim().is_empty()
                || case.fixture_id.trim().is_empty()
                || case.refusal_fixture_id.trim().is_empty()
                || case.refusal_trigger.trim().is_empty()
            {
                bail!("public workflow case '{}' has an empty identity", case.id);
            }
            if case.evidence_class != WorkflowEvidenceClass::SyntheticAnalytic {
                bail!(
                    "public workflow case '{}' uses an unsupported evidence class",
                    case.id
                );
            }
            if !valid_sha256(&case.input_sha256) || !valid_sha256(&case.refusal_input_sha256) {
                bail!(
                    "public workflow case '{}' has an invalid fixture SHA-256",
                    case.id
                );
            }
            if !case.sample_rate_hz.is_finite() || case.sample_rate_hz <= 0.0 {
                bail!(
                    "public workflow case '{}' has an invalid sample rate",
                    case.id
                );
            }
            if case.expected_positive_artifact.trim().is_empty()
                || case.expected_refusal.trim().is_empty()
                || case.expected_positive_artifact == case.expected_refusal
            {
                bail!(
                    "public workflow case '{}' needs distinct positive and refusal outcomes",
                    case.id
                );
            }
            let controls = &case.controls;
            let optimizer_valid = controls.optimizer.as_ref().is_some_and(|optimizer| {
                !optimizer.algorithm.trim().is_empty()
                    && optimizer.max_iter > 0
                    && optimizer.population >= 4
                    && optimizer.num_filters > 0
                    && optimizer.min_freq_hz.is_finite()
                    && optimizer.max_freq_hz.is_finite()
                    && optimizer.min_freq_hz > 0.0
                    && optimizer.max_freq_hz > optimizer.min_freq_hz
                    && optimizer.min_gain_db.is_finite()
                    && optimizer.max_gain_db.is_finite()
                    && optimizer.max_gain_db > optimizer.min_gain_db
            });
            let shape_matches = match case.kind {
                PublicWorkflowKind::Ctc => {
                    optimizer_valid
                        && controls
                            .ctc
                            .as_ref()
                            .is_some_and(|ctc| ctc.fir_taps >= 16 && ctc.minimax_iterations > 0)
                        && controls.dba.is_none()
                        && controls.supporting_source.is_none()
                        && controls.multiway.is_none()
                }
                PublicWorkflowKind::Dba => {
                    optimizer_valid
                        && controls.ctc.is_none()
                        && controls
                            .dba
                            .as_ref()
                            .is_some_and(|dba| dba.frequency_samples >= 16)
                        && controls.supporting_source.is_none()
                        && controls.multiway.is_none()
                }
                PublicWorkflowKind::SupportingSource => {
                    controls.optimizer.is_none()
                        && controls.ctc.is_none()
                        && controls.dba.is_none()
                        && controls.multiway.is_none()
                        && controls.supporting_source.as_ref().is_some_and(|support| {
                            support.delay_ms.is_finite()
                                && support.delay_ms >= 0.0
                                && support.fir_taps >= 16
                        })
                }
                PublicWorkflowKind::Multiway => {
                    optimizer_valid
                        && controls.ctc.is_none()
                        && controls.dba.is_none()
                        && controls.supporting_source.is_none()
                        && controls.multiway.as_ref().is_some_and(|multiway| {
                            !multiway.crossover_type.trim().is_empty()
                                && multiway.crossover_frequency_hz.is_finite()
                                && controls.optimizer.as_ref().is_some_and(|optimizer| {
                                    multiway.crossover_frequency_hz > optimizer.min_freq_hz
                                        && multiway.crossover_frequency_hz < optimizer.max_freq_hz
                                })
                        })
                }
            };
            if !shape_matches {
                bail!(
                    "public workflow case '{}' has invalid controls for {:?}",
                    case.id,
                    case.kind
                );
            }
            if matches!(case.kind, PublicWorkflowKind::SupportingSource) != case.seed.is_none() {
                bail!(
                    "public workflow case '{}' must declare a seed only when its optimizer consumes one",
                    case.id
                );
            }
        }
        if expected_workflow_kinds
            .iter()
            .any(|kind| !workflow_kinds.contains(kind))
        {
            bail!(
                "public workflow contracts must cover CTC, DBA, supporting-source, and multiway exactly once"
            );
        }
        let workflow_ids = self
            .public_workflow_cases
            .iter()
            .map(|case| case.id.as_str())
            .collect::<HashSet<_>>();
        let Some(workflow_suite) = self.suite_for_runner("public_workflows") else {
            bail!("RoomEQ QA registry is missing the public_workflows runner");
        };
        let suite_ids = workflow_suite
            .cases
            .iter()
            .map(String::as_str)
            .collect::<HashSet<_>>();
        if workflow_suite.cases.len() != workflow_ids.len() || suite_ids != workflow_ids {
            bail!("public_workflows suite must reference every public workflow case exactly once");
        }
        if workflow_suite.tier != QaTier::Pr {
            bail!("public workflow contracts must run in the PR tier");
        }
        // Reject empty or filtered-away decision matrices: every release tier
        // must select at least one decision case.
        for tier in [QaTier::Pr, QaTier::Nightly] {
            if self.decision_cases_for(tier).next().is_none() {
                bail!("RoomEQ QA registry selects no decision cases for tier '{tier:?}'");
            }
        }
        let mut runners = HashSet::new();
        for suite in &self.suites {
            if !ids.insert(&suite.id) {
                bail!("duplicate RoomEQ QA registry id '{}'", suite.id);
            }
            if suite.claims.is_empty() {
                bail!("RoomEQ QA registry suite '{}' has no claims", suite.id);
            }
            if !runners.insert(&suite.runner) {
                bail!("duplicate RoomEQ QA registry runner '{}'", suite.runner);
            }
        }
        Ok(())
    }

    pub fn families_for(&self, tier: QaTier) -> impl Iterator<Item = &ScenarioFamily> {
        self.families
            .iter()
            .filter(move |entry| tier.includes(entry.tier))
    }

    pub fn home_cinema_for(&self, tier: QaTier) -> impl Iterator<Item = &HomeCinemaSpec> {
        self.home_cinema
            .iter()
            .filter(move |entry| tier.includes(entry.tier))
    }

    pub fn suite_for_runner(&self, runner: &str) -> Option<&SuiteSpec> {
        self.suites.iter().find(|entry| entry.runner == runner)
    }

    pub fn quality_cases_for(&self, tier: QaTier) -> impl Iterator<Item = &QualityCaseSpec> {
        self.quality_cases
            .iter()
            .filter(move |entry| tier.includes(entry.tier))
    }

    pub fn decision_cases_for(&self, tier: QaTier) -> impl Iterator<Item = &DecisionCaseSpec> {
        self.decision_cases
            .iter()
            .filter(move |entry| tier.includes(entry.tier))
    }
}
