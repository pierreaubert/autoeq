//! Paired, absolute-reference decisions from independently measured field takes.

use autoeq_core::{AUDITORY_FREQUENCY_MEASURE_VERSION, erb_rate_weighted_rms};
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

/// Version of this protocol and its decision semantics.
pub const FIELD_DECISION_VERSION: &str = "field-decision-v1";

/// Predeclared seat and its allowable residual regression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldSeatPolicyV1 {
    pub seat_id: String,
    pub held_out: bool,
    pub protected: bool,
    pub max_regression_db: f64,
}

/// Frozen comparison inputs and acceptance limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldProtocolV1 {
    pub version: String,
    pub rig_id: String,
    pub source_id: String,
    pub calibration_id: String,
    pub level_reference_id: String,
    pub baseline_graph_id: String,
    pub candidate_graph_id: String,
    /// Declares that the candidate was frozen before held-out data was viewed.
    pub candidate_frozen_before_held_out: bool,
    /// Strictly increasing common grid; no interpolation or gap filling occurs.
    pub frequencies_hz: Vec<f64>,
    /// Absolute calibrated target SPL at each grid frequency.
    pub target_db: Vec<f64>,
    pub band_hz: [f64; 2],
    /// Seats used to fit or select this candidate before freezing.
    pub training_seat_ids: Vec<String>,
    pub seats: Vec<FieldSeatPolicyV1>,
    pub minimum_improvement_db: f64,
    /// Multiplier on the independently measured baseline-repeat RMS difference.
    pub repeat_multiplier: f64,
    /// Declared common absolute calibration uncertainty, in dB.
    pub calibration_uncertainty_db: f64,
    /// Maximum permitted observed output demand, in dBFS.
    pub max_output_dbfs: f64,
    /// Maximum RMS change in each available out-of-band region, if enforced.
    pub max_out_of_band_change_db: Option<f64>,
}

/// Source classification declared for a capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldEvidenceClass {
    IndependentMeasured,
    SyntheticOrDerived,
    Unknown,
}

/// One saved calibrated magnitude capture on an absolute level reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldTakeV1 {
    pub take_id: String,
    pub content_digest: String,
    pub evidence_class: FieldEvidenceClass,
    pub rig_id: String,
    pub source_id: String,
    pub seat_id: String,
    pub calibration_id: String,
    pub level_reference_id: String,
    pub graph_id: String,
    pub frequencies_hz: Vec<f64>,
    pub spl_db: Vec<f64>,
}

/// Available paired takes and an independently captured baseline repeat.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldSeatInputV1 {
    pub seat_id: String,
    pub baseline: Option<FieldTakeV1>,
    pub candidate: Option<FieldTakeV1>,
    pub baseline_repeat: Option<FieldTakeV1>,
}

/// Measured change for one band outside the decision band.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldBandChangeV1 {
    pub band_hz: [f64; 2],
    /// ERB-weighted RMS of candidate minus baseline SPL, in dB.
    pub change_rms_db: f64,
}

/// Per-seat absolute-reference diagnostics, retained even if promotion fails.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldSeatResultV1 {
    pub seat_id: String,
    pub baseline_residual_db: Option<f64>,
    pub candidate_residual_db: Option<f64>,
    /// Baseline residual minus candidate residual; negative means regression.
    pub improvement_db: Option<f64>,
    pub baseline_repeat_difference_db: Option<f64>,
    pub required_improvement_db: Option<f64>,
    pub candidate_worst_abs_residual_db: Option<f64>,
    pub candidate_worst_frequency_hz: Option<f64>,
    pub out_of_band: Vec<FieldBandChangeV1>,
    pub reasons: Vec<String>,
}

/// Final field-evidence decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldDecisionV1 {
    Accept,
    RetainBaseline,
    InsufficientEvidence,
}

/// Reproducible decision and partial seat diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldDecisionReportV1 {
    pub version: String,
    pub auditory_frequency_measure: String,
    pub decision: FieldDecisionV1,
    pub seats: Vec<FieldSeatResultV1>,
    pub worst_protected_seat: Option<String>,
    /// Minimum protected-seat improvement; a negative value is a regression.
    pub worst_protected_improvement_db: Option<f64>,
    pub reasons: Vec<String>,
}

fn valid_grid(freq: &[f64]) -> bool {
    freq.len() >= 2
        && freq.iter().all(|x| x.is_finite() && *x > 0.0)
        && freq.windows(2).all(|x| x[0] < x[1])
}

fn rms(freq: &[f64], values: &[f64], band: [f64; 2]) -> Option<f64> {
    let selected: Vec<_> = freq
        .iter()
        .zip(values)
        .filter(|(f, _)| **f >= band[0] && **f <= band[1])
        .collect();
    if selected.len() < 2 {
        return None;
    }
    let fs = Array1::from_iter(selected.iter().map(|(f, _)| **f));
    let vals: Vec<f64> = selected.iter().map(|(_, v)| **v).collect();
    erb_rate_weighted_rms(&fs, &vals)
}

impl FieldProtocolV1 {
    fn has_supported_target_band(&self) -> bool {
        valid_grid(&self.frequencies_hz)
            && self.target_db.len() == self.frequencies_hz.len()
            && self.target_db.iter().all(|x| x.is_finite())
            && self.band_hz[0] >= self.frequencies_hz[0]
            && self.band_hz[1] <= self.frequencies_hz[self.frequencies_hz.len() - 1]
            && self.band_hz[0] < self.band_hz[1]
            && rms(&self.frequencies_hz, &self.target_db, self.band_hz).is_some()
    }

    /// Check the decision protocol before the operator collects candidate sweeps.
    ///
    /// # Errors
    ///
    /// Returns the first invalid identity, frequency band, limit, or seat assignment.
    pub fn validate(&self) -> Result<(), String> {
        if self.version != FIELD_DECISION_VERSION {
            return Err(format!(
                "unsupported field protocol version {:?}",
                self.version
            ));
        }
        for (name, id) in [
            ("rig", &self.rig_id),
            ("source", &self.source_id),
            ("calibration", &self.calibration_id),
            ("level reference", &self.level_reference_id),
            ("baseline graph", &self.baseline_graph_id),
            ("candidate graph", &self.candidate_graph_id),
        ] {
            if id.trim().is_empty() {
                return Err(format!("missing {name} identity in field protocol"));
            }
        }
        if self.baseline_graph_id == self.candidate_graph_id
            || !self.candidate_frozen_before_held_out
        {
            return Err("the candidate must be distinct from the baseline and frozen before examining held-out data".into());
        }
        if !self.has_supported_target_band() {
            return Err("the field protocol requires a finite target on an increasing grid with at least two supported decision-band frequencies".into());
        }
        for (name, value) in [
            ("minimum improvement", self.minimum_improvement_db),
            ("repeat multiplier", self.repeat_multiplier),
            ("calibration uncertainty", self.calibration_uncertainty_db),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!(
                    "field protocol {name} must be finite and nonnegative"
                ));
            }
        }
        if !self.max_output_dbfs.is_finite() {
            return Err("field protocol maximum output must be finite".into());
        }
        if let Some(limit) = self.max_out_of_band_change_db {
            if !limit.is_finite() || limit < 0.0 {
                return Err("the out-of-band change limit must be finite and nonnegative".into());
            }
            let low = self
                .frequencies_hz
                .partition_point(|f| *f < self.band_hz[0]);
            let high = self.frequencies_hz.len()
                - self
                    .frequencies_hz
                    .partition_point(|f| *f <= self.band_hz[1]);
            if low + high == 0 || low == 1 || high == 1 {
                return Err("the out-of-band limit requires two frequencies in each declared outside region".into());
            }
        }
        if self.training_seat_ids.is_empty()
            || self.training_seat_ids.iter().any(|s| s.trim().is_empty())
        {
            return Err("field protocol requires named training seats".into());
        }
        let mut seats = HashSet::new();
        for seat in &self.seats {
            if seat.seat_id.trim().is_empty() || !seats.insert(&seat.seat_id) {
                return Err(format!(
                    "missing or duplicate field seat {:?}",
                    seat.seat_id
                ));
            }
            if seat.held_out && self.training_seat_ids.contains(&seat.seat_id) {
                return Err(format!(
                    "held-out seat {:?} was used for training",
                    seat.seat_id
                ));
            }
            if !seat.max_regression_db.is_finite() || seat.max_regression_db < 0.0 {
                return Err(format!(
                    "invalid regression allowance for seat {:?}",
                    seat.seat_id
                ));
            }
        }
        if !self.seats.iter().any(|s| s.held_out) || !self.seats.iter().any(|s| s.protected) {
            return Err("field protocol requires a held-out seat and a protected seat".into());
        }
        Ok(())
    }
}

fn take_reason(take: &FieldTakeV1, p: &FieldProtocolV1, seat: &str, graph: &str) -> Option<String> {
    if take.take_id.trim().is_empty() || take.content_digest.trim().is_empty() {
        return Some("capture identity or digest is missing".into());
    }
    if take.evidence_class != FieldEvidenceClass::IndependentMeasured {
        return Some("capture is not independently measured".into());
    }
    if take.rig_id != p.rig_id
        || take.source_id != p.source_id
        || take.seat_id != seat
        || take.calibration_id != p.calibration_id
        || take.level_reference_id != p.level_reference_id
        || take.graph_id != graph
    {
        return Some(
            "capture identity, calibration, reference, or graph differs from protocol".into(),
        );
    }
    if take.frequencies_hz != p.frequencies_hz
        || take.spl_db.len() != p.frequencies_hz.len()
        || take.spl_db.iter().any(|x| !x.is_finite())
    {
        return Some("capture grid or values differ from protocol".into());
    }
    None
}

fn valid_take<'a>(
    take: Option<&'a FieldTakeV1>,
    p: &FieldProtocolV1,
    seat: &str,
    graph: &str,
    result: &mut FieldSeatResultV1,
) -> Option<&'a FieldTakeV1> {
    match take {
        None => {
            result.reasons.push("required take missing".into());
            None
        }
        Some(take) => match take_reason(take, p, seat, graph) {
            Some(reason) => {
                result.reasons.push(reason);
                None
            }
            None => Some(take),
        },
    }
}

/// Evaluate frozen paired takes without independently recentering their levels.
///
/// Provenance is operator-declared; callers must verify digests and graph
/// bindings against saved artifacts. Missing or mismatched evidence cannot pass.
/// The repeat contribution is the measured ERB RMS difference times the
/// declared multiplier. It is a provisional engineering bound, not a
/// statistical confidence interval. Twice the declared calibration uncertainty
/// is added conservatively before requiring a strictly greater improvement.
pub fn evaluate_field_decision(
    p: &FieldProtocolV1,
    inputs: &[FieldSeatInputV1],
    observed_output_dbfs: Option<f64>,
) -> FieldDecisionReportV1 {
    let mut reasons = Vec::new();
    let mut failures = Vec::new();
    if let Err(reason) = p.validate() {
        reasons.push(reason);
    }
    let band_valid = reasons.is_empty() || p.has_supported_target_band();
    let mut by_seat = BTreeMap::new();
    for input in inputs {
        if by_seat.insert(input.seat_id.as_str(), input).is_some()
            || !p.seats.iter().any(|policy| policy.seat_id == input.seat_id)
        {
            reasons.push("duplicate or undeclared seat input".to_string());
        }
    }
    let mut ids = HashSet::new();
    let mut digests = HashSet::new();
    for take in inputs
        .iter()
        .flat_map(|i| [&i.baseline, &i.candidate, &i.baseline_repeat])
        .flatten()
    {
        if !ids.insert(&take.take_id) || !digests.insert(&take.content_digest) {
            reasons.push("duplicate take identity or content digest".to_string());
        }
    }
    let mut seats = Vec::new();
    let mut failed = false;
    let mut worst: Option<(String, f64)> = None;
    for policy in &p.seats {
        let mut result = FieldSeatResultV1 {
            seat_id: policy.seat_id.clone(),
            baseline_residual_db: None,
            candidate_residual_db: None,
            improvement_db: None,
            baseline_repeat_difference_db: None,
            required_improvement_db: None,
            candidate_worst_abs_residual_db: None,
            candidate_worst_frequency_hz: None,
            out_of_band: Vec::new(),
            reasons: Vec::new(),
        };
        let input = by_seat.get(policy.seat_id.as_str());
        // Use explicit bindings so each arm can produce diagnostics independently.
        let baseline = input.and_then(|i| i.baseline.as_ref());
        let candidate = input.and_then(|i| i.candidate.as_ref());
        let repeat = input.and_then(|i| i.baseline_repeat.as_ref());
        let baseline = valid_take(
            baseline,
            p,
            &policy.seat_id,
            &p.baseline_graph_id,
            &mut result,
        );
        let candidate = valid_take(
            candidate,
            p,
            &policy.seat_id,
            &p.candidate_graph_id,
            &mut result,
        );
        let repeat = valid_take(
            repeat,
            p,
            &policy.seat_id,
            &p.baseline_graph_id,
            &mut result,
        );
        if band_valid {
            let residual = |take: &FieldTakeV1| -> Vec<f64> {
                take.spl_db
                    .iter()
                    .zip(&p.target_db)
                    .map(|(a, b)| a - b)
                    .collect()
            };
            if let Some(take) = baseline {
                result.baseline_residual_db = rms(&p.frequencies_hz, &residual(take), p.band_hz);
            }
            if let Some(take) = candidate {
                let errors = residual(take);
                result.candidate_residual_db = rms(&p.frequencies_hz, &errors, p.band_hz);
                if let Some((i, error)) = errors
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| {
                        p.frequencies_hz[*i] >= p.band_hz[0] && p.frequencies_hz[*i] <= p.band_hz[1]
                    })
                    .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                {
                    result.candidate_worst_abs_residual_db = Some(error.abs());
                    result.candidate_worst_frequency_hz = Some(p.frequencies_hz[i]);
                }
            }
            if let (Some(base), Some(cand)) = (baseline, candidate) {
                let diff: Vec<_> = cand
                    .spl_db
                    .iter()
                    .zip(&base.spl_db)
                    .map(|(a, b)| a - b)
                    .collect();
                for (low, high) in [
                    (p.frequencies_hz[0], p.band_hz[0]),
                    (p.band_hz[1], *p.frequencies_hz.last().unwrap()),
                ] {
                    // Exclude the boundary bin shared with the decision band.
                    let idx: Vec<_> = p
                        .frequencies_hz
                        .iter()
                        .enumerate()
                        .filter(|(_, f)| {
                            **f >= low && **f <= high && (**f < p.band_hz[0] || **f > p.band_hz[1])
                        })
                        .map(|(i, _)| i)
                        .collect();
                    if idx.len() >= 2 {
                        let fs = Array1::from_iter(idx.iter().map(|&i| p.frequencies_hz[i]));
                        let vals: Vec<_> = idx.iter().map(|&i| diff[i]).collect();
                        if let Some(value) = erb_rate_weighted_rms(&fs, &vals) {
                            result.out_of_band.push(FieldBandChangeV1 {
                                band_hz: [fs[0], fs[fs.len() - 1]],
                                change_rms_db: value,
                            });
                        }
                    }
                }
            }
            if let (Some(base), Some(repeat)) = (baseline, repeat) {
                let diff: Vec<_> = base
                    .spl_db
                    .iter()
                    .zip(&repeat.spl_db)
                    .map(|(a, b)| a - b)
                    .collect();
                result.baseline_repeat_difference_db = rms(&p.frequencies_hz, &diff, p.band_hz);
            }
        }
        if result.baseline_residual_db.is_none_or(|v| !v.is_finite())
            || result.candidate_residual_db.is_none_or(|v| !v.is_finite())
            || result
                .baseline_repeat_difference_db
                .is_none_or(|v| !v.is_finite())
        {
            result
                .reasons
                .push("physical residual or repeat difference is unavailable".into());
        }
        if let (Some(b), Some(c)) = (result.baseline_residual_db, result.candidate_residual_db) {
            let improvement = b - c;
            result.improvement_db = Some(improvement);
            if policy.protected {
                if worst.as_ref().is_none_or(|(_, v)| improvement < *v) {
                    worst = Some((policy.seat_id.clone(), improvement));
                }
                if improvement < -policy.max_regression_db {
                    failed = true;
                    failures.push(format!(
                        "protected seat {} exceeds its regression allowance",
                        policy.seat_id
                    ));
                }
            }
            if policy.held_out
                && let Some(repeat) = result.baseline_repeat_difference_db
            {
                let threshold = p.minimum_improvement_db
                    + p.repeat_multiplier * repeat
                    + 2.0 * p.calibration_uncertainty_db;
                if !threshold.is_finite() || !improvement.is_finite() {
                    result
                        .reasons
                        .push("decision threshold is not finite".into());
                } else {
                    result.required_improvement_db = Some(threshold);
                }
                if improvement <= threshold {
                    failed = true;
                    failures.push(format!(
                        "held-out seat {} does not clear its improvement threshold",
                        policy.seat_id
                    ));
                }
            }
        }
        if let Some(limit) = p.max_out_of_band_change_db {
            let expected_regions = usize::from(p.frequencies_hz.iter().any(|f| *f < p.band_hz[0]))
                + usize::from(p.frequencies_hz.iter().any(|f| *f > p.band_hz[1]));
            if expected_regions == 0 || result.out_of_band.len() != expected_regions {
                result
                    .reasons
                    .push("out-of-band limit lacks supported bins".into());
            } else if result
                .out_of_band
                .iter()
                .any(|band| band.change_rms_db > limit)
            {
                failed = true;
                failures.push(format!(
                    "seat {} exceeds its out-of-band limit",
                    policy.seat_id
                ));
            }
        }
        if !result.reasons.is_empty() {
            reasons.push(format!("seat {} lacks eligible evidence", policy.seat_id));
        }
        seats.push(result);
    }
    match observed_output_dbfs {
        Some(value) if value.is_finite() => {
            if value > p.max_output_dbfs {
                failed = true;
                failures.push("measured output demand exceeds its limit".into());
            }
        }
        _ => reasons.push("measured output demand is missing or non-finite".into()),
    }
    let decision = if !reasons.is_empty() {
        FieldDecisionV1::InsufficientEvidence
    } else if failed {
        FieldDecisionV1::RetainBaseline
    } else {
        FieldDecisionV1::Accept
    };
    reasons.extend(failures);
    FieldDecisionReportV1 {
        version: FIELD_DECISION_VERSION.into(),
        auditory_frequency_measure: AUDITORY_FREQUENCY_MEASURE_VERSION.into(),
        decision,
        seats,
        worst_protected_seat: worst.as_ref().map(|v| v.0.clone()),
        worst_protected_improvement_db: worst.map(|v| v.1),
        reasons,
    }
}

/// Preset arm a retake must capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldRetakeRoleV1 {
    Baseline,
    Candidate,
    BaselineRepeat,
}

/// One seat/arm that needs another take, with the deciding reason.
///
/// This is the single owner of the "which protected seat needs another
/// take" decision; report clients present the returned seat, arm and
/// reason without re-deriving them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldRetakeNeedV1 {
    pub seat_id: String,
    pub role: FieldRetakeRoleV1,
    pub reason: String,
}

/// Decide which takes a second operator should collect next.
///
/// Missing or ineligible takes are requested by arm with the validation
/// reason. A held-out seat whose improvement does not clear its
/// repeatability-based requirement, without being a clear regression,
/// requests another baseline repeat to tighten the bound. When retention
/// is driven by the worst protected seat's regression, that seat's
/// candidate sweep is requested again to confirm the regression before
/// the preset is changed. Seats with conclusive evidence need nothing.
pub fn field_retake_needs(
    p: &FieldProtocolV1,
    inputs: &[FieldSeatInputV1],
    report: &FieldDecisionReportV1,
) -> Vec<FieldRetakeNeedV1> {
    let mut needs = Vec::new();
    let mut seen = HashSet::new();
    let mut push = |seat_id: &str, role: FieldRetakeRoleV1, reason: String| {
        if seen.insert((seat_id.to_owned(), role)) {
            needs.push(FieldRetakeNeedV1 {
                seat_id: seat_id.to_owned(),
                role,
                reason,
            });
        }
    };
    for policy in &p.seats {
        let seat = policy.seat_id.as_str();
        let input = inputs.iter().find(|input| input.seat_id == seat);
        let arms = [
            (
                FieldRetakeRoleV1::Baseline,
                input.and_then(|i| i.baseline.as_ref()),
                p.baseline_graph_id.as_str(),
                "baseline",
            ),
            (
                FieldRetakeRoleV1::Candidate,
                input.and_then(|i| i.candidate.as_ref()),
                p.candidate_graph_id.as_str(),
                "candidate",
            ),
            (
                FieldRetakeRoleV1::BaselineRepeat,
                input.and_then(|i| i.baseline_repeat.as_ref()),
                p.baseline_graph_id.as_str(),
                "baseline repeat",
            ),
        ];
        let mut complete = true;
        for (role, take, graph, label) in arms {
            let reason = match take {
                None => Some(format!("{label} take missing")),
                Some(take) => take_reason(take, p, seat, graph)
                    .map(|reason| format!("{label} take unusable: {reason}")),
            };
            if let Some(reason) = reason {
                complete = false;
                push(seat, role, reason);
            }
        }
        if !complete {
            continue;
        }
        let Some(result) = report.seats.iter().find(|result| result.seat_id == seat) else {
            continue;
        };
        let (Some(improvement), Some(required)) =
            (result.improvement_db, result.required_improvement_db)
        else {
            continue;
        };
        if policy.held_out && improvement <= required && improvement >= -policy.max_regression_db {
            push(
                seat,
                FieldRetakeRoleV1::BaselineRepeat,
                format!(
                    "improvement {improvement:+.3} dB does not clear the required \
                     {required:+.3} dB; another baseline repeat would tighten \
                     the repeatability bound"
                ),
            );
        }
    }
    if report.decision == FieldDecisionV1::RetainBaseline
        && let Some(worst_seat) = &report.worst_protected_seat
        && let Some(policy) = p.seats.iter().find(|policy| &policy.seat_id == worst_seat)
        && let Some(improvement) = report.worst_protected_improvement_db
        && improvement < -policy.max_regression_db
    {
        push(
            worst_seat,
            FieldRetakeRoleV1::Candidate,
            format!(
                "worst protected seat regressed {improvement:+.3} dB beyond its \
                 {:.3} dB allowance; repeat the candidate sweep to confirm the \
                 regression before changing the preset",
                policy.max_regression_db
            ),
        );
    }
    needs
}
