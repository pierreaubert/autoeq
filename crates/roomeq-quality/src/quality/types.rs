
use super::helpers::NO_FIR_PRE_RINGING_FLOOR_DB;
use super::quality_regression_policy::QualityRegressionPolicy;
use autoeq_core::Curve;
#[doc(inline)]
pub use roomeq_model::{AcousticQualityScorecard, CoherentTimingEvidence, TemporalQualityEvidence};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TemporalChannelEvidence {
    pub pre_ringing_audible_db: Option<f64>,
    pub main_time_ms: Option<f64>,
    pub fir_taps: Option<usize>,
}

pub fn derive_temporal_quality_evidence(
    channels: &[TemporalChannelEvidence],
    pre: &[Curve],
    post: &[Curve],
    sample_rate: f64,
) -> TemporalQualityEvidence {
    let channel_has_fir = |channel: &TemporalChannelEvidence| {
        channel.pre_ringing_audible_db.is_some()
            || channel.main_time_ms.is_some()
            || channel.fir_taps.is_some()
    };
    let has_fir = channels.iter().any(channel_has_fir);
    let pre_ringing_audible_db = channels
        .iter()
        .filter_map(|channel| channel.pre_ringing_audible_db)
        .reduce(f64::max)
        .or_else(|| (!has_fir).then_some(NO_FIR_PRE_RINGING_FLOOR_DB));
    let latency_ms = channels
        .iter()
        .map(|channel| {
            let explicit = channel.main_time_ms.unwrap_or(0.0);
            let linear_phase = channel
                .fir_taps
                .map(|taps| taps.saturating_sub(1) as f64 * 500.0 / sample_rate)
                .unwrap_or(0.0);
            explicit.max(linear_phase)
        })
        .fold(0.0_f64, f64::max);
    let max_boost_db = pre
        .iter()
        .zip(post)
        .flat_map(|(pre, post)| post.spl.iter().zip(&pre.spl))
        .map(|(post, pre)| post - pre)
        .fold(0.0_f64, f64::max);
    let phase_evidence_available = !pre.is_empty()
        && pre.len() == post.len()
        && pre.iter().zip(post).all(|(before, after)| {
            before.phase.as_ref().is_some_and(|phase| {
                after.phase.as_ref().is_some_and(|other| {
                    phase.len() == before.freq.len() && other.len() == after.freq.len()
                })
            })
        });
    // IIR-only channels do not need FIR measurements merely because another
    // channel uses FIR. Every channel with FIR evidence still needs both facts.
    let temporal_evidence_available = channels.iter().all(|channel| {
        !channel_has_fir(channel)
            || (channel.pre_ringing_audible_db.is_some() && channel.main_time_ms.is_some())
    });
    TemporalQualityEvidence {
        pre_ringing_audible_db,
        latency_ms: Some(latency_ms),
        available_headroom_db: Some(-max_boost_db.max(0.0)),
        phase_evidence_available,
        temporal_evidence_available,
        // Curve-only boundary: no config provenance, so replay assesses this.
        coherent_timing: CoherentTimingEvidence::Unassessed,
        // Alignment split lands at conversion, where the compile stage is visible.
        alignment_delay_ms: None,
        total_latency_ms: None,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QualityGateReport {
    pub passed: bool,
    pub enforced: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub violations: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub advisories: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum QualityBaselinePartition {
    Training,
    HeldOut,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QualityBaselineMetrics {
    pub partition: QualityBaselinePartition,
    pub post_weighted_rms_median_db: f64,
    pub post_p95_abs_residual_db: f64,
    pub improvement_median_db: f64,
    pub max_boost_db: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub induced_group_delay_rms_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bass_modal_roughness_db_per_octave2: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QualityBaselineComparison {
    pub partition: QualityBaselinePartition,
    pub weighted_rms_delta_db: f64,
    pub p95_delta_db: f64,
    pub improvement_delta_db: f64,
    pub max_boost_delta_db: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_delay_delta_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bass_modal_roughness_delta_db_per_octave2: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub violations: Vec<String>,
}

pub fn compare_quality_to_baseline(
    scorecard: &AcousticQualityScorecard,
    baseline: &QualityBaselineMetrics,
    policy: QualityRegressionPolicy,
) -> Result<QualityBaselineComparison, String> {
    let current = match baseline.partition {
        QualityBaselinePartition::Training => &scorecard.training,
        QualityBaselinePartition::HeldOut => scorecard
            .held_out
            .as_ref()
            .ok_or_else(|| "held-out baseline requires held-out candidate metrics".to_string())?,
    };
    let weighted_rms_delta_db =
        current.post_weighted_rms_median_db - baseline.post_weighted_rms_median_db;
    let p95_delta_db = current.post_p95_abs_residual_db - baseline.post_p95_abs_residual_db;
    let improvement_delta_db = current.improvement_median_db - baseline.improvement_median_db;
    let max_boost_delta_db = scorecard.max_boost_db - baseline.max_boost_db;
    let group_delay_delta_ms = scorecard
        .induced_group_delay_rms_ms
        .zip(baseline.induced_group_delay_rms_ms)
        .map(|(current, baseline)| current - baseline);
    let bass_modal_roughness_delta_db_per_octave2 = current
        .bass_post_modal_roughness_db_per_octave2
        .zip(baseline.bass_modal_roughness_db_per_octave2)
        .map(|(current, baseline)| current - baseline);
    let mut violations = Vec::new();
    if weighted_rms_delta_db > policy.max_weighted_rms_regression_db {
        violations.push("baseline_weighted_rms_regressed".to_string());
    }
    if p95_delta_db > policy.max_p95_regression_db {
        violations.push("baseline_p95_residual_regressed".to_string());
    }
    if improvement_delta_db < -policy.max_improvement_loss_db {
        violations.push("baseline_improvement_margin_regressed".to_string());
    }
    if group_delay_delta_ms.is_some_and(|delta| delta > policy.max_group_delay_regression_ms) {
        violations.push("baseline_group_delay_regressed".to_string());
    }
    if bass_modal_roughness_delta_db_per_octave2.is_some_and(|delta| {
        delta > policy.max_modal_roughness_regression_db_per_octave2
            && delta
                > baseline
                    .bass_modal_roughness_db_per_octave2
                    .unwrap_or(0.0)
                    .abs()
                    * policy.max_modal_roughness_regression_fraction
    }) {
        violations.push("baseline_bass_modal_roughness_regressed".to_string());
    }
    Ok(QualityBaselineComparison {
        partition: baseline.partition,
        weighted_rms_delta_db,
        p95_delta_db,
        improvement_delta_db,
        max_boost_delta_db,
        group_delay_delta_ms,
        bass_modal_roughness_delta_db_per_octave2,
        violations,
    })
}

/// Assessed support for one scorecard: which bands were requested and
/// which were actually measured, plus the K2 eligibility references the
/// assessment rests on.
///
/// Optimization, correction and evaluation bands are distinct inputs: the
/// optimizer may request one band, the active correction may cover a
/// narrower one, and scoring always observes the fixed evaluation band.
/// Anything requested but unmeasured is listed in `unassessed_bands_hz`
/// and must never contribute a zero residual or a passing score.
/// `evidence_refs` carries caller-supplied K2 operation-eligibility
/// reference ids (computed by `roomeq-analysis`); an empty list means the
/// assessment ran without eligibility evidence, not that support was good.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AssessedScorecardSupport {
    /// Band the optimizer was asked to improve, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimization_band_hz: Option<[f64; 2]>,
    /// Band the active correction covers, when a policy was selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correction_band_hz: Option<[f64; 2]>,
    /// Fixed observation band the scorecard was evaluated over.
    pub evaluated_band_hz: [f64; 2],
    /// Common measured band, when independently assessed inputs overlap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurement_overlap_hz: Option<[f64; 2]>,
    /// Requested evaluation sub-bands with no measured support.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unassessed_bands_hz: Vec<[f64; 2]>,
    /// K2 eligibility reference ids backing the assessment.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence_refs: Vec<String>,
}

/// Describe which evaluation sub-bands a scorecard actually assessed.
/// Bands are kept as caller-supplied inputs: this function reports
/// support, it never invents eligibility or fills unmeasured bands.
pub fn describe_assessed_support(
    scorecard: &AcousticQualityScorecard,
    optimization_band_hz: Option<[f64; 2]>,
    correction_band_hz: Option<[f64; 2]>,
    evidence_refs: &[String],
) -> AssessedScorecardSupport {
    let evaluated = scorecard.evaluated_band_hz;
    let mut unassessed_bands_hz = Vec::new();
    if let Some(overlap) = scorecard.measurement_overlap_hz {
        if overlap[0] > evaluated[0] {
            unassessed_bands_hz.push([evaluated[0], overlap[0]]);
        }
        if overlap[1] < evaluated[1] {
            unassessed_bands_hz.push([overlap[1], evaluated[1]]);
        }
    }
    AssessedScorecardSupport {
        optimization_band_hz,
        correction_band_hz: correction_band_hz.or(scorecard.correction_band_hz),
        evaluated_band_hz: evaluated,
        measurement_overlap_hz: scorecard.measurement_overlap_hz,
        unassessed_bands_hz,
        evidence_refs: evidence_refs.to_vec(),
    }
}

#[derive(Clone, Copy)]
pub(super) struct Sample {
    pub(super) frequency: f64,
    pub(super) pre: f64,
    pub(super) post: f64,
    pub(super) target: f64,
}
