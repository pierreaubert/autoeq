
use super::super::*;
use super::correction_safety_gate_context::rebuild;
use super::failed::refresh_responses;
use super::helpers::strength_search_level;
use super::scale::scale_correction;

pub(super) struct PreparedCandidate {
    pub(super) result: RoomOptimizationResult,
    pub(super) electrical:
        Vec<roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak>,
    pub(super) physical: std::collections::BTreeMap<String, super::physical_drive::Requirement>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct DiagnosticGraphHashes {
    pub(super) serialized_projection_sha256: String,
    pub(super) playback_projection_sha256: String,
}

pub(super) struct CorrectionSafetyGateContext<'a> {
    pub(super) config: &'a RoomConfig,
    pub(super) sample_rate: f64,
    pub(super) smoothing_n: usize,
    pub(super) evaluation_band: (f64, f64),
    pub(super) sidecar_dir: &'a Path,
    pub(super) processing_mode: ProcessingMode,
    pub(super) group_delay_budget_ms: Option<f64>,
}

pub(super) struct TrialEvaluationContext<'a> {
    pub(super) configured_comparison: &'a seat_replay::ConfiguredComparison<'a>,
    pub(super) original: &'a RoomOptimizationResult,
    pub(super) captures: &'a [seat_replay::Capture],
    pub(super) held_out: &'a HashMap<String, Vec<Curve>>,
    pub(super) config: &'a RoomConfig,
    pub(super) fs: f64,
    pub(super) dir: &'a Path,
    pub(super) store: &'a dyn crate::artifacts::ArtifactStore,
    pub(super) diagnostic_trial: Option<super::super::types::FinalizationDiagnosticTrial>,
    pub(super) joint_trials: &'a [super::joint_drive::JointTrial],
    pub(super) allow_role_refinement: bool,
    pub(super) has_post_eq_alternative: bool,
    pub(super) baseline_replay_cache: seat_replay::BaselineReplayCache,
}

pub(super) type TrialParameters = ((f64, f64, &'static str, f64, Option<usize>), bool);

pub(super) struct EvaluatedTrial {
    pub(super) candidate: Option<RoomOptimizationResult>,
    pub(super) attempt: Result<f64>,
    pub(super) check: StageCheck,
    pub(super) stop_after_trial: bool,
}

pub(super) fn trial_search_level(parameters: TrialParameters) -> (usize, usize) {
    let ((main, sub, _, _, joint), omit) = parameters;
    (
        usize::from(joint.is_some() || omit),
        strength_search_level(main).max(strength_search_level(sub)),
    )
}

pub(super) enum MarginBoundary {
    Maximum,
    ExclusiveMinimum,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Candidate rebuild keeps policy, validation curves and artifact IO explicit"
)]
pub(super) fn prepare_candidate(
    original: &RoomOptimizationResult,
    strengths: (f64, f64),
    sub_roles: &std::collections::BTreeSet<String>,
    config: &RoomConfig,
    validation: &HashMap<String, Vec<Curve>>,
    fs: f64,
    dir: &Path,
    store: &dyn crate::artifacts::ArtifactStore,
) -> Result<PreparedCandidate> {
    let mut result = original.clone();
    if strengths.0 < 1.0 || strengths.1 < 1.0 {
        scale_correction(
            &mut result,
            strengths,
            sub_roles,
            fs,
            dir,
            &config.optimizer.processing_mode,
            store,
        )?;
    }
    crate::topology::recalibrate_post_dsp_levels(&mut result, config, fs, dir)?;
    rebuild(&mut result, config, validation, fs, dir)?;
    super::sub_output_limiter::install(&mut result, config, fs)?;
    refresh_responses(&mut result, fs, dir)?;
    let electrical = crate::electrical_headroom::assess_final_graph(
        &result.to_dsp_chain_output(),
        fs,
        dir,
        &config.optimizer.finalization,
    )?;
    let physical = super::physical_drive::requirements(&result, config, fs, dir)?;
    Ok(PreparedCandidate {
        result,
        electrical,
        physical,
    })
}
