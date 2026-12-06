use super::is::is_subwoofer_channel;
use super::is::qa_primary_score_pair;
use super::helpers::scenario_description;
use super::solver::Solver;
use super::test_case::TestCase;
use crate::roomeq_qa::registry::{QaGatePurpose, QaTier, ScenarioExpect, load_registry};
use autoeq_optim::loss::calculate_standard_deviation_in_range;
use autoeq_optim::loss::phase_aware::{compute_group_delay, unwrap_phase_degrees};
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::{ChannelDspChain, ProcessingMode, RoomConfig};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProcessingMethod {
    Iir,
    Fir,
    Mixed,
    MixedPhase,
}

impl ProcessingMethod {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        match name {
            "iir" => Some(Self::Iir),
            "fir" => Some(Self::Fir),
            "mixed" => Some(Self::Mixed),
            "mixed_phase" => Some(Self::MixedPhase),
            _ => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            ProcessingMethod::Iir => "iir",
            ProcessingMethod::Fir => "fir",
            ProcessingMethod::Mixed => "mixed",
            ProcessingMethod::MixedPhase => "mixed_phase",
        }
    }

    pub(super) fn mode(&self) -> ProcessingMode {
        match self {
            ProcessingMethod::Iir => ProcessingMode::LowLatency,
            ProcessingMethod::Fir => ProcessingMode::PhaseLinear,
            ProcessingMethod::Mixed => ProcessingMode::Hybrid,
            ProcessingMethod::MixedPhase => ProcessingMode::MixedPhase,
        }
    }

    pub(super) fn config_file(&self) -> &'static str {
        match self {
            ProcessingMethod::Iir => "optimiser-iir.json",
            ProcessingMethod::Fir => "optimiser-fir.json",
            ProcessingMethod::Mixed => "optimiser-mixed.json",
            ProcessingMethod::MixedPhase => "optimiser-mixed-phase.json",
        }
    }
}

pub(super) fn build_test_matrix_for_tier(
    tier: QaTier,
    iir_only: bool,
    solver_filter: Option<&str>,
    mode_filter: Option<&str>,
) -> Vec<TestCase> {
    let registry = load_registry().expect("RoomEQ QA registry must be valid");
    let mut test_cases = Vec::new();
    for family in registry.families_for(tier) {
        if solver_filter.is_some_and(|filter| filter != "both" && family.solver != filter) {
            continue;
        }
        let solver = match family.solver.as_str() {
            "fem" => Solver::Fem,
            "fast-hybrid" => Solver::FastHybrid,
            other => panic!("unsupported registry solver '{other}' for {}", family.id),
        };
        for mode_name in &family.modes {
            let method = ProcessingMethod::from_name(mode_name)
                .unwrap_or_else(|| panic!("unsupported registry mode '{mode_name}'"));
            if iir_only && method != ProcessingMethod::Iir {
                continue;
            }
            if mode_filter.is_some_and(|filter| filter != "all" && method.name() != filter) {
                continue;
            }
            let mut expect = family.expect;
            if family.safety_modes.iter().any(|mode| mode == mode_name) {
                expect.allow_safe_revert = true;
                expect.gate_purpose = QaGatePurpose::Safety;
            }
            test_cases.push(TestCase {
                registry_id: format!("{}/{}", family.id, mode_name),
                scenario: family.scenario.clone(),
                description: scenario_description(&family.scenario),
                solver,
                method,
                case_name: None,
                override_file: None,
                home_cinema_expectations: None,
                claims: family.claims.clone(),
                expect,
            });
        }
    }
    test_cases
}

/// Build the bounded smoke matrix used by `--quick`.
///
/// This deliberately covers only the two fast, deterministic FEM/IIR paths:
/// conventional stereo and multi-sub optimization.  It is an execution and
/// safety smoke test, not a substitute for the registry-backed quality gates
/// exercised by the PR/nightly/weekly matrices.
pub(super) fn build_quick_test_matrix(
    tier: QaTier,
    solver_filter: Option<&str>,
    mode_filter: Option<&str>,
) -> Vec<TestCase> {
    const QUICK_SCENARIOS: [&str; 2] = ["small_stereo_2_0", "small_stereo_2_2_mso"];

    build_test_matrix_for_tier(
        tier,
        true,
        solver_filter.or(Some("fem")),
        mode_filter.or(Some("iir")),
    )
    .into_iter()
    .filter(|test_case| QUICK_SCENARIOS.contains(&test_case.scenario.as_str()))
    .map(|mut test_case| {
        // A 200-evaluation run establishes that the bounded optimizer can
        // produce a safe correction; percentage quality targets belong to
        // the adequately-budgeted registry matrices.
        test_case.expect.improvement_min_pct = 0.01;
        test_case.expect.max_post_score = 20.0;
        test_case.expect.allow_safe_revert = true;
        test_case.expect.gate_purpose = QaGatePurpose::Safety;
        test_case
    })
    .collect()
}

fn channel_has_plugin_type(chain: Option<&ChannelDspChain>, plugin_type: &str) -> bool {
    chain.is_some_and(|chain| {
        chain
            .plugins
            .iter()
            .chain(
                chain
                    .drivers
                    .iter()
                    .flatten()
                    .flat_map(|driver| driver.plugins.iter()),
            )
            .any(|plugin| plugin.plugin_type == plugin_type)
    })
}

fn correction_stage_was_reverted(
    result: &RoomOptimizationResult,
    channel: &str,
    stage: &str,
) -> bool {
    let expected = format!("{}:{}", channel, stage);
    result
        .metadata
        .correction_acceptance
        .as_ref()
        .is_some_and(|report| {
            report
                .reverted_stages
                .iter()
                .any(|value| value == &expected)
        })
}

/// Whether hybrid best-part selection recorded the given standalone part.
///
/// Part selection replaces the whole result with the winning standalone
/// graph, so its stage outcome is the delivered graph's own record of
/// why the split Hybrid stages are absent.
fn hybrid_part_selected(stage_outcomes: &[roomeq_model::StageOutcome], selected: &str) -> bool {
    stage_outcomes
        .iter()
        .filter(|stage| stage.stage == "hybrid_best_part_selection")
        .any(|stage| stage.advisories.iter().any(|value| value == selected))
}

fn required_stage_missing(
    improved: bool,
    has_stage: bool,
    stage_reverted: bool,
    allow_safe_revert: bool,
) -> bool {
    improved && !has_stage && !(stage_reverted && allow_safe_revert)
}

/// Validate the optimization result beyond just "post < pre".
/// Returns a list of failure reasons (empty = all checks passed).
pub(super) fn validate_result(
    result: &RoomOptimizationResult,
    expect: ScenarioExpect,
    method: ProcessingMethod,
    config: &RoomConfig,
) -> Vec<String> {
    let mut failures = Vec::new();

    // X.1 systems include an LFE/sub channel whose target and passband differ
    // from mains. Apply the room-size improvement threshold to the main speaker
    // bed, then keep separate per-channel checks below for regressions.
    let (pre, post) = qa_primary_score_pair(result, config);

    // Check 1: post must not regress. Exact flatness identity is useful only
    // for MSO when the canonical per-sub chain contains a material alignment
    // realization (gain, delay, polarity, or MSO/all-pass EQ).
    if post >= pre {
        failures.push(format!(
            "no improvement: post {:.4} >= pre {:.4}",
            post, pre
        ));
        return failures; // remaining checks meaningless if no improvement at all
    }
    // Check 2: minimum improvement threshold
    let improvement_pct = (1.0 - post / pre) * 100.0;
    let min_improvement = expect.improvement_min_pct;
    if improvement_pct < min_improvement {
        failures.push(format!(
            "insufficient improvement: {:.1}% < {:.1}% registry minimum",
            improvement_pct, min_improvement
        ));
    }

    // Check 3: absolute score ceiling
    let max_post = expect.max_post_score;
    if post > max_post {
        failures.push(format!(
            "post_score {:.4} exceeds registry maximum {:.1}",
            post, max_post
        ));
    }

    // Check 4: per-channel regression (strictly worse, not equal)
    for (name, ch_result) in &result.channel_results {
        if is_subwoofer_channel(config, name) {
            continue;
        }
        if ch_result.post_score > ch_result.pre_score {
            failures.push(format!(
                "channel '{}' regressed: {:.4} -> {:.4}",
                name, ch_result.pre_score, ch_result.post_score
            ));
        }
    }

    // Check 5: output sanity — filters must exist and be valid
    // Only require filters when the channel actually improved (pre > post).
    // When pre == post, the optimizer found no beneficial EQ (e.g., cardioid sub),
    // so missing filters is expected, not an error.
    for (name, ch_result) in &result.channel_results {
        let improved = ch_result.post_score < ch_result.pre_score;
        let chain = result.channels.get(name);
        let has_biquads = !ch_result.biquads.is_empty() || channel_has_plugin_type(chain, "eq");
        let has_fir = ch_result.fir_coeffs.as_ref().is_some_and(|c| !c.is_empty())
            || channel_has_plugin_type(chain, "convolution");
        let peq_reverted = correction_stage_was_reverted(result, name, "peq");
        let fir_reverted = correction_stage_was_reverted(result, name, "fir");
        // Hybrid best-part selection may legitimately replace the split
        // Hybrid graph with the better standalone IIR graph. That recorded
        // selection waives the retained-FIR requirement: the delivered
        // graph is the standalone IIR part by recorded choice, not a
        // silently lost FIR stage. A selected FIR part must still retain
        // its FIR stage below.
        let fir_stage_owed = !hybrid_part_selected(&result.metadata.stage_outcomes, "selected=iir");

        match method {
            ProcessingMethod::Iir => {
                if improved && !has_biquads && !peq_reverted {
                    failures.push(format!(
                        "channel '{}': IIR mode but no biquad filters",
                        name
                    ));
                }
            }
            ProcessingMethod::Fir => {
                if required_stage_missing(
                    improved,
                    has_fir,
                    fir_reverted,
                    expect.accepts_safe_revert(),
                ) {
                    failures.push(format!(
                        "channel '{}': FIR mode but no retained FIR stage",
                        name
                    ));
                }
            }
            ProcessingMethod::Mixed => {
                if required_stage_missing(
                    improved,
                    has_biquads,
                    peq_reverted,
                    expect.accepts_safe_revert(),
                ) {
                    failures.push(format!(
                        "channel '{}': Mixed mode but no retained IIR stage",
                        name
                    ));
                }
                if fir_stage_owed
                    && required_stage_missing(
                        improved,
                        has_fir,
                        fir_reverted,
                        expect.accepts_safe_revert(),
                    )
                {
                    failures.push(format!(
                        "channel '{}': Mixed mode but no retained FIR stage",
                        name
                    ));
                }
            }
            ProcessingMethod::MixedPhase => {
                // MixedPhase should always have IIR biquads; FIR is optional
                // (only generated when phase data is available)
                if improved && !has_biquads && !peq_reverted {
                    failures.push(format!(
                        "channel '{}': MixedPhase mode but no biquad filters",
                        name
                    ));
                }
            }
        }

        // Validate biquad filter parameters
        for (i, bq) in ch_result.biquads.iter().enumerate() {
            if bq.freq < 10.0 || bq.freq > 24000.0 {
                failures.push(format!(
                    "channel '{}' filter {}: frequency {:.1} Hz out of range [10, 24000]",
                    name, i, bq.freq
                ));
            }
            if bq.db_gain.abs() < 0.05 {
                failures.push(format!(
                    "channel '{}' filter {}: near-zero gain {:.3} dB (useless filter)",
                    name, i, bq.db_gain
                ));
            }
            if bq.db_gain > expect.max_boost_db {
                failures.push(format!(
                    "channel '{}' filter {}: boost {:.3} dB exceeds registry maximum {:.3} dB",
                    name, i, bq.db_gain, expect.max_boost_db
                ));
            }
        }

        // Check 6: Group delay reasonableness (FIR/Mixed modes with phase data)
        if matches!(method, ProcessingMethod::Fir | ProcessingMethod::Mixed)
            && let Some(ref phase) = ch_result.final_curve.phase
        {
            // Unwrap phase to avoid discontinuities that cause GD spikes
            let unwrapped = unwrap_phase_degrees(phase);
            // compute_group_delay returns values in ms
            let gd = compute_group_delay(&ch_result.final_curve.freq, &unwrapped);
            // Use passband mean (not global) for accurate std dev
            let mut gd_sum = 0.0;
            let mut gd_count = 0usize;
            for j in 0..ch_result.final_curve.freq.len() {
                if ch_result.final_curve.freq[j] >= 20.0 && ch_result.final_curve.freq[j] <= 500.0 {
                    gd_sum += gd[j];
                    gd_count += 1;
                }
            }
            if gd_count == 0 {
                continue;
            }
            let gd_mean = gd_sum / gd_count as f64;
            let deviation = &gd - gd_mean;
            let gd_std = calculate_standard_deviation_in_range(
                &ch_result.final_curve.freq,
                &deviation,
                20.0,
                500.0,
            );
            // GD std dev should be reasonable. Subwoofers and height channels
            // have steeper phase rolloff so allow a wider threshold.
            let name_lower = name.to_lowercase();
            let is_sub_or_height = name_lower.contains("lfe")
                || name_lower.starts_with("sub")
                || name_lower.starts_with("tf")
                || name_lower.starts_with("tr");
            let gd_limit = if is_sub_or_height { 120.0 } else { 70.0 };
            if gd_std > gd_limit {
                failures.push(format!(
                    "channel '{}': group delay std dev {:.1}ms > {:.0}ms",
                    name, gd_std, gd_limit
                ));
            }
        }

        // Check 7: FIR taps length matches configured taps
        if matches!(method, ProcessingMethod::Fir | ProcessingMethod::Mixed)
            && let Some(ref fir_coeffs) = ch_result.fir_coeffs
            && let Some(ref fir_config) = config.optimizer.fir
            && !fir_coeffs.is_empty()
            && fir_coeffs.len() != fir_config.taps
        {
            failures.push(format!(
                "channel '{}': FIR coeffs length {} != configured taps {}",
                name,
                fir_coeffs.len(),
                fir_config.taps
            ));
        }
    }

    failures
}

#[cfg(test)]
mod tests {
    use super::{
        ProcessingMethod, build_quick_test_matrix, build_test_matrix_for_tier,
        hybrid_part_selected, required_stage_missing,
    };
    use crate::roomeq_qa::registry::QaTier;

    #[test]
    fn quick_matrix_is_bounded_and_uses_smoke_expectations() {
        let cases = build_quick_test_matrix(QaTier::Weekly, None, None);
        let scenarios = cases
            .iter()
            .map(|case| case.scenario.as_str())
            .collect::<Vec<_>>();

        assert_eq!(scenarios, ["small_stereo_2_0", "small_stereo_2_2_mso"]);
        assert!(cases.iter().all(|case| {
            case.method == ProcessingMethod::Iir
                && case.solver.name() == "fem"
                && case.expect.improvement_min_pct == 0.01
                && case.expect.max_post_score == 20.0
                && case.expect.allow_safe_revert
                && case.expect.accepts_safe_revert()
        }));
    }

    #[test]
    fn declared_family_safety_mode_preserves_other_quality_modes() {
        let cases = build_test_matrix_for_tier(QaTier::Weekly, false, None, None);
        let fir = cases
            .iter()
            .find(|case| {
                case.scenario == "medium_surround_5_1" && case.method == ProcessingMethod::Fir
            })
            .unwrap();
        let iir = cases
            .iter()
            .find(|case| {
                case.scenario == "medium_surround_5_1" && case.method == ProcessingMethod::Iir
            })
            .unwrap();
        assert!(fir.expect.accepts_safe_revert());
        assert!(!iir.expect.accepts_safe_revert());
        assert_eq!(
            iir.expect.gate_purpose,
            crate::roomeq_qa::registry::QaGatePurpose::Quality
        );
    }

    #[test]
    fn hybrid_part_selection_reads_only_the_selection_stage() {
        // Regression: medium_stereo_2_0 mixed delivered the standalone IIR
        // part (selected=iir) and QA reported a silently missing FIR stage.
        let mut outcomes: Vec<roomeq_model::StageOutcome> = Vec::new();
        assert!(!hybrid_part_selected(&outcomes, "selected=iir"));
        outcomes.push(roomeq_model::StageOutcome {
            checks: Vec::new(),
            stage: "hybrid_best_part_selection".into(),
            status: roomeq_model::StageStatus::Applied,
            advisories: vec!["selected=iir".into()],
        });
        assert!(hybrid_part_selected(&outcomes, "selected=iir"));
        assert!(!hybrid_part_selected(&outcomes, "selected=fir"));
        assert!(!hybrid_part_selected(&outcomes, "selected=hybrid"));
    }

    #[test]
    fn required_mode_stage_cannot_silently_revert() {
        assert!(!required_stage_missing(true, true, false, false));
        assert!(!required_stage_missing(false, false, false, false));
        assert!(required_stage_missing(true, false, false, false));
        assert!(required_stage_missing(true, false, true, false));
        assert!(!required_stage_missing(true, false, true, true));
    }
}
