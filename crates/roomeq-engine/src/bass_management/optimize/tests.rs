
use crate::bass_management::types::{per_sub_crossover_keys, per_sub_crossover_plans};

use super::apply::apply_common_sub_correction;
use super::apply::apply_per_sub_splice_selection;
use super::consts::constrained_route_loss;
use super::joint::joint_group_frequency_bounds;
use super::helpers::baseline_bass_management_source_reports;
use super::helpers::cancellation_penalty_excess;
use super::helpers::candidate_restores_hard_safety;
use super::helpers::crossover_underfill_metrics;
use super::helpers::low_pass_driver_inputs;
use super::helpers::measured_source_route_trim_db;
use super::helpers::should_accept_route_candidate;
use super::optimize_bass_management_joint_solution;
use super::optimize_bass_management_joint_solution_controlled;
use super::optimize_home_cinema_group_crossovers;
use super::optimize_home_cinema_joint_group_crossovers;
use super::types::GroupCrossoverSolution;
use super::types::revert_group_crossover_if_no_improvement;

use super::super::types::{BassManagementJointGroupInput, GroupCrossoverPlan, SubDriverInfo};
use super::*;
use crate::home_cinema::BassManagementSubOutputReport;
use ndarray::Array1;
use roomeq_model::{
    BassManagementConfig, CrossoverConfig, OptimizerConfig, ProcessingMode, RoomConfig,
    SubwooferCrossoverRef, SubwooferStrategy, SubwooferSystemConfig, SystemConfig, SystemModel,
};
use std::collections::{BTreeMap, HashMap};

#[test]
fn common_correction_does_not_divide_extrapolated_acoustic_tails() {
    let measured = crate::Curve {
        freq: ndarray::array![20.0, 100.0, 199.0, 200.0],
        spl: ndarray::array![80.0, 80.0, 30.0, 20.0],
        phase: Some(ndarray::Array1::zeros(4)),
        ..Default::default()
    };
    let mut corrected = measured.clone();
    corrected.spl[2] += 2.0;
    corrected.spl[3] += 3.0;
    let driver_sum = crate::Curve {
        freq: ndarray::array![20.0, 200.0, 1000.0, 16000.0],
        spl: ndarray::array![80.0, 20.0, -100.0, -240.0],
        phase: Some(ndarray::Array1::zeros(4)),
        ..Default::default()
    };
    let result = super::apply_common_sub_correction(&driver_sum, &measured, &corrected).unwrap();
    assert!((result.spl[2] + 97.0).abs() < 1e-9);
    assert!((result.spl[3] + 237.0).abs() < 1e-9);
}

#[test]
fn constrained_route_loss_plateaus_beyond_correctable_dip_depth() {
    let evidence = roomeq_model::CrossoverCancellationEvidence {
        source_channel: "L".into(),
        baseline_db: None,
        baseline_worst_frequency_hz: None,
        final_db: 0.0,
        final_worst_frequency_hz: 80.0,
        comparison_band_hz: [40.0, 160.0],
        limit_db: 3.0,
        improvement_db: None,
        accepted: true,
        reason: String::new(),
    };
    let priced = |underfill: f64| constrained_route_loss(0.0, underfill, &evidence);
    assert_eq!(priced(25.0), priced(20.0));
    assert_eq!(priced(25.0), priced(6.0));
    assert!(priced(6.0) > priced(2.0));
    assert_eq!(priced(0.5), 0.0);
}

#[test]
fn actuation_regularization_prices_anchor_deviations_and_wrapped_delays() {
    // Sane routing: trim on its measured anchor, sub-cycle delay.
    let sane = super::route_actuation_regularization_db(4.2, 4.2, 1.0, 2.0, 72.0, 6.0);
    assert!((sane - 0.0).abs() < 1e-9, "sane routing overpriced: {sane}");
    // Tolerance keeps crossover interaction free.
    let near = super::route_actuation_regularization_db(5.0, 4.2, 1.0, 2.0, 72.0, 6.0);
    assert!(
        (near - 0.0).abs() < 1e-9,
        "in-tolerance trim priced: {near}"
    );
    // Chase deviation past tolerance costs more than RMS crumbs.
    let railed = super::route_actuation_regularization_db(6.0, 4.2, 1.0, 2.0, 72.0, 6.0);
    assert!(railed > 15.0, "chase deviation underpriced: {railed}");
    // Opposite-rail cut (measured kef R: -12 dB) is punished hard.
    let cut_rail = super::route_actuation_regularization_db(-12.0, 2.0, 1.0, 2.0, 72.0, 6.0);
    assert!(cut_rail > 100.0);
    // Non-finite anchor prices nothing instead of masking.
    let unanchored = super::route_actuation_regularization_db(6.0, f64::NAN, 1.0, 2.0, 72.0, 6.0);
    assert!((unanchored - 0.0).abs() < 1e-9);
    // Degenerate delay (measured: 17.6 ms at ~72 Hz crossover) exceeds
    // one cycle (13.9 ms) and pays quadratic excess.
    let wrapped = super::route_actuation_regularization_db(1.0, 1.0, 17.6, 0.0, 72.0, 6.0);
    let cycle_ms: f64 = 1000.0 / 72.0;
    let expected = (17.6 - cycle_ms).powi(2);
    assert!((wrapped - expected).abs() < 1e-9);
    assert!(wrapped > 10.0);
    // Sub-cycle delays stay free.
    let aligned = super::route_actuation_regularization_db(1.0, 1.0, 6.0, 2.0, 72.0, 6.0);
    assert!((aligned - 0.0).abs() < 1e-9);
}

#[test]
fn pool_overrun_follows_the_calibrated_weight_and_cuts_stay_free() {
    // Trim at the pool remainder pays nothing beyond anchor pricing.
    let at_pool = super::route_actuation_regularization_db(2.0, 2.0, 1.0, 2.0, 72.0, 2.0);
    assert!(
        (at_pool - 0.0).abs() < 1e-9,
        "at-pool trim priced: {at_pool}"
    );
    // Overrun pays the calibrated quadratic (currently zero: positive
    // weights tip genelec-fir into identity while unknown needs pool
    // dominance to move, so enforcement stays off pending true-headroom
    // pools). The formula stays exact at any weight.
    let overrun = super::route_actuation_regularization_db(6.0, 6.0, 1.0, 2.0, 72.0, 0.0);
    let expected = super::POOL_OVERRUN_WEIGHT * 6.0_f64.powi(2);
    assert!((overrun - expected).abs() < 1e-9);
    assert_eq!(
        super::POOL_OVERRUN_WEIGHT,
        0.0,
        "pool enforcement recalibrated; update the calibration record"
    );
    let cut = super::route_actuation_regularization_db(-4.0, -4.0, 1.0, 2.0, 72.0, 0.0);
    assert!((cut - 0.0).abs() < 1e-9, "cut priced against pool: {cut}");
    // Non-finite pool prices nothing instead of masking.
    let nopool = super::route_actuation_regularization_db(6.0, 6.0, 1.0, 2.0, 72.0, f64::NAN);
    assert!((nopool - 0.0).abs() < 1e-9);
}

#[test]
fn route_acceptance_uses_numeric_baseline_for_every_source() {
    let evidence = |after: f64, before: f64| roomeq_model::CrossoverCancellationEvidence {
        source_channel: "L".into(),
        baseline_db: Some(before),
        baseline_worst_frequency_hz: Some(80.0),
        final_db: after,
        final_worst_frequency_hz: 80.0,
        comparison_band_hz: [40.0, 160.0],
        limit_db: 3.0,
        improvement_db: Some(before - after),
        accepted: roomeq_model::crossover_cancellation_accepted(after, Some(before), 3.0),
        reason: String::new(),
    };
    assert!(should_accept_route_candidate(
        9.0,
        10.0,
        false,
        &[evidence(4.0, 10.0)]
    ));
    assert!(!should_accept_route_candidate(
        9.0,
        10.0,
        false,
        &[evidence(10.0, 10.0)]
    ));
    assert!(!should_accept_route_candidate(
        9.0,
        10.0,
        false,
        &[evidence(4.0, 10.0), evidence(4.0, 3.5)]
    ));
    assert!(should_accept_route_candidate(
        12.0,
        10.0,
        true,
        &[evidence(1.0, 10.0)]
    ));
    assert!(candidate_restores_hard_safety(&[evidence(1.0, 10.0)]));
    assert!(!candidate_restores_hard_safety(&[evidence(4.0, 10.0)]));
    assert_eq!(cancellation_penalty_excess(&evidence(4.0, 10.0)), 0.0);
    assert!(
        constrained_route_loss(1.0, 4.0, &evidence(4.0, 10.0))
            < constrained_route_loss(1.0, 10.0, &evidence(0.0, 10.0)),
        "turning bass down must not beat a useful baseline-improving residual"
    );
    assert!(cancellation_penalty_excess(&evidence(10.0, 10.0)) > 0.0);
    assert!(cancellation_penalty_excess(&evidence(4.0, 3.5)) > 0.0);
    let mut configured = evidence(4.0, 3.5);
    configured.baseline_db = None;
    assert!((cancellation_penalty_excess(&configured) - 1.0).abs() < 1e-12);
    configured.limit_db = 5.0;
    assert_eq!(cancellation_penalty_excess(&configured), 0.0);
    configured.final_db = f64::NAN;
    assert!(cancellation_penalty_excess(&configured).is_infinite());
}

#[test]
fn target_underfill_penalizes_optimization_without_becoming_phase_rejection() {
    assert_eq!(crossover_underfill_metrics(2.0, 7.0), (2.0, 7.0));
    assert_eq!(crossover_underfill_metrics(5.0, 1.0), (5.0, 5.0));
}

#[test]
fn joint_group_bounds_preserve_configured_crossover_range() {
    let config = RoomConfig {
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            subwoofers: Some(SubwooferSystemConfig {
                config: SubwooferStrategy::Single,
                crossover: Some("bass_xover".to_string().into()),
                routing: Default::default(),
                outputs: Vec::new(),
            }),
            bass_management: Some(BassManagementConfig::default()),
            ..SystemConfig::default()
        }),
        crossovers: Some(HashMap::from([(
            "bass_xover".to_string(),
            CrossoverConfig {
                crossover_type: "LR24".to_string(),
                frequency: None,
                frequencies: None,
                frequency_range: Some((60.0, 120.0)),
            },
        )])),
        ..RoomConfig::default()
    };

    assert_eq!(
        joint_group_frequency_bounds(&config, "surround", 43.0),
        (60.0, 120.0)
    );
}

fn flat_curve_with_phase() -> crate::Curve {
    let freq = Array1::logspace(10.0, f64::log10(20.0), f64::log10(20_000.0), 96);
    let spl = Array1::from_elem(freq.len(), 80.0);
    let phase = Some(Array1::from_elem(freq.len(), 0.0));
    crate::Curve {
        freq,
        spl,
        phase,
        ..Default::default()
    }
}

fn flat_curve_without_phase() -> crate::Curve {
    let mut c = flat_curve_with_phase();
    c.phase = None;
    c
}

fn curve_with_grid_offset() -> crate::Curve {
    let mut c = flat_curve_with_phase();
    if !c.freq.is_empty() {
        c.freq[0] += 1.0;
    }
    c
}

fn tiny_optimizer() -> OptimizerConfig {
    OptimizerConfig {
        processing_mode: ProcessingMode::LowLatency,
        max_iter: 20,
        population: 6,
        seed: Some(1),
        ..Default::default()
    }
}

fn base_room_config(optimizer: OptimizerConfig) -> RoomConfig {
    RoomConfig {
        version: "1.0.0".to_string(),
        system: None,
        speakers: HashMap::new(),
        crossovers: None,
        target_curve: None,
        optimizer,
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    }
}

fn fallback_crossover() -> CrossoverConfig {
    CrossoverConfig {
        crossover_type: "LR24".to_string(),
        frequency: Some(80.0),
        frequencies: None,
        frequency_range: None,
    }
}

fn make_curves(phase: bool) -> HashMap<String, crate::Curve> {
    let mut map = HashMap::new();
    for role in ["Left", "Right", "Center", "LFE"] {
        map.insert(
            role.to_string(),
            if phase {
                flat_curve_with_phase()
            } else {
                flat_curve_without_phase()
            },
        );
    }
    map
}

fn main_roles() -> Vec<String> {
    vec![
        "Left".to_string(),
        "Right".to_string(),
        "Center".to_string(),
    ]
}

#[test]
fn group_crossover_phase_available_returns_report() {
    let config = base_room_config(tiny_optimizer());
    let aligned_curves = make_curves(true);
    let aligned_pre_eq_curves = make_curves(true);
    let reports = optimize_home_cinema_group_crossovers(
        &config,
        &main_roles(),
        &aligned_curves,
        &aligned_pre_eq_curves,
        "LFE",
        &fallback_crossover(),
        48_000.0,
        None,
    )
    .unwrap();

    assert!(reports.contains_key("lcr"));
    let report = &reports["lcr"];
    assert_eq!(report.group_id, "lcr");
    assert!(report.roles.contains(&"Left".to_string()));
    assert!(report.selected_crossover_hz.is_some());
    assert!(report.advisories.iter().all(|a| {
        a == "ok"
            || a == "joint_de_optimized"
            || a == "group_optimizer_no_improvement"
            || a == "per_source_route_optimizer_deferred"
    }));
}

#[test]
fn group_crossover_auto_reports_unevaluated_lr24_fallback() {
    let config = base_room_config(tiny_optimizer());
    let aligned_curves = make_curves(true);
    let aligned_pre_eq_curves = make_curves(true);
    let mut crossover = fallback_crossover();
    crossover.crossover_type = "auto".to_string();
    let reports = optimize_home_cinema_group_crossovers(
        &config,
        &main_roles(),
        &aligned_curves,
        &aligned_pre_eq_curves,
        "LFE",
        &crossover,
        48_000.0,
        None,
    )
    .unwrap();
    let report = &reports["lcr"];
    assert_eq!(report.crossover_type, "LR24");
    assert!(
        report.advisories.iter().any(
            |advisory| advisory == "auto_crossover_type_fallback_lr24_without_phase_evaluation"
        )
    );
}

#[test]
fn group_crossover_missing_phase_returns_advisory() {
    let config = base_room_config(tiny_optimizer());
    let aligned_curves = make_curves(false);
    let aligned_pre_eq_curves = make_curves(false);
    let reports = optimize_home_cinema_group_crossovers(
        &config,
        &main_roles(),
        &aligned_curves,
        &aligned_pre_eq_curves,
        "LFE",
        &fallback_crossover(),
        48_000.0,
        None,
    )
    .unwrap();

    assert!(reports.contains_key("lcr"));
    assert!(
        reports["lcr"]
            .advisories
            .contains(&"missing_phase_group_crossover_alignment_skipped".to_string())
    );
}

#[test]
fn group_crossover_frequency_grid_mismatch_returns_advisory() {
    let config = base_room_config(tiny_optimizer());
    let mut aligned_curves = make_curves(true);
    let mut aligned_pre_eq_curves = make_curves(true);
    aligned_curves.insert("Left".to_string(), curve_with_grid_offset());
    aligned_pre_eq_curves.insert("Left".to_string(), curve_with_grid_offset());

    let reports = optimize_home_cinema_group_crossovers(
        &config,
        &main_roles(),
        &aligned_curves,
        &aligned_pre_eq_curves,
        "LFE",
        &fallback_crossover(),
        48_000.0,
        None,
    )
    .unwrap();

    assert!(reports.contains_key("lcr"));
    assert!(
        reports["lcr"]
            .advisories
            .contains(&"frequency_grid_mismatch_group_crossover_alignment_skipped".to_string())
    );
}

#[test]
fn group_crossover_ranged_frequency_optimizes_within_range() {
    let optimizer = tiny_optimizer();
    let system = SystemConfig {
        model: SystemModel::HomeCinema,
        speakers: HashMap::new(),
        subwoofers: None,
        bass_management: Some(BassManagementConfig {
            group_crossovers: HashMap::from([("lcr".to_string(), "lcr_range".to_string())]),
            ..Default::default()
        }),
        ..Default::default()
    };
    let config = RoomConfig {
        version: "1.0.0".to_string(),
        system: Some(system),
        speakers: HashMap::new(),
        crossovers: Some(HashMap::from([(
            "lcr_range".to_string(),
            CrossoverConfig {
                crossover_type: "LR24".to_string(),
                frequency: None,
                frequencies: None,
                frequency_range: Some((60.0, 100.0)),
            },
        )])),
        target_curve: None,
        optimizer,
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    };

    let aligned_curves = make_curves(true);
    let aligned_pre_eq_curves = make_curves(true);
    let reports = optimize_home_cinema_group_crossovers(
        &config,
        &main_roles(),
        &aligned_curves,
        &aligned_pre_eq_curves,
        "LFE",
        &fallback_crossover(),
        48_000.0,
        None,
    )
    .unwrap();

    let report = &reports["lcr"];
    let freq = report.selected_crossover_hz.unwrap();
    assert!(
        (60.0..=100.0).contains(&freq),
        "optimized crossover {freq} outside ranged bounds"
    );
}

fn revert_candidate() -> GroupCrossoverSolution {
    GroupCrossoverSolution {
        freq_hz: 95.0,
        main_delay_ms: 3.0,
        bass_delay_ms: 7.0,
        polarity_inverted: true,
        trim_db: 1.5,
        objective_after: Some(2.0),
    }
}

#[test]
fn group_crossover_no_improvement_reverts_to_baseline() {
    // Ties do not count as improvements: objective_after >= objective_before
    // restores the baseline plan and reports the baseline objective.
    let (solution, reverted) =
        revert_group_crossover_if_no_improvement(revert_candidate(), Some(2.0), 80.0);
    assert!(reverted);
    assert_eq!(solution.freq_hz, 80.0);
    assert_eq!(solution.main_delay_ms, 0.0);
    assert_eq!(solution.bass_delay_ms, 0.0);
    assert!(!solution.polarity_inverted);
    assert_eq!(solution.trim_db, 0.0);
    assert_eq!(solution.objective_after, Some(2.0));

    let (solution, reverted) = revert_group_crossover_if_no_improvement(
        GroupCrossoverSolution {
            objective_after: Some(3.0),
            ..revert_candidate()
        },
        Some(2.0),
        80.0,
    );
    assert!(reverted);
    assert_eq!(solution.freq_hz, 80.0);
    assert_eq!(solution.objective_after, Some(2.0));
}

#[test]
fn group_crossover_strict_improvement_keeps_solution() {
    let (solution, reverted) = revert_group_crossover_if_no_improvement(
        GroupCrossoverSolution {
            objective_after: Some(1.5),
            ..revert_candidate()
        },
        Some(2.0),
        80.0,
    );
    assert!(!reverted);
    assert_eq!(solution.freq_hz, 95.0);
    assert_eq!(solution.main_delay_ms, 3.0);
    assert_eq!(solution.bass_delay_ms, 7.0);
    assert!(solution.polarity_inverted);
    assert_eq!(solution.trim_db, 1.5);
    assert_eq!(solution.objective_after, Some(1.5));
}

#[test]
fn group_crossover_revert_preserves_option_ordering() {
    // Missing optimized objective (None) is worse than any measured
    // baseline, so the solution is kept; missing baseline reverts.
    let (_, reverted) = revert_group_crossover_if_no_improvement(
        GroupCrossoverSolution {
            objective_after: None,
            ..revert_candidate()
        },
        Some(2.0),
        80.0,
    );
    assert!(!reverted);

    let (solution, reverted) =
        revert_group_crossover_if_no_improvement(revert_candidate(), None, 80.0);
    assert!(reverted);
    assert_eq!(solution.freq_hz, 80.0);
    assert_eq!(solution.objective_after, None);
}

#[test]
fn joint_group_crossovers_happy_path_with_phase() {
    let config = base_room_config(tiny_optimizer());
    let virtual_main = flat_curve_with_phase();
    let sub_curve = flat_curve_with_phase();
    let plan = GroupCrossoverPlan {
        crossover_type: "LR24".to_string(),
        frequency_hz: 80.0,
        configured_hz: 80.0,
        frequency_range: None,
    };
    let input = BassManagementJointGroupInput {
        group_id: "lcr".to_string(),
        roles: main_roles(),
        plan,
        virtual_main,
        phase_available: true,
        advisories: vec![],
    };

    let current_reports = BTreeMap::new();
    let result = optimize_home_cinema_joint_group_crossovers(
        &config,
        &[input],
        &current_reports,
        &sub_curve,
        48_000.0,
    );

    if let Some(reports) = result {
        assert!(reports.contains_key("lcr"));
    }
}

#[test]
fn cancelled_route_search_does_not_commit_partial_controls() {
    let config = base_room_config(tiny_optimizer());
    let curves = make_curves(true);
    let mut groups = optimize_home_cinema_group_crossovers(
        &config,
        &main_roles(),
        &curves,
        &curves,
        "LFE",
        &fallback_crossover(),
        48_000.0,
        None,
    )
    .unwrap();
    let mut sources = Vec::new();
    let mut outputs = vec![BassManagementSubOutputReport {
        output_role: "LFE".into(),
        gain_db: 0.0,
        delay_ms: 0.0,
        polarity_inverted: false,
        strategy_source: "single".into(),
        headroom_contribution_db: 0.0,
        selected_low_pass_hz: None,
    }];
    let drivers = vec![SubDriverInfo {
        name: "LFE".into(),
        gain: 0.0,
        delay: 0.0,
        inverted: false,
        processing: None,
        initial_curve: curves.get("LFE").cloned(),
    }];
    let before = serde_json::to_value((&groups, &sources, &outputs)).unwrap();
    let control = autoeq_optim::optim::run_control::OptimizerRunControl::new(
        std::num::NonZeroUsize::new(100).unwrap(),
    );
    let error = optimize_bass_management_joint_solution_controlled(
        &config,
        &main_roles(),
        &curves,
        &curves,
        None,
        None,
        &mut groups,
        &mut sources,
        &mut outputs,
        Some(&drivers),
        "LFE",
        48_000.0,
        None,
        &control,
        Some(Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Stop)),
    )
    .unwrap_err();
    assert!(error.to_string().contains("cancelled"), "{error}");
    assert_eq!(control.snapshot().evaluations_completed, 1);
    assert_eq!(
        serde_json::to_value((&groups, &sources, &outputs)).unwrap(),
        before
    );
}

#[test]
fn joint_solution_happy_path_with_driver_metadata() {
    let config = base_room_config(tiny_optimizer());
    let aligned_curves = make_curves(true);
    let aligned_pre_eq_curves = make_curves(true);
    let mut group_results = optimize_home_cinema_group_crossovers(
        &config,
        &main_roles(),
        &aligned_curves,
        &aligned_pre_eq_curves,
        "LFE",
        &fallback_crossover(),
        48_000.0,
        None,
    )
    .unwrap();

    let mut sub_outputs = vec![BassManagementSubOutputReport {
        output_role: "LFE".to_string(),
        gain_db: 0.0,
        delay_ms: 0.0,
        polarity_inverted: false,
        strategy_source: "default".to_string(),
        headroom_contribution_db: 0.0,
        selected_low_pass_hz: None,
    }];
    let drivers = vec![SubDriverInfo {
        name: "LFE".to_string(),
        gain: 0.0,
        delay: 0.0,
        inverted: false,
        processing: None,
        initial_curve: Some(flat_curve_with_phase()),
    }];

    let advisories = optimize_bass_management_joint_solution(
        &config,
        &main_roles(),
        &aligned_pre_eq_curves,
        &aligned_pre_eq_curves,
        None,
        None,
        &mut group_results,
        &mut Vec::new(),
        &mut sub_outputs,
        Some(&drivers),
        "LFE",
        48_000.0,
    );

    assert!(
        !advisories
            .iter()
            .any(|a| a.starts_with("joint_route_optimizer_skipped"))
    );
    assert!(group_results.contains_key("lcr"));
}

#[test]
fn disabled_source_route_reports_cover_every_logical_main() {
    let config = base_room_config(tiny_optimizer());
    let curves = make_curves(true);
    let groups = optimize_home_cinema_group_crossovers(
        &config,
        &main_roles(),
        &curves,
        &curves,
        "LFE",
        &fallback_crossover(),
        48_000.0,
        None,
    )
    .unwrap();
    let outputs = vec![BassManagementSubOutputReport {
        output_role: "LFE".to_string(),
        gain_db: 0.0,
        delay_ms: 0.0,
        polarity_inverted: false,
        strategy_source: "single".to_string(),
        headroom_contribution_db: 0.0,
        selected_low_pass_hz: None,
    }];
    let drivers = vec![SubDriverInfo {
        name: "LFE".to_string(),
        gain: 0.0,
        delay: 0.0,
        inverted: false,
        processing: None,
        initial_curve: curves.get("LFE").cloned(),
    }];

    let reports = baseline_bass_management_source_reports(
        &main_roles(),
        &curves,
        &groups,
        &outputs,
        Some(&drivers),
        "LFE",
        48_000.0,
        "source_route_optimization_disabled",
    );

    assert_eq!(reports.len(), main_roles().len());
    for report in reports {
        assert!(!report.accepted);
        assert_eq!(report.objective_before, report.objective_after);
        assert!(report.objective_before.is_some_and(f64::is_finite));
        assert_eq!(report.advisories, ["source_route_optimization_disabled"]);
    }
}

#[test]
fn source_route_baseline_without_phase_is_explicitly_magnitude_only() {
    let config = base_room_config(tiny_optimizer());
    let curves = make_curves(false);
    let groups = optimize_home_cinema_group_crossovers(
        &config,
        &main_roles(),
        &curves,
        &curves,
        "LFE",
        &fallback_crossover(),
        48_000.0,
        None,
    )
    .unwrap();
    let outputs = vec![BassManagementSubOutputReport {
        output_role: "LFE".to_string(),
        gain_db: 0.0,
        delay_ms: 0.0,
        polarity_inverted: false,
        strategy_source: "single".to_string(),
        headroom_contribution_db: 0.0,
        selected_low_pass_hz: None,
    }];

    let reports = baseline_bass_management_source_reports(
        &main_roles(),
        &curves,
        &groups,
        &outputs,
        None,
        "LFE",
        48_000.0,
        "source_route_optimizer_skipped_missing_phase",
    );

    assert_eq!(reports.len(), main_roles().len());
    for report in reports {
        assert_eq!(report.objective_before, report.objective_after);
        assert!(report.objective_before.is_some_and(f64::is_finite));
        assert!(
            report
                .advisories
                .contains(&"source_route_baseline_magnitude_only".to_string())
        );
    }
}

#[test]
fn joint_solution_skips_on_driver_metadata_mismatch() {
    let config = base_room_config(tiny_optimizer());
    let aligned_pre_eq_curves = make_curves(true);
    let mut group_results = BTreeMap::new();
    let mut sub_outputs = vec![BassManagementSubOutputReport {
        output_role: "LFE".to_string(),
        gain_db: 0.0,
        delay_ms: 0.0,
        polarity_inverted: false,
        strategy_source: "default".to_string(),
        headroom_contribution_db: 0.0,
        selected_low_pass_hz: None,
    }];
    let drivers = vec![
        SubDriverInfo {
            name: "sub1".to_string(),
            gain: 0.0,
            delay: 0.0,
            inverted: false,
            processing: None,
            initial_curve: Some(flat_curve_with_phase()),
        },
        SubDriverInfo {
            name: "sub2".to_string(),
            gain: 0.0,
            delay: 0.0,
            inverted: false,
            processing: None,
            initial_curve: Some(flat_curve_with_phase()),
        },
    ];

    let advisories = optimize_bass_management_joint_solution(
        &config,
        &main_roles(),
        &aligned_pre_eq_curves,
        &aligned_pre_eq_curves,
        None,
        None,
        &mut group_results,
        &mut Vec::new(),
        &mut sub_outputs,
        Some(&drivers),
        "LFE",
        48_000.0,
    );

    assert!(
        advisories.contains(&"source_route_optimizer_skipped_driver_metadata_mismatch".to_string())
    );
}

#[test]
fn joint_solution_skips_when_no_phase_valid_groups() {
    let config = base_room_config(tiny_optimizer());
    let aligned_pre_eq_curves = make_curves(false);
    let mut group_results = BTreeMap::new();
    let mut sub_outputs = vec![BassManagementSubOutputReport {
        output_role: "LFE".to_string(),
        gain_db: 0.0,
        delay_ms: 0.0,
        polarity_inverted: false,
        strategy_source: "default".to_string(),
        headroom_contribution_db: 0.0,
        selected_low_pass_hz: None,
    }];
    let drivers = vec![SubDriverInfo {
        name: "LFE".to_string(),
        gain: 0.0,
        delay: 0.0,
        inverted: false,
        processing: None,
        initial_curve: Some(flat_curve_with_phase()),
    }];

    let advisories = optimize_bass_management_joint_solution(
        &config,
        &main_roles(),
        &aligned_pre_eq_curves,
        &aligned_pre_eq_curves,
        None,
        None,
        &mut group_results,
        &mut Vec::new(),
        &mut sub_outputs,
        Some(&drivers),
        "LFE",
        48_000.0,
    );

    assert!(
        advisories
            .iter()
            .any(|advisory| advisory.starts_with("source_route_optimizer_skipped_"))
    );
}

#[test]
fn per_source_route_is_invariant_to_unrelated_channel_phase() {
    let mut config = base_room_config(tiny_optimizer());
    config.crossovers = Some(HashMap::from([("bass".to_string(), fallback_crossover())]));
    config.system = Some(SystemConfig {
        bass_management: Some(BassManagementConfig {
            enabled: true,
            ..BassManagementConfig::default()
        }),
        subwoofers: Some(SubwooferSystemConfig {
            config: SubwooferStrategy::default(),
            crossover: Some("bass".to_string().into()),
            routing: Default::default(),
            outputs: Vec::new(),
        }),
        ..SystemConfig::default()
    });

    let run = |curves: HashMap<String, crate::Curve>| {
        let mut groups = optimize_home_cinema_group_crossovers(
            &config,
            &main_roles(),
            &curves,
            &curves,
            "LFE",
            &fallback_crossover(),
            48_000.0,
            None,
        )
        .unwrap();
        let mut sources = Vec::new();
        let mut outputs = vec![BassManagementSubOutputReport {
            output_role: "LFE".to_string(),
            gain_db: 0.0,
            delay_ms: 0.0,
            polarity_inverted: false,
            strategy_source: "single".to_string(),
            headroom_contribution_db: 0.0,
            selected_low_pass_hz: None,
        }];
        let drivers = vec![SubDriverInfo {
            name: "LFE".to_string(),
            gain: 0.0,
            delay: 0.0,
            inverted: false,
            processing: None,
            initial_curve: curves.get("LFE").cloned(),
        }];
        optimize_bass_management_joint_solution(
            &config,
            &main_roles(),
            &curves,
            &curves,
            None,
            None,
            &mut groups,
            &mut sources,
            &mut outputs,
            Some(&drivers),
            "LFE",
            48_000.0,
        );
        sources
    };

    let reference = run(make_curves(true));
    let mut phase_mutated = make_curves(true);
    for role in ["Right", "Center"] {
        let phase = phase_mutated.get_mut(role).unwrap().phase.as_mut().unwrap();
        for (index, value) in phase.iter_mut().enumerate() {
            *value = 0.8 * (index as f64 * 0.17).sin();
        }
    }
    let mutated = run(phase_mutated);
    let left = reference
        .iter()
        .find(|source| source.source_channel == "Left")
        .unwrap();
    let mutated_left = mutated
        .iter()
        .find(|source| source.source_channel == "Left")
        .unwrap();
    assert!((left.main_delay_ms - mutated_left.main_delay_ms).abs() < 1.0e-9);
    assert!((left.bass_route_delay_ms - mutated_left.bass_route_delay_ms).abs() < 1.0e-9);
    assert!((left.trim_db - mutated_left.trim_db).abs() < 1.0e-9);
    assert_eq!(left.polarity_inverted, mutated_left.polarity_inverted);
    for source in mutated {
        let before = source.objective_before.unwrap();
        let after = source.objective_after.unwrap();
        assert!(after <= before + (before.abs() * 0.01).max(1.0e-9));
    }
}

#[test]
fn joint_solution_preserves_existing_dba_output_settings() {
    let config = base_room_config(tiny_optimizer());
    let aligned_curves = make_curves(true);
    let aligned_pre_eq_curves = make_curves(true);
    let mut group_results = optimize_home_cinema_group_crossovers(
        &config,
        &main_roles(),
        &aligned_curves,
        &aligned_pre_eq_curves,
        "LFE",
        &fallback_crossover(),
        48_000.0,
        None,
    )
    .unwrap();

    let mut sub_outputs = vec![
        BassManagementSubOutputReport {
            output_role: "sub_front".to_string(),
            gain_db: 0.0,
            delay_ms: 0.0,
            polarity_inverted: false,
            strategy_source: "dba_front".to_string(),
            headroom_contribution_db: 0.0,
            selected_low_pass_hz: None,
        },
        BassManagementSubOutputReport {
            output_role: "sub_rear".to_string(),
            gain_db: 0.0,
            delay_ms: 0.0,
            polarity_inverted: false,
            strategy_source: "dba_rear".to_string(),
            headroom_contribution_db: 0.0,
            selected_low_pass_hz: None,
        },
    ];
    let drivers = vec![
        SubDriverInfo {
            name: "sub_front".to_string(),
            gain: 0.0,
            delay: 0.0,
            inverted: false,
            processing: None,
            initial_curve: Some(flat_curve_with_phase()),
        },
        SubDriverInfo {
            name: "sub_rear".to_string(),
            gain: 0.0,
            delay: 0.0,
            inverted: false,
            processing: None,
            initial_curve: Some(flat_curve_with_phase()),
        },
    ];

    let advisories = optimize_bass_management_joint_solution(
        &config,
        &main_roles(),
        &aligned_pre_eq_curves,
        &aligned_pre_eq_curves,
        None,
        None,
        &mut group_results,
        &mut Vec::new(),
        &mut sub_outputs,
        Some(&drivers),
        "LFE",
        48_000.0,
    );

    assert!(
        !advisories
            .iter()
            .any(|a| a.starts_with("joint_route_optimizer_skipped"))
    );
    assert!(group_results.contains_key("lcr"));
    assert!(
        sub_outputs
            .iter()
            .any(|o| o.strategy_source == "dba_front" && !o.polarity_inverted)
    );
    // The live joint optimizer does not rewrite per-output DBA settings;
    // those invariants are established by the DBA optimizer itself.
    assert!(
        sub_outputs
            .iter()
            .any(|o| o.strategy_source == "dba_rear" && !o.polarity_inverted)
    );
}

#[test]
fn measured_route_trim_includes_target_bass_lift() {
    let main = flat_curve_with_phase();
    let sub = flat_curve_with_phase();
    let mut target = flat_curve_with_phase();
    for (frequency, level) in target.freq.iter().zip(target.spl.iter_mut()) {
        *level = -10.0 * (*frequency / 20.0).log10() / 3.0;
    }

    let flat_trim = measured_source_route_trim_db(&main, &sub, None, 100.0, -12.0, 6.0);
    let tilted_trim = measured_source_route_trim_db(&main, &sub, Some(&target), 100.0, -12.0, 6.0);

    assert!(tilted_trim > flat_trim + 3.0);
}

#[test]
fn common_sub_correction_is_applied_to_driver_sum() {
    let mut driver_sum = flat_curve_with_phase();
    driver_sum.spl.fill(70.0);
    driver_sum.phase.as_mut().unwrap().fill(10.0);
    let measured = flat_curve_with_phase();
    let mut corrected = measured.clone();
    corrected.spl.mapv_inplace(|level| level + 6.0);
    corrected
        .phase
        .as_mut()
        .unwrap()
        .mapv_inplace(|phase| phase + 45.0);

    let realized = apply_common_sub_correction(&driver_sum, &measured, &corrected).unwrap();

    assert!(
        realized
            .spl
            .iter()
            .all(|level| (*level - 76.0).abs() < 1.0e-9)
    );
    assert!(
        realized
            .phase
            .as_ref()
            .unwrap()
            .iter()
            .all(|phase| (*phase - 55.0).abs() < 1.0e-9)
    );
}

fn per_sub_config(crossover: SubwooferCrossoverRef) -> RoomConfig {
    RoomConfig {
        version: "1.0.0".to_string(),
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            subwoofers: Some(SubwooferSystemConfig {
                config: SubwooferStrategy::Mso,
                crossover: Some(crossover),
                routing: Default::default(),
                outputs: Vec::new(),
            }),
            bass_management: Some(BassManagementConfig::default()),
            ..SystemConfig::default()
        }),
        speakers: HashMap::new(),
        crossovers: Some(HashMap::from([
            (
                "bass_xover1".to_string(),
                CrossoverConfig {
                    crossover_type: "LR24".to_string(),
                    frequency: None,
                    frequencies: None,
                    frequency_range: Some((40.0, 130.0)),
                },
            ),
            (
                "bass_xover2".to_string(),
                CrossoverConfig {
                    crossover_type: "LR24".to_string(),
                    frequency: None,
                    frequencies: None,
                    frequency_range: Some((60.0, 130.0)),
                },
            ),
        ])),
        target_curve: None,
        optimizer: tiny_optimizer(),
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    }
}

fn two_mains() -> Vec<String> {
    vec!["Left".to_string(), "Right".to_string()]
}

#[test]
fn per_sub_crossover_plans_resolve_positional_ranges() {
    let config = per_sub_config(SubwooferCrossoverRef::PerSub(vec![
        "bass_xover1".to_string(),
        "bass_xover2".to_string(),
    ]));
    let plans = per_sub_crossover_plans(&config).expect("per-sub plans resolve");
    assert_eq!(plans.len(), 2);
    assert_eq!(plans[0].selectable_bounds_hz(), (40.0, 130.0));
    assert_eq!(plans[1].selectable_bounds_hz(), (60.0, 130.0));
    assert!((plans[0].configured_hz - (40.0_f64 * 130.0).sqrt()).abs() < 1.0e-9);

    let shared = per_sub_config(SubwooferCrossoverRef::Shared("bass_xover1".to_string()));
    assert!(per_sub_crossover_keys(&shared).is_empty());
    assert!(per_sub_crossover_plans(&shared).is_none());

    let single = per_sub_config(SubwooferCrossoverRef::PerSub(vec![
        "bass_xover1".to_string(),
    ]));
    assert!(per_sub_crossover_keys(&single).is_empty());
    assert!(per_sub_crossover_plans(&single).is_none());

    let missing = per_sub_config(SubwooferCrossoverRef::PerSub(vec![
        "bass_xover1".to_string(),
        "no_such_key".to_string(),
    ]));
    assert_eq!(per_sub_crossover_keys(&missing).len(), 2);
    assert!(per_sub_crossover_plans(&missing).is_none());
}

#[test]
fn per_sub_joint_search_matches_matrix_and_source_polarity_without_harming_other_input() {
    let mut config = per_sub_config(SubwooferCrossoverRef::PerSub(vec![
        "bass_xover1".into(),
        "bass_xover2".into(),
    ]));
    for crossover in config.crossovers.as_mut().unwrap().values_mut() {
        crossover.frequency = Some(80.0);
        crossover.frequency_range = None;
    }
    let curves = make_curves(true);
    let groups = optimize_home_cinema_group_crossovers(
        &config,
        &two_mains(),
        &curves,
        &curves,
        "LFE",
        &fallback_crossover(),
        48000.0,
        None,
    )
    .unwrap();
    let mut opposite = curves["LFE"].clone();
    opposite.phase.as_mut().unwrap().fill(180.0);
    let drivers: Vec<_> = [curves["LFE"].clone(), opposite]
        .into_iter()
        .enumerate()
        .map(|(index, curve)| SubDriverInfo {
            name: format!("sub{}", index + 1),
            gain: 0.0,
            delay: 0.0,
            inverted: false,
            processing: None,
            initial_curve: Some(curve),
        })
        .collect();
    let original: Vec<_> = (0..2)
        .map(|index| BassManagementSubOutputReport {
            output_role: format!("sub{}", index + 1),
            gain_db: 0.0,
            delay_ms: 0.0,
            polarity_inverted: false,
            strategy_source: "mso".into(),
            headroom_contribution_db: 0.0,
            selected_low_pass_hz: None,
        })
        .collect();
    let matrix = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    for source_polarity in [false, true] {
        let sources = vec![home_cinema::BassManagementSourceReport {
            source_channel: "Right".into(),
            group_id: "lcr".into(),
            main_delay_ms: 0.0,
            bass_route_delay_ms: 0.0,
            polarity_inverted: source_polarity,
            trim_db: 0.0,
            objective_before: None,
            objective_after: None,
            accepted: true,
            safety_restored: false,
            advisories: Vec::new(),
        }];
        let mut selected = original.clone();
        let mut selected_groups = groups.clone();
        let advisories = apply_per_sub_splice_selection(
            &config,
            &two_mains(),
            &curves,
            Some(&curves["LFE"]),
            Some(&curves["LFE"]),
            None,
            Some(&curves),
            &mut selected_groups,
            &mut selected,
            &drivers,
            48000.0,
            &sources,
            Some(&matrix),
            None,
            None,
        );
        assert!(!selected[0].polarity_inverted, "{advisories:?}");
        assert_eq!(
            selected[1].polarity_inverted, !source_polarity,
            "{advisories:?}"
        );
        let filtered = low_pass_driver_inputs(&config, &drivers, &[80.0, 80.0], 48000.0).unwrap();
        for (column, role) in two_mains().iter().enumerate() {
            let weights: Vec<_> = matrix.iter().map(|row| row[column]).collect();
            let bass = sum_weighted_sub_output_responses_on_grid(
                &curves[role].freq,
                &filtered,
                &selected,
                &weights,
            )
            .unwrap();
            let bass =
                apply_delay_and_polarity_to_curve(&bass, 0.0, column == 1 && source_polarity);
            let main =
                apply_crossover_response_to_curve(&curves[role], "LR24", 80.0, 48000.0, false);
            let combined = complex_sum_mains(&[&main, &bass]);
            let underfill = bass_management_max_underfill_db_with_target(
                Some(&combined),
                Some(&curves[role]),
                80.0,
            )
            .unwrap();
            assert!(
                underfill < 0.01,
                "{role}: {underfill:.9} dB; {advisories:?}"
            );
        }
    }
    // The discrete polarity seeds and DE share one root search quota;
    // baseline/final checks are separately visible validation work.
    for budget in [1, 3, 17] {
        let control = autoeq_optim::optim::run_control::OptimizerRunControl::new(
            std::num::NonZeroUsize::new(budget).unwrap(),
        );
        let mut selected = original.clone();
        let mut selected_groups = groups.clone();
        apply_per_sub_splice_selection(
            &config,
            &two_mains(),
            &curves,
            Some(&curves["LFE"]),
            Some(&curves["LFE"]),
            None,
            Some(&curves),
            &mut selected_groups,
            &mut selected,
            &drivers,
            48_000.0,
            &[],
            Some(&matrix),
            Some(&control),
            None,
        );
        let snapshot = control.snapshot();
        assert!(snapshot.evaluations_completed <= budget / 3);
        assert!(snapshot.validation_evaluations_completed >= 2);
    }
    // Invalid matrices never silently fall back to an unweighted array.
    let mut selected = original.clone();
    let mut selected_groups = groups.clone();
    let advisories = apply_per_sub_splice_selection(
        &config,
        &two_mains(),
        &curves,
        Some(&curves["LFE"]),
        Some(&curves["LFE"]),
        None,
        Some(&curves),
        &mut selected_groups,
        &mut selected,
        &drivers,
        48000.0,
        &[],
        Some(&[vec![1.0, 0.0]]),
        None,
        None,
    );
    assert_eq!(
        serde_json::to_value(&selected).unwrap(),
        serde_json::to_value(&original).unwrap()
    );
    assert!(
        advisories
            .iter()
            .any(|advisory| advisory.contains("skipped"))
    );
}

#[test]
fn per_sub_splice_selects_one_low_pass_per_sub() {
    let config = per_sub_config(SubwooferCrossoverRef::PerSub(vec![
        "bass_xover1".to_string(),
        "bass_xover2".to_string(),
    ]));
    let curves = make_curves(true);
    let mut group_results = optimize_home_cinema_group_crossovers(
        &config,
        &two_mains(),
        &curves,
        &curves,
        "LFE",
        &fallback_crossover(),
        48_000.0,
        None,
    )
    .unwrap();
    let mut sources = Vec::new();
    let mut sub_outputs = vec![
        BassManagementSubOutputReport {
            output_role: "sub1".to_string(),
            gain_db: 0.0,
            delay_ms: 0.0,
            polarity_inverted: false,
            strategy_source: "mso".to_string(),
            headroom_contribution_db: 0.0,
            selected_low_pass_hz: None,
        },
        BassManagementSubOutputReport {
            output_role: "sub2".to_string(),
            gain_db: 0.0,
            delay_ms: 0.0,
            polarity_inverted: false,
            strategy_source: "mso".to_string(),
            headroom_contribution_db: 0.0,
            selected_low_pass_hz: None,
        },
    ];
    let drivers = vec![
        SubDriverInfo {
            name: "sub1".to_string(),
            gain: 0.0,
            delay: 0.0,
            inverted: false,
            processing: None,
            initial_curve: curves.get("LFE").cloned(),
        },
        SubDriverInfo {
            name: "sub2".to_string(),
            gain: 0.0,
            delay: 0.0,
            inverted: false,
            processing: None,
            initial_curve: curves.get("LFE").cloned(),
        },
    ];

    let advisories = optimize_bass_management_joint_solution(
        &config,
        &two_mains(),
        &curves,
        &curves,
        None,
        None,
        &mut group_results,
        &mut sources,
        &mut sub_outputs,
        Some(&drivers),
        "LFE",
        48_000.0,
    );

    // Physical driver order: each LP stays inside its own configured range.
    let lp1 = sub_outputs[0]
        .selected_low_pass_hz
        .expect("sub1 LP selected");
    let lp2 = sub_outputs[1]
        .selected_low_pass_hz
        .expect("sub2 LP selected");
    assert!(
        (40.0..=130.0).contains(&lp1),
        "LP_1 {lp1} outside [40, 130]"
    );
    assert!(
        (60.0..=130.0).contains(&lp2),
        "LP_2 {lp2} outside [60, 130]"
    );
    let group = &group_results["lcr"];
    assert_eq!(group.selected_sub_low_pass_hz.len(), 2);
    assert!((group.selected_sub_low_pass_hz[0] - lp1).abs() < 1.0e-12);
    assert!((group.selected_sub_low_pass_hz[1] - lp2).abs() < 1.0e-12);
    assert!(
        group
            .advisories
            .contains(&"per_sub_splice_lp_selected".to_string())
    );
    assert!(
        advisories
            .iter()
            .any(|advisory| advisory.starts_with("per_sub_splice_lp_selected:")),
        "missing per-sub selection summary: {advisories:?}"
    );
    assert!(
        advisories.contains(&"per_sub_splice_routes_use_driver_lp".to_string()),
        "missing shared-bus honesty advisory: {advisories:?}"
    );
}

#[test]
fn per_sub_splice_leaves_single_string_behavior_untouched() {
    let config = per_sub_config(SubwooferCrossoverRef::Shared("bass_xover1".to_string()));
    let curves = make_curves(true);
    let mut group_results = optimize_home_cinema_group_crossovers(
        &config,
        &two_mains(),
        &curves,
        &curves,
        "LFE",
        &fallback_crossover(),
        48_000.0,
        None,
    )
    .unwrap();
    let mut sub_outputs = vec![BassManagementSubOutputReport {
        output_role: "LFE".to_string(),
        gain_db: 0.0,
        delay_ms: 0.0,
        polarity_inverted: false,
        strategy_source: "mso".to_string(),
        headroom_contribution_db: 0.0,
        selected_low_pass_hz: None,
    }];
    let drivers = vec![SubDriverInfo {
        name: "LFE".to_string(),
        gain: 0.0,
        delay: 0.0,
        inverted: false,
        processing: None,
        initial_curve: curves.get("LFE").cloned(),
    }];

    let advisories = optimize_bass_management_joint_solution(
        &config,
        &two_mains(),
        &curves,
        &curves,
        None,
        None,
        &mut group_results,
        &mut Vec::new(),
        &mut sub_outputs,
        Some(&drivers),
        "LFE",
        48_000.0,
    );

    assert!(sub_outputs[0].selected_low_pass_hz.is_none());
    for (group_id, group) in &group_results {
        assert!(
            group.selected_sub_low_pass_hz.is_empty(),
            "{group_id} gained per-sub LPs under a shared crossover"
        );
        assert!(
            !group
                .advisories
                .iter()
                .any(|advisory| advisory.contains("per_sub")),
            "{group_id} gained per-sub advisories under a shared crossover"
        );
        // Group frequency selection itself is owned by the route stage,
        // which runs identically with or without this child: this guard
        // pins only that the per-sub stage added nothing.
    }
    assert!(
        !advisories
            .iter()
            .any(|advisory| advisory.contains("per_sub")),
        "legacy path emitted per-sub advisories: {advisories:?}"
    );
}
