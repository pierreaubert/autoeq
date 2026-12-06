
use crate::Curve;
use autoeq_optim::loss::joint_multisub_loss;
use ndarray::Array1;
use num_complex::Complex64;
use roomeq_model::OptimizerConfig;
use std::f64::consts::PI;

use super::bass_gain_ledger::BassGainLedger;
use super::helpers::apply_shared_eq_to_residual;
use super::optimize::optimize_joint_sub_array;
use super::process::process_joint_sub_group;
use super::process::process_joint_sub_group_detailed;
use super::types::BassGainStage;
use super::types::JointSubRequest;
use super::types::SeatRow;
use super::types::render_combined_field;

use autoeq_optim::loss::JointSubWeights;
use ndarray::array;

fn sub_curve(level_db: f64, phase_deg: f64) -> Curve {
    Curve {
        freq: array![30.0, 60.0, 120.0],
        spl: array![level_db, level_db, level_db],
        phase: Some(array![phase_deg, phase_deg, phase_deg]),
        ..Default::default()
    }
}

fn two_sub_two_seat_request() -> JointSubRequest {
    JointSubRequest {
        measurements: vec![
            vec![sub_curve(80.0, 0.0), sub_curve(78.0, 0.0)],
            vec![sub_curve(80.0, 0.0), sub_curve(78.0, 0.0)],
        ],
        target_db: vec![86.0, 86.0, 86.0],
        weights: JointSubWeights::default(),
        lfe_gain_db: vec![0.0, 0.0],
        redirected_gain_db: vec![0.0, 0.0],
        physical_outputs: vec!["sub-1".to_string(), "sub-2".to_string()],
        reference_scope: Some(vec![
            vec!["seat-loop".to_string(), "seat-loop".to_string()],
            vec!["seat-loop".to_string(), "seat-loop".to_string()],
        ]),
    }
}

fn tiny_config() -> OptimizerConfig {
    OptimizerConfig {
        min_freq: 30.0,
        max_freq: 120.0,
        algorithm: "autoeq:de".to_string(),
        max_iter: 100,
        population: 10,
        seed: Some(7),
        min_db: -12.0,
        max_db: 12.0,
        ..Default::default()
    }
}

#[test]
fn complex_renderer_matches_independent_polar_sum_on_irregular_grid() {
    let freqs = [21.0, 38.5, 79.0, 133.0];
    let gains = [-3.0, 2.5, 0.0];
    let delays = [4.0, 0.0, 12.7];
    let matrix: Vec<_> = (0..3)
        .map(|seat| SeatRow {
            subs: (0..3)
                .map(|sub| {
                    freqs
                        .iter()
                        .enumerate()
                        .map(|(bin, _)| {
                            Complex64::from_polar(
                                1.0 + (seat + sub + bin) as f64,
                                (seat as f64 * 1.7 - sub as f64 * 2.3 + bin as f64 * 0.4) * PI,
                            )
                        })
                        .collect()
                })
                .collect(),
        })
        .collect();
    let rendered = render_combined_field(&matrix, &freqs, &gains, &delays);
    for (seat_index, seat) in matrix.iter().enumerate() {
        for (bin, frequency) in freqs.iter().enumerate() {
            let expected: Complex64 = seat
                .subs
                .iter()
                .enumerate()
                .map(|(sub, response)| {
                    Complex64::from_polar(
                        response[bin].norm() * 10.0_f64.powf(gains[sub] / 20.0),
                        response[bin].arg() - 2.0 * PI * frequency * delays[sub] / 1000.0,
                    )
                })
                .sum();
            assert!((rendered[seat_index][bin] - expected).norm() < 1e-12);
        }
    }
}

#[test]
#[ignore = "release-only renderer microbenchmark; prints timings without a flaky speed assertion"]
fn joint_renderer_microbenchmark() {
    use std::hint::black_box;
    for (subs, seats, bins) in [(2, 1, 128), (4, 4, 512), (8, 8, 1024)] {
        let frequencies: Vec<_> = (0..bins)
            .map(|bin| 20.0 * 8.0_f64.powf(bin as f64 / (bins - 1) as f64))
            .collect();
        let matrix: Vec<_> = (0..seats)
            .map(|seat| SeatRow {
                subs: (0..subs)
                    .map(|sub| {
                        frequencies
                            .iter()
                            .map(|frequency| {
                                Complex64::from_polar(
                                    10_000.0 + sub as f64 * 100.0,
                                    frequency * 0.003 + seat as f64 * 0.5 - sub as f64 * 0.7,
                                )
                            })
                            .collect()
                    })
                    .collect(),
            })
            .collect();
        let gains = vec![-1.5; subs];
        let delays: Vec<_> = (0..subs).map(|sub| sub as f64 * 0.5).collect();
        // Frozen pre-audit algorithm, retained solely as a timing/control
        // oracle. Production uses cached complex measurements directly.
        let legacy = || -> Vec<Vec<Complex64>> {
            let matrix = black_box(&matrix);
            let frequencies = black_box(&frequencies);
            let gains = black_box(&gains);
            let delays = black_box(&delays);
            matrix
                .iter()
                .map(|seat| {
                    frequencies
                        .iter()
                        .enumerate()
                        .map(|(bin, frequency)| {
                            seat.subs
                                .iter()
                                .enumerate()
                                .map(|(sub, response)| {
                                    Complex64::from_polar(
                                        10.0_f64.powf(gains[sub] / 20.0) * response[bin].norm(),
                                        response[bin].arg()
                                            - 2.0 * PI * frequency * delays[sub] / 1000.0,
                                    )
                                })
                                .sum()
                        })
                        .collect()
                })
                .collect()
        };
        let iterations = 200;
        let start = std::time::Instant::now();
        for _ in 0..iterations {
            black_box(legacy());
        }
        let legacy_us = start.elapsed().as_secs_f64() * 1e6 / iterations as f64;
        let start = std::time::Instant::now();
        for _ in 0..iterations {
            black_box(render_combined_field(
                black_box(&matrix),
                black_box(&frequencies),
                black_box(&gains),
                black_box(&delays),
            ));
        }
        let optimized_us = start.elapsed().as_secs_f64() * 1e6 / iterations as f64;
        println!(
            "renderer subs={subs} seats={seats} bins={bins} legacy_us={legacy_us:.3} optimized_us={optimized_us:.3}"
        );
    }
}

fn broadband_delayed_curve(level: f64, delay_ms: f64) -> Curve {
    let freq = Array1::from_iter((0..128).map(|bin| 20.0 * 8.0_f64.powf(bin as f64 / 127.0)));
    Curve {
        spl: Array1::from_elem(freq.len(), level),
        phase: Some(freq.mapv(|frequency| -360.0 * frequency * delay_ms / 1000.0)),
        freq,
        ..Default::default()
    }
}

#[test]
fn broadband_alignment_is_feasible_for_every_sub_order() {
    let config = OptimizerConfig {
        min_freq: 20.0,
        max_freq: 160.0,
        min_db: 0.0,
        max_db: 0.0,
        max_iter: 300,
        population: 30,
        ..tiny_config()
    };
    for arrivals in [
        vec![0.0, 4.0],
        vec![4.0, 0.0],
        vec![1.0, 4.0, 2.0],
        vec![2.0, 4.0, 1.0],
    ] {
        let subs = arrivals.len();
        let target = 80.0 + 20.0 * (subs as f64).log10();
        let request = JointSubRequest {
            measurements: arrivals
                .iter()
                .map(|&delay| vec![broadband_delayed_curve(80.0, delay); 2])
                .collect(),
            target_db: vec![target; 128],
            weights: JointSubWeights::default(),
            lfe_gain_db: vec![0.0; subs],
            redirected_gain_db: vec![0.0; subs],
            physical_outputs: (0..subs).map(|index| format!("sub-{index}")).collect(),
            reference_scope: Some(vec![vec!["clock".into(); 2]; subs]),
        };
        let result = optimize_joint_sub_array(&request, &config, 48_000.0).unwrap();
        assert!(result.array_rejection_reason.is_none(), "{arrivals:?}");
        assert!(
            result.post_components.total < 1e-4,
            "{arrivals:?}: {}",
            result.post_components.total
        );
        let latest = arrivals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (&arrival, &delay) in arrivals.iter().zip(&result.delays_ms) {
            assert!(
                (arrival + delay - latest).abs() < 0.05,
                "{arrivals:?}: {:?}",
                result.delays_ms
            );
            assert!((0.0..=20.0).contains(&delay));
        }
        assert_eq!(
            result
                .delays_ms
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min),
            0.0
        );
    }
}

#[test]
fn joint_dispatch_uses_and_validates_configured_primary_seat() {
    let mut prepared = dispatch_prepared();
    prepared.seat_measurements = Some(vec![vec![sub_curve(80.0, 0.0), sub_curve(90.0, 90.0)]; 2]);
    let mut room = dispatch_room_config();
    room.optimizer.multi_seat = Some(roomeq_model::MultiSeatConfig {
        enabled: true,
        primary_seat: 1,
        ..Default::default()
    });
    let scope = Some(vec![vec!["clock".into(); 2]; 2]);
    let (_, combined, result) = process_joint_sub_group_detailed(
        "subs",
        &dispatch_group(),
        &room,
        48_000.0,
        &prepared,
        scope.clone(),
    )
    .unwrap();
    let primary = combined.primary_seat_complex.unwrap();
    assert_eq!(primary.spl, result.per_seat_post[1].spl);
    assert_eq!(primary.phase, result.per_seat_post[1].phase);
    for sub in prepared.seat_measurements.as_mut().unwrap() {
        sub.swap(0, 1);
    }
    room.optimizer.multi_seat.as_mut().unwrap().primary_seat = 0;
    let (_, reordered) = process_joint_sub_group(
        "subs",
        &dispatch_group(),
        &room,
        48_000.0,
        &prepared,
        scope.clone(),
    )
    .unwrap();
    assert_eq!(primary.spl, reordered.primary_seat_complex.unwrap().spl);
    room.optimizer.multi_seat.as_mut().unwrap().primary_seat = 2;
    room.optimizer.algorithm = "must-not-run".into();
    let error =
        process_joint_sub_group("subs", &dispatch_group(), &room, 48_000.0, &prepared, scope)
            .unwrap_err();
    assert!(error.to_string().contains("primary seat 2"), "{error}");
    room.optimizer.multi_seat.as_mut().unwrap().primary_seat = 0;
    prepared.seat_measurements.as_mut().unwrap()[0][0].spl = Array1::zeros(0);
    let error = process_joint_sub_group(
        "subs",
        &dispatch_group(),
        &room,
        48_000.0,
        &prepared,
        Some(vec![vec!["clock".into(); 2]; 2]),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("finite measured level"),
        "{error}"
    );
}

#[test]
fn joint_dispatch_preserves_aligned_arrays_with_flat_and_zero_slope_targets() {
    for subs in [2, 4] {
        for level in [-20.0, 80.0] {
            let curve = broadband_delayed_curve(level, 0.0);
            let mut group = dispatch_group();
            group.subwoofers = vec![roomeq_model::MeasurementSource::InMemory(curve.clone()); subs];
            let prepared = crate::multisub::PreparedMultiSubGroup {
                subwoofers: vec![curve.clone(); subs],
                seat_measurements: Some(vec![vec![curve; 2]; subs]),
                reference_scope: None,
            };
            for custom in [false, true] {
                let mut room = dispatch_room_config();
                room.optimizer.min_freq = 20.0;
                room.optimizer.max_freq = 160.0;
                room.optimizer.target_response =
                    custom.then_some(roomeq_model::TargetResponseConfig {
                        shape: roomeq_model::TargetShape::Custom,
                        slope_db_per_octave: 0.0,
                        ..Default::default()
                    });
                let (_, combined, result) = process_joint_sub_group_detailed(
                    "subs",
                    &group,
                    &room,
                    48_000.0,
                    &prepared,
                    Some(vec![vec!["clock".into(); 2]; subs]),
                )
                .unwrap();
                let expected = level + 20.0 * (subs as f64).log10();
                assert!(
                    combined
                        .spatial_magnitude
                        .spl
                        .iter()
                        .all(|value| (value - expected).abs() < 1e-8)
                );
                assert!(result.pre_components.target_error < 1e-20);
                assert!(
                    result
                        .output_views
                        .iter()
                        .all(|view| view.delta_db.abs() < 1e-8)
                );
            }
        }
    }
}

#[test]
fn joint_dispatch_tilt_is_invariant_to_common_spl_calibration() {
    let mut results = Vec::new();
    for level in [20.0, 100.0] {
        let curve = broadband_delayed_curve(level, 0.0);
        let prepared = crate::multisub::PreparedMultiSubGroup {
            subwoofers: vec![curve.clone(); 2],
            seat_measurements: Some(vec![vec![curve; 2]; 2]),
            reference_scope: None,
        };
        let mut room = dispatch_room_config();
        room.optimizer.min_freq = 20.0;
        room.optimizer.max_freq = 160.0;
        room.optimizer.target_response = Some(roomeq_model::TargetResponseConfig {
            shape: roomeq_model::TargetShape::Custom,
            slope_db_per_octave: -0.5,
            ..Default::default()
        });
        let (_, _, result) = process_joint_sub_group_detailed(
            "subs",
            &dispatch_group(),
            &room,
            48_000.0,
            &prepared,
            Some(vec![vec!["clock".into(); 2]; 2]),
        )
        .unwrap();
        results.push(result);
    }
    assert!(
        (results[0].pre_components.target_error - results[1].pre_components.target_error).abs()
            < 1e-10
    );
    assert!((results[0].post_components.total - results[1].post_components.total).abs() < 1e-8);
    for (first, second) in results[0].gains_db.iter().zip(&results[1].gains_db) {
        assert!((first - second).abs() < 1e-7);
    }
    for (first, second) in results[0].delays_ms.iter().zip(&results[1].delays_ms) {
        assert!((first - second).abs() < 1e-7);
    }
}

#[test]
fn joint_budget_and_array_cancellation_are_enforced_before_shared_eq() {
    let mut config = tiny_config();
    config.joint_sub_evaluation_limit = std::num::NonZeroUsize::new(3);
    let result = optimize_joint_sub_array(&two_sub_two_seat_request(), &config, 48_000.0).unwrap();
    assert!(result.search.evaluation_count <= 3);
    assert_eq!(result.search.evaluation_limit, Some(3));
    let mut prepared = dispatch_prepared();
    prepared.reference_scope = Some(vec![vec!["clock".into()]; 2]);
    let resources = crate::eq::EqResources::default();
    let error = crate::group_processing::process_multisub_group_with_callback(
        "subs",
        &dispatch_group(),
        &dispatch_room_config(),
        48_000.0,
        &prepared,
        &resources,
        &resources,
        Some(Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Stop)),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("joint array optimization failed"),
        "{error}"
    );
    assert!(error.to_string().contains("stopped by user"), "{error}");
}

#[test]
fn shared_residual_eq_rejects_misaligned_and_invalid_curves() {
    let reference = sub_curve(80.0, 0.0);
    let mut shifted = reference.clone();
    shifted.freq[1] = 65.0;
    let error = apply_shared_eq_to_residual(&[reference.clone(), shifted], &[0.0; 3]).unwrap_err();
    assert!(error.to_string().contains("resample explicitly"));
    for mutation in 0..4 {
        let mut malformed = reference.clone();
        match mutation {
            0 => malformed.freq[1] = malformed.freq[0],
            1 => malformed.spl[1] = f64::NAN,
            2 => malformed.phase = Some(array![0.0]),
            _ => malformed.spl = array![80.0],
        }
        assert!(apply_shared_eq_to_residual(&[malformed], &[0.0; 3]).is_err());
    }
    let mut huge = reference;
    huge.spl[0] = f64::MAX;
    assert!(apply_shared_eq_to_residual(&[huge], &[f64::MAX, 0.0, 0.0]).is_err());
}

#[test]
fn joint_invalid_measurement_and_output_identity_refused_before_search() {
    let mut config = tiny_config();
    config.algorithm = "must-not-run".into();
    for mutation in 0..4 {
        let mut request = two_sub_two_seat_request();
        match mutation {
            0 => request.measurements[0][0].freq[1] = 30.0,
            1 => request.measurements[0][0].spl[1] = f64::NAN,
            2 => request.physical_outputs[1] = request.physical_outputs[0].clone(),
            _ => request.physical_outputs[1] = " ".into(),
        }
        let error = optimize_joint_sub_array(&request, &config, 48_000.0).unwrap_err();
        assert!(
            !error.to_string().contains("optimization failed"),
            "{error}"
        );
    }
}

#[test]
fn joint_reference_scope_mismatch_rejected() {
    let mut request = two_sub_two_seat_request();
    request.reference_scope = Some(vec![
        vec!["loop-a".to_string(), "loop-a".to_string()],
        vec!["loop-b".to_string(), "loop-a".to_string()],
    ]);
    assert!(optimize_joint_sub_array(&request, &tiny_config(), 48000.0).is_err());
}

#[test]
fn roadmap_correction_joint_invalid_weights_refused_before_search() {
    let mut request = two_sub_two_seat_request();
    request.weights.target_error = -1.0;
    let mut config = tiny_config();
    config.algorithm = "must-not-run".into();
    let error = optimize_joint_sub_array(&request, &config, 48_000.0).unwrap_err();
    assert!(
        error.to_string().contains("weight `target_error`"),
        "{error}"
    );
}

#[test]
fn roadmap_correction_joint_objective_respects_requested_band() {
    let mut request = two_sub_two_seat_request();
    for curve in request.measurements.iter_mut().flatten() {
        curve.freq = array![30.0, 60.0, 120.0, 1000.0];
        curve.spl = array![80.0, 80.0, 80.0, 80.0];
        curve.phase = Some(array![0.0, 0.0, 0.0, 0.0]);
    }
    request.target_db = vec![86.0, 86.0, 86.0, 86.0];
    let first = optimize_joint_sub_array(&request, &tiny_config(), 48_000.0).unwrap();
    request.target_db[3] = 20.0;
    let second = optimize_joint_sub_array(&request, &tiny_config(), 48_000.0).unwrap();
    let expected_target_error = second
        .per_seat_post
        .iter()
        .flat_map(|curve| curve.spl.iter().take(3).map(|level| (level - 86.0).powi(2)))
        .sum::<f64>()
        / 6.0;
    assert!(
        (second.post_components.target_error - expected_target_error).abs() < 1e-9,
        "reported candidate score must describe retained in-band responses"
    );
    assert_eq!(
        first.pre_components, second.pre_components,
        "an out-of-band target must not change the joint search objective"
    );
    assert_eq!(
        second.per_seat_pre[0].freq.len(),
        4,
        "full measured response must remain available for safety and reporting"
    );
    let in_band = two_sub_two_seat_request();
    let mut unsupported = tiny_config();
    unsupported.min_freq = 500.0;
    unsupported.max_freq = 2000.0;
    unsupported.algorithm = "must-not-run".into();
    let error = optimize_joint_sub_array(&in_band, &unsupported, 48_000.0).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("at least two shared measurement bins"),
        "{error}"
    );
}

#[test]
fn roadmap_correction_joint_array_protects_seat_despite_better_mean() {
    let mut request = two_sub_two_seat_request();
    // Seat 0 already meets the target; the other seat is 20 dB low.
    // A common increase improves mean squared error but damages seat 0.
    request.measurements = vec![
        vec![sub_curve(80.0, 0.0), sub_curve(60.0, 0.0)],
        vec![sub_curve(80.0, 0.0), sub_curve(60.0, 0.0)],
    ];
    request.target_db.fill(80.0 + 20.0 * 2.0_f64.log10());
    request.weights = JointSubWeights::new(0.0, 0.0, 1.0).unwrap();
    let result = optimize_joint_sub_array(&request, &tiny_config(), 48_000.0).unwrap();
    for (actual, target) in result.per_seat_post[0].spl.iter().zip(&request.target_db) {
        assert!(
            (actual - target).abs() < 1e-6,
            "protected seat regressed: {actual} vs {target}"
        );
    }
    assert!(
        result
            .array_rejection_reason
            .as_deref()
            .unwrap()
            .contains("seat_target_weighted_rms_regressed")
    );
    assert_eq!(result.gains_db, vec![0.0; 2]);
    assert_eq!(result.delays_ms, vec![0.0; 2]);
    assert_eq!(result.post_components, result.pre_components);
}

#[test]
fn roadmap_correction_joint_array_accepts_improvement_at_every_seat() {
    let mut request = two_sub_two_seat_request();
    request.target_db.fill(92.0);
    request.weights = JointSubWeights::new(0.0, 0.0, 1.0).unwrap();
    let result = optimize_joint_sub_array(&request, &tiny_config(), 48_000.0).unwrap();
    assert!(result.array_rejection_reason.is_none());
    assert!(result.post_components.total < result.pre_components.total);
    for (pre, post) in result.per_seat_pre.iter().zip(&result.per_seat_post) {
        for ((before, after), target) in pre.spl.iter().zip(&post.spl).zip(&request.target_db) {
            assert!((after - target).abs() < (before - target).abs());
        }
    }
}

#[test]
fn joint_result_retains_per_seat_responses_and_output_views() {
    let result =
        optimize_joint_sub_array(&two_sub_two_seat_request(), &tiny_config(), 48000.0).unwrap();
    assert_eq!(result.per_seat_post.len(), 2);
    assert_eq!(result.output_views.len(), 2);
    assert_eq!(
        result.reference_scope_per_seat,
        vec!["seat-loop".to_string(), "seat-loop".to_string()]
    );
    // Gains stay finite and the reference sub stays fixed.
    assert_eq!(result.gains_db[0], 0.0);
    assert_eq!(
        result
            .delays_ms
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min),
        0.0
    );
    assert!(result.post_components.total <= result.pre_components.total + 1e-9);
}

/// Shared EQ on the residual cannot change relative seat responses.
#[test]
fn joint_shared_eq_preserves_relative_seat_response() {
    let result =
        optimize_joint_sub_array(&two_sub_two_seat_request(), &tiny_config(), 48000.0).unwrap();
    let shared_eq = vec![-2.0, 1.5, 0.5];
    let corrected = apply_shared_eq_to_residual(&result.per_seat_post, &shared_eq).unwrap();
    assert_eq!(corrected.len(), 2);
    for bin in 0..3 {
        let before = result.per_seat_post[0].spl[bin] - result.per_seat_post[1].spl[bin];
        let after = corrected[0].spl[bin] - corrected[1].spl[bin];
        assert!(
            (before - after).abs() < 1e-9,
            "shared EQ changed relative seat response"
        );
    }
}

/// Unnormalized output views expose common attenuation (F11).
#[test]
fn joint_output_loss_survives_normalization() {
    let result =
        optimize_joint_sub_array(&two_sub_two_seat_request(), &tiny_config(), 48000.0).unwrap();
    for view in &result.output_views {
        assert!(view.pre_level_db.is_finite());
        assert!(view.post_level_db.is_finite());
        assert!((view.delta_db - (view.post_level_db - view.pre_level_db)).abs() < 1e-12);
    }
    // Attenuating both subs surfaces as an absolute pre-control level
    // drop in the retained views even though the normalized shape is
    // unchanged; the optimizer may compensate with allowed gain, but the
    // views never renormalize the evidence away.
    let mut request = two_sub_two_seat_request();
    for sub in &mut request.measurements {
        for seat in sub.iter_mut() {
            seat.spl.mapv_inplace(|spl| spl - 6.0);
        }
    }
    let quiet = optimize_joint_sub_array(&request, &tiny_config(), 48000.0).unwrap();
    assert!(quiet.output_views[0].pre_level_db < result.output_views[0].pre_level_db - 5.0);
    assert!(
        (quiet.output_views[0].pre_level_db - (result.output_views[0].pre_level_db - 6.0)).abs()
            < 1e-9
    );
}

#[test]
fn joint_variance_only_candidate_rejected() {
    // Seat responses that agree perfectly but sit far below target must
    // not beat a lively array once output and target terms participate.
    let weights = JointSubWeights::default();
    let reference = vec![80.0, 80.0, 80.0];
    let target = vec![86.0, 86.0, 86.0];
    let quiet = vec![vec![74.0; 3], vec![74.0; 3]];
    let lively = vec![vec![86.0; 3], vec![85.0, 86.0, 87.0]];
    let quiet_loss = joint_multisub_loss(&quiet, &reference, &target, &weights).unwrap();
    let lively_loss = joint_multisub_loss(&lively, &reference, &target, &weights).unwrap();
    assert!(quiet_loss.total > lively_loss.total);
}

/// LFE and redirected gains are traced separately and never doubled.
#[test]
fn joint_bass_gain_ledger_traces_lfe_and_redirected_without_double_application() {
    let mut ledger = BassGainLedger::new();
    ledger
        .apply_gain(BassGainStage::Lfe, "sub-1", 10.0)
        .unwrap();
    ledger
        .apply_gain(BassGainStage::Redirected, "sub-1", -3.0)
        .unwrap();
    assert_eq!(ledger.entries().len(), 2);
    assert!((ledger.total_for("sub-1") - 7.0).abs() < 1e-12);
    assert!(
        ledger
            .apply_gain(BassGainStage::Lfe, "sub-1", 10.0)
            .is_err()
    );
    assert!(
        ledger
            .apply_gain(BassGainStage::Redirected, "sub-1", -3.0)
            .is_err()
    );
    // The joint result carries a fully traced ledger by construction.
    let result =
        optimize_joint_sub_array(&two_sub_two_seat_request(), &tiny_config(), 48000.0).unwrap();
    assert_eq!(result.ledger.entries().len(), 4);
}

fn dispatch_group() -> roomeq_model::MultiSubGroup {
    roomeq_model::MultiSubGroup {
        name: String::from("subs"),
        speaker_name: None,
        subwoofers: vec![
            roomeq_model::MeasurementSource::InMemory(sub_curve(80.0, 0.0)),
            roomeq_model::MeasurementSource::InMemory(sub_curve(80.0, 0.0)),
        ],
        allpass_optimization: false,
        joint_optimization: true,
    }
}

fn dispatch_room_config() -> roomeq_model::RoomConfig {
    roomeq_model::RoomConfig {
        optimizer: tiny_config(),
        ..Default::default()
    }
}

fn dispatch_prepared() -> crate::multisub::PreparedMultiSubGroup {
    crate::multisub::PreparedMultiSubGroup {
        subwoofers: vec![sub_curve(80.0, 0.0), sub_curve(80.0, 0.0)],
        seat_measurements: Some(vec![vec![sub_curve(80.0, 0.0)], vec![sub_curve(78.0, 0.0)]]),
        reference_scope: None,
    }
}

/// Unknown scope never authorizes a coherent result: dispatch refuses
/// before any array search runs, even with measured phase everywhere.
#[test]
fn roadmap_correction_joint_unknown_scope_refused_before_search() {
    let error = process_joint_sub_group(
        "subs",
        &dispatch_group(),
        &dispatch_room_config(),
        48_000.0,
        &dispatch_prepared(),
        None,
    )
    .expect_err("unknown scope must refuse coherent dispatch");
    assert!(error.to_string().contains("timing reference"), "{error}");
}

#[test]
fn roadmap_correction_joint_outer_dispatch_preserves_admission_refusal() {
    let resources = crate::eq::EqResources::default();
    for missing_matrix in [false, true] {
        let mut prepared = dispatch_prepared();
        if missing_matrix {
            prepared.seat_measurements = None;
        }
        let error = crate::group_processing::process_multisub_group(
            "subs",
            &dispatch_group(),
            &dispatch_room_config(),
            48_000.0,
            &prepared,
            &resources,
            &resources,
        )
        .expect_err("selected joint mode must not bypass refusal through another optimizer");
        let message = error.to_string();
        assert!(
            message.contains(if missing_matrix {
                "seat matrix"
            } else {
                "timing reference"
            }),
            "{message}"
        );
    }
}

#[test]
fn allpass_outer_dispatch_requires_matching_timing_scope() {
    let resources = crate::eq::EqResources::default();
    let mut group = dispatch_group();
    group.joint_optimization = false;
    group.allpass_optimization = true;
    for scope in [
        None,
        Some(vec![vec!["clock-a".into()], vec!["clock-b".into()]]),
        Some(vec![vec!["unknown".into()]; 2]),
    ] {
        let mut prepared = dispatch_prepared();
        prepared.reference_scope = scope;
        let error = crate::group_processing::process_multisub_group(
            "subs",
            &group,
            &dispatch_room_config(),
            48_000.0,
            &prepared,
            &resources,
            &resources,
        )
        .map_or_else(
            |error| error,
            |_| panic!("all-pass workflow must refuse unverified timing"),
        );
        assert!(error.to_string().contains("timing reference"), "{error}");
    }
}

#[test]
fn joint_dispatch_refuses_placeholder_timing_before_search() {
    for reference in ["", " ", "UNKNOWN", " unknown "] {
        let mut prepared = dispatch_prepared();
        prepared.reference_scope = Some(vec![vec![reference.into()]; 2]);
        let mut room = dispatch_room_config();
        // An invalid backend proves timing admission precedes search.
        room.optimizer.algorithm = "invalid-diagnostic-backend".into();
        let error = process_joint_sub_group(
            "subs",
            &dispatch_group(),
            &room,
            48_000.0,
            &prepared,
            prepared.reference_scope.clone(),
        )
        .map_or_else(
            |error| error,
            |_| panic!("placeholder timing cannot authorize joint processing"),
        );
        assert!(
            error.to_string().contains("timing reference"),
            "{reference:?}: {error}"
        );
    }
}

/// The library objective labels unknown scope honestly: optimization
/// still runs, but the result is explicitly unvalidated.
#[test]
fn roadmap_correction_joint_unknown_scope_marks_result_unvalidated() {
    let mut request = two_sub_two_seat_request();
    request.reference_scope = None;
    let result = optimize_joint_sub_array(&request, &tiny_config(), 48000.0).unwrap();
    assert!(!result.coherent_scope_validated);
    assert_eq!(
        result.reference_scope_per_seat,
        vec!["unknown".to_string(), "unknown".to_string()]
    );
}

/// A verified agreeing scope reaches the objective and emits the
/// chosen graph: per-sub gains/delays plus the combined response.
#[test]
fn roadmap_correction_joint_dispatch_preserves_source_seat_axes() {
    let mut prepared = dispatch_prepared();
    prepared.seat_measurements = Some(vec![
        vec![
            sub_curve(80.0, 0.0),
            sub_curve(79.0, 0.0),
            sub_curve(78.0, 0.0),
        ],
        vec![
            sub_curve(78.0, 0.0),
            sub_curve(79.0, 0.0),
            sub_curve(80.0, 0.0),
        ],
    ]);
    let scope = vec![vec!["seat-a".into(), "seat-b".into(), "seat-c".into()]; 2];
    let (base, combined) = process_joint_sub_group(
        "subs",
        &dispatch_group(),
        &dispatch_room_config(),
        48_000.0,
        &prepared,
        Some(scope),
    )
    .expect("loader matrix is [sub][seat], including nonsquare matrices");
    assert_eq!(base.gains.len(), 2);
    assert_eq!(base.delays.len(), 2);
    assert!(combined.primary_seat_complex.is_some());
}

#[test]
fn roadmap_correction_joint_selection_precedes_legacy_multiseat() {
    use crate::eq::EqResources;
    use crate::group_processing::process_multisub_group;

    let mut prepared = dispatch_prepared();
    prepared.reference_scope = Some(vec![vec!["stationary-seat-a".into()]; 2]);
    let mut room = dispatch_room_config();
    room.optimizer.num_filters = 1;
    room.optimizer.refine = false;
    let resources = EqResources::default();
    let standalone = process_multisub_group(
        "subs",
        &dispatch_group(),
        &room,
        48_000.0,
        &prepared,
        &resources,
        &resources,
    )
    .expect("joint group emits a graph");
    room.optimizer.multi_seat = Some(roomeq_model::MultiSeatConfig {
        enabled: true,
        per_sub_peq: false,
        global_eq: false,
        ..Default::default()
    });
    let with_legacy = process_multisub_group(
        "subs",
        &dispatch_group(),
        &room,
        48_000.0,
        &prepared,
        &resources,
        &resources,
    )
    .expect("explicit joint selection takes precedence");
    assert_eq!(
        serde_json::to_value(&standalone.0.drivers).unwrap(),
        serde_json::to_value(&with_legacy.0.drivers).unwrap(),
        "legacy multi-seat settings must not replace joint array controls",
    );
    for (expected, actual) in standalone.3.spl.iter().zip(with_legacy.3.spl.iter()) {
        assert!(
            (expected - actual).abs() < 1e-9,
            "joint pre-EQ response changed"
        );
    }

    prepared.seat_measurements.as_mut().unwrap()[1][0].phase = None;
    let error = process_multisub_group(
        "subs",
        &dispatch_group(),
        &room,
        48_000.0,
        &prepared,
        &resources,
        &resources,
    )
    .expect_err("selected coherent joint mode must refuse missing phase");
    assert!(error.to_string().contains("phase"), "{error}");
}

#[test]
fn roadmap_correction_joint_report_replays_serialized_controls_and_detects_mutation() {
    use crate::dsp_realization::{NoConvolutionIr, RealizedDsp};
    use crate::eq::EqResources;
    use crate::group_processing::process_multisub_group;
    let mut prepared = dispatch_prepared();
    prepared.seat_measurements = Some(vec![
        vec![
            sub_curve(80.0, 0.0),
            sub_curve(78.0, 30.0),
            sub_curve(79.0, -20.0),
        ],
        vec![
            sub_curve(78.0, 25.0),
            sub_curve(80.0, -40.0),
            sub_curve(77.0, 10.0),
        ],
    ]);
    prepared.reference_scope = Some(vec![
        vec!["seat-a".into(), "seat-b".into(), "seat-c".into()];
        2
    ]);
    let mut room = dispatch_room_config();
    room.optimizer.num_filters = 1;
    room.optimizer.refine = false;
    let resources = EqResources::default();
    let (chain, ..) = process_multisub_group(
        "subs",
        &dispatch_group(),
        &room,
        48_000.0,
        &prepared,
        &resources,
        &resources,
    )
    .unwrap();
    let serialized = serde_json::to_string(&chain).unwrap();
    let mut roundtrip: roomeq_model::ChannelDspChain = serde_json::from_str(&serialized).unwrap();
    let report = roundtrip.joint_sub.as_ref().expect("joint report emitted");
    assert!(report.channel_processing_matches);
    assert_eq!(report.seats.len(), 3);
    assert_eq!(report.gain_applications.len(), 4);
    let measurements = prepared.seat_measurements.as_ref().unwrap();
    let mut shared_chain = roundtrip.clone();
    shared_chain.drivers = None;
    for (seat, prediction) in report.seats.iter().enumerate() {
        for (bin, frequency) in prediction.after_shared_eq.freq.iter().enumerate() {
            let mut sum = Complex64::new(0.0, 0.0);
            for (sub, driver) in roundtrip.drivers.as_ref().unwrap().iter().enumerate() {
                let mut branch = shared_chain.clone();
                branch.plugins = driver.plugins.clone();
                let mut ir = NoConvolutionIr;
                let control = RealizedDsp::new(&branch, 48_000.0, &mut ir)
                    .unwrap()
                    .response_at(*frequency)
                    .unwrap();
                let measured = &measurements[sub][seat];
                sum += Complex64::from_polar(
                    10.0_f64.powf(measured.spl[bin] / 20.0),
                    measured.phase.as_ref().unwrap()[bin].to_radians(),
                ) * control;
            }
            let mut ir = NoConvolutionIr;
            sum *= RealizedDsp::new(&shared_chain, 48_000.0, &mut ir)
                .unwrap()
                .response_at(*frequency)
                .unwrap();
            let replay_db = 20.0 * sum.norm().log10();
            assert!(
                (replay_db - prediction.after_shared_eq.spl[bin]).abs() < 1e-8,
                "seat {seat}, bin {bin}: {replay_db} != {}",
                prediction.after_shared_eq.spl[bin]
            );
        }
    }
    roundtrip.drivers.as_mut().unwrap()[1]
        .plugins
        .push(crate::output::create_gain_plugin(1.0));
    let output = crate::output::create_dsp_chain_output(
        std::collections::HashMap::from([("subs".into(), roundtrip)]),
        None,
    );
    let historical = output.channels["subs"].joint_sub.as_ref().unwrap();
    assert!(
        !historical.channel_processing_matches,
        "mutated controls invalidate current prediction"
    );
    assert_eq!(
        historical.seats.len(),
        3,
        "historical evidence is not discarded"
    );
}

#[test]
fn roadmap_correction_joint_emission_preserves_small_array_controls() {
    use crate::dsp_realization::{NoConvolutionIr, RealizedDsp};
    let gain_db = 0.005;
    let delay_ms = 0.0005;
    let chain = crate::output::build_multisub_dsp_chain_with_allpass(
        "subs",
        "subs",
        2,
        &[0.0, gain_db],
        &[0.0, delay_ms],
        &[],
        None,
        None,
        None,
        None,
        48_000.0,
    );
    let frequency = 1_000.0;
    let mut ir = NoConvolutionIr;
    let actual = RealizedDsp::new(&chain, 48_000.0, &mut ir)
        .unwrap()
        .response_at(frequency)
        .unwrap();
    let expected = Complex64::new(1.0, 0.0)
        + Complex64::from_polar(
            10.0_f64.powf(gain_db / 20.0),
            -2.0 * PI * frequency * delay_ms / 1000.0,
        );
    assert!(
        (actual - expected).norm() < 1e-12,
        "emission must not silently drop optimized controls"
    );
}

#[test]
fn roadmap_correction_joint_validated_scope_emits_graph() {
    let scope = Some(vec![
        vec!["seat-loop".to_string()],
        vec!["seat-loop".to_string()],
    ]);
    let (base, combined) = process_joint_sub_group(
        "subs",
        &dispatch_group(),
        &dispatch_room_config(),
        48_000.0,
        &dispatch_prepared(),
        scope,
    )
    .expect("verified scope must reach joint optimization");
    assert_eq!(base.gains.len(), 2);
    assert_eq!(base.delays.len(), 2);
    assert_eq!(base.gains[0], 0.0);
    assert_eq!(base.delays[0], 0.0);
    assert!(base.gains.iter().all(|gain| gain.is_finite()));
    assert!(
        base.delays
            .iter()
            .all(|delay| *delay >= 0.0 && *delay <= 20.0)
    );
    assert_eq!(combined.spatial_magnitude.spl.len(), 3);
    assert!(combined.primary_seat_complex.is_some());
    assert!(base.post_objective <= base.pre_objective + 1e-9);
}

/// A ragged transfer matrix is refused: every sub must cover every seat.
#[test]
fn roadmap_correction_joint_ragged_matrix_refused() {
    let mut request = two_sub_two_seat_request();
    request.measurements[1].pop();
    request.reference_scope = Some(vec![
        vec!["seat-loop".to_string(), "seat-loop".to_string()],
        vec!["seat-loop".to_string()],
    ]);
    assert!(optimize_joint_sub_array(&request, &tiny_config(), 48000.0).is_err());
}

/// Coherent cancellation cannot beat the protected baseline claim:
/// two subs 180° apart keep raw output views, bounded gains, and a
/// post total no worse than pre — never a normalized illusion.
#[test]
fn roadmap_correction_joint_cancellation_keeps_protected_baseline() {
    let mut request = two_sub_two_seat_request();
    for seat in request.measurements[1].iter_mut() {
        seat.phase = Some(ndarray::array![180.0, 180.0, 180.0]);
    }
    let result = optimize_joint_sub_array(&request, &tiny_config(), 48000.0).unwrap();
    assert!(result.post_components.total <= result.pre_components.total + 1e-9);
    assert!(
        result
            .gains_db
            .iter()
            .all(|gain| *gain >= -12.0 && *gain <= 12.0)
    );
    assert!(
        result
            .delays_ms
            .iter()
            .all(|delay| *delay >= 0.0 && *delay <= 20.0)
    );
    for view in &result.output_views {
        assert!(view.pre_level_db.is_finite());
        assert!(view.post_level_db.is_finite());
        assert!((view.delta_db - (view.post_level_db - view.pre_level_db)).abs() < 1e-12);
    }
}
