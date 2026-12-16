use crate::Curve;
use ndarray::Array1;
use num_complex::Complex64;
use roomeq_model::OptimizerConfig;
use std::f64::consts::PI;

use super::optimize::optimize_joint_sub_array;
use super::process::process_joint_sub_group;
use super::process::process_joint_sub_group_detailed;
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

