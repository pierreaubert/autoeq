//! Property-based tests for `roomeq-model` contracts, quality metrics, and room acoustics helpers.

use autoeq_core::Curve;
use autoeq_core::curve_transforms::create_log_frequency_grid;
use ndarray::Array1;
use proptest::prelude::*;
use roomeq_model::quality::{
    AggregationOrder, OutputHeadroomInput, QualityEvaluationConfig, TemporalQualityEvidence,
    aggregate_seat_bin, assess_output_headroom, evaluate_acoustic_quality, fit_t60,
    hilbert_envelope, schroeder_decay_db, schroeder_frequency_hz, step_response, worst_tail_mean,
};
use roomeq_model::target_tilt::build_complete_target_curve;
use roomeq_model::{DspGraph, RoomConfig, TargetResponseConfig};

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    ProptestConfig::with_cases(cases)
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn schroeder_frequency_monotone_in_rt60_and_inverse_volume(
        vol1 in 15.0_f64..200.0,
        dvol in 1.0_f64..200.0,
        rt1 in 0.15_f64..1.5,
        drt in 0.05_f64..1.5,
    ) {
        let f_base = schroeder_frequency_hz(vol1, rt1);
        let f_bigger_room = schroeder_frequency_hz(vol1 + dvol, rt1);
        let f_longer_rt = schroeder_frequency_hz(vol1, rt1 + drt);
        prop_assert!(f_base.is_finite() && f_base > 0.0);
        prop_assert!(f_bigger_room < f_base, "larger volume should lower f_s: {f_base} -> {f_bigger_room}");
        prop_assert!(f_longer_rt > f_base, "longer RT60 should raise f_s: {f_base} -> {f_longer_rt}");
    }

    #[test]
    fn worst_tail_mean_bounded_between_mean_and_max(
        vals in prop::collection::vec(-50.0_f64..50.0, 2..=32),
        frac in 0.05_f64..=1.0,
    ) {
        let cvar = worst_tail_mean(&vals, frac);
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        prop_assert!(cvar.is_finite());
        prop_assert!(cvar >= mean - 1e-9, "CVaR {cvar} < mean {mean}");
        prop_assert!(cvar <= max_v + 1e-9, "CVaR {cvar} > max {max_v}");
    }

    #[test]
    fn aggregate_seat_bin_constant_values_return_constant(
        c in -20.0_f64..20.0,
        n_seats in 1_usize..=5,
        n_bins in 2_usize..=16,
    ) {
        let values = vec![vec![c; n_bins]; n_seats];
        let weights = vec![1.0; n_bins];
        for order in [AggregationOrder::BinsThenSeats, AggregationOrder::SeatsThenBins] {
            let agg = aggregate_seat_bin(&values, &weights, order).expect("valid aggregation");
            prop_assert!(
                (agg - c.abs()).abs() < 1e-9 || (agg - c).abs() < 1e-9,
                "constant {c} aggregated to {agg} under {order:?}"
            );
        }
    }

    #[test]
    fn pure_delay_has_zero_group_delay_ripple(
        delay_ms in 0.5_f64..8.0,
        level_db in 70.0_f64..90.0,
    ) {
        let freq = create_log_frequency_grid(96, 20.0, 20_000.0);
        let phase_unwrapped = freq.mapv(|f| -360.0 * f * (delay_ms * 1e-3));
        let phase_wrapped = phase_unwrapped.mapv(|p| ((p + 180.0).rem_euclid(360.0)) - 180.0);
        let curve = Curve {
            freq: freq.clone(),
            spl: Array1::from_elem(freq.len(), level_db),
            phase: Some(phase_wrapped),
            ..Default::default()
        };
        let target = Curve {
            freq,
            spl: Array1::from_elem(96, level_db),
            phase: None,
            ..Default::default()
        };
        let cfg = QualityEvaluationConfig {
            min_freq_hz: 20.0,
            max_freq_hz: 20_000.0,
            schroeder_hz: Some(250.0),
            normalize_level: true,
        };
        let sc = evaluate_acoustic_quality(
            std::slice::from_ref(&curve),
            std::slice::from_ref(&curve),
            &[],
            &[],
            Some(&target),
            cfg,
            TemporalQualityEvidence::default(),
        )
        .expect("valid acoustic quality evaluation");
        prop_assert!(
            sc.training.post_weighted_rms_median_db.is_finite()
                && sc.training.post_weighted_rms_median_db >= 0.0
        );
        if let Some(gd_rms) = sc.induced_group_delay_rms_ms {
            prop_assert!(gd_rms.is_finite() && gd_rms < 1e-3, "pure delay had GD ripple {gd_rms} ms");
        }
    }

    #[test]
    fn schroeder_decay_is_non_increasing_and_step_response_starts_at_ir0(
        ir in prop::collection::vec(-1.0_f64..1.0, 8..=64),
    ) {
        let step = step_response(&ir);
        prop_assert_eq!(step.len(), ir.len());
        prop_assert!((step[0] - ir[0]).abs() < 1e-12);
        let total: f64 = ir.iter().sum();
        prop_assert!((step[step.len() - 1] - total).abs() < 1e-9);

        let env = hilbert_envelope(&ir);
        prop_assert_eq!(env.len(), ir.len());
        prop_assert!(env.iter().all(|&v| v.is_finite() && v >= 0.0));

        if ir.iter().any(|&v| v.abs() > 1e-9) {
            let decay = schroeder_decay_db(&ir);
            prop_assert_eq!(decay.len(), ir.len());
            for w in decay.windows(2) {
                prop_assert!(w[1] <= w[0] + 1e-9, "Schroeder decay increased: {} -> {}", w[0], w[1]);
            }
            let times: Vec<f64> = (0..ir.len()).map(|i| i as f64 / 48_000.0).collect();
            let (t60, r2) = fit_t60(&times, &decay, -5.0, -25.0);
            prop_assert!(t60.is_finite() || t60.is_nan());
            prop_assert!(r2.is_finite() || r2.is_nan());
        }
    }

    #[test]
    fn assess_output_headroom_monotone_in_peak_level(
        ceiling in -6.0_f64..=0.0,
        peak_lo in -24.0_f64..-6.0,
        delta in 1.0_f64..20.0,
    ) {
        let mk = |peak| OutputHeadroomInput {
            output_name: "L".to_string(),
            true_peak_dbfs: Some(peak),
            demand_db_spl: None,
            amplifier_limit_db_spl: None,
            driver_limit_db_spl: None,
        };
        let a = assess_output_headroom(ceiling, &mk(peak_lo));
        let b = assess_output_headroom(ceiling, &mk(peak_lo + delta));
        let ma = a.digital_margin_db.expect("digital margin a");
        let mb = b.digital_margin_db.expect("digital margin b");
        prop_assert!(ma >= mb - 1e-9);
    }

    #[test]
    fn target_curve_builder_returns_finite_matching_length(
        slope in -2.0_f64..1.0,
    ) {
        let freqs = create_log_frequency_grid(48, 20.0, 20_000.0);
        let cfg = TargetResponseConfig {
            slope_db_per_octave: slope,
            ..Default::default()
        };
        let curve = build_complete_target_curve(&freqs, &cfg);
        prop_assert_eq!(curve.freq.len(), freqs.len());
        prop_assert_eq!(curve.spl.len(), freqs.len());
        prop_assert!(curve.spl.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dsp_graph_json_roundtrips_cleanly(
        channel_name in "[A-Za-z][A-Za-z0-9_]{0,8}",
    ) {
        let mut graph = DspGraph::new("1.0.0");
        graph.add_channel(channel_name, Vec::new());
        let json = serde_json::to_string(&graph).expect("serialize DspGraph");
        let parsed: DspGraph = serde_json::from_str(&json).expect("deserialize DspGraph");
        prop_assert_eq!(parsed.channels.len(), 1);
    }
}

#[test]
fn room_config_minimal_json_roundtrip() {
    let raw = r#"{"speakers":{}}"#;
    let parsed: RoomConfig = serde_json::from_str(raw).expect("deserialize minimal RoomConfig");
    let json = serde_json::to_string(&parsed).expect("serialize RoomConfig");
    let back: RoomConfig = serde_json::from_str(&json).expect("roundtrip RoomConfig");
    assert_eq!(back.speakers.len(), parsed.speakers.len());
}
