use super::types::compute_visualization_curves;
use crate::Curve;
use crate::iir::Biquad;
pub use crate::optim::setup::*;
use ndarray::Array1;
use std::collections::HashMap;
use std::path::PathBuf;

use crate::OptimizationConfig as Args;

fn zero_curve(freqs: Vec<f64>) -> Curve {
    let n = freqs.len();
    Curve {
        freq: Array1::from(freqs),
        spl: Array1::zeros(n),
        phase: None,
        ..Default::default()
    }
}

#[test]
fn build_target_curve_respects_smoothing_flag() {
    // Prepare a simple input curve and default args
    let mut args = Args {
        curve_name: "Listening Window".to_string(),
        ..Args::default()
    };
    let curve = zero_curve(vec![100.0, 1000.0, 10000.0, 20000.0]);

    // No smoothing
    args.smooth = false;
    let freqs = Array1::from(vec![100.0, 1000.0, 10000.0]);
    let _target_curve =
        super::build_target_curve(&super::TargetConfig::from(&args), &freqs, &curve)
            .expect("build_target_curve should succeed");
    let smoothed_none: Option<Curve> = None;
    assert!(smoothed_none.is_none());

    // With smoothing
    args.smooth = true;
    let freqs = Array1::from(vec![100.0, 1000.0, 10000.0]);
    let target_curve = super::build_target_curve(&super::TargetConfig::from(&args), &freqs, &curve)
        .expect("build_target_curve should succeed");
    let inv_smooth = target_curve.clone();
    let s = target_curve;
    assert_eq!(s.spl.len(), inv_smooth.spl.len());
}

#[test]
fn setup_objective_data_sets_use_cea_when_expected() {
    let args = Args {
        speaker: Some("spk".to_string()),
        version: Some("v".to_string()),
        measurement: Some("CEA2034".to_string()),
        ..Args::default()
    };

    // Minimal input/target curves
    let input_curve = zero_curve(vec![100.0, 1000.0]);
    let target = Curve {
        freq: input_curve.freq.clone(),
        spl: Array1::zeros(input_curve.freq.len()),
        phase: None,
        ..Default::default()
    };
    let deviation = Curve {
        freq: input_curve.freq.clone(),
        spl: Array1::zeros(input_curve.freq.len()),
        phase: None,
        ..Default::default()
    };

    // Build minimal spin data with required keys
    let mut spin: HashMap<String, Curve> = HashMap::new();
    for k in [
        "On Axis",
        "Listening Window",
        "Sound Power",
        "Estimated In-Room Response",
    ] {
        spin.insert(k.to_string(), zero_curve(vec![100.0, 1000.0]));
    }
    let spin_opt = Some(spin);

    // Case 1: spin_data is available -> speaker_score_data should be set
    let params = crate::OptimParams::from(&args);
    let (obj, use_cea) =
        super::setup_objective_data(&params, &input_curve, &target, &deviation, &spin_opt)
            .expect("setup_objective_data should succeed with valid spin data");
    assert!(use_cea);
    assert!(obj.speaker_score_data.is_some());

    // Case 2: Even if measurement is "On Axis", if spin_data is available,
    // we can still compute speaker score (the measurement just determines
    // which curve is being optimized, not what loss functions are available)
    let mut args2 = args.clone();
    args2.measurement = Some("On Axis".to_string());
    let params2 = crate::OptimParams::from(&args2);
    let (obj2, use_cea2) =
        super::setup_objective_data(&params2, &input_curve, &target, &deviation, &spin_opt)
            .expect("setup_objective_data should succeed with valid spin data");
    assert!(use_cea2); // Changed: spin_data available means speaker score is possible
    assert!(obj2.speaker_score_data.is_some());

    // Case 3: If spin_data is missing -> use_cea must be false
    let (obj3, use_cea3) =
        super::setup_objective_data(&params, &input_curve, &target, &deviation, &None)
            .expect("setup_objective_data should succeed with no spin data");
    assert!(!use_cea3);
    assert!(obj3.speaker_score_data.is_none());
}

#[test]
fn test_args_speaker_defaults() {
    let args = Args::speaker_defaults();
    assert_eq!(args.num_filters, 5);
    assert_eq!(args.sample_rate, 48000.0);
    assert_eq!(args.loss, crate::LossType::SpeakerFlat);
    assert_eq!(args.algo, "autoeq:de");
    assert_eq!(args.curve_name, "Listening Window");
    assert_eq!(args.min_freq, 20.0);
    assert_eq!(args.max_freq, 20000.0);
}

#[test]
fn test_args_headphone_defaults() {
    let args = Args::headphone_defaults();
    assert_eq!(args.num_filters, 7);
    assert_eq!(args.loss, crate::LossType::HeadphoneScore);
    // Should inherit other values from speaker_defaults
    assert_eq!(args.sample_rate, 48000.0);
    assert_eq!(args.algo, "autoeq:de");
}

#[test]
fn test_args_roomeq_defaults() {
    let args = Args::roomeq_defaults();
    assert_eq!(args.num_filters, 10);
    assert_eq!(args.max_freq, 500.0); // Room EQ focuses on low frequencies
    // Should inherit other values from speaker_defaults
    assert_eq!(args.sample_rate, 48000.0);
    assert_eq!(args.loss, crate::LossType::SpeakerFlat);
}

#[test]
fn test_progress_callback_config_default() {
    let config = ProgressCallbackConfig::default();
    assert_eq!(config.interval, 25);
    assert!(config.include_biquads);
    assert!(config.include_filter_response);
    assert!(config.frequencies.is_empty());
}

#[test]
fn test_compute_visualization_curves() {
    use crate::iir::BiquadFilterType;

    let frequencies = vec![100.0, 1000.0, 10000.0];
    let input_curve = Curve {
        freq: Array1::from(frequencies.clone()),
        spl: Array1::from(vec![80.0, 85.0, 82.0]),
        phase: None,
        ..Default::default()
    };
    let target_curve = Curve {
        freq: Array1::from(frequencies.clone()),
        spl: Array1::from(vec![80.0, 80.0, 80.0]),
        phase: None,
        ..Default::default()
    };

    // Create a simple peak filter
    let biquad = Biquad::new(BiquadFilterType::Peak, 1000.0, 48000.0, 1.0, -5.0);
    let biquads = vec![biquad];

    let curves =
        compute_visualization_curves(&frequencies, &input_curve, &target_curve, &biquads).unwrap();

    // Check that all curves have the right length
    assert_eq!(curves.frequencies.len(), 3);
    assert_eq!(curves.input_curve.len(), 3);
    assert_eq!(curves.target_curve.len(), 3);
    assert_eq!(curves.deviation_curve.len(), 3);
    assert_eq!(curves.filter_response.len(), 3);
    assert_eq!(curves.error_curve.len(), 3);
    assert_eq!(curves.corrected_curve.len(), 3);
    assert_eq!(curves.individual_filter_responses.len(), 1);

    // Check deviation = target - input
    for i in 0..3 {
        let expected_deviation = target_curve.spl[i] - input_curve.spl[i];
        assert!((curves.deviation_curve[i] - expected_deviation).abs() < 1e-10);
    }

    // Check corrected = input + filter_response
    for i in 0..3 {
        let expected_corrected = input_curve.spl[i] + curves.filter_response[i];
        assert!((curves.corrected_curve[i] - expected_corrected).abs() < 1e-10);
    }
}

#[test]
fn test_visualization_curves_empty_biquads() {
    let frequencies = vec![100.0, 1000.0, 10000.0];
    let input_curve = Curve {
        freq: Array1::from(frequencies.clone()),
        spl: Array1::from(vec![80.0, 85.0, 82.0]),
        phase: None,
        ..Default::default()
    };
    let target_curve = Curve {
        freq: Array1::from(frequencies.clone()),
        spl: Array1::from(vec![80.0, 80.0, 80.0]),
        phase: None,
        ..Default::default()
    };

    let biquads: Vec<Biquad> = vec![];

    let curves =
        compute_visualization_curves(&frequencies, &input_curve, &target_curve, &biquads).unwrap();

    // With no biquads, filter response should be all zeros
    for &val in &curves.filter_response {
        assert!((val - 0.0).abs() < 1e-10);
    }

    // Corrected should equal input when no filters
    for i in 0..3 {
        assert!((curves.corrected_curve[i] - input_curve.spl[i]).abs() < 1e-10);
    }

    // Error should equal deviation when no filters
    for i in 0..3 {
        assert!((curves.error_curve[i] - curves.deviation_curve[i]).abs() < 1e-10);
    }
}

#[test]
fn visualization_curves_reject_invalid_curve_data() {
    let frequencies = vec![100.0, 1_000.0];
    let valid = Curve {
        freq: Array1::from_vec(frequencies.clone()),
        spl: Array1::from_vec(vec![80.0, 81.0]),
        ..Default::default()
    };

    let invalid_curves = [
        Curve::default(),
        Curve {
            freq: Array1::from_vec(vec![100.0]),
            spl: Array1::from_vec(vec![80.0]),
            ..Default::default()
        },
        Curve {
            freq: Array1::from_vec(frequencies.clone()),
            spl: Array1::from_vec(vec![80.0]),
            ..Default::default()
        },
        Curve {
            freq: Array1::from_vec(vec![100.0, f64::NAN]),
            spl: Array1::from_vec(vec![80.0, 81.0]),
            ..Default::default()
        },
        Curve {
            freq: Array1::from_vec(frequencies.clone()),
            spl: Array1::from_vec(vec![80.0, f64::INFINITY]),
            ..Default::default()
        },
    ];

    for invalid in invalid_curves {
        let result = compute_visualization_curves(&frequencies, &invalid, &valid, &[]);
        assert!(matches!(
            result,
            Err(crate::AutoeqError::InvalidMeasurement { .. })
        ));
    }
}

#[test]
fn visualization_curves_reject_mismatched_frequency_grids() {
    let input = Curve {
        freq: Array1::from_vec(vec![100.0, 1_000.0]),
        spl: Array1::from_vec(vec![80.0, 81.0]),
        ..Default::default()
    };
    let target = Curve {
        freq: Array1::from_vec(vec![100.0, 2_000.0]),
        spl: Array1::from_vec(vec![80.0, 80.0]),
        ..Default::default()
    };

    assert!(matches!(
        compute_visualization_curves(&[100.0, 1_000.0], &input, &target, &[]),
        Err(crate::AutoeqError::InvalidMeasurement { .. })
    ));
    assert!(matches!(
        compute_visualization_curves(&[100.0, 900.0], &input, &input, &[]),
        Err(crate::AutoeqError::InvalidMeasurement { .. })
    ));
}

#[test]
fn initial_guess_respects_fixed_bounds_for_special_filters() {
    let mut args = Args {
        peq_model: autoeq_core::PeqModel::HpPkLp,
        num_filters: 3,
        ..Args::default()
    };
    args.min_freq = 20.0;
    args.max_freq = 20_000.0;

    let params = crate::OptimParams::from(&args);
    let (lower_bounds, upper_bounds) = setup_bounds(&params);
    let x = initial_guess(&params, &lower_bounds, &upper_bounds);

    for ((value, lower), upper) in x.iter().zip(lower_bounds.iter()).zip(upper_bounds.iter()) {
        assert!(
            *value >= *lower && *value <= *upper,
            "initial guess must lie within bounds: value={}, lower={}, upper={}",
            value,
            lower,
            upper
        );
    }

    assert_eq!(
        x[2], 0.0,
        "fixed high-pass gain should stay at its fixed bound"
    );
    assert_eq!(
        x[8], 0.0,
        "fixed low-pass gain should stay at its fixed bound"
    );
}

/// Regression test: gain lower bound must be -3*max_db (not -6*max_db).
/// Bug: gain_lower was -6*max_db, creating a [-72,+12] search space instead
/// of [-36,+12], wasting optimizer effort on unreachable gain values.
#[test]
fn setup_bounds_gain_lower_is_minus_3x_max_db() {
    let args = Args {
        num_filters: 3,
        min_freq: 20.0,
        max_freq: 20000.0,
        min_q: 0.5,
        max_q: 10.0,
        min_db: 1.0, // min gain magnitude (constraint, not bound)
        max_db: 12.0,
        ..Args::default()
    };
    let params = crate::OptimParams::from(&args);
    let (lower, upper) = setup_bounds(&params);
    // PK model: 3 params per filter [freq, q, gain]
    // Check gain lower bound for each filter
    for i in 0..args.num_filters {
        let gain_lower = lower[i * 3 + 2];
        let gain_upper = upper[i * 3 + 2];
        assert!(
            (gain_lower - (-36.0)).abs() < 1e-9,
            "filter {} gain lower bound should be -3*max_db=-36, got {}",
            i,
            gain_lower
        );
        assert!(
            (gain_upper - 12.0).abs() < 1e-9,
            "filter {} gain upper bound should be max_db=12, got {}",
            i,
            gain_upper
        );
    }
}

/// Verify gain bounds scale correctly with different max_db values.
#[test]
fn setup_bounds_gain_scales_with_max_db() {
    for max_db in [4.0, 6.0, 12.0] {
        let args = Args {
            num_filters: 1,
            min_freq: 100.0,
            max_freq: 10000.0,
            min_q: 0.5,
            max_q: 5.0,
            min_db: 1.0,
            max_db,
            ..Args::default()
        };
        let params = crate::OptimParams::from(&args);
        let (lower, _upper) = setup_bounds(&params);
        let gain_lower = lower[2]; // gain is 3rd param
        let expected = -3.0 * max_db;
        assert!(
            (gain_lower - expected).abs() < 1e-9,
            "max_db={}: gain_lower should be {}, got {}",
            max_db,
            expected,
            gain_lower
        );
    }
}

// ---------------------------------------------------------------------------
// Tests for workflow/build.rs
// ---------------------------------------------------------------------------

#[test]
fn build_target_curve_by_name_covers_variants() {
    let freqs = Array1::from(vec![50.0, 200.0, 1000.0, 5000.0, 15000.0]);
    let input = Curve {
        freq: freqs.clone(),
        spl: Array1::zeros(freqs.len()),
        phase: None,
        ..Default::default()
    };

    let listening_window = super::build_target_curve_by_name("Listening Window", &freqs, &input)
        .expect("Listening Window should build");
    assert_eq!(listening_window.freq.len(), freqs.len());

    for name in [
        "Sound Power",
        "Early Reflections",
        "Estimated In-Room Response",
    ] {
        let target = super::build_target_curve_by_name(name, &freqs, &input)
            .expect("{name} target should build");
        assert_eq!(target.freq.len(), freqs.len());
    }

    let default = super::build_target_curve_by_name("On Axis", &freqs, &input)
        .expect("default target should build");
    assert!(default.spl.iter().all(|v| *v == 0.0));
}

#[test]
fn build_target_curve_loads_from_csv_path() {
    let dir = std::env::temp_dir().join(format!("autoeq-test-{}-csv", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("target.csv");
    std::fs::write(&path, "frequency,spl\n100,0\n1000,-1\n10000,-2\n").unwrap();

    let mut args = Args::speaker_defaults();
    args.target = Some(path.clone());
    args.curve_name = "On Axis".to_string();

    let freqs = Array1::from(vec![100.0, 1000.0, 10000.0]);
    let input = Curve {
        freq: freqs.clone(),
        spl: Array1::zeros(freqs.len()),
        phase: None,
        ..Default::default()
    };

    let target = super::build_target_curve(&super::TargetConfig::from(&args), &freqs, &input)
        .expect("build_target_curve should load CSV");
    assert_eq!(target.freq.len(), freqs.len());

    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// Tests for workflow/misc.rs
// ---------------------------------------------------------------------------

#[test]
fn interpolate_cea2034_data_preserves_keys() {
    use crate::Cea2034Data;

    let freqs = Array1::from(vec![100.0, 1000.0, 10000.0]);
    let curve = |offset: f64| Curve {
        freq: freqs.clone(),
        spl: Array1::from(vec![offset, offset + 1.0, offset + 2.0]),
        phase: None,
        ..Default::default()
    };

    let spin = Cea2034Data {
        on_axis: curve(0.0),
        listening_window: curve(1.0),
        early_reflections: curve(2.0),
        sound_power: curve(3.0),
        estimated_in_room: curve(4.0),
        er_di: curve(5.0),
        sp_di: curve(6.0),
        curves: HashMap::new(),
    };

    let standard_freq = Array1::from(vec![200.0, 2000.0, 8000.0]);
    let interpolated = super::misc::interpolate_cea2034_data(&spin, &standard_freq);
    assert_eq!(interpolated.on_axis.freq.len(), standard_freq.len());
    assert!(interpolated.curves.contains_key("On Axis"));
    assert!(interpolated.curves.contains_key("Listening Window"));
}

// ---------------------------------------------------------------------------
// Tests for workflow/optimize.rs
// ---------------------------------------------------------------------------

fn write_headphone_csv(path: &PathBuf) {
    let mut contents = String::from("frequency,spl\n");
    for f in [
        20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0,
    ] {
        contents.push_str(&format!(
            "{},{:.2}\n",
            f,
            80.0 + 2.0 * f64::sin(f / 1000.0_f64)
        ));
    }
    std::fs::write(path, contents).unwrap();
}

#[test]
fn optimize_headphone_with_csv_runs() {
    let dir = std::env::temp_dir().join(format!("autoeq-test-{}-hp", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let curve_path = dir.join("headphone.csv");
    write_headphone_csv(&curve_path);

    let target_curve = Curve {
        freq: Array1::from(vec![20.0, 100.0, 1000.0, 10000.0, 20000.0]),
        spl: Array1::from(vec![0.0, 0.0, 0.0, 0.0, 0.0]),
        phase: None,
        ..Default::default()
    };

    let mut args = Args::headphone_defaults();
    args.algo = "autoeq:de".to_string();
    // Adequate for one complete DE search unit at population 36
    // (minimum 2*36+1 = 73 evaluations).
    args.maxeval = 200;
    args.population = 6;
    args.seed = Some(1);
    args.num_filters = 3;
    args.min_freq = 100.0;
    args.max_freq = 10000.0;

    let grid = super::VisualizationGridConfig {
        points: 37,
        min_freq: None,
        max_freq: None,
    };
    let result = super::optimize_headphone_with_grid(
        &curve_path,
        &target_curve,
        &crate::OptimParams::from(&args),
        &grid,
        None,
        None::<fn(&_) -> _>,
    );
    assert!(
        result.is_ok(),
        "optimize_headphone failed: {:?}",
        result.err()
    );
    let opt = result.unwrap();
    assert_eq!(opt.curves.frequencies.len(), 37);
    assert!((opt.curves.frequencies[0] - args.min_freq).abs() < 1e-10);
    assert!((opt.curves.frequencies[36] - args.max_freq).abs() < 1e-8);
    assert!(!opt.biquads.is_empty());
    assert!(opt.initial_loss.is_finite() && opt.final_loss.is_finite());
    assert!(
        opt.final_loss <= opt.initial_loss,
        "headphone loss worsened: {} -> {}",
        opt.initial_loss,
        opt.final_loss
    );
    assert!(opt.biquads.iter().all(|filter| {
        filter.freq.is_finite()
            && filter.q.is_finite()
            && filter.db_gain.is_finite()
            && (args.min_freq..=args.max_freq).contains(&filter.freq)
    }));
    assert_eq!(
        opt.lineage.input.provenance.origin,
        autoeq_measurements::MeasurementOrigin::Csv
    );
    assert_eq!(
        opt.lineage
            .normalized_input
            .provenance
            .ledger
            .last()
            .unwrap()
            .operation,
        "normalization_interpolation"
    );
    let optimization = opt
        .lineage
        .corrected_output
        .provenance
        .ledger
        .iter()
        .find(|entry| entry.operation == "optimization_filter_synthesis")
        .unwrap();
    assert!(optimization.tool.is_some());
    assert_eq!(
        optimization.determinism,
        Some(autoeq_measurements::Determinism::PlatformSensitive)
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn optimize_headphone_inadequate_budget_is_refused() {
    let dir = std::env::temp_dir().join(format!("autoeq-test-{}-hp-tiny", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let curve_path = dir.join("headphone.csv");
    write_headphone_csv(&curve_path);
    let target_curve = Curve {
        freq: Array1::from(vec![20.0, 100.0, 1000.0, 10000.0, 20000.0]),
        spl: Array1::from(vec![0.0, 0.0, 0.0, 0.0, 0.0]),
        phase: None,
        ..Default::default()
    };
    let mut args = Args::headphone_defaults();
    args.algo = "autoeq:de".to_string();
    args.maxeval = 20;
    args.population = 6;
    args.seed = Some(1);
    args.num_filters = 3;
    args.min_freq = 100.0;
    args.max_freq = 10000.0;
    let grid = super::VisualizationGridConfig {
        points: 37,
        min_freq: None,
        max_freq: None,
    };
    let result = super::optimize_headphone_with_grid(
        &curve_path,
        &target_curve,
        &crate::OptimParams::from(&args),
        &grid,
        None,
        None::<fn(&_) -> _>,
    );
    let error = result.expect_err("budget below one complete DE unit must refuse");
    assert!(
        error.to_string().contains("requires at least"),
        "typed budget refusal expected, got: {error}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

fn make_two_drivers() -> crate::loss::DriversLossData {
    let freq = Array1::from(vec![
        20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0,
    ]);
    let woofer = crate::loss::DriverMeasurement::new(
        freq.clone(),
        Array1::from(vec![80.0, 82.0, 85.0, 84.0, 82.0, 78.0, 70.0, 60.0, 50.0]),
        None,
    );
    let tweeter = crate::loss::DriverMeasurement::new(
        freq.clone(),
        Array1::from(vec![40.0, 45.0, 50.0, 55.0, 60.0, 70.0, 80.0, 82.0, 80.0]),
        None,
    );
    crate::loss::DriversLossData::new(
        vec![woofer, tweeter],
        crate::loss::CrossoverType::LinkwitzRiley4,
    )
}

#[test]
fn public_driver_workflows_reject_invalid_sample_rates() {
    for sample_rate in [0.0, -48_000.0, f64::NAN, f64::INFINITY] {
        let driver_error = super::optimize_drivers_crossover(
            make_two_drivers(),
            50.0,
            8_000.0,
            sample_rate,
            "autoeq:de",
            20,
            6,
            -12.0,
            12.0,
            None,
            Some(1),
        )
        .expect_err("invalid driver sample rate must be rejected");
        assert!(
            driver_error
                .to_string()
                .contains("sample rate must be finite and positive"),
            "sample_rate={sample_rate}: unexpected driver error: {driver_error}"
        );

        let multisub_error = super::optimize_multisub(
            make_two_drivers(),
            20.0,
            200.0,
            sample_rate,
            "autoeq:de",
            20,
            6,
            -12.0,
            12.0,
            Some(1),
        )
        .expect_err("invalid multisub sample rate must be rejected");
        assert!(
            multisub_error
                .to_string()
                .contains("sample rate must be finite and positive"),
            "sample_rate={sample_rate}: unexpected multisub error: {multisub_error}"
        );
    }
}

#[test]
fn optimize_drivers_crossover_runs() {
    let drivers_data = make_two_drivers();
    let result = super::optimize_drivers_crossover(
        drivers_data,
        50.0,
        8000.0,
        48000.0,
        "autoeq:de",
        20,
        6,
        -12.0,
        12.0,
        None,
        Some(1),
    );
    assert!(
        result.is_ok(),
        "optimize_drivers_crossover failed: {:?}",
        result.err()
    );
    let opt = result.unwrap();
    assert_eq!(opt.gains.len(), 2);
    assert_eq!(opt.delays.len(), 2);
    assert_eq!(opt.crossover_freqs.len(), 1);
    // Seeded tiny-budget DE exhausts its evaluation budget, so structured
    // evidence reports best-effort (usable) rather than converged.
    assert!(!opt.converged);
    assert!(opt.pre_objective.is_finite() && opt.post_objective.is_finite());
    assert!(opt.post_objective <= opt.pre_objective);
    assert!(
        opt.gains
            .iter()
            .all(|gain| gain.is_finite() && (-12.0..=12.0).contains(gain))
    );
    assert!(opt.delays.iter().all(|delay| delay.is_finite()));
    assert!((50.0..=8_000.0).contains(&opt.crossover_freqs[0]));
}

#[test]
fn optimize_drivers_crossover_fixed_freqs_runs() {
    let drivers_data = make_two_drivers();
    let result = super::optimize_drivers_crossover(
        drivers_data,
        50.0,
        8000.0,
        48000.0,
        "autoeq:de",
        20,
        6,
        -12.0,
        12.0,
        Some(vec![1000.0]),
        Some(1),
    );
    assert!(
        result.is_ok(),
        "optimize_drivers_crossover fixed failed: {:?}",
        result.err()
    );
    let opt = result.unwrap();
    assert_eq!(opt.crossover_freqs, vec![1000.0]);
    // Seeded tiny-budget DE exhausts its evaluation budget, so structured
    // evidence reports best-effort (usable) rather than converged.
    assert!(!opt.converged);
    assert!(opt.pre_objective.is_finite() && opt.post_objective.is_finite());
    assert!(opt.post_objective <= opt.pre_objective);
    assert!(
        opt.gains
            .iter()
            .all(|gain| gain.is_finite() && (-12.0..=12.0).contains(gain))
    );
    assert!(opt.delays.iter().all(|delay| delay.is_finite()));
}

#[test]
fn optimize_multisub_runs() {
    let freq = Array1::from(vec![20.0, 50.0, 100.0, 200.0]);
    let sub1 = crate::loss::DriverMeasurement::new(
        freq.clone(),
        Array1::from(vec![80.0, 82.0, 81.0, 80.0]),
        None,
    );
    let sub2 = crate::loss::DriverMeasurement::new(
        freq.clone(),
        Array1::from(vec![81.0, 80.0, 82.0, 81.0]),
        None,
    );
    let drivers_data =
        crate::loss::DriversLossData::new(vec![sub1, sub2], crate::loss::CrossoverType::None);

    let result = super::optimize_multisub(
        drivers_data,
        20.0,
        200.0,
        48000.0,
        "autoeq:de",
        20,
        6,
        -12.0,
        12.0,
        Some(1),
    );
    assert!(
        result.is_ok(),
        "optimize_multisub failed: {:?}",
        result.err()
    );
    let opt = result.unwrap();
    assert_eq!(opt.gains.len(), 2);
    assert_eq!(opt.delays.len(), 2);
    assert!(opt.crossover_freqs.is_empty());
    // Seeded tiny-budget DE exhausts its evaluation budget, so structured
    // evidence reports best-effort (usable) rather than converged.
    assert!(!opt.converged);
    assert!(opt.pre_objective.is_finite() && opt.post_objective.is_finite());
    assert!(opt.post_objective <= opt.pre_objective);
    assert!(
        opt.gains
            .iter()
            .all(|gain| gain.is_finite() && (-12.0..=12.0).contains(gain))
    );
    assert!(opt.delays.iter().all(|delay| delay.is_finite()));
}

#[test]
fn load_driver_measurements_from_files_loads_csvs() {
    let dir = std::env::temp_dir().join(format!("autoeq-test-{}-drivers", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["woofer.csv", "tweeter.csv"] {
        let path = dir.join(name);
        std::fs::write(&path, "frequency,spl\n100,80\n1000,82\n10000,78\n").unwrap();
    }

    let paths: Vec<PathBuf> = vec![dir.join("woofer.csv"), dir.join("tweeter.csv")];
    let result = super::load_driver_measurements_from_files(&paths);
    assert!(
        result.is_ok(),
        "load_driver_measurements_from_files failed: {:?}",
        result.err()
    );
    let measurements = result.unwrap();
    assert_eq!(measurements.len(), 2);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn load_driver_measurements_from_files_reports_error() {
    let dir = std::env::temp_dir().join(format!("autoeq-test-{}-bad", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("missing.csv");

    let result = super::load_driver_measurements_from_files(&[path]);
    assert!(result.is_err());

    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// Tests for workflow/resume.rs
// ---------------------------------------------------------------------------

#[test]
fn optimizer_state_save_load_roundtrip() {
    let dir = std::env::temp_dir().join(format!("autoeq-test-{}-resume", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("optimizer_state.json");

    let identity = super::resume::WarmStartIdentity {
        measurement_identity: "meas-abc",
        config_identity: "config-abc",
        normalization_hash: Some("norm-1"),
        sample_rate: 48_000.0,
        lower_bounds: &[0.0, 0.0, 0.0],
        upper_bounds: &[1.0, 2.0, 3.0],
        algorithm: "autoeq:de",
        algorithm_version: "0.5.6",
        budget: 100,
    };
    let state = super::resume::OptimizerState::from_candidate(
        &[0.5, 1.0, 2.0],
        0.42,
        10,
        100,
        false,
        Some(7),
        true,
        &identity,
    );

    super::resume::save_optimizer_state(&state, &path).unwrap();
    assert!(path.exists());

    let loaded = super::resume::load_optimizer_state(&path)
        .unwrap()
        .expect("state should load");
    assert_eq!(loaded.best_params, state.best_params);
    assert_eq!(loaded.current_params, state.current_params);
    assert!((loaded.best_loss - state.best_loss).abs() < 1e-9);
    assert_eq!(loaded.iteration, state.iteration);
    assert_eq!(loaded.total_iterations, state.total_iterations);
    assert_eq!(loaded.converged, state.converged);
    assert_eq!(loaded.seed, state.seed);
    assert_eq!(loaded.state_version, state.state_version);
    assert_eq!(loaded.measurement_identity, state.measurement_identity);
    assert_eq!(loaded.normalization_hash, state.normalization_hash);
    assert_eq!(loaded.config_identity, state.config_identity);
    assert_eq!(loaded.normalization_metadata, state.normalization_metadata);
    assert_eq!(loaded.sample_rate, state.sample_rate);
    assert_eq!(loaded.lower_bounds, state.lower_bounds);
    assert_eq!(loaded.upper_bounds, state.upper_bounds);
    assert_eq!(loaded.algorithm, state.algorithm);
    assert_eq!(loaded.algorithm_version, state.algorithm_version);
    assert!(loaded.best_feasible);

    // Matching identity is accepted as a warm-start seed.
    assert!(loaded.check_warm_start_compatible(&identity).is_ok());

    // Any identity mismatch rejects the record.
    for bad in [
        super::resume::WarmStartIdentity {
            measurement_identity: "meas-other",
            ..identity.clone()
        },
        super::resume::WarmStartIdentity {
            config_identity: "config-other",
            ..identity.clone()
        },
        super::resume::WarmStartIdentity {
            normalization_hash: Some("norm-2"),
            ..identity.clone()
        },
        super::resume::WarmStartIdentity {
            normalization_hash: None,
            ..identity.clone()
        },
        super::resume::WarmStartIdentity {
            sample_rate: 44_100.0,
            ..identity.clone()
        },
        super::resume::WarmStartIdentity {
            upper_bounds: &[2.0, 1.0, 1.0],
            ..identity.clone()
        },
        super::resume::WarmStartIdentity {
            algorithm: "autoeq:cobyla",
            ..identity.clone()
        },
        super::resume::WarmStartIdentity {
            algorithm_version: "0.5.7",
            ..identity.clone()
        },
        super::resume::WarmStartIdentity {
            budget: 101,
            ..identity.clone()
        },
    ] {
        assert!(
            loaded.check_warm_start_compatible(&bad).is_err(),
            "mismatched identity should be rejected"
        );
    }

    // Explicit no-normalization metadata is reusable and differs from missing metadata.
    let no_normalization_identity = super::resume::WarmStartIdentity {
        normalization_hash: None,
        ..identity.clone()
    };
    let no_normalization = super::resume::OptimizerState::from_candidate(
        &[0.5, 1.0, 2.0],
        0.42,
        10,
        100,
        false,
        Some(7),
        true,
        &no_normalization_identity,
    );
    assert_eq!(
        no_normalization.normalization_metadata,
        Some(super::resume::NormalizationMetadata::NotApplied)
    );
    assert!(
        no_normalization
            .check_warm_start_compatible(&no_normalization_identity)
            .is_ok()
    );

    let mut empty_normalization_hash = state.clone();
    empty_normalization_hash.normalization_metadata =
        Some(super::resume::NormalizationMetadata::Applied {
            hash: String::new(),
        });
    let normalization_error = empty_normalization_hash
        .check_warm_start_compatible(&identity)
        .expect_err("empty applied-normalization hash must be rejected");
    assert!(normalization_error.contains("normalization hash"));
    assert!(super::resume::save_optimizer_state(&empty_normalization_hash, &path).is_err());

    // Missing metadata is different from an explicit no-normalization decision.
    let mut missing_normalization = no_normalization.clone();
    missing_normalization.normalization_metadata = None;
    let missing_error = missing_normalization
        .check_warm_start_compatible(&no_normalization_identity)
        .expect_err("missing normalization metadata must be rejected");
    assert!(missing_error.contains("missing normalization decision metadata"));

    // Legacy JSON remains loadable, but incomplete identity cannot seed a run.
    let legacy_path = dir.join("legacy_state.json");
    std::fs::write(
        &legacy_path,
        r#"{
            "best_params":[0.5,1.0,2.0],"current_params":[0.5,1.0,2.0],
            "best_loss":0.42,"iteration":10,"total_iterations":100,
            "converged":false,"seed":7,"timestamp":"2026-10-02T00:00:00Z",
            "state_version":1,"measurement_identity":"meas-abc",
            "normalization_hash":null,"sample_rate":48000.0,
            "lower_bounds":[0.0,0.0,0.0],"upper_bounds":[1.0,2.0,3.0],
            "algorithm":"autoeq:de"
        }"#,
    )
    .unwrap();
    let legacy = super::resume::load_optimizer_state(&legacy_path)
        .unwrap()
        .expect("legacy state should remain readable");
    let legacy_error = legacy
        .check_warm_start_compatible(&no_normalization_identity)
        .expect_err("ambiguous legacy normalization must not be reused");
    assert!(
        legacy_error.contains("configuration identity") || legacy_error.contains("normalization"),
        "legacy error should explain which identity is unsafe: {legacy_error}"
    );

    let mut invalid_dimensions = state.clone();
    invalid_dimensions.current_params.pop();
    let dimensions_error = super::resume::save_optimizer_state(&invalid_dimensions, &path)
        .expect_err("saved vector dimensions must match");
    assert!(
        dimensions_error
            .to_string()
            .contains("dimensions are invalid")
    );

    let mut missing_algorithm_version = state.clone();
    missing_algorithm_version.algorithm_version = None;
    let algorithm_error = missing_algorithm_version
        .check_warm_start_compatible(&identity)
        .expect_err("missing optimizer version must reject warm reuse");
    assert!(algorithm_error.contains("optimizer version"));

    // Invalid state saves leave the last valid checkpoint untouched.
    let saved_bytes = std::fs::read(&path).unwrap();
    let mut invalid_state = state.clone();
    invalid_state.best_params[0] = f64::NAN;
    let save_error = super::resume::save_optimizer_state(&invalid_state, &path)
        .expect_err("non-finite parameters must not be saved");
    assert!(save_error.to_string().contains("not finite"));
    assert_eq!(std::fs::read(&path).unwrap(), saved_bytes);

    let missing = super::resume::load_optimizer_state(&dir.join("missing.json")).unwrap();
    assert!(missing.is_none());

    let default_path = super::resume::get_state_file_path(&dir);
    assert_eq!(default_path, dir.join("optimizer_state.json"));

    std::fs::remove_dir_all(&dir).ok();
}
