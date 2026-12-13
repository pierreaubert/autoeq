//! Deterministic seeded fuzz tests for `autoeq-measurements`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use autoeq_core::Curve;
use autoeq_measurements::cea2034::{
    SpinoramaBundleBuilder, bayesian_room_residual, compute_pir_from_lw_er_sp, lfx,
    octave_intervals, score,
};
use autoeq_measurements::mic_phase_calibration::MicPhaseCalibration;
use autoeq_measurements::read::{
    parse_rew_header, read_curve_from_csv, read_stereo_curves_from_csv, sanitize_dir_name,
};
use autoeq_measurements::timing::{
    ClockCorrectionMethod, ReferenceMarker, apply_clock_correction, fit_clock_markers,
};
use ndarray::Array1;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xAEAD_F005_0000_0002);
    let iters = std::env::var("FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256);
    (ChaCha8Rng::seed_from_u64(seed), iters)
}

fn adv_f64(rng: &mut ChaCha8Rng) -> f64 {
    match rng.random_range(0..14) {
        0 => 0.0,
        1 => -0.0,
        2 => f64::NAN,
        3 => f64::INFINITY,
        4 => f64::NEG_INFINITY,
        5 => f64::MIN_POSITIVE,
        6 => 1e308,
        7 => -1e308,
        8 => rng.random_range(-200.0..200.0),
        9 => rng.random_range(0.01..50_000.0),
        _ => rng.random_range(-10.0..10.0),
    }
}

fn adv_bytes(rng: &mut ChaCha8Rng, max_len: usize) -> Vec<u8> {
    let len = rng.random_range(0..=max_len);
    (0..len).map(|_| rng.random::<u8>()).collect()
}

fn adv_csv(rng: &mut ChaCha8Rng) -> Vec<u8> {
    if rng.random_bool(0.35) {
        return adv_bytes(rng, 256);
    }
    let mut s = String::new();
    let lines = rng.random_range(0..20);
    for l in 0..lines {
        if l == 0 && rng.random_bool(0.5) {
            s.push_str("* REW header\nfreq,spl,phase\n");
            continue;
        }
        let cols = rng.random_range(0..5);
        for c in 0..cols {
            if c > 0 {
                s.push(if rng.random_bool(0.7) { ',' } else { '\t' });
            }
            match rng.random_range(0..6) {
                0 => s.push_str(&format!("{:.3}", adv_f64(rng))),
                1 => s.push_str("NaN"),
                2 => s.push_str("inf"),
                3 => s.push_str("abc"),
                4 => s.push_str(""),
                _ => s.push_str(&format!("{}", rng.random_range(1..20_000))),
            }
        }
        s.push('\n');
    }
    s.into_bytes()
}

#[test]
fn fuzz_csv_and_rew_and_plotly_parsers_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("fuzz.csv");

    for _ in 0..iters {
        let data = adv_csv(&mut rng);
        std::fs::write(&path, &data).expect("write fuzz csv");
        let _ = read_curve_from_csv(&path);
        let _ = read_stereo_curves_from_csv(&path);

        let text = String::from_utf8_lossy(&data);
        let _ = parse_rew_header(&text);
        let _ = sanitize_dir_name(&text);
    }
}

#[test]
fn fuzz_clock_and_mic_calibration_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let n = rng.random_range(0..=10);
        let markers: Vec<ReferenceMarker> = (0..n)
            .map(|_| ReferenceMarker {
                reference_time_s: adv_f64(&mut rng),
                observed_time_s: adv_f64(&mut rng),
            })
            .collect();
        if let Ok(fit) = fit_clock_markers(&markers) {
            let samples: Vec<f64> = (0..rng.random_range(0..=64))
                .map(|_| adv_f64(&mut rng))
                .collect();
            let _ = apply_clock_correction(
                &samples,
                adv_f64(&mut rng),
                &fit,
                ClockCorrectionMethod::LinearResample,
            );
        }

        let m = rng.random_range(0..=16);
        let cal = MicPhaseCalibration {
            freq: Array1::from_vec((0..m).map(|_| adv_f64(&mut rng)).collect()),
            mag_db: Array1::from_vec((0..m).map(|_| adv_f64(&mut rng)).collect()),
            phase_deg: Array1::from_vec((0..m).map(|_| adv_f64(&mut rng)).collect()),
            coherence: Array1::from_vec((0..m).map(|_| adv_f64(&mut rng)).collect()),
        };
        let mut curve = Curve {
            freq: Array1::from_vec(
                (0..rng.random_range(0..=16))
                    .map(|_| adv_f64(&mut rng))
                    .collect(),
            ),
            spl: Array1::from_vec(
                (0..rng.random_range(0..=16))
                    .map(|_| adv_f64(&mut rng))
                    .collect(),
            ),
            phase: None,
            ..Default::default()
        };
        if curve.freq.len() == curve.spl.len() {
            let _ = cal.apply_to_curve(&mut curve);
        }
    }
}

#[test]
fn fuzz_cea2034_and_spinorama_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let n = rng.random_range(1..=32);
        let freq = Array1::from_vec(
            (0..n)
                .map(|i| 20.0 * (1000.0_f64).powf(i as f64 / n.max(2) as f64))
                .collect(),
        );
        let on = Array1::from_vec((0..n).map(|_| adv_f64(&mut rng)).collect());
        let lw = Array1::from_vec((0..n).map(|_| adv_f64(&mut rng)).collect());
        let er = Array1::from_vec((0..n).map(|_| adv_f64(&mut rng)).collect());
        let sp = Array1::from_vec((0..n).map(|_| adv_f64(&mut rng)).collect());

        let pir = compute_pir_from_lw_er_sp(&lw, &er, &sp);
        let _ = lfx(&freq, &lw, &sp);
        let intervals = octave_intervals(2, &freq);
        let _ = score(&freq, &intervals, &on, &lw, &sp, &pir);

        let mk = |spl: Array1<f64>| Curve {
            freq: freq.clone(),
            spl,
            phase: None,
            ..Default::default()
        };
        let room_curve = mk(on.clone());
        let pir_curve = mk(pir);
        if let Ok(bundle) = SpinoramaBundleBuilder::new()
            .on_axis(mk(on))
            .listening_window(mk(lw))
            .early_reflections(mk(er))
            .sound_power(mk(sp))
            .build()
        {
            let _ = bayesian_room_residual(&room_curve, &pir_curve, &bundle, adv_f64(&mut rng));
        }
    }
}
