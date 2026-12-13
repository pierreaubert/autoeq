//! Deterministic seeded fuzz tests for `roomeq-engine`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use autoeq_core::Curve;
use ndarray::Array1;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use roomeq_engine::analysis::crossover_utils::compute_lr24_crossover_responses;
use roomeq_engine::analysis::frequency_grid::is_valid_frequency_grid;
use roomeq_engine::analysis::spatial_robustness::try_spatial_std_dev;
use roomeq_engine::analysis::temporal_targets::{
    max_acceptable_decay_time_checked, q_for_decay_time, temporal_severity,
};
use roomeq_engine::analysis::time_align::find_arrival_time_samples;
use roomeq_engine::analysis::virtual_binaural::resample_linear;
use roomeq_engine::fir_design::{FirPhase, generate_fir_from_response_checked};
use roomeq_engine::ir_acoustics::{measured_early_reflections, measured_octave_t60};
use roomeq_engine::mixed_crossover::fir_bulk_delay_ms;
use roomeq_engine::phase_alignment::interpolate_curve_complex;
use roomeq_engine::summation_search::{DelayEntry, DelayLedger, SearchGrid, search_summation};

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xE061_F005_0000_0007);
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
        9 => rng.random_range(0.01..40_000.0),
        _ => rng.random_range(-10.0..10.0),
    }
}

#[test]
fn fuzz_delay_ledger_and_summation_search_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let mut ledger = DelayLedger {
            common_latency_s: adv_f64(&mut rng),
            entries: vec![
                DelayEntry {
                    label: "L".into(),
                    delay_s: adv_f64(&mut rng),
                    sample_rate_hz: adv_f64(&mut rng),
                },
                DelayEntry {
                    label: "Sub".into(),
                    delay_s: adv_f64(&mut rng),
                    sample_rate_hz: adv_f64(&mut rng),
                },
            ],
        };
        let _ = ledger.validate();
        let _ = ledger.apply_advance("Sub", adv_f64(&mut rng));
        let _ = ledger.apply_advance("Missing", adv_f64(&mut rng));

        let n = rng.random_range(0..=16);
        let freqs: Vec<f64> = (0..n).map(|_| adv_f64(&mut rng)).collect();
        let m_mag: Vec<f64> = (0..n).map(|_| adv_f64(&mut rng)).collect();
        let m_ph: Vec<f64> = (0..n).map(|_| adv_f64(&mut rng)).collect();
        let s_mag: Vec<f64> = (0..n).map(|_| adv_f64(&mut rng)).collect();
        let s_ph: Vec<f64> = (0..n).map(|_| adv_f64(&mut rng)).collect();
        let grid = SearchGrid {
            delays_s: vec![adv_f64(&mut rng), adv_f64(&mut rng)],
            gains_db: vec![adv_f64(&mut rng)],
            include_polarity_inversion: rng.random_bool(0.5),
        };
        let _ = search_summation(
            &freqs,
            &m_mag,
            &m_ph,
            &s_mag,
            &s_ph,
            [adv_f64(&mut rng), adv_f64(&mut rng)],
            &grid,
        );
    }
}

#[test]
fn fuzz_fir_phase_binaural_and_ir_acoustics_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let taps: Vec<f64> = (0..rng.random_range(0..=64))
            .map(|_| adv_f64(&mut rng))
            .collect();
        let _ = fir_bulk_delay_ms(&taps, adv_f64(&mut rng), adv_f64(&mut rng));
        let _ = resample_linear(&taps, adv_f64(&mut rng), adv_f64(&mut rng));

        let n = rng.random_range(0..=24);
        let freq = Array1::from_vec((0..n).map(|_| adv_f64(&mut rng)).collect());
        let spl = Array1::from_vec((0..n).map(|_| adv_f64(&mut rng)).collect());
        let phase = Some(Array1::from_vec(
            (0..n).map(|_| adv_f64(&mut rng)).collect(),
        ));
        let curve = Curve {
            freq: freq.clone(),
            spl,
            phase,
            ..Default::default()
        };

        let _ = is_valid_frequency_grid(&freq);
        let _ = interpolate_curve_complex(&curve, &freq);
        let _ = try_spatial_std_dev(std::slice::from_ref(&curve));
        let _ = generate_fir_from_response_checked(
            &curve,
            adv_f64(&mut rng),
            rng.random_range(0..=64),
            FirPhase::Linear,
        );
        let _ = compute_lr24_crossover_responses(&freq, adv_f64(&mut rng), 48_000.0);

        let _ = max_acceptable_decay_time_checked(adv_f64(&mut rng), rng.random_bool(0.5));
        let _ = q_for_decay_time(adv_f64(&mut rng), adv_f64(&mut rng));
        let _ = temporal_severity(adv_f64(&mut rng), adv_f64(&mut rng), rng.random_bool(0.5));

        let samples: Vec<f32> = (0..rng.random_range(0..=128))
            .map(|_| adv_f64(&mut rng) as f32)
            .collect();
        let _ = find_arrival_time_samples(&samples, 48_000, Some(adv_f64(&mut rng)));
        let _ = measured_early_reflections(&samples, 48_000.0);
        let _ = measured_octave_t60(&samples, 48_000.0);
    }
}
