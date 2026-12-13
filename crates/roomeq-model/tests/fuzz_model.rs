//! Deterministic seeded fuzz tests for `roomeq-model`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use autoeq_core::Curve;
use ndarray::Array1;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use roomeq_model::quality::{
    AggregationOrder, OutputHeadroomInput, QualityEvaluationConfig, TemporalQualityEvidence,
    aggregate_seat_bin, assess_output_headroom, evaluate_acoustic_quality, fit_t60,
    hilbert_envelope, schroeder_decay_db, schroeder_frequency_hz, step_response, worst_tail_mean,
};
use roomeq_model::{DspGraph, RoomConfig, SystemConfig};

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xA00E_F005_0000_0006);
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

fn rand_bytes(rng: &mut ChaCha8Rng, max_len: usize) -> Vec<u8> {
    let len = rng.random_range(0..=max_len);
    (0..len).map(|_| rng.random::<u8>()).collect()
}

#[test]
fn fuzz_serde_deserializers_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let seeds = [
        b"{}".as_slice(),
        b"{\"version\":\"1.0\",\"channels\":{}}".as_slice(),
        b"{\"speakers\":{},\"optimizer\":{}}".as_slice(),
    ];
    for i in 0..iters {
        let bytes = if i < seeds.len() {
            seeds[i].to_vec()
        } else if rng.random_bool(0.4) {
            let mut b = seeds[rng.random_range(0..seeds.len())].to_vec();
            for _ in 0..rng.random_range(1..=6) {
                if !b.is_empty() {
                    let idx = rng.random_range(0..b.len());
                    b[idx] ^= rng.random::<u8>();
                }
            }
            b
        } else {
            rand_bytes(&mut rng, 512)
        };
        let _ = serde_json::from_slice::<RoomConfig>(&bytes);
        let _ = serde_json::from_slice::<DspGraph>(&bytes);
        let _ = serde_json::from_slice::<SystemConfig>(&bytes);
    }
}

#[test]
fn fuzz_quality_metrics_and_ir_helpers_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let _ = schroeder_frequency_hz(adv_f64(&mut rng), adv_f64(&mut rng));

        let n = rng.random_range(0..=32);
        let vals: Vec<f64> = (0..n).map(|_| adv_f64(&mut rng)).collect();
        let _ = worst_tail_mean(&vals, adv_f64(&mut rng));
        let _ = aggregate_seat_bin(
            std::slice::from_ref(&vals),
            &vals,
            AggregationOrder::BinsThenSeats,
        );
        let _ = aggregate_seat_bin(
            std::slice::from_ref(&vals),
            &vals,
            AggregationOrder::SeatsThenBins,
        );

        let _ = step_response(&vals);
        let _ = hilbert_envelope(&vals);
        let decay = schroeder_decay_db(&vals);
        let _ = fit_t60(&vals, &decay, adv_f64(&mut rng), adv_f64(&mut rng));

        let _ = assess_output_headroom(
            adv_f64(&mut rng),
            &OutputHeadroomInput {
                output_name: "L".to_string(),
                true_peak_dbfs: Some(adv_f64(&mut rng)),
                demand_db_spl: None,
                amplifier_limit_db_spl: None,
                driver_limit_db_spl: None,
            },
        );

        let m = rng.random_range(0..=24);
        let freq: Vec<f64> = (0..m).map(|i| 20.0 + (i as f64) * 100.0).collect();
        let spl: Vec<f64> = (0..m).map(|_| adv_f64(&mut rng)).collect();
        let phase = if rng.random_bool(0.5) {
            Some(Array1::from_vec(
                (0..m).map(|_| adv_f64(&mut rng)).collect(),
            ))
        } else {
            None
        };
        let c = Curve {
            freq: Array1::from_vec(freq),
            spl: Array1::from_vec(spl),
            phase,
            ..Default::default()
        };
        let cfg = QualityEvaluationConfig {
            min_freq_hz: adv_f64(&mut rng),
            max_freq_hz: adv_f64(&mut rng),
            schroeder_hz: Some(adv_f64(&mut rng)),
            normalize_level: rng.random_bool(0.5),
        };
        let _ = evaluate_acoustic_quality(
            std::slice::from_ref(&c),
            std::slice::from_ref(&c),
            &[],
            &[],
            None,
            cfg,
            TemporalQualityEvidence::default(),
        );
    }
}
