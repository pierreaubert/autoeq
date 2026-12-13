//! Deterministic seeded fuzz tests for `autoeq-report-native`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use autoeq_report_native::{
    FieldSeatRecaptureInput, FieldVerificationDiff, compute_field_verification_diff,
    load_saved_bundle,
};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xAE9A_F005_0000_000B);
    let iters = std::env::var("FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256);
    (ChaCha8Rng::seed_from_u64(seed), iters)
}

fn adv_f64(rng: &mut ChaCha8Rng) -> f64 {
    match rng.random_range(0..12) {
        0 => 0.0,
        1 => -0.0,
        2 => f64::NAN,
        3 => f64::INFINITY,
        4 => f64::NEG_INFINITY,
        5 => 1e308,
        6 => -1e308,
        7 => rng.random_range(15.0..20_000.0),
        _ => rng.random_range(-40.0..100.0),
    }
}

fn rand_bytes(rng: &mut ChaCha8Rng, max_len: usize) -> Vec<u8> {
    let len = rng.random_range(0..=max_len);
    (0..len).map(|_| rng.random::<u8>()).collect()
}

#[test]
fn fuzz_field_verification_and_bundle_loader_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let dir = tempfile::tempdir().expect("tempdir");
    let bundle_file = dir.path().join("fuzz_bundle.json");

    for _ in 0..iters {
        let n_seats = rng.random_range(0..=3);
        let mut seats = Vec::with_capacity(n_seats);
        for s in 0..n_seats {
            let n = rng.random_range(0..=24);
            seats.push(FieldSeatRecaptureInput {
                seat_id: format!("s{s}"),
                is_reserved_seat: rng.random_bool(0.4),
                freqs_hz: (0..n).map(|_| adv_f64(&mut rng)).collect(),
                predicted_post_spl_db: (0..rng.random_range(0..=24))
                    .map(|_| adv_f64(&mut rng))
                    .collect(),
                recaptured_post_spl_db: (0..rng.random_range(0..=24))
                    .map(|_| adv_f64(&mut rng))
                    .collect(),
                pre_eq_spl_db: None,
                target_spl_db: None,
                pre_modal_t30_s: Some(adv_f64(&mut rng)),
                predicted_post_modal_t30_s: Some(adv_f64(&mut rng)),
                recaptured_post_modal_t30_s: Some(adv_f64(&mut rng)),
            });
        }
        let _ = compute_field_verification_diff(&seats);

        let bytes = rand_bytes(&mut rng, 512);
        let _ = serde_json::from_slice::<FieldSeatRecaptureInput>(&bytes);
        let _ = serde_json::from_slice::<FieldVerificationDiff>(&bytes);
        std::fs::write(&bundle_file, &bytes).expect("write fuzz file");
        let _ = load_saved_bundle(&bundle_file);
    }
}
