//! Deterministic seeded fuzz tests for `autoeq-workflow`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use autoeq_core::Curve;
use autoeq_core::optim_types::OptimizationConfig;
use autoeq_workflow::OptimParams;
use autoeq_workflow::workflow::exact_resume::{ExactOptimizerState, load_exact_optimizer_state};
use autoeq_workflow::workflow::product::verify_apo_preset_binding;
use autoeq_workflow::workflow::resume::{
    OptimizerState, canonical_optimizer_identity, load_optimizer_state,
};
use autoeq_workflow::workflow::{VisualizationGridConfig, compute_visualization_curves};
use ndarray::Array1;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xAF0F_F005_0000_0004);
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
        7 => rng.random_range(10.0..25_000.0),
        _ => rng.random_range(-50.0..50.0),
    }
}

fn rand_bytes(rng: &mut ChaCha8Rng, max_len: usize) -> Vec<u8> {
    let len = rng.random_range(0..=max_len);
    (0..len).map(|_| rng.random::<u8>()).collect()
}

#[test]
fn fuzz_resume_and_sidecar_parsers_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let dir = tempfile::tempdir().expect("tempdir");
    let state_path = dir.path().join("state.json");
    let exact_path = dir.path().join("exact.json");

    for _ in 0..iters {
        let bytes = rand_bytes(&mut rng, 512);
        let sidecar = rand_bytes(&mut rng, 512);
        let _ = verify_apo_preset_binding(&bytes, &sidecar);
        let _ = serde_json::from_slice::<OptimizerState>(&bytes);
        let _ = serde_json::from_slice::<ExactOptimizerState>(&bytes);

        std::fs::write(&state_path, &bytes).expect("write state");
        let _ = load_optimizer_state(&state_path);
        std::fs::write(&exact_path, &bytes).expect("write exact");
        let _ = load_exact_optimizer_state(&exact_path);

        let s = String::from_utf8_lossy(&bytes);
        let _ = canonical_optimizer_identity(&s);
    }
}

#[test]
fn fuzz_visualization_grid_and_curves_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let params = OptimParams::from(&OptimizationConfig::speaker_defaults());
    for _ in 0..iters {
        let cfg = VisualizationGridConfig {
            points: rng.random_range(0..=32),
            min_freq: Some(adv_f64(&mut rng)),
            max_freq: Some(adv_f64(&mut rng)),
        };
        let _ = cfg.create_frequency_grid(&params);

        let n = rng.random_range(0..=16);
        let freqs: Vec<f64> = (0..n).map(|_| adv_f64(&mut rng)).collect();
        let m = rng.random_range(0..=16);
        let input = Curve {
            freq: Array1::from_vec((0..m).map(|_| adv_f64(&mut rng)).collect()),
            spl: Array1::from_vec((0..m).map(|_| adv_f64(&mut rng)).collect()),
            phase: None,
            ..Default::default()
        };
        let target = Curve {
            freq: Array1::from_vec((0..m).map(|_| adv_f64(&mut rng)).collect()),
            spl: Array1::from_vec((0..m).map(|_| adv_f64(&mut rng)).collect()),
            phase: None,
            ..Default::default()
        };
        let _ = compute_visualization_curves(&freqs, &input, &target, &[]);
    }
}
