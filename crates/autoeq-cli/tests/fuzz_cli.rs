//! Deterministic seeded fuzz tests for `autoeq-cli`.
//!
//! Configure with `FUZZ_SEED` (u64) and `FUZZ_ITERS` (usize, default 256).

use autoeq_cli::cli::{Args, validate_args};
use clap::Parser;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xC110_F005_0000_0005);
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
        5 => -100.0,
        6 => 1e9,
        _ => rng.random_range(0.01..30_000.0),
    }
}

#[test]
fn fuzz_cli_parser_and_validator_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let known_flags = [
        "--num-filters",
        "--min-freq",
        "--max-freq",
        "--min-q",
        "--max-q",
        "--min-db",
        "--max-db",
        "--algo",
        "--loss",
        "--peq-model",
        "--sample-rate",
        "--maxeval",
        "--seed",
        "--speaker",
        "--curve",
        "--target",
        "--smooth",
        "--smooth-n",
    ];
    for _ in 0..iters {
        let argc = rng.random_range(0..=12);
        let mut argv = vec!["autoeq".to_string()];
        for _ in 0..argc {
            match rng.random_range(0..4) {
                0 => argv.push(known_flags[rng.random_range(0..known_flags.len())].to_string()),
                1 => argv.push(format!("{}", adv_f64(&mut rng))),
                2 => argv.push(format!("{}", rng.random_range(-5_i64..50_i64))),
                _ => {
                    let len = rng.random_range(0..=16);
                    let s: String = (0..len)
                        .map(|_| (rng.random_range(33_u8..126_u8)) as char)
                        .collect();
                    argv.push(s);
                }
            }
        }
        if let Ok(mut parsed) = Args::try_parse_from(&argv) {
            parsed.apply_preset();
            let _ = validate_args(&parsed);
            let _ = parsed.effective_peq_model();
            let _ = parsed.resolved_search_budget();
        }
    }
}

#[test]
fn fuzz_args_validate_adversarial_floats_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    for _ in 0..iters {
        let mut args = if rng.random_bool(0.5) {
            Args::speaker_defaults()
        } else {
            Args::headphone_defaults()
        };
        args.min_freq = adv_f64(&mut rng);
        args.max_freq = adv_f64(&mut rng);
        args.min_q = adv_f64(&mut rng);
        args.max_q = adv_f64(&mut rng);
        args.min_db = adv_f64(&mut rng);
        args.max_db = adv_f64(&mut rng);
        args.sample_rate = adv_f64(&mut rng);
        args.num_filters = rng.random_range(0..=64);
        let _ = validate_args(&args);
    }
}
