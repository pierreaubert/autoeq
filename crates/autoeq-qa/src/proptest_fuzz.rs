//! Property-based and deterministic seeded fuzz tests for `autoeq-qa`.
//!
//! Kept as a `#[cfg(test)]` module inside `src/` so `autoeq-qa` preserves its
//! `autotests = false` and `expected_rust_test_target_count: 12` manifest contract.

use super::*;
use num_complex::Complex64;
use proptest::prelude::*;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    ProptestConfig::with_cases(cases)
}

fn fuzz_rng() -> (ChaCha8Rng, usize) {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0x0A0A_F005_0000_000E);
    let iters = std::env::var("FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(256);
    (ChaCha8Rng::seed_from_u64(seed), iters)
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn rel_error_zero_on_equality_nonnegative_and_exact_ratio(
        a in -1e6_f64..1e6,
        b in -1e6_f64..1e6,
    ) {
        prop_assert_eq!(rel_error(a, a), 0.0);
        let e = rel_error(a, b);
        if b == 0.0 {
            if a == 0.0 {
                prop_assert_eq!(e, 0.0);
            } else {
                prop_assert!(e.is_infinite() && e.is_sign_positive());
            }
        } else {
            prop_assert!(e.is_finite() && e >= 0.0);
            let expected = ((a - b) / b).abs();
            prop_assert!((e - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn rel_error_is_scale_invariant_away_from_zero(
        a in 1.0_f64..1e4,
        b in 1.0_f64..1e4,
        scale in 1.0_f64..1e3,
    ) {
        let e1 = rel_error(a, b);
        let e2 = rel_error(a * scale, b * scale);
        prop_assert!((e1 - e2).abs() < 1e-9, "not scale invariant: {e1} vs {e2}");
    }

    #[test]
    fn complex_rel_error_zero_on_equality_nonnegative_and_scale_invariant(
        ar in -1e4_f64..1e4,
        ai in -1e4_f64..1e4,
        br in 1.0_f64..1e4,
        bi in -1e4_f64..1e4,
        scale in 1.0_f64..1e3,
    ) {
        let a = Complex64::new(ar, ai);
        let b = Complex64::new(br, bi);
        prop_assert_eq!(complex_rel_error(a, a), 0.0);
        let e1 = complex_rel_error(a, b);
        let e2 = complex_rel_error(a * scale, b * scale);
        prop_assert!(e1.is_finite() && e1 >= 0.0);
        prop_assert!((e1 - e2).abs() < 1e-9, "complex_rel_error not scale invariant: {e1} vs {e2}");
    }
}

#[test]
fn fuzz_qa_error_metrics_and_reference_lookup_no_panic() {
    let (mut rng, iters) = fuzz_rng();
    let dir = tempfile::tempdir().expect("tempdir");

    let adv = |rng: &mut ChaCha8Rng| -> f64 {
        match rng.random_range(0..10) {
            0 => 0.0,
            1 => -0.0,
            2 => f64::NAN,
            3 => f64::INFINITY,
            4 => f64::NEG_INFINITY,
            5 => f64::MIN_POSITIVE,
            6 => 1e308,
            _ => rng.random_range(-1e6..1e6),
        }
    };

    for _ in 0..iters {
        let a = adv(&mut rng);
        let b = adv(&mut rng);
        let _ = rel_error(a, b);
        let ca = Complex64::new(adv(&mut rng), adv(&mut rng));
        let cb = Complex64::new(adv(&mut rng), adv(&mut rng));
        let _ = complex_rel_error(ca, cb);

        let name: String = (0..rng.random_range(0..=16))
            .map(|_| (rng.random_range(b'a'..=b'z')) as char)
            .collect();
        let _ = reference_with(&name, dir.path());
    }
}
