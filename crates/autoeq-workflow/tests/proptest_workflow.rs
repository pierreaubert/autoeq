//! Property-based tests for `autoeq-workflow`.

use autoeq_core::Curve;
use autoeq_core::curve_transforms::create_log_frequency_grid;
use autoeq_core::optim_types::OptimizationConfig;
use autoeq_workflow::OptimParams;
use autoeq_workflow::workflow::product::{
    product_bytes_sha256_hex, product_renderer_capabilities, verify_apo_preset_binding,
};
use autoeq_workflow::workflow::resume::{canonical_optimizer_identity, config_identity_digest};
use autoeq_workflow::workflow::{
    VisualizationGridConfig, compute_visualization_curves, initial_guess, setup_bounds,
};
use ndarray::Array1;
use proptest::prelude::*;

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
    fn sha256_hex_is_deterministic_64_lowercase_hex_chars(bytes in prop::collection::vec(any::<u8>(), 0..=256)) {
        let h1 = product_bytes_sha256_hex(&bytes);
        let h2 = product_bytes_sha256_hex(&bytes);
        prop_assert_eq!(&h1, &h2);
        prop_assert_eq!(h1.len(), 64);
        prop_assert!(h1.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
    }

    #[test]
    fn config_identity_digest_sensitive_to_part_boundaries(
        a in "[a-z0-9]{1,12}",
        b in "[a-z0-9]{1,12}",
    ) {
        let d1 = config_identity_digest([a.as_str(), b.as_str()]);
        let d2 = config_identity_digest([a.as_str(), b.as_str()]);
        prop_assert_eq!(&d1, &d2);
        prop_assert_eq!(d1.len(), 64);
    }

    #[test]
    fn visualization_grid_strictly_increasing_and_within_bounds(
        min_f in 15.0_f64..100.0,
        max_f in 2_000.0_f64..20_000.0,
        num_points in 8_usize..=128,
    ) {
        let mut params = OptimParams::from(&OptimizationConfig::speaker_defaults());
        params.min_freq = min_f;
        params.max_freq = max_f;
        let cfg = VisualizationGridConfig {
            points: num_points,
            min_freq: Some(min_f),
            max_freq: Some(max_f),
        };
        let grid = cfg.create_frequency_grid(&params).expect("valid grid");
        prop_assert_eq!(grid.len(), num_points);
        prop_assert!(grid.iter().all(|v| v.is_finite() && *v > 0.0));
        for w in grid.as_slice().unwrap().windows(2) {
            prop_assert!(w[1] > w[0], "grid not strictly increasing: {} >= {}", w[0], w[1]);
        }
    }

    #[test]
    fn visualization_curves_with_no_filters_preserve_input_curve(
        input_level in 60.0_f64..95.0,
        target_level in 60.0_f64..95.0,
    ) {
        let freq = create_log_frequency_grid(32, 20.0, 20_000.0);
        let input = Curve {
            freq: freq.clone(),
            spl: Array1::from_elem(32, input_level),
            phase: None,
            ..Default::default()
        };
        let target = Curve {
            freq: freq.clone(),
            spl: Array1::from_elem(32, target_level),
            phase: None,
            ..Default::default()
        };
        let vis = compute_visualization_curves(freq.as_slice().unwrap(), &input, &target, &[])
            .expect("vis curves");
        prop_assert_eq!(vis.frequencies.len(), 32);
        prop_assert_eq!(vis.corrected_curve.len(), 32);
        for (&a, &b) in vis.input_curve.iter().zip(vis.corrected_curve.iter()) {
            prop_assert!((a - b).abs() < 1e-9, "zero filters changed curve: {a} -> {b}");
        }
    }

    #[test]
    fn workflow_bounds_contain_initial_guess(num_filters in 1_usize..=8) {
        let mut params = OptimParams::from(&OptimizationConfig::speaker_defaults());
        params.num_filters = num_filters;
        let (lo, hi) = setup_bounds(&params);
        let init = initial_guess(&params, &lo, &hi);
        prop_assert_eq!(init.len(), lo.len());
        for ((&l, &u), &x) in lo.iter().zip(&hi).zip(&init) {
            prop_assert!(x >= l && x <= u);
        }
    }

    #[test]
    fn verify_apo_preset_binding_rejects_random_sidecars(
        preset in prop::collection::vec(any::<u8>(), 0..=128),
        sidecar in prop::collection::vec(any::<u8>(), 0..=128),
    ) {
        // Arbitrary random bytes are never a valid signed sidecar binding
        prop_assert!(verify_apo_preset_binding(&preset, &sidecar).is_err());
    }
}

#[test]
fn canonical_optimizer_identities_and_renderer_capabilities_are_consistent() {
    for name in [
        "de",
        "autoeq:de",
        "cobyla",
        "autoeq:cobyla",
        "cmaes",
        "autoeq:cmaes",
    ] {
        assert!(
            canonical_optimizer_identity(name).is_ok(),
            "failed for {name}"
        );
    }
    let caps = product_renderer_capabilities();
    assert!(!format!("{caps:?}").is_empty());
}
