//! Property-based tests for `autoeq-cli` argument validation, presets, and display helpers.
//! (Complements `property_tests.rs`.)

use autoeq_cli::cli::{
    Args, render_algorithm_list, render_peq_model_list, render_strategy_list, validate_args,
};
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
    fn reversed_frequency_bounds_fail_validation(
        lo in 20.0_f64..10_000.0,
        span in 1.0_f64..5_000.0,
    ) {
        let mut args = Args::speaker_defaults();
        args.min_freq = lo + span;
        args.max_freq = lo;
        prop_assert!(validate_args(&args).is_err());
    }

    #[test]
    fn reversed_q_bounds_fail_validation(
        lo in 0.2_f64..5.0,
        span in 0.1_f64..5.0,
    ) {
        let mut args = Args::speaker_defaults();
        args.min_q = lo + span;
        args.max_q = lo;
        prop_assert!(validate_args(&args).is_err());
    }

    #[test]
    fn valid_speaker_and_headphone_ranges_pass_validation(
        num_filters in 1_usize..=16,
        min_freq in 20.0_f64..100.0,
        max_freq in 5_000.0_f64..20_000.0,
        min_q in 0.2_f64..2.0,
        max_q in 3.0_f64..12.0,
        max_db in 1.0_f64..18.0,
    ) {
        let mut args = Args::speaker_defaults();
        args.num_filters = num_filters;
        args.min_freq = min_freq;
        args.max_freq = max_freq;
        args.min_q = min_q;
        args.max_q = max_q;
        args.min_db = 0.25;
        args.max_db = max_db;
        prop_assert!(validate_args(&args).is_ok(), "unexpected error: {:?}", validate_args(&args));
    }
}

#[test]
fn display_lists_are_nonempty_and_deterministic() {
    assert_eq!(render_algorithm_list(), render_algorithm_list());
    assert!(!render_algorithm_list().is_empty());
    assert_eq!(render_strategy_list(), render_strategy_list());
    assert!(!render_strategy_list().is_empty());
    assert_eq!(render_peq_model_list(), render_peq_model_list());
    assert!(!render_peq_model_list().is_empty());
}
