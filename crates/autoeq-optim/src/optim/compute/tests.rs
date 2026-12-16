#[cfg(test)]
thread_local! {
    pub(super) static RESPONSE_COMPUTATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) mod smoothness_penalty_edge_tests {
    use super::super::compute_smoothness_penalty;
    use crate::SmoothnessPenaltyConfig;
    use ndarray::Array1;

    #[test]
    fn smoothness_penalty_short_array_returns_zero() {
        let y = Array1::from_vec(vec![1.0, 2.0]);
        let freqs = Array1::from_vec(vec![100.0, 200.0]);
        let cfg = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            ..Default::default()
        };
        assert_eq!(
            compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg),
            0.0
        );
    }

    #[test]
    fn smoothness_penalty_mismatched_lengths_returns_zero() {
        let y = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let freqs = Array1::from_vec(vec![100.0, 200.0]);
        let cfg = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            ..Default::default()
        };
        assert_eq!(
            compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg),
            0.0
        );
    }

    #[test]
    fn smoothness_penalty_negative_or_zero_freqs_skipped() {
        let freqs = Array1::from_vec(vec![0.0, 100.0, 200.0, 300.0]);
        let y = Array1::from_vec(vec![0.0, 0.0, 1.0, 0.0]);
        let cfg = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            ..Default::default()
        };
        let p = compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg);
        assert!(p.is_finite() && p >= 0.0);
    }

    #[test]
    fn smoothness_penalty_is_invariant_to_log_grid_density() {
        let evaluate = |count| {
            let frequencies = Array1::<f64>::logspace(10.0, 1.0, 4.0, count);
            let response = frequencies.mapv(|frequency| frequency.ln().powi(2));
            compute_smoothness_penalty(
                &response,
                &frequencies,
                10.0,
                10_000.0,
                &SmoothnessPenaltyConfig {
                    tv2_weight: 1.0,
                    exponent: 2.0,
                    ..Default::default()
                },
            )
        };

        let coarse = evaluate(17);
        let dense = evaluate(257);
        assert!(coarse > 0.0 && dense > 0.0);
        assert!(
            (coarse - dense).abs() <= 1e-10 * coarse.max(dense),
            "coarse={coarse}, dense={dense}"
        );
    }

    #[test]
    fn smoothness_penalty_custom_exponent() {
        let n = 50;
        let freqs = Array1::<f64>::logspace(10.0, 1.0, 4.0, n);
        let y = freqs.mapv(|f| 2.0 * (f.log10() * 10.0).sin());
        let cfg1 = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            exponent: 1.5,
            ..Default::default()
        };
        let cfg2 = SmoothnessPenaltyConfig {
            tv2_weight: 1.0,
            exponent: 2.0,
            ..Default::default()
        };
        let p1 = compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg1);
        let p2 = compute_smoothness_penalty(&y, &freqs, 20.0, 20000.0, &cfg2);
        assert!(p1 > 0.0 && p2 > 0.0);
        assert!(
            p2 > p1 * 0.5,
            "exponent=2.0 should produce comparable or larger penalty than 1.5"
        );
    }

}

#[cfg(test)]
pub(super) mod multi_objective_and_base_fitness_tests {
    
    
    
    
    
    
    
    use ndarray::Array1;
    
    

    fn freqs() -> Array1<f64> {
        Array1::from_vec(vec![100.0, 200.0, 400.0, 800.0, 1600.0])
    }

}
