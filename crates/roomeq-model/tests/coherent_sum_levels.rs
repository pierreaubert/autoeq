// Rust guideline compliant 2026-10-09

use roomeq_model::synthetic::spatial::{CoherentSum, coherent_sum_db};

#[test]
fn coherent_sums_are_relative_to_source_level() {
    let sum = coherent_sum_db(-300.0, -300.0, 0.0).unwrap();
    let CoherentSum::Constructive { db, .. } = sum else {
        panic!("two in-phase sources must not be classified as cancellation");
    };
    assert!((db - (-300.0 + 20.0 * 2.0_f64.log10())).abs() < 1e-10);
    assert!(matches!(
        coherent_sum_db(-300.0, -300.0, 180.0).unwrap(),
        CoherentSum::Cancellation { .. }
    ));
}

#[test]
fn unrepresentable_pressure_is_rejected() {
    assert!(coherent_sum_db(10_000.0, 10_000.0, 0.0).is_err());
    assert!(coherent_sum_db(-10_000.0, -10_000.0, 0.0).is_err());
}
