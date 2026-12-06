// Rust guideline compliant 2026-10-09

use roomeq_engine::shared_bass_verdict::{SummationVerdict, check_shared_bass_summation};

#[test]
fn levels_outside_tolerance_are_not_consistent() {
    let excess = check_shared_bass_summation(6.0, 12.0, 0.5).unwrap();
    assert!(matches!(
        excess,
        SummationVerdict::ExcessFlagged { excess_db: 6.0 }
    ));
    let deficit = check_shared_bass_summation(6.0, 0.0, 0.5).unwrap();
    assert!(matches!(
        deficit,
        SummationVerdict::CancellationFlagged { .. }
    ));
    for measured in [5.5, 6.0, 6.5] {
        assert!(matches!(
            check_shared_bass_summation(6.0, measured, 0.5).unwrap(),
            SummationVerdict::Consistent { .. }
        ));
    }
    assert!(check_shared_bass_summation(-f64::MAX, f64::MAX, 0.5).is_err());
}
