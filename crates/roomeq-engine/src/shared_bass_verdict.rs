//! Standalone shared-bass coherence and gain-convention guards.
//!
//! Isolated versus shared-bass inputs stay distinct: redirected-bass and LFE
//! gain conventions are never merged, and correlated shared-bass summation is
//! checked against the ideal coherent gain prediction.

// Rust guideline compliant 2026-02-21

/// Failure returned when shared-bass summation or convention inputs are invalid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditError(pub String);

impl std::fmt::Display for AuditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "shared-bass check failed: {}", self.0)
    }
}

impl std::error::Error for AuditError {}

/// Ideal coherent summation gain of `equal_sources` equal in-phase sources
/// in dB: 20 log10(n) (F03).
pub fn coherent_sum_gain_db(equal_sources: u32) -> f64 {
    f64::from(equal_sources).log10() * 20.0
}

/// Outcome of a shared-bass summation check.
#[derive(Debug, Clone, PartialEq)]
pub enum SummationVerdict {
    /// Measured sum matches the coherent prediction within tolerance.
    Consistent {
        /// Measured minus expected sum in dB.
        delta_db: f64,
    },
    /// Measured sum falls short: cancellation flagged, never clamped into
    /// a good score.
    CancellationFlagged {
        /// Expected minus measured sum in dB.
        deficit_db: f64,
    },
    /// Measured sum exceeds the coherent prediction beyond tolerance.
    ExcessFlagged {
        /// Measured minus expected sum in dB.
        excess_db: f64,
    },
}

/// Check correlated shared-bass inputs against the coherent summation prediction.
///
/// # Errors
/// Returns an error if the inputs or their difference are not finite, or if
/// the tolerance is negative.
pub fn check_shared_bass_summation(
    expected_sum_db: f64,
    measured_sum_db: f64,
    tolerance_db: f64,
) -> Result<SummationVerdict, AuditError> {
    if !expected_sum_db.is_finite() || !measured_sum_db.is_finite() {
        return Err(AuditError(String::from("summation levels must be finite")));
    }
    if !tolerance_db.is_finite() || tolerance_db < 0.0 {
        return Err(AuditError(String::from(
            "summation tolerance must be finite and nonnegative",
        )));
    }
    let delta = measured_sum_db - expected_sum_db;
    if !delta.is_finite() {
        return Err(AuditError(String::from(
            "summation difference must be finite",
        )));
    }
    if delta < -tolerance_db {
        Ok(SummationVerdict::CancellationFlagged { deficit_db: -delta })
    } else if delta > tolerance_db {
        Ok(SummationVerdict::ExcessFlagged { excess_db: delta })
    } else {
        Ok(SummationVerdict::Consistent { delta_db: delta })
    }
}

/// Bass gain convention: redirected bass and LFE gains are never merged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BassGainConvention {
    /// Low-frequency-effects channel gain.
    #[default]
    Lfe,
    /// Redirected (bass-managed) gain.
    Redirected,
}

/// Combine two bass gains only when their conventions match. Mixing LFE and
/// redirected conventions is rejected instead of silently summed.
pub fn merge_bass_gains(
    first_db: f64,
    first_convention: BassGainConvention,
    second_db: f64,
    second_convention: BassGainConvention,
) -> Result<f64, AuditError> {
    if !first_db.is_finite() || !second_db.is_finite() {
        return Err(AuditError(String::from("bass gains must be finite")));
    }
    if first_convention != second_convention {
        return Err(AuditError(format!(
            "refusing to merge {first_convention:?} and {second_convention:?} bass gains"
        )));
    }
    Ok(first_db + second_db)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_opposed_shared_bass_detected() {
        // F03: two equal coherent sources sum to 20 log10(2); opposite
        // polarity flags cancellation instead of a good score.
        let expected = coherent_sum_gain_db(2);
        assert!((expected - 6.020599913279624).abs() < 1e-9);
        assert_eq!(coherent_sum_gain_db(1), 0.0);
        let consistent =
            check_shared_bass_summation(expected, expected - 0.1, 0.5).expect("valid check");
        assert!(matches!(consistent, SummationVerdict::Consistent { .. }));
        let opposed = check_shared_bass_summation(expected, -40.0, 0.5).expect("valid check");
        match opposed {
            SummationVerdict::CancellationFlagged { deficit_db } => {
                assert!(deficit_db > 40.0);
            }
            SummationVerdict::Consistent { .. } | SummationVerdict::ExcessFlagged { .. } => {
                panic!("opposed shared bass must flag cancellation, never consistency")
            }
        }
        // Shared conventions combine; LFE and redirected gains never merge.
        assert_eq!(
            merge_bass_gains(3.0, BassGainConvention::Lfe, 2.0, BassGainConvention::Lfe)
                .expect("same convention"),
            5.0
        );
        assert!(
            merge_bass_gains(
                3.0,
                BassGainConvention::Lfe,
                2.0,
                BassGainConvention::Redirected
            )
            .is_err()
        );
    }
}
