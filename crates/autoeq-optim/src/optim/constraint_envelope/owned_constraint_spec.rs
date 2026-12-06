
use super::constraint_spec::ConstraintSpec;
use super::helpers::VALIDATED_SUBDIVISIONS_PER_BIN;
use super::helpers::policy_local_q_knots;

/// Owned constraint spec built from optimizer params and objective envelopes.
///
/// [`ConstraintSpec`] borrows its knots; this owner carries the
/// policy-derived local-Q knots so dispatchers and engine emission share
/// one spec-building path instead of drifting apart.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OwnedConstraintSpec {
    /// Global Q cap applied with the local envelope (`+inf` disables).
    pub global_max_q: f64,
    /// Local Q caps as owned `(frequency_hz, max_q)` knots.
    pub local_q_knots: Option<Vec<(f64, f64)>>,
    /// Dense-grid subdivisions per coarse bin.
    pub subdivisions_per_bin: usize,
}

impl OwnedConstraintSpec {
    /// Build the enforcement spec from optimizer params.
    ///
    /// The global cap is `params.max_q`; local caps come from the
    /// frequency-Q policy when declared. Composite knots fall back to the
    /// objective's own gain envelopes inside [`constrain_candidate`], so an
    /// absent envelope everywhere keeps legacy results.
    ///
    /// # Errors
    ///
    /// Returns a description when the global cap or the policy knots are
    /// incoherent.
    pub fn from_params(params: &crate::OptimParams) -> Result<Self, String> {
        if params.max_q.is_nan() || params.max_q <= 0.0 {
            return Err(format!(
                "constraint spec needs a finite positive global_max_q or +inf (got {})",
                params.max_q
            ));
        }
        let local_q_knots = match &params.frequency_q_policy {
            Some(policy) => policy_local_q_knots(policy, params.max_q)?,
            None => None,
        };
        Ok(Self {
            global_max_q: params.max_q,
            local_q_knots,
            subdivisions_per_bin: VALIDATED_SUBDIVISIONS_PER_BIN,
        })
    }

    /// Borrow this owner as a [`ConstraintSpec`].
    pub fn as_spec(&self) -> ConstraintSpec<'_> {
        ConstraintSpec {
            global_max_q: self.global_max_q,
            local_q_knots: self.local_q_knots.as_deref(),
            boost_knots: None,
            cut_knots: None,
            subdivisions_per_bin: self.subdivisions_per_bin,
        }
    }
}
