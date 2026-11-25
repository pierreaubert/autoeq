//! Decision ledger access to the portable payload binding.

#[doc(inline)]
pub use autoeq_core::payload_binding::{
    PAYLOAD_BINDING_ALGORITHM, PayloadBinding, strip_volatile_identity_fields,
};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn roadmap_correction_payload_binding_checks_content_and_numeric_types() {
        let value = json!({"unicode": "é𝄞", "small": 1e-20, "large": u64::MAX,
            "nested": [null, true, false, -0.0, 1.0, -7]});
        let binding = PayloadBinding::new(&value, "graph-1");
        // Independently encoded by Python; shared regression vector, not an
        // acoustic/reference-model validation claim.
        assert_eq!(
            binding.sha256,
            "ea5287ff38c712e5de32deb7ce8ecdc89c8d9309eb30dd35e2c6616c7a75c029"
        );
        assert!(binding.matches(&value, "graph-1"));
        assert!(!binding.matches(&value, "graph-2"));
        let mut changed = value.clone();
        changed["nested"][4] = json!(1);
        assert!(!binding.matches(&changed, "graph-1"));
        changed = value.clone();
        changed["nested"][3] = json!(0.0);
        assert!(!binding.matches(&changed, "graph-1"));
        let mut unsupported = binding.clone();
        unsupported.algorithm = "unknown".to_owned();
        assert!(!unsupported.matches(&value, "graph-1"));
    }

    #[test]
    fn roadmap_identity_ignores_emission_timestamp_but_binds_content() {
        let early =
            json!({"channels": {"L": 1.0}, "metadata": {"timestamp": "2026-01-01T00:00:00+00:00"}});
        let late =
            json!({"channels": {"L": 1.0}, "metadata": {"timestamp": "2026-12-31T23:59:59+00:00"}});
        let binding = PayloadBinding::new(&early, "graph-1");
        // Timestamp-only drift keeps the binding: same content, same digest.
        assert!(binding.matches(&late, "graph-1"));
        assert_eq!(binding.sha256, PayloadBinding::new(&late, "graph-1").sha256);
        // Content drift still breaks the binding.
        let mut changed = late.clone();
        changed["channels"]["L"] = json!(2.0);
        assert!(!binding.matches(&changed, "graph-1"));
        // The FNV fingerprint path applies the same normalization.
        assert_eq!(
            crate::decision_ledger::canonical_value_identity(&early).fingerprint,
            crate::decision_ledger::canonical_value_identity(&late).fingerprint
        );
    }
}
