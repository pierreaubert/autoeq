//! Portable SHA-256 binding for a JSON payload and a declared graph identity.
//!
//! The caller selects the payload. Graph consumers omit the decision ledger
//! when binding a delivered graph. Commissioning reports bind their complete
//! comparison payload. The digest verifies content consistency.
//!
//! Version 1 starts with the UTF-8 algorithm name and a zero byte, followed by
//! the encoded graph identity string and payload. Null and booleans have the
//! tags `n`, `t`, and `f`. Integers carry `i`, ASCII decimal and a final `;`.
//! Floating numbers carry `d` and eight big-endian IEEE-754 binary64 bytes.
//! Strings carry `s`, a big-endian u64 UTF-8 byte count and the bytes.
//! Arrays and objects carry `a` or `o`, a big-endian u64 element or pair count,
//! and their encoded contents. Object keys sort in Unicode scalar order.
//! Array order, numeric type and signed floating zero are significant.
//! `scripts/src/payload_binding.py` implements the same encoding for Python.

// Rust guideline compliant 2026-10-09

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Versioned, format-independent digest codec for delivered JSON values.
pub const PAYLOAD_BINDING_ALGORITHM: &str = "sha256-json-typed-v1";

/// Remove volatile wall-clock fields before content-identity hashing.
///
/// `metadata.timestamp` records the emission moment (provenance), not the
/// delivered DSP. Hashing it would make every run's fingerprint unique even
/// when the content is bit-identical, defeating cross-run comparison and
/// golden baselines. The shipped output keeps its timestamp; only the hash
/// input is normalized. Both identity paths ([`PayloadBinding::new`] and
/// `decision_ledger::canonical_value_identity`) and the Python mirror
/// (`scripts/src/payload_binding.py::payload_digest`) apply this policy so
/// binders and verifiers agree.
///
/// Volatile set (minimal, by evidence): `metadata.timestamp` only. No other
/// wall-clock or per-process value reaches the delivered payload.
pub fn strip_volatile_identity_fields(value: &mut Value) {
    if let Some(metadata) = value.get_mut("metadata")
        && let Some(object) = metadata.as_object_mut()
    {
        object.remove("timestamp");
    }
}

/// Binding between a delivered payload and its existing decision graph identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PayloadBinding {
    /// Exact encoding version; unknown versions cannot authorize report claims.
    pub algorithm: String,
    /// Existing graph identity used by all final decision records.
    pub graph_identity: String,
    /// SHA-256 over the typed payload encoding and graph identity.
    pub sha256: String,
}

impl PayloadBinding {
    /// Bind an already serialized payload, excluding its decision ledger.
    ///
    /// Volatile wall-clock fields are normalized out of the hash input (see
    /// [`strip_volatile_identity_fields`]); the caller's payload is untouched.
    pub fn new(payload: &Value, graph_identity: &str) -> Self {
        let mut hash = Sha256::new();
        hash.update(PAYLOAD_BINDING_ALGORITHM.as_bytes());
        hash.update([0]);
        encode(&mut hash, &Value::String(graph_identity.to_owned()));
        let mut normalized = payload.clone();
        strip_volatile_identity_fields(&mut normalized);
        encode(&mut hash, &normalized);
        Self {
            algorithm: PAYLOAD_BINDING_ALGORITHM.to_owned(),
            graph_identity: graph_identity.to_owned(),
            sha256: hash
                .finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect(),
        }
    }

    /// Recompute the binding; supplied labels alone never establish agreement.
    pub fn matches(&self, payload: &Value, graph_identity: &str) -> bool {
        !graph_identity.is_empty() && *self == Self::new(payload, graph_identity)
    }
}

fn encode(hash: &mut Sha256, value: &Value) {
    match value {
        Value::Null => hash.update(b"n"),
        Value::Bool(true) => hash.update(b"t"),
        Value::Bool(false) => hash.update(b"f"),
        Value::Number(number) if number.is_i64() || number.is_u64() => {
            hash.update(b"i");
            hash.update(number.to_string().as_bytes());
            hash.update(b";");
        }
        Value::Number(number) => {
            hash.update(b"d");
            // serde_json Number is a finite binary64 or an integer in this API.
            hash.update(
                number
                    .as_f64()
                    .expect("JSON number is representable")
                    .to_be_bytes(),
            );
        }
        Value::String(text) => {
            hash.update(b"s");
            hash.update((text.len() as u64).to_be_bytes());
            hash.update(text.as_bytes());
        }
        Value::Array(values) => {
            hash.update(b"a");
            hash.update((values.len() as u64).to_be_bytes());
            for value in values {
                encode(hash, value);
            }
        }
        Value::Object(values) => {
            hash.update(b"o");
            hash.update((values.len() as u64).to_be_bytes());
            let mut keys: Vec<_> = values.keys().collect();
            keys.sort();
            for key in keys {
                encode(hash, &Value::String(key.clone()));
                encode(hash, &values[key]);
            }
        }
    }
}
