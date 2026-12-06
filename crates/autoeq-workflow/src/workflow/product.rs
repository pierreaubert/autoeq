//! Product-oriented speaker and headphone preparation with separate source,
//! target, measurement-rig, and device-profile declarations.


use sha2::{Digest, Sha256};
use std::path::Path;

#[path = "product/consts.rs"]
mod consts;
#[path = "product/default.rs"]
mod default;
#[path = "product/device_profile.rs"]
mod device_profile;
#[path = "product/device_range.rs"]
mod device_range;
#[path = "product/load.rs"]
mod load;
#[path = "product/helpers.rs"]
mod helpers;
#[path = "product/prepared_product.rs"]
mod prepared_product;
#[path = "product/product_renderer.rs"]
mod product_renderer;
#[path = "product/product_renderer_refusal_code.rs"]
mod product_renderer_refusal_code;
#[path = "product/profiled.rs"]
mod profiled;
#[path = "product/publish.rs"]
mod publish;
#[path = "product/read_mod.rs"]
mod read_mod;
#[path = "product/required.rs"]
mod required;
#[path = "product/target_profile.rs"]
mod target_profile;
#[cfg(test)]
#[path = "product/tests.rs"]
mod tests;
#[path = "product/types.rs"]
mod types;
#[path = "product/validate.rs"]
mod validate;
#[path = "product/write.rs"]
mod write;

pub use consts::*;
pub use device_profile::*;
pub use device_range::*;
pub use prepared_product::*;
pub use product_renderer::*;
pub use product_renderer_refusal_code::*;
pub use profiled::*;
pub use publish::*;
pub use target_profile::*;
pub use types::*;

/// Return the current versioned product renderer capability report.
pub fn product_renderer_capabilities() -> ProductRendererCapabilities {
    ProductRendererCapabilities {
        schema_version: PRODUCT_RENDERER_CAPABILITIES_SCHEMA_VERSION,
        renderers: [
            ProductRenderer::EqualizerApo,
            ProductRenderer::RmeTotalMix,
            ProductRenderer::AppleAu,
        ]
        .into_iter()
        .map(ProductRenderer::capability)
        .collect(),
    }
}

/// Return the lowercase SHA-256 digest of product output bytes.
pub fn product_bytes_sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Verify that an APO provenance sidecar is bound to these exact preset bytes.
/// Call this before trusting the sidecar's device or realized-filter metadata.
/// The check validates content identity; it does not make two-file publication
/// power-loss atomic.
///
/// # Errors
///
/// Returns an error when the sidecar is malformed, lacks a preset digest, or
/// is bound to different preset bytes.
pub fn verify_apo_preset_binding(preset_bytes: &[u8], sidecar_bytes: &[u8]) -> Result<(), String> {
    let sidecar: serde_json::Value = serde_json::from_slice(sidecar_bytes)
        .map_err(|error| format!("invalid product provenance sidecar: {error}"))?;
    let recorded_hash = sidecar
        .get("apo_serialization")
        .and_then(|serialization| serialization.get("preset_sha256"))
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "product sidecar has no APO preset SHA-256 binding".to_owned())?;
    let actual_hash = product_bytes_sha256_hex(preset_bytes);
    if recorded_hash != actual_hash {
        return Err("product sidecar SHA-256 does not match the APO preset bytes".into());
    }
    Ok(())
}

/// Convenience: return the CSV target path when a caller needs to report its
/// source separately from the measurement path.
pub fn product_target_path(target: &ProductTarget) -> Option<&Path> {
    match target {
        ProductTarget::Csv { path, .. } => Some(path),
        ProductTarget::Named { .. } => None,
    }
}
