//! I/O-free measurement descriptors shared by model and loader crates.


#[path = "measurement_contracts/estimated_position.rs"]
mod estimated_position;
#[path = "measurement_contracts/inline_measurement.rs"]
mod inline_measurement;
#[path = "measurement_contracts/measurement_multiple.rs"]
mod measurement_multiple;
#[path = "measurement_contracts/measurement_provenance.rs"]
mod measurement_provenance;
#[path = "measurement_contracts/measurement_ref.rs"]
mod measurement_ref;
#[path = "measurement_contracts/measurement_single.rs"]
mod measurement_single;
#[path = "measurement_contracts/measurement_source.rs"]
mod measurement_source;
#[path = "measurement_contracts/helpers.rs"]
mod helpers;
#[path = "measurement_contracts/spinorama_bundle.rs"]
mod spinorama_bundle;
#[cfg(test)]
#[path = "measurement_contracts/tests.rs"]
mod tests;
#[path = "measurement_contracts/types.rs"]
mod types;
#[path = "measurement_contracts/verified_fixed_capture_projection.rs"]
mod verified_fixed_capture_projection;

pub use estimated_position::*;
pub use inline_measurement::*;
pub use measurement_multiple::*;
pub use measurement_provenance::*;
pub use measurement_ref::*;
pub use measurement_single::*;
pub use measurement_source::*;
pub use helpers::*;
pub use spinorama_bundle::*;
pub use types::*;
pub use verified_fixed_capture_projection::*;
