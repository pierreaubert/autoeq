//! Deterministic, I/O-free transforms over canonical frequency-response curves.


#[path = "curve_transforms/interpolate.rs"]
mod interpolate;
#[path = "curve_transforms/log_frequency_integral.rs"]
mod log_frequency_integral;
#[path = "curve_transforms/helpers.rs"]
mod helpers;
#[path = "curve_transforms/normalize.rs"]
mod normalize;
#[path = "curve_transforms/psychoacoustic_smoothing_config.rs"]
mod psychoacoustic_smoothing_config;
#[path = "curve_transforms/resolution_magnitude_basis.rs"]
mod resolution_magnitude_basis;
#[path = "curve_transforms/smooth.rs"]
mod smooth;
#[cfg(test)]
#[path = "curve_transforms/tests.rs"]
mod tests;

pub use interpolate::*;
pub use helpers::*;
pub use normalize::*;
pub use psychoacoustic_smoothing_config::*;
pub use resolution_magnitude_basis::*;
pub use smooth::*;
