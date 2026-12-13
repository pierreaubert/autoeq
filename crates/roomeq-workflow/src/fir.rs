//! Target resolution for engine-owned FIR correction design.

use autoeq_measurements::Curve;
use roomeq_model::{OptimizerConfig, TargetCurveConfig};
use std::error::Error;

pub(crate) fn resolve_fir_target_curve(
    measurement: &Curve,
    config: &OptimizerConfig,
    target_config: Option<&TargetCurveConfig>,
) -> Result<Curve, Box<dyn Error>> {
    let resources = roomeq_engine::eq::EqResources {
        target: crate::prepare_eq_target(target_config)?,
        impulse_response: None,
        capture: None,
        external_per_bin_weights: None,
    };
    Ok(roomeq_engine::fir::prepared_fir_target_curve(
        measurement,
        config.active_correction_band(),
        &resources,
    ))
}

pub fn generate_fir_correction(
    measurement: &Curve,
    config: &OptimizerConfig,
    target_config: Option<&TargetCurveConfig>,
    sample_rate: f64,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let target = resolve_fir_target_curve(measurement, config, target_config)?;
    let settings = roomeq_engine::fir::FirDesignSettings::from_optimizer_config(config)?;
    roomeq_engine::fir::generate_fir_correction_prepared(
        measurement,
        &settings,
        &target,
        sample_rate,
    )
}

pub fn generate_fir_correction_with_gd_target(
    measurement: &Curve,
    config: &OptimizerConfig,
    target_config: Option<&TargetCurveConfig>,
    sample_rate: f64,
    gd_target: Option<&roomeq_engine::gd_opt::GdAlignmentTarget>,
    channel_index: usize,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let target = resolve_fir_target_curve(measurement, config, target_config)?;
    let settings = roomeq_engine::fir::FirDesignSettings::from_optimizer_config(config)?;
    roomeq_engine::fir::generate_fir_correction_with_gd_target_prepared(
        measurement,
        &settings,
        &target,
        sample_rate,
        gd_target,
        channel_index,
    )
}

pub use roomeq_engine::fir::{
    FirDesignSettings, FirPhase, apply_gd_delay_to_fir_coefficients,
    generate_fir_correction_prepared, generate_fir_correction_with_gd_target_prepared,
};

#[cfg(test)]
mod tests {
    use ndarray::Array1;

    use super::*;

    #[test]
    fn default_target_is_prepared_in_memory() {
        let measurement = Curve {
            freq: Array1::from_vec(vec![20.0, 100.0, 1000.0]),
            spl: Array1::from_vec(vec![70.0, 80.0, 90.0]),
            ..Default::default()
        };
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 1000.0,
            ..Default::default()
        };
        let target = resolve_fir_target_curve(&measurement, &config, None).unwrap();
        let expected_level = roomeq_engine::analysis::response_metrics::mean_response_in_range(
            &measurement,
            config.min_freq,
            config.max_freq,
        );
        assert!(
            target
                .spl
                .iter()
                .all(|level| (*level - expected_level).abs() < 1e-6)
        );
    }
}
