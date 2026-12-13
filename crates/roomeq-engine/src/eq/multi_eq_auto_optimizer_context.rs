use super::representative::representative_multi_measurement_curve;
use crate::Curve;
use log::debug;
use roomeq_model::OptimizerConfig;
use roomeq_model::auto_tune::{self, AutoOptimizerContext};

#[derive(Debug, Clone, Copy)]
pub struct MultiEqAutoOptimizerContext {
    pub is_sub_channel: bool,
    pub target_tilt_active: bool,
    pub broadband_enabled: bool,
}

impl MultiEqAutoOptimizerContext {
    pub fn sub_channel() -> Self {
        Self {
            is_sub_channel: true,
            target_tilt_active: false,
            broadband_enabled: false,
        }
    }
}

pub fn resolve_multi_measurement_auto_optimizer_config(
    curves: &[Curve],
    config: &OptimizerConfig,
    context: MultiEqAutoOptimizerContext,
) -> OptimizerConfig {
    if !config
        .auto_optimizer
        .as_ref()
        .is_some_and(|auto| auto.enabled)
        || curves.is_empty()
        || curves.iter().any(|c| c.freq.is_empty() || c.spl.is_empty())
    {
        return config.clone();
    }

    let representative_curve = representative_multi_measurement_curve(curves);
    if representative_curve.freq.is_empty() || representative_curve.spl.is_empty() {
        return config.clone();
    }
    let data_min_freq = representative_curve.freq[0];
    let data_max_freq = representative_curve.freq[representative_curve.freq.len() - 1];
    let [configured_min_freq, configured_max_freq] = config.active_correction_band();
    let effective_min_freq = configured_min_freq.max(data_min_freq);
    let effective_max_freq = configured_max_freq.min(data_max_freq);
    let detected_f3_hz = match crate::excursion::detect_f3_with_config(
        &representative_curve,
        None,
        config.excursion_protection.as_ref(),
    ) {
        Ok(f3_result)
            if f3_result.f3_hz > effective_min_freq && f3_result.f3_hz < effective_max_freq =>
        {
            Some(f3_result.f3_hz)
        }
        Ok(_) => None,
        Err(e) => {
            debug!(
                "  Auto optimizer: multi-measurement F3 detection skipped: {}",
                e
            );
            None
        }
    };

    let auto_context = AutoOptimizerContext {
        is_sub_channel: context.is_sub_channel,
        effective_min_freq,
        effective_max_freq,
        detected_f3_hz,
        schroeder_hz: auto_tune::resolved_schroeder_hz(config),
        target_tilt_active: context.target_tilt_active,
        broadband_enabled: context.broadband_enabled,
    };
    auto_tune::resolve_auto_optimizer_config(&representative_curve, config, &auto_context)
}
