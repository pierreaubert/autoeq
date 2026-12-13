use super::helpers::build_clamped_optimizer;
use super::helpers::slope_reference_curve;
use super::helpers::warn_if_optimizer_bounds_exceed_data;
use crate::PreparedChannelInput;
use crate::channel_iir::{IirChannelMode, IirChannelRequest, process_iir_channel};
use crate::channel_preprocessing::{PreprocessedFeatures, preprocess_channel};
use crate::channel_result::ChannelProcessingResult;
use crate::channel_target::{TargetContext, build_target_context_with_prepared_target};
use crate::eq::EqResources;
use autoeq_core::{AutoeqError, Result};
use autoeq_optim::optim::OptimProgressCallback;
use log::debug;
use roomeq_model::{OptimizerConfig, RoomConfig};

/// Deterministic state shared by workflow resource preparation and execution.
pub struct PreparedChannelExecution {
    pub(super) target: TargetContext,
    pub(super) preprocessed: PreprocessedFeatures,
    pub(super) optimizer: OptimizerConfig,
}

impl PreparedChannelExecution {
    pub fn target(&self) -> &TargetContext {
        &self.target
    }
}

/// Build deterministic execution state from a workflow-prepared channel.
pub fn prepare_channel_execution(
    channel_name: &str,
    prepared: &PreparedChannelInput,
    room_config: &RoomConfig,
    sample_rate: f64,
    shared_mean_spl: Option<f64>,
) -> Result<PreparedChannelExecution> {
    let raw_curve = prepared.measurements().representative();
    let usable = prepared.usable_curve(raw_curve)?;
    let curve = usable.as_ref();
    if curve.freq.is_empty() || curve.spl.is_empty() {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!("Empty measurement for channel '{channel_name}'"),
        });
    }
    debug!(
        "  Loaded measurement: {:.1} Hz - {:.1} Hz",
        curve.freq[0],
        curve.freq[curve.freq.len() - 1]
    );
    warn_if_optimizer_bounds_exceed_data(channel_name, curve, &room_config.optimizer);

    // Keep the requested target on the original reporting grid. Only measured
    // slope inference is restricted; level and score are recomputed below.
    // Multi-segment support infers slope on the widest segment in octaves so
    // the internal gap never tilts the estimate.
    let mut target_config = std::borrow::Cow::Borrowed(room_config);
    if prepared.has_valid_bands()
        && room_config
            .optimizer
            .from_measurement_slope_override
            .is_none()
        && room_config
            .optimizer
            .target_response
            .as_ref()
            .is_some_and(|target| target.shape == roomeq_model::TargetShape::FromMeasurement)
        && !roomeq_model::home_cinema::role_for_channel(channel_name).is_sub_or_lfe()
    {
        target_config
            .to_mut()
            .optimizer
            .from_measurement_slope_override = Some(
            crate::analysis::slope::estimate_slope_db_per_octave(
                slope_reference_curve(prepared, curve).as_ref(),
                crate::analysis::slope::DEFAULT_SLOPE_MIN_FREQ,
                crate::analysis::slope::DEFAULT_SLOPE_MAX_FREQ,
            )
            .unwrap_or(0.0),
        );
    }
    let mut target = build_target_context_with_prepared_target(
        channel_name,
        &target_config,
        raw_curve,
        shared_mean_spl,
        prepared.eq_resources().target.as_ref(),
    )?;
    // A configured band is not measurement evidence. Clamp before scoring,
    // preprocessing, and FIR/PEQ dispatch so all stages use the same support.
    // In particular, out-of-band PEQs can still change the measured response;
    // warning that such filters will be "ignored" does not make them harmless.
    target.min_freq = target.min_freq.max(curve.freq[0]);
    target.max_freq = target.max_freq.min(curve.freq[curve.freq.len() - 1]);
    // Clamp to the support hull. Gap bins are absent from the usable curve,
    // so scoring and optimization never consume them; the post-realization
    // segment check additionally refuses filters centered in a gap.
    if let (Some([first_low, _]), Some([_, last_high])) = (
        prepared.valid_bands_hz().first(),
        prepared.valid_bands_hz().last(),
    ) {
        target.min_freq = target.min_freq.max(*first_low);
        target.max_freq = target.max_freq.min(*last_high);
    }
    if target.min_freq >= target.max_freq {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "Channel '{channel_name}': configured correction band does not overlap measurement support"
            ),
        });
    }
    let preprocessed = preprocess_channel(
        channel_name,
        prepared,
        room_config,
        sample_rate,
        shared_mean_spl,
        &mut target,
    )?;
    let optimizer = build_clamped_optimizer(
        channel_name,
        room_config,
        curve,
        &preprocessed.curve_for_optim,
        preprocessed.score_min_freq,
        target.max_freq,
        target.target_tilt_curve.as_ref(),
        preprocessed.broadband_enabled,
    );
    Ok(PreparedChannelExecution {
        target,
        preprocessed,
        optimizer,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn process_iir(
    mode: IirChannelMode,
    channel_name: &str,
    prepared: &PreparedChannelInput,
    room_config: &RoomConfig,
    sample_rate: f64,
    execution: &PreparedChannelExecution,
    eq_resources: &EqResources,
    callback: Option<OptimProgressCallback>,
    exact: Option<crate::eq::exact_recovery::ExactDERecoveryOptions>,
) -> Result<ChannelProcessingResult> {
    let mut merged_resources;
    let effective_resources = if let Some(ref weights) =
        execution.preprocessed.bayesian_room_weights
        && eq_resources.external_per_bin_weights.is_none()
    {
        merged_resources = eq_resources.clone();
        merged_resources.external_per_bin_weights = Some(weights.clone());
        &merged_resources
    } else {
        eq_resources
    };
    let request = IirChannelRequest {
        mode,
        channel_name,
        prepared,
        room_config,
        sample_rate,
        target: &execution.target,
        preprocessed: &execution.preprocessed,
        optimizer: &execution.optimizer,
        eq_resources: effective_resources,
        callback,
    };
    match exact {
        Some(exact) => {
            crate::channel_iir::process_iir_channel_with_exact_checkpoint(request, exact)
        }
        None => process_iir_channel(request),
    }
}
