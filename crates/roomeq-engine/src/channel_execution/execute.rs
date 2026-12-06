
use super::helpers::required_sidecar;
use super::prepared_channel_execution::PreparedChannelExecution;
use super::prepared_channel_execution::process_iir;
use crate::PreparedChannelInput;
use crate::channel_fir::{FirChannelMode, FirChannelRequest, process_fir_channel};
use crate::channel_iir::IirChannelMode;
use crate::channel_result::{ChannelProcessingResult, ConvolutionSidecarReference};
use crate::eq::EqResources;
use crate::mixed_crossover::{MixedCrossoverRequest, process_mixed_crossover};
use autoeq_core::{AutoeqError, Result};
use autoeq_optim::optim::OptimProgressCallback;
use roomeq_model::{ProcessingMode, RoomConfig};

/// Execute one prepared channel without filesystem or artifact access.
#[allow(clippy::too_many_arguments)]
pub fn execute_prepared_channel(
    channel_name: &str,
    prepared: &PreparedChannelInput,
    room_config: &RoomConfig,
    sample_rate: f64,
    execution: &PreparedChannelExecution,
    eq_resources: &EqResources,
    sidecar_reference: Option<ConvolutionSidecarReference>,
    callback: Option<OptimProgressCallback>,
) -> Result<ChannelProcessingResult> {
    execute_prepared_channel_with_optional_exact_checkpoint(
        channel_name,
        prepared,
        room_config,
        sample_rate,
        execution,
        eq_resources,
        sidecar_reference,
        callback,
        None,
    )
}

/// Execute one prepared channel with an optional exact-DE recovery state.
#[allow(clippy::too_many_arguments)]
pub fn execute_prepared_channel_with_exact_checkpoint(
    channel_name: &str,
    prepared: &PreparedChannelInput,
    room_config: &RoomConfig,
    sample_rate: f64,
    execution: &PreparedChannelExecution,
    eq_resources: &EqResources,
    sidecar_reference: Option<ConvolutionSidecarReference>,
    callback: Option<OptimProgressCallback>,
    exact: crate::eq::exact_recovery::ExactDERecoveryOptions,
) -> Result<ChannelProcessingResult> {
    execute_prepared_channel_with_optional_exact_checkpoint(
        channel_name,
        prepared,
        room_config,
        sample_rate,
        execution,
        eq_resources,
        sidecar_reference,
        callback,
        Some(exact),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_prepared_channel_with_optional_exact_checkpoint(
    channel_name: &str,
    prepared: &PreparedChannelInput,
    room_config: &RoomConfig,
    sample_rate: f64,
    execution: &PreparedChannelExecution,
    eq_resources: &EqResources,
    sidecar_reference: Option<ConvolutionSidecarReference>,
    callback: Option<OptimProgressCallback>,
    mut exact: Option<crate::eq::exact_recovery::ExactDERecoveryOptions>,
) -> Result<ChannelProcessingResult> {
    if exact.is_some() && room_config.optimizer.processing_mode != ProcessingMode::LowLatency {
        return Err(AutoeqError::InvalidConfiguration {
            message: "exact DE recovery requires LowLatency processing mode".into(),
        });
    }
    // Multi-segment authorization runs once per channel, after every
    // processing mode assembles its realized result.
    let mut result = match room_config.optimizer.processing_mode {
        ProcessingMode::PhaseLinear => process_fir_channel(FirChannelRequest {
            mode: FirChannelMode::PhaseLinear,
            channel_name,
            prepared,
            room_config,
            sample_rate,
            target: &execution.target,
            preprocessed: &execution.preprocessed,
            optimizer: &execution.optimizer,
            eq_resources,
            sidecar_reference: required_sidecar(sidecar_reference, channel_name)?,
            callback,
        }),
        ProcessingMode::Hybrid => {
            let sidecar_reference = required_sidecar(sidecar_reference, channel_name)?;
            if let Some(mixed_config) = &room_config.optimizer.mixed_config {
                let preference_filters = crate::channel_preference::build_preference_filters(
                    channel_name,
                    room_config,
                    sample_rate,
                );
                process_mixed_crossover(MixedCrossoverRequest {
                    channel_name,
                    prepared: Some(prepared),
                    curve: &execution.preprocessed.curve_for_optim,
                    target: &execution.target,
                    preference_filters: &preference_filters,
                    excursion_filters: &execution.preprocessed.excursion_filters,
                    mixed_config,
                    optimizer: &execution.optimizer,
                    eq_resources,
                    sample_rate,
                    min_freq: execution.target.min_freq,
                    max_freq: execution.target.max_freq,
                    mean_spl: execution.target.mean_spl,
                    pre_score: execution.target.pre_score,
                    arrival_time_ms: prepared.arrival_time_ms(),
                    sidecar_reference,
                    callback,
                })
            } else {
                process_fir_channel(FirChannelRequest {
                    mode: FirChannelMode::Hybrid,
                    channel_name,
                    prepared,
                    room_config,
                    sample_rate,
                    target: &execution.target,
                    preprocessed: &execution.preprocessed,
                    optimizer: &execution.optimizer,
                    eq_resources,
                    sidecar_reference,
                    callback,
                })
            }
        }
        ProcessingMode::MixedPhase => process_fir_channel(FirChannelRequest {
            mode: FirChannelMode::MixedPhase,
            channel_name,
            prepared,
            room_config,
            sample_rate,
            target: &execution.target,
            preprocessed: &execution.preprocessed,
            optimizer: &execution.optimizer,
            eq_resources,
            sidecar_reference: required_sidecar(sidecar_reference, channel_name)?,
            callback,
        }),
        ProcessingMode::LowLatency => process_iir(
            IirChannelMode::LowLatency,
            channel_name,
            prepared,
            room_config,
            sample_rate,
            execution,
            eq_resources,
            callback,
            exact.take(),
        ),
        ProcessingMode::WarpedIir => process_iir(
            IirChannelMode::WarpedIir,
            channel_name,
            prepared,
            room_config,
            sample_rate,
            execution,
            eq_resources,
            callback,
            None,
        ),
        ProcessingMode::KautzModal => process_iir(
            IirChannelMode::KautzModal,
            channel_name,
            prepared,
            room_config,
            sample_rate,
            execution,
            eq_resources,
            callback,
            None,
        ),
    }?;
    result.segment_support = crate::segment_support::assess_segment_support(
        channel_name,
        prepared,
        &result.raw_pre_eq_curve,
        &result.raw_post_eq_curve,
        &result.filters,
        result.fir_coeffs.as_deref(),
        sample_rate,
    )?;
    // Measured-room acoustics ride with the delivered chain when the channel
    // declared an optimization-time IR. Incomplete IRs leave the fields
    // absent and the report cells pending.
    if let Some(impulse) = prepared.eq_resources().impulse_response.as_ref() {
        if result.channel.early_reflections.is_none() {
            result.channel.early_reflections = crate::ir_acoustics::measured_early_reflections(
                &impulse.samples,
                impulse.sample_rate,
            );
        }
        if result.channel.t60_octaves.is_none() {
            result.channel.t60_octaves =
                crate::ir_acoustics::measured_octave_t60(&impulse.samples, impulse.sample_rate);
        }
        if (result.channel.waterfall.is_none() || result.channel.resonance_decays.is_none())
            && let Some((waterfall, decays)) =
                crate::ir_acoustics::measured_waterfall(&impulse.samples, impulse.sample_rate)
        {
            result.channel.waterfall = Some(waterfall);
            result.channel.resonance_decays = Some(decays);
        }
        if result.channel.wavelet.is_none() {
            result.channel.wavelet =
                crate::ir_acoustics::measured_wavelet(&impulse.samples, impulse.sample_rate);
        }
    }
    Ok(result)
}
