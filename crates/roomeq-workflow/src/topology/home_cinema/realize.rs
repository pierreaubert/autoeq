
use super::is::is_source_post_route_plugin;
use super::is::is_source_pre_route_plugin;
use super::is::prepare_source_pre_route_transfer;
use super::helpers::embedded_convolution_irs;
use math_audio_iir_fir::Biquad;
use roomeq_engine::error::{AutoeqError, Result};
use roomeq_engine::topology::{
    apply_crossover_response_to_curve, apply_delay_and_polarity_to_curve, mark_plugin_stage,
};
use roomeq_engine::{Curve, home_cinema as engine_home_cinema, output, response};
use roomeq_model::{ChannelDspChain, PluginConfigWrapper};
use std::collections::HashMap;

pub(in super::super) fn realize_plugins_on_curve(
    source_channel: &str,
    plugins: Vec<PluginConfigWrapper>,
    input: &Curve,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
    embedded_irs: &HashMap<String, Vec<f64>>,
) -> Result<Curve> {
    let chain = ChannelDspChain {
        physical_correction_target: None,
        channel: source_channel.to_string(),
        plugins,
        drivers: None,
        initial_curve: None,
        final_curve: None,
        eq_response: None,
        target_curve: None,
        pre_ir: None,
        post_ir: None,
        fir_temporal_masking: None,
        direct_early_late_correction: None,
        joint_sub: None,
        early_reflections: None,
        t60_octaves: None,
        speech_transmission: None,
        waterfall: None,
        resonance_decays: None,
        wavelet: None,
        early_late_curves: None,
    };
    crate::ctc::apply_channel_dsp_chain_to_curve_with_embedded_irs(
        &chain,
        input,
        sample_rate,
        sidecar_dir,
        embedded_irs,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit routed branch controls mirror the deployed signal path"
)]
pub(super) fn realize_routed_main_training_branch(
    source_channel: &str,
    plugins: &[PluginConfigWrapper],
    input: &Curve,
    align_gain_db: f64,
    crossover_type: &str,
    crossover_hz: f64,
    main_gain_db: f64,
    main_delay_ms: f64,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
    fir_coeffs: Option<&[f64]>,
) -> Result<Curve> {
    let mut pre_route_plugins = plugins
        .iter()
        .filter(|plugin| is_source_pre_route_plugin(plugin))
        .cloned()
        .collect::<Vec<_>>();
    if align_gain_db.abs() > 0.01 {
        pre_route_plugins.insert(
            0,
            mark_plugin_stage(output::create_gain_plugin(align_gain_db), "pre_route"),
        );
    }
    let pre_route_embedded_irs = embedded_convolution_irs(&pre_route_plugins, None)?;
    let main_input = realize_plugins_on_curve(
        source_channel,
        pre_route_plugins,
        input,
        sample_rate,
        sidecar_dir,
        &pre_route_embedded_irs,
    )?;
    let mut main_route = apply_crossover_response_to_curve(
        &main_input,
        crossover_type,
        crossover_hz,
        sample_rate,
        false,
    );
    main_route.spl.mapv_inplace(|level| level + main_gain_db);
    main_route = apply_delay_and_polarity_to_curve(&main_route, main_delay_ms, false);

    let post_route_plugins = plugins
        .iter()
        .filter(|plugin| is_source_post_route_plugin(plugin))
        .cloned()
        .collect::<Vec<_>>();
    let post_route_embedded_irs = embedded_convolution_irs(&post_route_plugins, fir_coeffs)?;
    realize_plugins_on_curve(
        source_channel,
        post_route_plugins,
        &main_route,
        sample_rate,
        sidecar_dir,
        &post_route_embedded_irs,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit routed branch controls mirror the deployed signal path"
)]
pub(super) fn realize_routed_sub_training_branch(
    sub_role: &str,
    plugins: &[PluginConfigWrapper],
    input: &Curve,
    gain_adjust_db: f64,
    post_eq_filters: &[Biquad],
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
    fir_coeffs: Option<&[f64]>,
) -> Result<Curve> {
    let embedded_irs = embedded_convolution_irs(plugins, fir_coeffs)?;
    let mut sub_output = realize_plugins_on_curve(
        sub_role,
        plugins.to_vec(),
        input,
        sample_rate,
        sidecar_dir,
        &embedded_irs,
    )?;
    sub_output.spl.mapv_inplace(|level| level + gain_adjust_db);
    if !post_eq_filters.is_empty() {
        let response =
            response::compute_peq_complex_response(post_eq_filters, &sub_output.freq, sample_rate);
        sub_output = response::apply_complex_response(&sub_output, &response);
    }
    Ok(sub_output)
}

pub(super) fn realize_source_pre_route_transfer(
    source_channel: &str,
    plugins: impl IntoIterator<Item = PluginConfigWrapper>,
    reference: &Curve,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
    embedded_irs: &HashMap<String, Vec<f64>>,
) -> Result<Curve> {
    let (chain, transfer_input) =
        prepare_source_pre_route_transfer(source_channel, plugins, reference);
    crate::ctc::apply_channel_dsp_chain_to_curve_with_embedded_irs(
        &chain,
        &transfer_input,
        sample_rate,
        sidecar_dir,
        embedded_irs,
    )
}

pub(super) fn source_pre_route_transfers(
    channels: &HashMap<String, ChannelDspChain>,
    fir_coeffs_by_channel: &HashMap<String, Vec<f64>>,
    source_roles: impl IntoIterator<Item = String>,
    reference: &Curve,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
    provider: &mut Option<&mut impl roomeq_engine::dsp_realization::ConvolutionIrProvider>,
) -> Result<HashMap<String, Curve>> {
    source_roles
        .into_iter()
        .map(|role| {
            let Some(chain) = channels.get(&role) else {
                if engine_home_cinema::role_for_channel(&role) == roomeq_model::HomeCinemaRole::Lfe
                {
                    let transfer = if let Some(provider) = provider.as_deref_mut() {
                        realize_source_pre_route_transfer_with_provider(
                            &role,
                            std::iter::empty(),
                            reference,
                            sample_rate,
                            provider,
                        )?
                    } else {
                        realize_source_pre_route_transfer(
                            &role,
                            std::iter::empty(),
                            reference,
                            sample_rate,
                            sidecar_dir,
                            &HashMap::new(),
                        )?
                    };
                    return Ok((role, transfer));
                }
                return Err(AutoeqError::InvalidConfiguration {
                    message: format!("missing source chain '{role}' for pre-route realization"),
                });
            };
            let fir_coeffs = fir_coeffs_by_channel.get(&role).map(Vec::as_slice);
            let transfer = if let Some(provider) = provider.as_deref_mut() {
                realize_source_pre_route_transfer_with_provider(
                    &role,
                    chain.plugins.clone(),
                    reference,
                    sample_rate,
                    provider,
                )?
            } else {
                // Retain the legacy association rule: one retained FIR is
                // associated against the full channel plugin list before the
                // source-stage subset is realized.
                let embedded_irs = embedded_convolution_irs(&chain.plugins, fir_coeffs)?;
                realize_source_pre_route_transfer(
                    &role,
                    chain.plugins.clone(),
                    reference,
                    sample_rate,
                    sidecar_dir,
                    &embedded_irs,
                )?
            };
            Ok((role, transfer))
        })
        .collect()
}

pub(super) fn realize_source_pre_route_transfer_with_provider<
    P: roomeq_engine::dsp_realization::ConvolutionIrProvider,
>(
    source_channel: &str,
    plugins: impl IntoIterator<Item = PluginConfigWrapper>,
    reference: &Curve,
    sample_rate: f64,
    provider: &mut P,
) -> Result<Curve> {
    let (chain, transfer_input) =
        prepare_source_pre_route_transfer(source_channel, plugins, reference);
    crate::ctc::apply_channel_dsp_chain_to_curve_with_provider(
        &chain,
        &transfer_input,
        sample_rate,
        provider,
    )
}
