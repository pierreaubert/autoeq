
use super::helpers::is_subwoofer_channel;
use super::misc_mod::retained_fir_coeffs_by_channel;
pub use super::room_optimization_result::*;
use roomeq_model::{AutoeqError, Result, RoomConfig};
use std::collections::HashMap;
use std::path::Path;

pub(super) fn refresh_deployed_inter_channel_deviation(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
) {
    let curves = result
        .deployed_source_curves
        .iter()
        .filter(|(name, _)| !is_subwoofer_channel(config, name))
        .map(|(name, curve)| (name.clone(), curve.clone()))
        .collect::<HashMap<_, _>>();
    if curves.len() <= 1 {
        result.metadata.inter_channel_deviation = None;
        return;
    }
    let f3 = curves
        .values()
        .filter_map(|curve| {
            roomeq_engine::excursion::detect_f3(curve, None)
                .ok()
                .map(|result| result.f3_hz)
        })
        .reduce(f64::min)
        .unwrap_or(50.0);
    result.metadata.inter_channel_deviation =
        Some(roomeq_engine::spectral_align::compute_inter_channel_deviation(&curves, f3));
}

pub(super) fn refresh_non_routed_deployed_source_curves(
    result: &mut RoomOptimizationResult,
    sample_rate: f64,
    sidecar_dir: &Path,
) -> Result<()> {
    // Generic driver groups use an empty deployed map to signal that their
    // reported aggregate/target response, rather than a logical source replay,
    // owns final level validation.
    if result.deployed_source_curves.is_empty()
        && result
            .channels
            .values()
            .any(|chain| chain.drivers.is_some())
    {
        return Ok(());
    }
    let embedded_irs = retained_fir_coeffs_by_channel(result);
    let realized = result
        .channel_results
        .iter()
        .map(|(name, channel)| {
            let chain =
                result
                    .channels
                    .get(name)
                    .ok_or_else(|| AutoeqError::OptimizationFailed {
                        message: format!("missing serialized DSP chain for channel '{name}'"),
                    })?;
            let curve = crate::ctc::apply_channel_dsp_chain_to_curve_with_embedded_irs(
                chain,
                &channel.initial_curve,
                sample_rate,
                sidecar_dir,
                &embedded_irs,
            )?;
            Ok((name.clone(), curve))
        })
        .collect::<Result<HashMap<_, _>>>()?;
    result.deployed_source_curves = realized;
    Ok(())
}
