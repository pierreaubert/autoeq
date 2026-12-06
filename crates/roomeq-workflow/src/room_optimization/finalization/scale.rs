
use super::super::*;
use super::failed::failed;
use super::failed::refinement_delay_reference;
use super::helpers::negligible_correction_gain;
use roomeq_model::PluginConfigWrapper;

pub(super) fn scale_correction(
    result: &mut RoomOptimizationResult,
    strengths: (f64, f64),
    sub_roles: &std::collections::BTreeSet<String>,
    fs: f64,
    dir: &Path,
    mode: &ProcessingMode,
    store: &dyn crate::artifacts::ArtifactStore,
) -> Result<()> {
    for (name, chain) in &mut result.channels {
        let strength = if sub_roles.contains(name) {
            strengths.1
        } else {
            strengths.0
        };
        let single_common_fir = chain
            .plugins
            .iter()
            .filter(|plugin| plugin.plugin_type == "convolution")
            .count()
            == 1;
        let existing_fir_taps = if single_common_fir {
            result
                .channel_results
                .get(name)
                .and_then(|channel| channel.fir_coeffs.as_deref())
                .filter(|taps| !taps.is_empty())
                .map(|taps| taps.to_vec())
        } else {
            None
        };
        let mut scaled_common_firs: Vec<Vec<f64>> = Vec::new();
        for plugin in &mut chain.plugins {
            if *mode == ProcessingMode::MixedPhase && plugin.plugin_type == "convolution" {
                continue;
            }
            let source_taps = if plugin.plugin_type == "convolution" && single_common_fir {
                existing_fir_taps.as_deref()
            } else {
                None
            };
            if let Some(taps) =
                scale_plugin_with_taps(plugin, strength, fs, dir, name, store, source_taps)?
            {
                scaled_common_firs.push(taps);
            }
        }
        if let Some(drivers) = &mut chain.drivers {
            for driver in drivers {
                for plugin in &mut driver.plugins {
                    if *mode == ProcessingMode::MixedPhase && plugin.plugin_type == "convolution" {
                        continue;
                    }
                    let _ = scale_plugin_with_taps(
                        plugin,
                        strength,
                        fs,
                        dir,
                        &format!("{name}_{}", driver.index),
                        store,
                        None,
                    )?;
                }
            }
        }
        if let Some(channel) = result.channel_results.get_mut(name) {
            // Keep the retained common serial filters consistent with the
            // scaled plugins. Rebuild coefficients, not only their gain labels.
            // Parallel driver filters do not belong in this common list.
            for filter in &mut channel.biquads {
                *filter = math_audio_iir_fir::Biquad::new(
                    filter.filter_type,
                    filter.freq,
                    fs,
                    filter.q,
                    filter.db_gain * strength,
                );
            }
            channel.biquads.retain(|filter| {
                !negligible_correction_gain(filter.filter_type.long_name(), filter.db_gain)
            });
            // Selected artifacts own their coefficients; reuse in-memory scaled
            // taps directly instead of re-reading the newly written WAV from disk.
            let fir_count = chain
                .plugins
                .iter()
                .filter(|plugin| plugin.plugin_type == "convolution")
                .count();
            channel.fir_coeffs = if fir_count == 1 {
                if scaled_common_firs.len() == 1 {
                    scaled_common_firs.pop()
                } else {
                    let path = chain
                        .plugins
                        .iter()
                        .find(|plugin| plugin.plugin_type == "convolution")
                        .and_then(|plugin| plugin.parameters.get("ir_file"))
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| failed("missing selected FIR path"))?;
                    let mut data = crate::ctc::read_wav_channels_f64(
                        &dir.join(path),
                        crate::ctc::checked_sample_rate(fs)?,
                        "selected correction FIR",
                    )?;
                    if data.len() != 1 {
                        return Err(failed("selected correction FIR must be mono"));
                    }
                    Some(data.remove(0))
                }
            } else {
                None
            };
            for run in &mut channel.optimizer_evidence {
                run.selected_for_output = false;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn scale_plugin(
    plugin: &mut PluginConfigWrapper,
    strength: f64,
    fs: f64,
    dir: &Path,
    owner: &str,
    store: &dyn crate::artifacts::ArtifactStore,
) -> Result<()> {
    scale_plugin_with_taps(plugin, strength, fs, dir, owner, store, None).map(|_| ())
}

fn scale_plugin_with_taps(
    plugin: &mut PluginConfigWrapper,
    strength: f64,
    fs: f64,
    dir: &Path,
    owner: &str,
    store: &dyn crate::artifacts::ArtifactStore,
    existing_taps: Option<&[f64]>,
) -> Result<Option<Vec<f64>>> {
    if plugin.plugin_type == "eq" {
        let filters = plugin
            .parameters
            .get_mut("filters")
            .and_then(|v| v.as_array_mut())
            .ok_or_else(|| failed("malformed correction EQ filters"))?;
        for filter in filters.iter_mut() {
            if filter.get("topology").and_then(serde_json::Value::as_str) == Some("kautz_filter") {
                super::kautz::scale_weights(filter, strength)?;
                continue;
            }
            if let Some(gain) = filter.get("db_gain").and_then(|v| v.as_f64()) {
                if !gain.is_finite() {
                    return Err(failed("nonfinite correction EQ gain"));
                }
                filter["db_gain"] = serde_json::json!(gain * strength);
            }
        }
        filters.retain(|filter| {
            filter.get("topology").and_then(serde_json::Value::as_str) == Some("kautz_filter")
                || !filter
                    .get("filter_type")
                    .and_then(serde_json::Value::as_str)
                    .zip(filter.get("db_gain").and_then(serde_json::Value::as_f64))
                    .is_some_and(|(kind, gain)| negligible_correction_gain(kind, gain))
        });
    } else if plugin.plugin_type == "gain"
        && plugin.parameters["label"] == "automatic_input_level_alignment"
        && plugin.parameters["room_eq_correction_gain"] == true
    {
        let gain = plugin.parameters["gain_db"]
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| failed("nonfinite automatic alignment gain"))?;
        // Only the derived alignment belongs to correction strength. Manual
        // calibration and independently enforced safety gains remain intact.
        plugin.parameters["gain_db"] = serde_json::json!(gain * strength);
    } else if plugin.plugin_type == "convolution" {
        let path = plugin
            .parameters
            .get("ir_file")
            .and_then(|v| v.as_str())
            .ok_or_else(|| failed("missing correction FIR path"))?;
        let mut taps = if let Some(cached) = existing_taps {
            cached.to_vec()
        } else {
            let mut channels = crate::ctc::read_wav_channels_f64(
                &dir.join(path),
                crate::ctc::checked_sample_rate(fs)?,
                "correction selection",
            )?;
            if channels.len() != 1 || channels[0].is_empty() {
                return Err(failed("correction selection requires a nonempty mono FIR"));
            }
            channels.remove(0)
        };
        let delay = plugin
            .parameters
            .get("latency_samples")
            .and_then(|v| v.as_u64())
            .map(|n| n as f64)
            .or_else(|| {
                plugin
                    .parameters
                    .get("correction_design_delay_ms")
                    .and_then(|v| v.as_f64())
                    .map(|ms| ms * fs / 1000.0)
            })
            .ok_or_else(|| failed("FIR refinement requires explicit causal design delay"))?;
        let reference = refinement_delay_reference(delay, taps.len(), fs)?;
        for tap in &mut taps {
            *tap *= strength;
        }
        for (tap, reference) in taps.iter_mut().zip(reference) {
            *tap += (1.0 - strength) * reference;
        }
        if crate::ctc::is_trial_fir_scope_active(dir) {
            let sr = crate::ctc::checked_sample_rate(fs)?;
            let filename = crate::ctc::register_trial_fir(dir, owner, strength, sr, &taps);
            plugin.parameters["ir_file"] = serde_json::json!(filename);
            // Return float32-quantized taps matching WAV quantization.
            let quantized: Vec<f64> = taps.into_iter().map(|v| f64::from(v as f32)).collect();
            return Ok(Some(quantized));
        }
        let mut reservation = crate::artifacts::roomeq::reserve_convolution_artifact(
            dir,
            &format!("{owner}_strength_{strength}"),
            crate::artifacts::roomeq::ConvolutionArtifactKind::Fir,
            fs,
        )
        .map_err(|error| failed(error.to_string()))?;
        math_audio_iir_fir::save_fir_to_wav(&taps, fs as u32, reservation.path())
            .map_err(|error| failed(error.to_string()))?;
        // Replay reads the WAV on disk; final binding reads the artifact
        // store. Register precisely those bytes for either store backend.
        let bytes = std::fs::read(reservation.path()).map_err(|error| failed(error.to_string()))?;
        store.write(reservation.path(), &bytes)?;
        reservation.mark_persisted();
        plugin.parameters["ir_file"] = serde_json::json!(reservation.filename());
        return Ok(Some(taps));
    }
    Ok(None)
}
