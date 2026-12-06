
use super::capture::capture_impulse_response;
use super::capture::capture_source_id;
use super::consts::MAX_CAPTURE_IR_SECONDS;
use super::consts::MIN_SAMPLES;
use super::consts::apply_chain_acoustics;
use super::consts::reflection_report;
use super::consts::speech_transmission_report;
use super::consts::t60_report;
use super::consts::waterfall_report;
use super::consts::wavelet_report;
use super::helpers::is_sub_channel;
use super::types::load_measured_ir;
use roomeq_model::config::{MeasuredIrSource, validate_measured_ir_map};
use roomeq_model::{DspGraph, MeasurementSource, RoomConfig, SpeakerConfig};
use std::collections::BTreeMap;
use std::path::Path;

/// Attach declared measured IRs to an optimized output.
///
/// For every declared channel present in the output, the measured waveform
/// replaces the synthesized `pre_ir` and the R1–R5 acoustic analyses run on
/// it. Channels without a declaration are untouched. A declaration for an
/// unknown channel, an unreadable file, or a failed validation gate fails
/// closed with a reason.
///
/// Returns per-channel warning lines (an analysis that declines on a valid
/// file, never a failure).
///
/// # Errors
///
/// Returns a reason for an invalid declaration map or a failed attachment.
pub fn attach_measured_acoustics(
    output: &mut DspGraph,
    declared: &BTreeMap<String, MeasuredIrSource>,
    config_dir: &Path,
) -> Result<Vec<String>, String> {
    validate_measured_ir_map(declared)?;
    let mut warnings = Vec::new();
    for (channel, source) in declared {
        let output_channel = source.output_channel.as_deref().unwrap_or(channel);
        let multiple = declared
            .iter()
            .filter(|(key, other)| {
                other.output_channel.as_deref().unwrap_or(key) == output_channel
                    && other.driver == source.driver
            })
            .count()
            > 1;
        if multiple && !source.report_primary {
            continue;
        }
        let chain = output.channels.get_mut(output_channel).ok_or_else(|| {
            format!("channel '{channel}' declares a measured IR but has no output chain")
        })?;
        let measured = load_measured_ir(channel, source, config_dir)?;
        let samples: Vec<f32> = measured
            .waveform
            .amplitude
            .iter()
            .map(|v| *v as f32)
            .collect();
        let speech_transmission =
            match speech_transmission_report(&samples, measured.sample_rate_hz) {
                Ok(report) => Some(report),
                Err(reason) => {
                    warnings.push(format!(
                        "capture '{channel}': speech transmission unavailable: {reason}"
                    ));
                    None
                }
            };
        if let Some(driver_name) = &source.driver {
            let driver = chain.drivers.as_mut().and_then(|drivers| {
                drivers.iter_mut().find(|driver| driver.name == *driver_name)
            }).ok_or_else(|| format!(
                "capture '{channel}' targets missing driver '{driver_name}' in '{output_channel}'"
            ))?;
            let waterfall = waterfall_report(&samples, measured.sample_rate_hz);
            driver.measured_acoustics = Some(roomeq_model::MeasuredRoomAcoustics {
                sample_rate_hz: measured.sample_rate_hz,
                timing_reference_id: source.timing_reference_id.clone(),
                early_late_curves: crate::channel_acoustics::measured_early_late_curves(
                    &samples,
                    measured.sample_rate_hz,
                    is_sub_channel(driver_name),
                ),
                early_reflections: reflection_report(&samples, measured.sample_rate_hz),
                t60_octaves: t60_report(&samples, measured.sample_rate_hz),
                speech_transmission,
                waterfall: waterfall.as_ref().map(|(grid, _)| grid.clone()),
                resonance_decays: waterfall.map(|(_, decays)| decays),
                wavelet: wavelet_report(&samples, measured.sample_rate_hz),
                pre_ir: measured.waveform,
            });
            continue;
        }
        chain.pre_ir = Some(measured.waveform);
        chain.speech_transmission = speech_transmission;
        apply_chain_acoustics(
            chain,
            &samples,
            measured.sample_rate_hz,
            channel,
            &mut warnings,
        );
    }
    Ok(warnings)
}

/// Attach measured acoustics derived from a capture handoff's sweep takes.
///
/// Sessions captured as spatial magnitude sweeps already contain a full
/// measured impulse response per speaker and microphone: the selected
/// primary (first) microphone take is deconvolved against the handoff
/// stimulus at the handoff sample rate, and the R1–R5 analyses run on the
/// result, exactly as for a declared measured IR. The synthesized `pre_ir`
/// is left untouched. Any gap — no handoff, no stimulus, changed audio,
/// failed deconvolution, or a declined analysis — leaves the affected
/// fields pending with a warning; this path never fails the output.
///
/// Returns per-channel warning lines.
///
/// # Errors
///
/// This function does not intentionally return an error; failures are
/// reported as warnings so a capture gap cannot refuse a valid output.
pub fn attach_capture_measured_acoustics(
    output: &mut DspGraph,
    config: &RoomConfig,
    config_dir: &Path,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let Some(handoff_name) = config
        .recording_config
        .as_ref()
        .and_then(|recording| recording.capture_handoff_file.as_deref())
    else {
        return warnings;
    };
    if !crate::capture_handoff::sweep_capture_declared(config) {
        return warnings;
    }
    let Some(handoff) = std::fs::read(config_dir.join(handoff_name))
        .ok()
        .and_then(|bytes| {
            serde_json::from_slice::<autoeq_core::capture_handoff::CaptureHandoff>(&bytes).ok()
        })
        .filter(|handoff| handoff.validate().is_ok())
    else {
        warnings.push("capture measured acoustics unavailable: handoff unreadable".into());
        return warnings;
    };
    let Some(stimulus) = crate::capture_handoff::stimulus_artifact(&handoff).and_then(|artifact| {
        crate::capture_handoff::verified_audio_samples(config_dir, &handoff, &artifact.file)
    }) else {
        warnings.push("capture measured acoustics unavailable: no usable stimulus".into());
        return warnings;
    };
    let Some(_sweep_range_hz) = config
        .recording_config
        .as_ref()
        .and_then(|recording| Some((recording.sweep_start_freq?, recording.sweep_end_freq?)))
        .filter(|(start, end)| {
            start.is_finite() && end.is_finite() && *start > 0.0 && *end > *start
        })
    else {
        warnings.push("capture measured acoustics unavailable: no sweep range".into());
        return warnings;
    };
    let sample_rate_hz = f64::from(handoff.sample_rate_hz);
    let max_samples = (MAX_CAPTURE_IR_SECONDS * sample_rate_hz) as usize;
    let primary_microphone = handoff.microphone_ids.first().cloned();
    let channel_names: Vec<String> = output.channels.keys().cloned().collect();
    for channel in &channel_names {
        let Some(source_id) = capture_source_id(config, channel) else {
            continue;
        };
        let Some(SpeakerConfig::Single(MeasurementSource::Multiple(_))) =
            config.speakers.get(&source_id)
        else {
            continue;
        };
        let Some(microphone_id) = primary_microphone.as_deref() else {
            continue;
        };
        let Some(take) = handoff.takes.iter().find(|take| {
            take.source_id == source_id
                && take.provenance.microphone_id == microphone_id
                && handoff
                    .selected_take_ids
                    .as_ref()
                    .map_or(take.repeat_index == 0, |selected| {
                        selected.iter().any(|id| id == &take.take_id)
                    })
        }) else {
            warnings.push(format!(
                "channel '{channel}': capture measured acoustics unavailable: primary take missing"
            ));
            continue;
        };
        let Some(recording) = crate::capture_handoff::verified_audio_samples(
            config_dir,
            &handoff,
            &take.processed_audio_file,
        ) else {
            warnings.push(format!(
                "channel '{channel}': capture measured acoustics unavailable: processed audio unusable"
            ));
            continue;
        };
        let Some(samples) = capture_impulse_response(&recording, &stimulus, handoff.sample_rate_hz)
        else {
            warnings.push(format!(
                "channel '{channel}': capture measured acoustics unavailable: deconvolution failed"
            ));
            continue;
        };
        // Window to 5 ms before the direct peak: deconvolution pre-ringing
        // at the buffer start must not be mistaken for the direct sound.
        // The deconvolved IR is circular, so a take whose direct arrival
        // precedes the stimulus reference wraps to the buffer end; rotate
        // the window around the peak instead of slicing.
        let peak = samples
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map_or(0, |(index, _)| index);
        let pre_roll = (0.005 * sample_rate_hz) as usize;
        let window_start = if samples.is_empty() || peak >= pre_roll {
            peak.saturating_sub(pre_roll)
        } else {
            samples.len() - (pre_roll - peak)
        };
        let count = max_samples.min(samples.len());
        let samples: Vec<f32> = (0..count)
            .map(|offset| samples[(window_start + offset) % samples.len()])
            .collect();
        if samples.len() < MIN_SAMPLES {
            warnings.push(format!(
                "channel '{channel}': capture measured acoustics unavailable: deconvolved IR too short"
            ));
            continue;
        }
        let Some(chain) = output.channels.get_mut(channel) else {
            continue;
        };
        match speech_transmission_report(&samples, sample_rate_hz) {
            Ok(report) => chain.speech_transmission = Some(report),
            Err(reason) => warnings.push(format!(
                "capture '{channel}': speech transmission unavailable: {reason}"
            )),
        }
        apply_chain_acoustics(chain, &samples, sample_rate_hz, channel, &mut warnings);
    }
    warnings
}
