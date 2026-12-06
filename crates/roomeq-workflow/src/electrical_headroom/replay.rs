
use super::helpers::MAX_ELECTRICAL_PATH_SAMPLES;
use super::types::SerializedElectricalPath;
use num_complex::Complex64;
use roomeq_engine::quality::electrical_headroom::{
    ElectricalPath, SampledElectricalAssessment, SampledElectricalOutputPeak,
    evaluate_sampled_electrical_assessment,
};
use roomeq_model::{AutoeqError, Result};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

pub fn replay_sampled_electrical_headroom(
    paths: &[SerializedElectricalPath<'_>],
    frequencies_hz: &[f64],
    sample_rate_hz: f64,
    input_peak_limits: &BTreeMap<String, f64>,
    sidecar_dir: &Path,
    embedded_irs: &HashMap<String, Vec<f64>>,
) -> Result<Vec<SampledElectricalOutputPeak>> {
    replay_sampled_electrical_assessment(
        paths,
        frequencies_hz,
        sample_rate_hz,
        input_peak_limits,
        sidecar_dir,
        embedded_irs,
    )
    .map(|assessment| assessment.outputs)
}

/// Replay serialized paths and retain their frequency-dependent electrical envelopes.
///
/// At most 16,777,216 path/frequency pairs may be retained. Oversized requests
/// refuse before response allocation or sidecar access; the grid is not reduced.
///
/// # Errors
/// Rejects requests beyond the path/sample budget, unsupported DSP, incomplete
/// physical paths, invalid grids, and unavailable resources.
pub fn replay_sampled_electrical_assessment(
    paths: &[SerializedElectricalPath<'_>],
    frequencies_hz: &[f64],
    sample_rate_hz: f64,
    input_peak_limits: &BTreeMap<String, f64>,
    sidecar_dir: &Path,
    embedded_irs: &HashMap<String, Vec<f64>>,
) -> Result<SampledElectricalAssessment> {
    let invalid = |message: &str| AutoeqError::InvalidMeasurement {
        message: message.into(),
    };
    if paths
        .len()
        .checked_mul(frequencies_hz.len())
        .is_none_or(|samples| samples > MAX_ELECTRICAL_PATH_SAMPLES)
    {
        return Err(invalid("electrical replay exceeds the path/sample budget"));
    }
    if !sample_rate_hz.is_finite()
        || sample_rate_hz <= 0.0
        || frequencies_hz.len() < 2
        || frequencies_hz
            .iter()
            .any(|f| !f.is_finite() || *f < 0.0 || *f > sample_rate_hz / 2.0)
        || frequencies_hz.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(invalid("invalid electrical replay rate/grid"));
    }
    let mut responses = Vec::with_capacity(paths.len());
    for path in paths {
        if path.stages.is_empty() {
            return Err(invalid(
                "electrical path requires an explicit identity or DSP stage",
            ));
        }
        let mut response = vec![Complex64::new(1.0, 0.0); frequencies_hz.len()];
        for chain in path.stages {
            // The shared curve interpreter reads the first channel of a WAV.
            // A physical electrical path cannot silently inherit that choice:
            // multichannel IR routing must be expanded explicitly by its owner.
            for plugin in &chain.plugins {
                if plugin.plugin_type == "convolution"
                    && let Some(file) = plugin.parameters.get("ir_file").and_then(|v| v.as_str())
                    && !embedded_irs.contains_key(file)
                {
                    let file = Path::new(file);
                    let resolved = if file.is_absolute() {
                        file.to_path_buf()
                    } else {
                        sidecar_dir.join(file)
                    };
                    let reader = hound::WavReader::open(&resolved).map_err(|_| {
                        invalid("electrical replay cannot read required convolution sidecar")
                    })?;
                    if reader.spec().channels != 1 {
                        return Err(invalid(
                            "electrical replay requires an explicitly selected mono IR per physical path",
                        ));
                    }
                }
            }
            if chain
                .drivers
                .as_ref()
                .is_some_and(|drivers| !drivers.is_empty())
            {
                return Err(invalid(
                    "electrical replay requires explicitly expanded physical driver paths",
                ));
            }
            let stage = crate::ctc::channel_electrical_response_with_embedded_irs(
                chain,
                frequencies_hz,
                sample_rate_hz,
                sidecar_dir,
                embedded_irs,
            )?;
            if stage.len() != response.len() {
                return Err(invalid("electrical DSP replay changed the assessment grid"));
            }
            for (transfer, stage) in response.iter_mut().zip(stage) {
                *transfer *= stage;
            }
        }
        responses.push(response);
    }
    let realized: Vec<_> = paths
        .iter()
        .zip(&responses)
        .map(|(path, transfer)| ElectricalPath {
            input: path.input,
            output: path.output,
            transfer,
        })
        .collect();
    evaluate_sampled_electrical_assessment(
        frequencies_hz,
        sample_rate_hz,
        &realized,
        input_peak_limits,
    )
    .map_err(|message| invalid(&message))
}
