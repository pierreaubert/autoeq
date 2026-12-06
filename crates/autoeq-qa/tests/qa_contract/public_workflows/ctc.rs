
use super::helpers::optimizer_config;
use roomeq_model::{
    CtcConfig, CtcMeasurementConfig, CtcMeasurementFileConfig, CtcRegularizationConfig,
};
use autoeq_qa::roomeq_qa::registry::PublicWorkflowCaseSpec;
use std::collections::HashMap;
use std::path::PathBuf;

pub(super) fn ctc_wav(first_left: i16, first_right: i16) -> Vec<u8> {
    let mut samples = Vec::with_capacity(64 * 4);
    samples.extend(first_left.to_le_bytes());
    samples.extend(first_right.to_le_bytes());
    for _ in 1..64 {
        samples.extend(0_i16.to_le_bytes());
        samples.extend(0_i16.to_le_bytes());
    }
    let mut wav = Vec::with_capacity(44 + samples.len());
    wav.extend(b"RIFF");
    wav.extend((36_u32 + samples.len() as u32).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16_u32.to_le_bytes());
    wav.extend(1_u16.to_le_bytes());
    wav.extend(2_u16.to_le_bytes());
    wav.extend(48_000_u32.to_le_bytes());
    wav.extend(192_000_u32.to_le_bytes());
    wav.extend(4_u16.to_le_bytes());
    wav.extend(16_u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend((samples.len() as u32).to_le_bytes());
    wav.extend(samples);
    wav
}

pub(super) fn ctc_config(
    spec: &PublicWorkflowCaseSpec,
    paths: &HashMap<&'static str, PathBuf>,
) -> Result<CtcConfig, String> {
    let controls = spec
        .controls
        .ctc
        .as_ref()
        .ok_or_else(|| format!("{} has no CTC controls", spec.id))?;
    let ir_path = |name: &'static str| {
        paths
            .get(name)
            .cloned()
            .ok_or_else(|| format!("missing CTC input {name}"))
    };
    let optimizer = optimizer_config(spec)?;
    Ok(CtcConfig {
        enabled: true,
        matrix_source: "measured".to_string(),
        measurements: Some(CtcMeasurementConfig {
            speakers: vec!["L".to_string(), "R".to_string()],
            mics: vec!["left_ear".to_string(), "right_ear".to_string()],
            head_positions: Vec::new(),
            files: vec![
                CtcMeasurementFileConfig {
                    head_position: "primary".to_string(),
                    speaker: "L".to_string(),
                    ir: Some(ir_path("ctc-left.wav")?),
                    raw_sweep: None,
                    loopback: None,
                },
                CtcMeasurementFileConfig {
                    head_position: "primary".to_string(),
                    speaker: "R".to_string(),
                    ir: Some(ir_path("ctc-right.wav")?),
                    raw_sweep: None,
                    loopback: None,
                },
            ],
        }),
        regularization: CtcRegularizationConfig {
            beta_db: -60.0,
            beta_lf_db: -60.0,
            beta_hf_db: -60.0,
            max_gain_db: optimizer.max_db,
        },
        include_room_eq_dsp: true,
        fir_taps: controls.fir_taps,
        minimax_iterations: controls.minimax_iterations,
        ..Default::default()
    })
}
