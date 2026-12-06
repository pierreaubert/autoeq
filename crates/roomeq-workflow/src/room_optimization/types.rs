use super::phase::*;
use super::room_optimization_progress::send_progress;
use super::room_optimization_progress::{RoomOptimizationProgress, SharedPipelineObserver};
use crate::artifacts::ArtifactStore;
use math_audio_iir_fir::Biquad;
use roomeq_engine::pipeline::{PipelineStepId, PipelineStepStatus};
use roomeq_model::Curve;
use roomeq_model::{AutoeqError, Result};
use roomeq_model::{ChannelDspChain, ProcessingMode, RoomConfig};
use std::collections::HashMap;
use std::io;
use std::path::Path;

/// Receives immutable JSON events from an explicitly enabled finalization trace.
pub trait FinalizationDiagnosticSink {
    /// Persist one named event without changing optimization behavior.
    ///
    /// Implementations should reject duplicate event names and use atomic,
    /// no-overwrite file publication when writing to disk.
    ///
    /// # Errors
    ///
    /// Returns an error when the event cannot be serialized or durably stored.
    fn write_event(&self, name: &str, json: &[u8]) -> io::Result<()>;
}

/// Exact finalization trial selected for opt-in diagnostic capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinalizationDiagnosticTrial {
    /// Capture the unmodified-strength, output-safety candidate before fallback selection.
    ZeroStrengthOutput,
    /// Capture the full-strength output-safety candidate before fallback selection.
    FullStrengthOutput,
}

/// Application-owned data accompanying an in-memory engine request.
pub struct WorkflowContext<'a> {
    /// Optional destination for generated artifacts.
    pub output_dir: Option<&'a Path>,
    /// Artifact persistence selected by the application.
    pub artifact_store: &'a dyn ArtifactStore,
    /// Measurements excluded from optimization and reserved for validation.
    pub validation_measurements: &'a HashMap<String, Vec<Curve>>,
}

/// Internal result type for speaker processing to reduce type complexity
/// Returns: (channel_name, chain, pre_score, post_score, initial_curve, final_curve, biquads, mean_spl, arrival_time_ms, fir_coeffs)
pub(super) type SpeakerProcessResult = std::result::Result<
    (
        String,
        ChannelDspChain,
        f64,
        f64,
        roomeq_model::Curve,
        roomeq_model::Curve,
        Vec<math_audio_iir_fir::Biquad>,
        f64,
        Option<f64>,
        Option<Vec<f64>>,
        Vec<roomeq_engine::OptimizerRunEvidence>,
        Vec<roomeq_model::FilterVetoVerdict>,
        Option<roomeq_model::VetoAdjudicationReport>,
        Option<roomeq_engine::channel_measurements::MeasurementConditioningReceipt>,
    ),
    AutoeqError,
>;

pub(super) struct GenericChannelCollection {
    pub(super) channel_chains: HashMap<String, ChannelDspChain>,
    pub(super) channel_results: HashMap<String, ChannelOptimizationResult>,
    pub(super) pre_scores: Vec<f64>,
    pub(super) post_scores: Vec<f64>,
    pub(super) curves: HashMap<String, roomeq_model::Curve>,
    pub(super) channel_means: HashMap<String, f64>,
    pub(super) channel_arrivals: HashMap<String, f64>,
    pub(super) provisional_decisions: Vec<roomeq_model::decision_ledger::DecisionRecord>,
}

/// Result type for mixed mode processing
/// Returns: (chain, pre_score, post_score, initial_curve, final_curve, biquads, mean_spl, arrival_time_ms, fir_coeffs)
pub(super) type MixedModeResult = (
    ChannelDspChain,
    f64,
    f64,
    Curve,
    Curve,
    Vec<Biquad>,
    f64,
    Option<f64>,
    Option<Vec<f64>>,
    Vec<roomeq_engine::OptimizerRunEvidence>,
    Vec<roomeq_model::FilterVetoVerdict>,
    Option<roomeq_model::VetoAdjudicationReport>,
    Option<roomeq_engine::channel_measurements::MeasurementConditioningReceipt>,
    Option<roomeq_engine::segment_support::SegmentSupportReport>,
);

/// Action to take after progress callback
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallbackAction {
    /// Continue optimization
    Continue,
    /// Stop optimization early
    Stop,
}

/// Callback type for room optimization progress
pub type RoomOptimizationCallback =
    Box<dyn FnMut(&RoomOptimizationProgress) -> CallbackAction + Send>;

/// Callback type for single speaker optimization progress
pub type SpeakerOptimizationCallback =
    Box<dyn FnMut(&RoomOptimizationProgress) -> CallbackAction + Send>;

pub use roomeq_engine::room_result::{ChannelOptimizationResult, SpeakerOptimizationResult};

/// Selected high-level Room EQ topology route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TopologyRoute {
    Stereo2_0,
    Stereo2_1,
    HomeCinema,
    /// Fallback when no specific workflow applies (Custom layout or speaker groups).
    Generic,
}

pub(super) fn collect_generic_channel_results(
    results: Vec<SpeakerProcessResult>,
    config: &RoomConfig,
    sample_rate: f64,
    output_dir: Option<&Path>,
    total_speakers: usize,
    observer_shared: &SharedPipelineObserver,
) -> Result<GenericChannelCollection> {
    let mut channel_chains: HashMap<String, ChannelDspChain> = HashMap::new();
    let mut channel_results: HashMap<String, ChannelOptimizationResult> = HashMap::new();
    let mut pre_scores: Vec<f64> = Vec::new();
    let mut post_scores: Vec<f64> = Vec::new();
    let mut curves: HashMap<String, roomeq_model::Curve> = HashMap::new();
    let mut channel_means: HashMap<String, f64> = HashMap::new();
    let mut channel_arrivals: HashMap<String, f64> = HashMap::new();
    let mut provisional_decisions = Vec::new();

    for res in results {
        let (
            channel_name,
            mut chain,
            pre_score,
            post_score,
            initial_curve,
            mut final_curve,
            biquads,
            mean_spl,
            arrival_time_ms,
            fir_coeffs,
            optimizer_evidence,
            audibility_veto,
            veto_adjudication,
            measurement_conditioning,
        ) = res?;

        let physical_fir = config
            .optimizer
            .fir
            .as_ref()
            .is_some_and(|fir| fir.placement == roomeq_model::FirPlacement::PerDriver)
            && chain
                .drivers
                .as_ref()
                .is_some_and(|drivers| !drivers.is_empty())
            && config.optimizer.processing_mode != ProcessingMode::LowLatency;
        if physical_fir {
            let (curve, decisions) = super::per_driver_fir::generate_recorded(
                &mut chain,
                config,
                sample_rate,
                output_dir,
            )?;
            final_curve = curve;
            provisional_decisions.extend(decisions);
        }
        channel_chains.insert(channel_name.clone(), chain);
        curves.insert(channel_name.clone(), final_curve.clone());
        pre_scores.push(pre_score);
        post_scores.push(post_score);
        channel_means.insert(channel_name.clone(), mean_spl);
        if let Some(arrival_ms) = arrival_time_ms {
            channel_arrivals.insert(channel_name.clone(), arrival_ms);
        }

        // Post-generate FIR coefficients for channels that need them but don't have them
        // (e.g., speaker groups that only support IIR internally)
        let mut post_generated_fir = None;
        let fir_coeffs = if !physical_fir
            && fir_coeffs.is_none()
            && !matches!(config.optimizer.processing_mode, ProcessingMode::LowLatency)
        {
            send_progress(
                observer_shared,
                PipelineStepId::FirGeneration,
                PipelineStepStatus::Started,
                &RoomOptimizationProgress {
                    current_speaker: format!("FIR: {}", channel_name),
                    speaker_index: 0,
                    total_speakers,
                    iteration: 0,
                    max_iterations: 0,
                    loss: 0.0,
                    overall_progress: 0.95,
                    message: Some(format!(
                        "Generating FIR coefficients for {}...",
                        channel_name
                    )),
                    epa_preference: None,
                    step_id: None,
                    step_status: None,
                },
            )?;
            let generated =
                if matches!(config.optimizer.processing_mode, ProcessingMode::MixedPhase) {
                    match post_generate_mixed_phase_fir(
                        &channel_name,
                        &initial_curve,
                        &config.optimizer,
                        sample_rate,
                        Some(output_dir.unwrap_or(Path::new("."))),
                    ) {
                        Ok(generated) => generated,
                        Err(MixedPhasePostError::Artifact(message)) => {
                            return Err(AutoeqError::OptimizationFailed { message });
                        }
                        Err(MixedPhasePostError::Candidate(error)) => {
                            log::warn!(
                                "Mixed-phase FIR candidate rejected for '{}': {}",
                                channel_name,
                                error
                            );
                            None
                        }
                    }
                } else {
                    Some(
                    post_generate_fir(
                        &channel_name,
                        &initial_curve,
                        &final_curve,
                        &config.optimizer,
                        config.target_curve.as_ref(),
                            sample_rate,
                            Some(output_dir.unwrap_or(Path::new("."))),
                            channel_chains.get(&channel_name),
                    )
                    .ok_or_else(|| AutoeqError::OptimizationFailed {
                        message: format!(
                            "required FIR generation or sidecar write failed for '{channel_name}'"
                        ),
                    })?,
                )
                };
            post_generated_fir = generated.clone();
            generated.map(|generated| generated.coeffs)
        } else {
            fir_coeffs
        };

        channel_results.insert(
            channel_name.clone(),
            ChannelOptimizationResult {
                name: channel_name.clone(),
                pre_score,
                post_score,
                initial_curve,
                final_curve,
                biquads,
                fir_coeffs,
                optimizer_evidence,
                audibility_veto,
                veto_adjudication,
                measurement_conditioning,
            },
        );

        if let Some(generated) = post_generated_fir {
            if let Some(chain) = channel_chains.get_mut(&channel_name) {
                chain
                    .plugins
                    .push(generated.convolution_plugin(&config.optimizer, sample_rate));
            }
            sync_reported_fir_adjustment(
                &channel_name,
                &mut channel_results,
                &mut channel_chains,
                &generated.coeffs,
                sample_rate,
            );
        }
    }

    Ok(GenericChannelCollection {
        curves: collect_current_final_curves(&channel_results),
        channel_chains,
        channel_results,
        pre_scores,
        post_scores,
        channel_means,
        channel_arrivals,
        provisional_decisions,
    })
}

#[cfg(test)]
mod artifact_retry_tests {
    use super::*;
    use ndarray::Array1;
    use std::process::Command;

    #[test]
    fn generic_post_fir_avoids_a_crashed_placeholder_without_an_output_dir() {
        const CHILD: &str = "AUTOEQ_GENERIC_FIR_RETRY_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let directory = tempfile::tempdir().unwrap();
            let status = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "room_optimization::types::artifact_retry_tests::generic_post_fir_avoids_a_crashed_placeholder_without_an_output_dir",
                ])
                .env(CHILD, "1")
                .current_dir(directory.path())
                .status()
                .unwrap();
            assert!(status.success(), "isolated retry workflow failed");
            return;
        }

        let abandoned = Path::new("left_fir_48000hz.wav");
        std::fs::write(abandoned, []).unwrap();
        let mut room = crate::test_fixtures::single_channel_room_result("left");
        let mut chain = room.channels.remove("left").unwrap();
        chain.plugins.clear();
        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 96);
        let curve = Curve {
            spl: Array1::from_elem(freq.len(), 80.0),
            freq,
            ..Curve::default()
        };
        let mut config = RoomConfig::default();
        config.optimizer.processing_mode = ProcessingMode::PhaseLinear;
        config.optimizer.fir = Some(roomeq_model::FirConfig {
            taps: 64,
            phase: "linear".into(),
            ..Default::default()
        });
        let observer = std::sync::Arc::new(std::sync::Mutex::new(None));
        let collection = collect_generic_channel_results(
            vec![Ok((
                "left".into(),
                chain,
                0.0,
                0.0,
                curve.clone(),
                curve,
                vec![],
                80.0,
                None,
                None,
                vec![],
                vec![],
                None,
                None,
            ))],
            &config,
            48_000.0,
            None,
            1,
            &observer,
        )
        .unwrap();
        let plugin = collection.channel_chains["left"]
            .plugins
            .iter()
            .find(|plugin| plugin.plugin_type == "convolution")
            .unwrap();
        let filename = plugin.parameters["ir_file"].as_str().unwrap();
        assert_ne!(filename, abandoned.to_str().unwrap());
        assert_eq!(std::fs::metadata(abandoned).unwrap().len(), 0);
        let reader = hound::WavReader::open(filename).unwrap();
        assert_eq!(reader.spec().sample_rate, 48_000);
        assert!(reader.duration() > 0);
    }
}
