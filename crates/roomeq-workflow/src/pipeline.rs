//! RoomEQ application pipeline composition.

use std::collections::HashMap;
use std::path::Path;

use autoeq_artifacts::{ArtifactStore, FsArtifactStore};
use roomeq_engine::{
    EngineRequest, PipelineObserver, RoomEngine, room_result::RoomOptimizationResult,
};
use roomeq_model::{Curve, Result, RoomConfig};

use crate::DEFAULT_FREQUENCY_SAMPLES;
use crate::room_optimization::RoomOptimizationCallback;
use crate::room_optimization::callback_pipeline_observer;

pub use crate::room_optimization::{FinalizationDiagnosticSink, FinalizationDiagnosticTrial};

pub use crate::room_optimization::WorkflowContext;

/// Request data for a RoomEQ workflow run.
#[derive(Clone, Copy)]
pub struct RoomPipelineRequest<'a> {
    /// Complete room configuration.
    pub config: &'a RoomConfig,
    /// Sample rate for filter design.
    pub sample_rate: f64,
    /// Optional directory for generated artifacts.
    pub output_dir: Option<&'a Path>,
    /// Optional per-channel probe-based arrival times in milliseconds.
    pub probe_arrival_overrides: Option<&'a HashMap<String, f64>>,
}

/// Observable RoomEQ application pipeline.
pub struct RoomPipeline<'a> {
    request: RoomPipelineRequest<'a>,
    validation_measurements: HashMap<String, Vec<Curve>>,
    frequency_samples: usize,
    finalization_diagnostic: Option<(
        FinalizationDiagnosticTrial,
        &'a dyn FinalizationDiagnosticSink,
    )>,
    recovery_session: Option<crate::room_recovery::RoomRecoverySession>,
}

impl<'a> RoomPipeline<'a> {
    /// Create a workflow for the given request.
    pub fn new(request: RoomPipelineRequest<'a>) -> Self {
        Self {
            request,
            validation_measurements: HashMap::new(),
            frequency_samples: DEFAULT_FREQUENCY_SAMPLES,
            finalization_diagnostic: None,
            recovery_session: None,
        }
    }

    /// Attach a sink for opt-in finalization candidate diagnostics.
    ///
    /// The trace is restricted to the selected output candidate. Normal
    /// runs perform no diagnostic writes when no sink is attached.
    pub fn with_finalization_diagnostic_sink(
        mut self,
        trial: FinalizationDiagnosticTrial,
        sink: &'a dyn FinalizationDiagnosticSink,
    ) -> Self {
        self.finalization_diagnostic = Some((trial, sink));
        self
    }

    /// Set the number of log-frequency samples used when reducing dense
    /// measurements before optimization.
    pub fn with_frequency_samples(mut self, frequency_samples: usize) -> Self {
        self.frequency_samples = frequency_samples;
        self
    }

    /// Attach measurements excluded from optimization for runtime quality
    /// validation. Keys use routed output channel names.
    pub fn with_validation_measurements(
        mut self,
        validation_measurements: HashMap<String, Vec<Curve>>,
    ) -> Self {
        self.validation_measurements = validation_measurements;
        self
    }

    /// Attach a single-channel exact-DE crash-recovery session.
    ///
    /// The session rejects configurations outside its explicitly supported
    /// lane before the optimizer dispatches any search work.
    pub fn with_recovery_session(
        mut self,
        recovery_session: crate::room_recovery::RoomRecoverySession,
    ) -> Self {
        self.recovery_session = Some(recovery_session);
        self
    }

    /// Run the canonical RoomEQ optimization workflow with the production
    /// filesystem artifact store.
    pub fn run(
        self,
        observer: Option<Box<dyn PipelineObserver>>,
    ) -> Result<RoomOptimizationResult> {
        let artifact_store = FsArtifactStore::new();
        self.run_with_store(&artifact_store, observer)
    }

    /// Run with an injected artifact store.
    ///
    /// This is the root-free test seam for application composition. Production
    /// uses [Self::run] and therefore selects the filesystem adapter here, not
    /// in the engine.
    pub fn run_with_store(
        self,
        artifact_store: &dyn ArtifactStore,
        observer: Option<Box<dyn PipelineObserver>>,
    ) -> Result<RoomOptimizationResult> {
        // Programmatic callers need the same canonical resolution as file loads.
        let mut config = self.request.config.clone();
        config.resolve_room_dimensions();
        let engine_request = EngineRequest {
            config: &config,
            sample_rate: self.request.sample_rate,
            probe_arrival_overrides: self.request.probe_arrival_overrides,
        };
        let context = WorkflowContext {
            output_dir: self.request.output_dir,
            artifact_store,
            validation_measurements: &self.validation_measurements,
        };
        let finalization_diagnostic = self.finalization_diagnostic;
        let frequency_samples = self.frequency_samples;
        let recovery_session = self.recovery_session;

        RoomEngine.run(
            engine_request,
            observer,
            move |request, observer| match recovery_session.as_ref() {
                Some(recovery) => {
                    crate::room_optimization::optimize_room_pipeline_impl_with_recovery(
                        request,
                        &context,
                        observer,
                        frequency_samples,
                        recovery,
                        finalization_diagnostic,
                    )
                }
                None => {
                    crate::room_optimization::optimize_room_pipeline_impl_with_frequency_samples(
                        request,
                        &context,
                        observer,
                        frequency_samples,
                        finalization_diagnostic,
                    )
                }
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use autoeq_artifacts::MemoryArtifactStore;
    use roomeq_engine::{PipelineControl, PipelineEvent};

    use super::*;

    #[test]
    fn root_free_pipeline_composes_store_observer_and_engine() {
        let config = RoomConfig::default();
        let store = MemoryArtifactStore::new();
        let event_count = Arc::new(AtomicUsize::new(0));
        let observer_count = Arc::clone(&event_count);
        let observer = move |_: &PipelineEvent| {
            observer_count.fetch_add(1, Ordering::Relaxed);
            PipelineControl::Continue
        };
        let request = RoomPipelineRequest {
            config: &config,
            sample_rate: 48_000.0,
            output_dir: Some(Path::new("artifacts")),
            probe_arrival_overrides: None,
        };

        let result = RoomPipeline::new(request).run_with_store(&store, Some(Box::new(observer)));

        assert!(result.is_err(), "empty config should fail validation");
        assert!(event_count.load(Ordering::Relaxed) > 0);
    }
}

/// Optimize a complete room configuration
///
/// Processes all speakers in parallel and returns DSP chains for each channel.
///
/// # Arguments
/// * `config` - Complete room configuration
/// * `sample_rate` - Sample rate for filter design (e.g., 48000.0)
/// * `callback` - Optional progress callback
/// * `output_dir` - Optional directory for writing intermediate artifacts
///
/// # Returns
/// * `RoomOptimizationResult` containing DSP chains and optimization results
pub fn optimize_room(
    config: &RoomConfig,
    sample_rate: f64,
    callback: Option<RoomOptimizationCallback>,
    output_dir: Option<&Path>,
) -> Result<RoomOptimizationResult> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(roomeq_model::AutoeqError::InvalidConfiguration {
            message: format!("sample rate must be finite and positive, got {sample_rate}"),
        });
    }
    RoomPipeline::new(RoomPipelineRequest {
        config,
        sample_rate,
        output_dir,
        probe_arrival_overrides: None,
    })
    .run(callback.map(callback_pipeline_observer))
}

/// Same as [`optimize_room`] but accepts per-channel probe-based arrival times.
///
/// When the delay-detection UI step has measured arrival times with a tone
/// burst probe, pass them here so the channel workflow uses the measured
/// values instead of falling back to WAV-onset detection. Channels absent from
/// `probe_arrival_ms` still use the WAV-onset fallback.
pub fn optimize_room_with_probe_arrivals(
    config: &RoomConfig,
    sample_rate: f64,
    callback: Option<RoomOptimizationCallback>,
    output_dir: Option<&Path>,
    probe_arrival_ms: &HashMap<String, f64>,
) -> Result<RoomOptimizationResult> {
    RoomPipeline::new(RoomPipelineRequest {
        config,
        sample_rate,
        output_dir,
        probe_arrival_overrides: Some(probe_arrival_ms),
    })
    .run(callback.map(callback_pipeline_observer))
}
