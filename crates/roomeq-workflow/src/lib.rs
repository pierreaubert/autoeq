//! RoomEQ application workflows and resource adapters.

pub mod arrival;
/// Artifact storage contracts for AutoEQ reports, exports, and sidecars.
pub mod artifacts;
pub mod capture_handoff;
pub mod cea2034;
pub(crate) mod chain_realization;
pub mod channel;
pub mod channel_acoustics;
pub mod channel_measurements;
pub mod config_loader;
pub mod crossover_summation;
pub mod ctc;
pub mod dba;
pub mod delay_compile;
pub mod electrical_headroom;
pub mod eq;
pub mod eq_resources;
pub mod evidence_intake;
pub mod executor;
pub mod export;
/// External DSP format renderers, conformance checks, and package builders.
pub mod export_formats;
pub mod final_ledger;
pub mod fir;
pub mod group_measurements;
pub mod group_processing;
pub mod home_cinema;
pub mod measured_ir;
pub mod measurement;
pub mod multisub;
pub mod output;
pub mod output_bundle;
pub mod pipeline;
pub mod room_optimization;
pub mod room_recovery;
pub mod sidecar;
pub mod supporting_source;
pub mod symmetric_report;
pub mod target_enforcement;
pub mod topology;
pub mod verification;
mod wav;

pub use arrival::{prepare_channel_arrival_time, prepare_channel_input};
pub use channel::{ChannelWorkflowResult, process_single_channel};
pub use channel_measurements::prepare_channel_measurements;
pub use config_loader::{
    SHALLOW_MERGE_KEYS, deserialize_room_config_strict, load_config,
    load_config_with_frequency_samples, load_merged_config_strict, merge_json_objects,
};
pub use eq_resources::{prepare_eq_resources, prepare_eq_target};
pub use export::{
    export_dsp_chain, export_dsp_chain_with_convolution_sidecars,
    export_dsp_chain_with_convolution_sidecars_to_staging, package_convolution_sidecars,
    publish_staged_export_package_with, publish_staged_export_package_with_native_bundle,
};
pub use group_measurements::load_multisub_seat_measurements;
pub use group_processing::{
    process_cardioid, process_dba, process_multisub_group, process_speaker_group,
    process_speaker_topology,
};
pub use measurement::{
    DEFAULT_FREQUENCY_SAMPLES, load_curve_from_csv, load_curve_from_csv_with_frequency_samples,
    load_measurement, load_measurement_with_frequency_samples, load_source, load_source_individual,
    load_source_individual_with_frequency_samples, load_source_with_frequency_samples,
    load_source_with_individual, load_source_with_individual_with_frequency_samples,
};
pub use output::save_dsp_chain;
pub use output_bundle::{
    FrozenBundleResource, FrozenOutputBundle, MEASUREMENTS_INDEX_FILENAME,
    OutputBundleVerification, RUN_LOG_FILENAME, RUN_MANIFEST_FILENAME, assets_dir_for,
    candidate_asset_dirs, load_output_bundle, load_output_bundle_frozen,
    manifest_path_for as bundle_manifest_path_for, native_output_sha256,
    publish_output_bundle_from,
    publish_output_bundle_from_during_external_transaction_with_source_recovery,
    read_convolution_bytes, recover_output_bundle_transactions, resolve_convolution_path,
    run_log_path_for, save_output_bundle, save_output_bundle_with_resources,
    save_output_bundle_with_resources_and_prepare,
};
pub use pipeline::{
    FinalizationDiagnosticSink, FinalizationDiagnosticTrial, RoomPipeline, RoomPipelineRequest,
    WorkflowContext, optimize_room, optimize_room_with_probe_arrivals,
};
pub use room_optimization::{
    CallbackAction, ChannelOptimizationResult, RoomOptimizationCallback, RoomOptimizationProgress,
    RoomOptimizationResult, SpeakerOptimizationCallback, SpeakerOptimizationResult,
    optimize_speaker,
};
pub use room_recovery::{RoomRecoveryOpen, RoomRecoverySession, RoomRecoveryStatus};
pub use crate::export_formats::{
    ExportCapability, ExportCapabilityCode, ExportCapabilityReason, ExportConfigAdvice,
    ExportConfigAdviceCode, ExportFormat, query_config_export_advice, query_export_capabilities,
    query_export_capabilities_at_sample_rate, query_export_capability,
    query_export_capability_at_sample_rate,
};
pub use sidecar::{
    ReservedConvolutionSidecar, persist_convolution_sidecar, reserve_channel_convolution_sidecar,
    reserve_mixed_crossover_sidecar,
};

#[cfg(test)]
mod test_fixtures;
