//! Optimizer-neutral contracts shared by AutoEQ optimizers and RoomEQ.
//!
//! This crate owns parser-independent configuration, objective selection,
//! and serialized optimizer evidence so neither `autoeq-optim` nor
//! `roomeq-model` has to depend on the other for shared types.

pub mod evidence;
pub mod q_adjustment;

pub use evidence::{
    InputNormalizationEvidence, MultiInputNormalizationEvidence, NormalizationPopulation,
    NormalizationReferencePolicy, ParetoCandidateEvidence, ParetoCrowdingDistance,
    ParetoDispatchReport, ParetoSelectionEvidence, SelectionSensitivity,
};

pub mod config;
pub mod loss;
pub mod search_budget;
pub mod settings;
pub use config::OptimizationConfig;
pub use loss::LossType;
pub use q_adjustment::QAdjustment;
pub use search_budget::{
    PlateauPolicy, ResolvedSearchBudget, SEARCH_BUDGET_SCHEMA, SearchBudgetPolicy,
    SearchBudgetScope, SearchPrecision, StopUnits,
};
pub use settings::{
    AsymmetricLossConfig, AudibilityDeadbandConfig, EpaConfig, EpaScore, FrequencyBandWeights,
    ModeProximityEvidence, MultiMeasurementStrategy, OptimizerConfidence, OptimizerRestartEvidence,
    OptimizerTermination, TemporalIrMaskingMetrics, TemporalMaskingConfig, TemporalMaskingProfile,
};
