
use anyhow::{Context, Result, anyhow};
#[cfg(test)]
use candidate::{candidate_deltas, candidate_numeric_preference, candidate_recommendation_status};
#[cfg(test)]
use helpers::{capture_artifact_role_name, record_variant_failure};
#[cfg(test)]
use preset_comparison::PresetComparison;
#[cfg(test)]
use roomeq_engine::room_result::RoomOptimizationResult;
#[cfg(test)]
use roomeq_model::quality::evaluate_quality_gate;
use roomeq_model::quality::{
    AcousticCorpusBaseline, AcousticCorpusBaselineEntry, AcousticCorpusScenario,
    AcousticQualityScorecard, CandidateRecommendationStatus, QualityBaselineMetrics,
    QualityBaselinePartition, QualityGateReport,
};
#[cfg(test)]
use roomeq_workflow::ctc::apply_channel_dsp_chain_to_curve;

mod baseline;
mod identities;
mod output_loss;
mod preset_comparison;
#[cfg(test)]
mod tests;

#[path = "acoustic/apply.rs"]
mod apply;
#[path = "acoustic/candidate.rs"]
mod candidate;
#[path = "acoustic/collect.rs"]
mod collect;
#[path = "acoustic/consts.rs"]
mod consts;
#[path = "acoustic/corpus_report.rs"]
mod corpus_report;
#[path = "acoustic/evaluate.rs"]
mod evaluate;
#[path = "acoustic/frozen_graph_receipt.rs"]
mod frozen_graph_receipt;
#[path = "acoustic/input.rs"]
mod input;
#[path = "acoustic/helpers.rs"]
mod helpers;
#[path = "acoustic/tests_mod.rs"]
mod tests_mod;
#[path = "acoustic/types.rs"]
mod types;

pub use types::*;

use consts::HEADROOM_TRADE_REDUCTION_DB;
use consts::HEADROOM_TRADE_RMS_DB;
use consts::RMS_TOLERANCE_DB;
use helpers::graph_reference;
use helpers::sha256_hex;
use types::CorpusReport;
use types::FrozenGraphReceipt;
use types::InputFileIdentity;
use types::ScenarioReport;
use types::VariantEvaluation;
