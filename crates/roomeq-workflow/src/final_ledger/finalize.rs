use super::delivered_gains;
use super::helpers::joint_sub_rejection_history;
use super::helpers::processing_snapshot;
use super::helpers::refuse_negative_delays;
use super::helpers::verify_final_binding;
use super::types::ReconciliationEvents;
use super::types::reconcile_ledger;
use roomeq_model::DspGraph;
use roomeq_model::decision_ledger::{
    DecisionAction, DecisionRecord, DecisionStage, DecisionStatus,
};
#[doc = " Canonical delivered-payload identity lives with the ledger contract in"]
#[doc = " the model so the export lane can rebind carried ledgers after"]
#[doc = " reference rewriting without depending on workflow."]
pub use roomeq_model::decision_ledger::{GraphIdentity, canonical_value_identity};

/// Finalize public workflow decisions after all processing and report mutations.
pub(crate) fn finalize_result_ledger(
    result: &mut roomeq_engine::room_result::RoomOptimizationResult,
    assessed_processing: &serde_json::Value,
    sample_rate_hz: f64,
) -> Result<(), String> {
    refuse_negative_delays(result)?;
    // Inner safety stages can remove phase processing before the outer processing
    // snapshot is taken. Reconcile the operation's actual emitted FIR reference,
    // not just the later snapshot or a generic acceptance status.
    let mut rolled_back_ids = Vec::new();
    for record in &mut result.metadata.provisional_decisions {
        if record.action != DecisionAction::PhaseCorrect || record.status != DecisionStatus::Applied
        {
            continue;
        }
        let expected: Vec<_> = record
            .evidence_refs
            .iter()
            .filter_map(|value| value.strip_prefix("phase-fir:"))
            .collect();
        if expected.is_empty() {
            continue;
        }
        let references: Vec<_> = result
            .channels
            .get(&record.physical_output)
            .into_iter()
            .flat_map(|channel| {
                channel.plugins.iter().chain(
                    channel
                        .drivers
                        .iter()
                        .flatten()
                        .flat_map(|driver| &driver.plugins),
                )
            })
            .filter(|plugin| plugin.plugin_type == "convolution")
            .map(|plugin| {
                plugin
                    .parameters
                    .get("ir_file")
                    .and_then(serde_json::Value::as_str)
            })
            .collect();
        let branches_match = record
            .evidence_refs
            .iter()
            .filter_map(|value| value.strip_prefix("phase-fir-driver:"))
            .all(|binding| {
                binding.split_once(':').is_some_and(|(index, filename)| {
                    index.parse::<usize>().ok().is_some_and(|index| {
                        result
                            .channels
                            .get(&record.physical_output)
                            .and_then(|channel| channel.drivers.as_ref())
                            .is_some_and(|drivers| {
                                drivers.iter().any(|driver| {
                                    driver.index == index
                                        && driver.plugins.iter().any(|plugin| {
                                            plugin.plugin_type == "convolution"
                                                && plugin
                                                    .parameters
                                                    .get("ir_file")
                                                    .and_then(serde_json::Value::as_str)
                                                    == Some(filename)
                                        })
                                })
                            })
                    })
                })
            });
        if expected
            .iter()
            .all(|reference| references.contains(&Some(*reference)))
            && branches_match
        {
            continue;
        }
        if references.is_empty() {
            // The emitted convolution stage is gone. Keep its candidate as history
            // and emit a separate bound reversion through the canonical reconciler.
            rolled_back_ids.push(record.decision_id.clone());
            record
                .reason_codes
                .push("phase_fir_removed_before_delivery".to_owned());
        } else {
            // A redistributed/replaced FIR may preserve the effect, but a path
            // substitution alone is not a replay witness of that equivalence.
            record.status = DecisionStatus::Unresolved;
            record
                .reason_codes
                .push("phase_fir_replaced_requires_reassessment".to_owned());
        }
    }
    // A candidate-stage claim cannot be promoted against changed processing.
    // Keep the original decision and its observations as unresolved history until
    // the owning operation supplies a final replay/reversion witness. A change
    // alone cannot establish whether a particular correction was removed.
    if processing_snapshot(result)? != *assessed_processing {
        for record in &mut result.metadata.provisional_decisions {
            if matches!(
                record.status,
                DecisionStatus::Applied
                    | DecisionStatus::Constrained
                    | DecisionStatus::AlreadyAcceptable
            ) {
                record.status = DecisionStatus::Unresolved;
                record.stage = DecisionStage::Provisional;
                record.final_graph_identity = None;
                record.reason_codes.push(
                    "processing_changed_during_finalization_requires_reassessment".to_owned(),
                );
            }
        }
    }
    result.finalized_decisions = None;
    let mut output = result.to_dsp_chain_output();
    finalize_output_ledger(
        &mut output,
        &result.metadata.provisional_decisions,
        &ReconciliationEvents {
            rolled_back_ids,
            final_acceptance: result.metadata.correction_acceptance.clone(),
            ..Default::default()
        },
    )?;
    let evidence = roomeq_model::quality::graph_acceptance_evidence(&output, sample_rate_hz)?;
    output
        .correction_decisions
        .as_mut()
        .ok_or("final ledger missing")?
        .acceptance_evidence = Some(evidence);
    result.finalized_decisions = Some(roomeq_engine::room_result::FinalizedDecisions::from_output(
        &output,
    )?);
    Ok(())
}

/// Bind acceptance decisions to the native preset after assets and metadata are finalized.
///
/// # Errors
/// Returns an error for missing required metadata or an invalid decision ledger.
pub fn finalize_native_output(
    output: &mut DspGraph,
    provisional: &[DecisionRecord],
    events: &ReconciliationEvents,
    effective_config: Option<&roomeq_model::RoomConfig>,
) -> anyhow::Result<()> {
    if let Some(config) = effective_config {
        let metadata = output
            .metadata
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("RoomEQ output is missing optimization metadata"))?;
        metadata.effective_config = Some(Box::new(config.clone()));
    }
    let requested = output
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.effective_config.as_ref())
        .map(|config| config.optimizer.processing_mode.clone());
    if let Some(report) = output
        .metadata
        .as_mut()
        .and_then(|metadata| metadata.correction_acceptance.as_mut())
        && let Some(realized) = report.realized_processing
    {
        report.processing_fallback = roomeq_model::report_contracts::processing_fallback_reason(
            requested.as_ref(),
            &realized,
        );
    }
    finalize_output_ledger(output, provisional, events).map_err(|reason| {
        anyhow::anyhow!("final decision ledger refused delivered output: {reason}")
    })?;
    Ok(())
}

/// Reconcile provisional records against the delivered output and attach
/// the finalized ledger.
///
/// The identity is computed over `output` with any previous ledger
/// cleared, so a stale or forged attachment cannot survive: it is
/// replaced by reconciliation against the exact bytes being shipped.
/// Final delivery claims bind the fresh fingerprint; history stays
/// provisional. Retained joint-stage refusals are added as history. Without
/// provisional records or such refusals, the ledger is explicitly empty
/// (valid) — the report layer, not this function, explains *why*
/// no decision applied. Every emission point (native save, export
/// package) finalizes its own object; any later mutation must
/// re-finalize, which [`verify_final_binding`] enforces.
///
/// # Errors
///
/// Returns a reason when the output does not serialize or a provisional
/// record is invalid: an invalid producer fails the emission
/// fail-closed instead of shipping an unbound ledger.
pub fn finalize_output_ledger(
    output: &mut DspGraph,
    provisional: &[DecisionRecord],
    events: &ReconciliationEvents,
) -> Result<GraphIdentity, String> {
    populate_spinorama_priors_metadata(output);
    output.correction_decisions = None;
    let value = serde_json::to_value(&*output)
        .map_err(|error| format!("delivered output does not serialize: {error}"))?;
    let identity = canonical_value_identity(&value);
    let mut records = provisional.to_vec();
    let gains = super::delivered_gains::records(output)?;
    for previous in provisional.iter().filter(|record| {
        record
            .decision_id
            .starts_with(super::delivered_gains::ID_PREFIX)
    }) {
        if !gains
            .iter()
            .any(|gain| gain.decision_id == previous.decision_id)
        {
            return Err(format!(
                "stale delivered gain record: {}",
                previous.decision_id
            ));
        }
    }
    for record in joint_sub_rejection_history(output)?
        .into_iter()
        .chain(gains)
    {
        if let Some(existing) = records
            .iter()
            .find(|existing| existing.decision_id == record.decision_id)
        {
            let mut comparable = existing.clone();
            // Reconciliation may append final-acceptance context, but must
            // never replace the source refusal or promote it to applied EQ.
            comparable
                .reason_codes
                .retain(|code| !code.starts_with("final_acceptance_"));
            // A repeated finalization may carry the previous binding. The
            // processing facts must still match the freshly derived record.
            if record
                .decision_id
                .starts_with(super::delivered_gains::ID_PREFIX)
            {
                comparable.stage = record.stage;
                comparable.final_graph_identity = record.final_graph_identity.clone();
            }
            if comparable != record {
                return Err(format!(
                    "conflicting {} history: {}",
                    if record.decision_id.starts_with(delivered_gains::ID_PREFIX) {
                        "delivered-gain"
                    } else {
                        "joint-stage"
                    },
                    record.decision_id
                ));
            }
        } else {
            records.push(record);
        }
    }
    for record in &records {
        record
            .validate()
            .map_err(|reason| format!("provisional record refused: {reason}"))?;
    }
    let mut ledger = reconcile_ledger(&records, &identity, events);
    ledger.payload_binding = Some(roomeq_model::payload_binding::PayloadBinding::new(
        &value,
        &identity.fingerprint,
    ));
    verify_final_binding(&ledger, &identity)?;
    output.correction_decisions = Some(ledger);
    Ok(identity)
}

fn populate_spinorama_priors_metadata(output: &mut DspGraph) {
    let mut priors = std::collections::HashMap::new();
    for (channel_name, chain) in &output.channels {
        for plugin in &chain.plugins {
            if let Some(prior_val) = plugin.parameters.get("spinorama_prior")
                && let Ok(prior) = serde_json::from_value::<roomeq_model::SpinoramaPriorMetadata>(
                    prior_val.clone(),
                )
            {
                priors.insert(channel_name.clone(), prior);
            }
        }
    }
    if !priors.is_empty()
        && let Some(ref mut metadata) = output.metadata
        && metadata.spinorama_priors.is_none()
    {
        metadata.spinorama_priors = Some(priors);
    }
}
