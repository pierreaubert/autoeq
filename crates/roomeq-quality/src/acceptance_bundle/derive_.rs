
use super::assess::assess_output_headroom;
use super::helpers::HEADROOM_EPSILON_DB;
use super::types::DspDispositionView;
use super::types::HeadroomVerdict;
use super::types::RoutedHeadroomView;
use super::types::ViewProvenance;
use super::types::combine_verdicts;
use super::types::disposition_for_chain;

/// Derive final per-channel DSP dispositions from a finalized graph.
///
/// The derivation is total and single-counting: rebuilding from the same
/// graph bytes yields the same view (last write wins; no stale merges),
/// and every gain/delay/inversion fact comes from exactly one stage sum.
///
/// # Errors
///
/// Returns a reason when the graph holds no channels or a gain/delay
/// stage lacks a finite parameter: an unmeasurable chain is unavailable,
/// never half-derived.
pub fn derive_dsp_dispositions(
    graph: &roomeq_model::DspGraph,
    provenance: ViewProvenance,
    settings_hash: String,
) -> Result<DspDispositionView, String> {
    if graph.channels.is_empty() {
        return Err(String::from(
            "no channels in the finalized graph; disposition unavailable",
        ));
    }
    let value = serde_json::to_value(graph)
        .map_err(|error| format!("finalized graph does not serialize: {error}"))?;
    let mut cleared = value.clone();
    if let Some(object) = cleared.as_object_mut() {
        object.remove("correction_decisions");
    }
    let graph_identity =
        roomeq_model::decision_ledger::canonical_value_identity(&cleared).fingerprint;
    let mut channels: Vec<String> = graph.channels.keys().cloned().collect();
    channels.sort();
    let mut dispositions = Vec::with_capacity(channels.len());
    let unavailable = vec![
        String::from("mute is not a graph stage; muting lives outside the delivered graph"),
        String::from("FIR tap counts need sidecar bytes; references only"),
    ];
    for channel in channels {
        let chain = graph.channels.get(&channel).expect("channel listed");
        dispositions.push(disposition_for_chain(channel, chain, None)?);
    }
    if provenance.graph_identity != graph_identity {
        return Err(String::from(
            "disposition provenance does not identify the supplied graph",
        ));
    }
    Ok(DspDispositionView {
        provenance,
        settings_hash,
        graph_identity,
        channels: dispositions,
        unavailable,
    })
}

/// Re-derive the headroom verdict from a view's stored evidence.
///
/// The bundle gate re-runs the assessment over the retained per-output
/// inputs instead of trusting deserialized flags, so tampering with
/// `passes` or a per-output verdict over failing evidence is rejected.
/// Returns the verdict plus whether the stored assessment matches the
/// re-derived one.
pub fn derive_headroom_verdict(view: &RoutedHeadroomView) -> (HeadroomVerdict, bool) {
    if view.outputs.is_empty() {
        // Legacy views predate per-output evidence: the bare dB limits carry
        // no calibration or trial, so physical margin is unknowable.
        let verdict = match view.true_peak_dbfs {
            Some(peak)
                if peak.is_finite()
                    && view.digital_ceiling_dbfs.is_finite()
                    && peak <= view.digital_ceiling_dbfs + HEADROOM_EPSILON_DB =>
            {
                HeadroomVerdict::Unknown
            }
            Some(_) => HeadroomVerdict::Fail,
            None => HeadroomVerdict::Unknown,
        };
        return (verdict, !view.passes);
    }
    let mut consistent = true;
    let mut verdicts = Vec::with_capacity(view.outputs.len());
    for output in &view.outputs {
        let recomputed = assess_output_headroom(view.digital_ceiling_dbfs, &output.input);
        consistent = consistent && recomputed == *output;
        verdicts.push(recomputed.verdict);
    }
    let verdict = combine_verdicts(&verdicts);
    consistent = consistent && (view.passes == (verdict == HeadroomVerdict::Pass));
    (verdict, consistent)
}
