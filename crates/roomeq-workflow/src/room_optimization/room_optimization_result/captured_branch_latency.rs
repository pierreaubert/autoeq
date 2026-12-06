
use super::is::is_latency_alignment_plugin;
use super::is::real_branch_bulk_ms;
use super::is::release_masking_without_fir_bulk;
use super::helpers::partner_target_bulk_ms;
use super::types::CapturedBranchLatency;
use crate::chain_realization::*;
pub use roomeq_engine::room_result::RoomOptimizationResult;

pub(super) fn capture_branch_latency(
    result: &RoomOptimizationResult,
) -> std::collections::HashMap<String, CapturedBranchLatency> {
    result
        .channels
        .iter()
        .map(|(name, chain)| {
            (
                name.clone(),
                CapturedBranchLatency {
                    alignment: chain
                        .plugins
                        .iter()
                        .filter(|plugin| is_latency_alignment_plugin(plugin))
                        .cloned()
                        .collect(),
                    masking: chain.fir_temporal_masking.clone(),
                },
            )
        })
        .collect()
}

/// Reinstall FIR latency alignment orphaned by stage removal.
///
/// Reverting one branch's FIR while its crossover partners keep theirs
/// splits the crossover sum by the design delay at every downstream
/// strength: the reverted branch plays ~42 ms off its partners, failing
/// body regression and group-delay gates no strength can pass. Delays
/// commute with every linear stage, so the reverted branch rejoins the
/// surviving partner bulk exactly: mains rejoin their subs' bulk, a
/// reverted sub rejoins its mains'. Branches that never carried
/// alignment, kept theirs, or already hold converted bulk need nothing;
/// a fully reverted graph (no surviving bulk) stays at zero latency.
/// Installs track the live gap across gates (partners shed bulk after
/// the install); unmarked delays never count as bulk on either side.
pub(super) fn reinstall_orphaned_latency_alignment(
    result: &mut RoomOptimizationResult,
    captured: &std::collections::HashMap<String, CapturedBranchLatency>,
) {
    let has_subs = result.channels.values().any(is_graph_routed_bass_output);
    let sub_bulk_ms = result
        .channels
        .values()
        .filter(|chain| is_graph_routed_bass_output(chain))
        .map(real_branch_bulk_ms)
        .fold(0.0, f64::max);
    let main_bulk_ms = result
        .channels
        .values()
        .filter(|chain| !is_graph_routed_bass_output(chain))
        .map(real_branch_bulk_ms)
        .fold(0.0, f64::max);
    // Pass 1: reconcile installs from earlier gates against the live bulk.
    // Partner bulk evolves after the install (later strips, rebuilds, trial
    // states), and this gate's `captured` only covers fresh reverts, so a
    // write-once install goes stale. Track the live gap instead.
    let targets: std::collections::HashMap<String, f64> = result
        .channels
        .iter()
        .map(|(name, chain)| {
            let target = partner_target_bulk_ms(has_subs, chain, sub_bulk_ms, main_bulk_ms);
            (name.clone(), target)
        })
        .collect();
    for (name, chain) in result.channels.iter_mut() {
        let target_bulk_ms = targets.get(name).copied().unwrap_or(0.0);
        if !target_bulk_ms.is_finite() {
            continue;
        }
        let gap_ms = target_bulk_ms - real_branch_bulk_ms(chain);
        let own_index = chain.plugins.iter().position(|plugin| {
            is_latency_alignment_plugin(plugin)
                && !plugin.parameters.as_object().is_some_and(|object| {
                    object.contains_key(roomeq_engine::topology::CORRECTION_STAGE_PARAMETER)
                })
        });
        let Some(index) = own_index else {
            continue;
        };
        if gap_ms > 0.1 {
            chain.plugins[index].parameters["delay_ms"] = serde_json::json!(gap_ms);
            if let Some(masking) = chain.fir_temporal_masking.as_mut()
                && masking.masking_profile == "realigned-bulk-delay"
            {
                masking.main_time_ms = target_bulk_ms;
            }
        } else {
            chain.plugins.remove(index);
            if chain
                .fir_temporal_masking
                .as_ref()
                .is_some_and(|masking| masking.masking_profile == "realigned-bulk-delay")
            {
                chain.fir_temporal_masking = None;
            }
            release_masking_without_fir_bulk(chain);
        }
    }
    for (name, captured) in captured {
        if captured.alignment.is_empty() {
            continue;
        }
        let Some(chain) = result.channels.get_mut(name) else {
            continue;
        };
        if chain.plugins.iter().any(is_latency_alignment_plugin) {
            continue;
        }
        let target_bulk_ms = partner_target_bulk_ms(has_subs, chain, sub_bulk_ms, main_bulk_ms);
        if !target_bulk_ms.is_finite() {
            continue;
        }
        // Pass 2: install for channels reverted by this gate. The gap is
        // against real bulk (Pass 1 already reconciled older installs,
        // and unmarked delays never count toward either side).
        let gap_ms = target_bulk_ms - real_branch_bulk_ms(chain);
        // Millisecond-scale gaps are real splits; microsecond dust from
        // rounded plugin values must not churn the graph.
        if gap_ms <= 0.1 {
            continue;
        }
        let mut plugin = captured.alignment[0].clone();
        plugin.parameters["delay_ms"] = serde_json::json!(gap_ms);
        // Standalone bulk, not a crossover-block member: drop the hybrid
        // stage marker so block-atomicity validation ignores it. The
        // `hybrid_fir_latency_alignment` label still classifies it as FIR
        // correction, so baseline/fallback replays strip it with the FIR.
        if let Some(object) = plugin.parameters.as_object_mut() {
            object.remove(roomeq_engine::topology::CORRECTION_STAGE_PARAMETER);
        }
        chain.plugins.push(plugin);
        if chain.fir_temporal_masking.is_none() {
            // The reinstalled delay is pure bulk: no precursor by
            // construction, with the surviving bulk as its timing.
            chain.fir_temporal_masking = Some(captured.masking.clone().map_or(
                roomeq_model::TemporalIrMaskingMetrics {
                    main_index: 0,
                    main_time_ms: target_bulk_ms,
                    pre_ringing_peak_db: -300.0,
                    post_ringing_peak_db: -300.0,
                    pre_ringing_audible_db: -300.0,
                    post_ringing_audible_db: -300.0,
                    pre_energy_ratio_db: -300.0,
                    penalty: 0.0,
                    taps: 0,
                    sample_rate_hz: 48_000.0,
                    masking_profile: "realigned-bulk-delay".to_string(),
                    pre_mask_ms: 2.0,
                    post_mask_ms: 20.0,
                    audibility_threshold_db: -20.0,
                },
                |mut masking| {
                    masking.main_time_ms = target_bulk_ms;
                    masking
                },
            ));
        }
    }
}
