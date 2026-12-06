
use super::super::processing_method::ProcessingMethod;
use super::has::has_eq_filter_type;
use super::has::has_plugin;
use super::helpers::configured_group_crossover_bounds;
use super::helpers::hybrid_stage_was_atomically_reverted;
use super::helpers::known_baseline_advisory;
use super::helpers::route_reconstructs_optimizer_metadata;
use super::types::BassRoutingExpectation;
use super::types::HomeCinemaExpectations;
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::{
    BassManagementReport, CorrectionDecision, MultiSeatStrategy, RoomConfig, StageOutcome,
    StageStatus,
};

pub(super) fn validate_stage_outcomes(
    outcomes: &[StageOutcome],
    expect_height_alignment: bool,
    allow_safe_revert: bool,
    verified_fallback: bool,
) -> Vec<String> {
    let mut failures = Vec::new();

    for outcome in outcomes {
        // These diagnostics describe an unselected correction or unavailable
        // measurement provenance, not the independently replayed fallback.
        // Failed safety/structural checks and unrelated stages still fail.
        let candidate_diagnostic = verified_fallback
            && outcome.status == StageStatus::Degraded
            && outcome
                .checks
                .iter()
                .all(|check| check.kind == roomeq_model::StageCheckKind::Quality)
            && match outcome.stage.as_str() {
                "correction_candidate_requires_final_refinement" => {
                    outcome.checks.is_empty()
                        && matches!(outcome.advisories.as_slice(), [advisory]
                            if advisory.starts_with("optimization failed: final routed crossover underfill for '")
                                && advisory.ends_with(')'))
                }
                "optimizer_confidence" => {
                    !outcome.advisories.is_empty()
                        && outcome
                            .advisories
                            .iter()
                            .all(|advisory| advisory == "optimizer_no_selected_run")
                }
                "final_correction_selection" => {
                    outcome
                        .advisories
                        .iter()
                        .any(|advisory| advisory == "structural_baseline_published")
                        && outcome
                            .advisories
                            .iter()
                            .all(|advisory| known_baseline_advisory(advisory))
                }
                "measurement_input_conditioning" => {
                    outcome.checks.is_empty()
                        && matches!(outcome.advisories.as_slice(), [coverage, missing]
                            if coverage == "partial_conditioning_coverage;_absence_is_not_evidence_of_unchanged_input"
                                && missing.strip_prefix("channels_without_loading_receipts:")
                                    .and_then(|value| serde_json::from_str::<Vec<String>>(value).ok())
                                    .is_some_and(|channels| !channels.is_empty()
                                        && channels.iter().all(|channel| !channel.is_empty())))
                }
                stage if stage.starts_with("post_eq_main_target_preservation_") => {
                    outcome.checks.len() == 1
                        && outcome.checks[0].id == "preserved_main_target_weighted_rms_db"
                        && matches!(outcome.advisories.as_slice(), [advisory]
                            if advisory == "historical_common_peq_candidate_screen; final_native_graph_validation_required")
                }
                "routed_splice_final_replay" => {
                    outcome.checks.is_empty()
                        && matches!(outcome.advisories.as_slice(), [advisory]
                            if advisory.strip_prefix("splice_cancellation_reverted_")
                                .and_then(|value| value.strip_suffix(":improved_residual_cancellation"))
                                .is_some_and(|channel| !channel.is_empty()))
                }
                _ => false,
            };
        if candidate_diagnostic {
            continue;
        }
        let safe_reversion_stage = outcome.stage.starts_with("final_correction_safety_")
            || outcome.stage == "final_runtime_acceptance";
        if matches!(outcome.status, StageStatus::Degraded | StageStatus::Failed)
            && !(allow_safe_revert && safe_reversion_stage)
        {
            failures.push(format!(
                "stage '{}' ended {:?}: {}",
                outcome.stage,
                outcome.status,
                outcome.advisories.join(", ")
            ));
        }
    }
    if expect_height_alignment
        && !outcomes.iter().any(|outcome| {
            outcome.stage == "height_channel_alignment" && outcome.status == StageStatus::Applied
        })
    {
        let detail = outcomes
            .iter()
            .filter(|outcome| outcome.stage == "height_channel_alignment")
            .map(|outcome| format!("{:?} ({})", outcome.status, outcome.advisories.join(", ")))
            .collect::<Vec<_>>();
        failures.push(format!(
            "height-channel alignment was not applied successfully: {}",
            if detail.is_empty() {
                "stage outcome missing".to_string()
            } else {
                detail.join("; ")
            }
        ));
    }
    failures
}

pub(super) fn validate_bass_management(
    report: Option<&BassManagementReport>,
    config: &RoomConfig,
    expectation: BassRoutingExpectation,
    require_objective_progress: bool,
) -> Vec<String> {
    let mut failures = Vec::new();
    let Some(report) = report else {
        return vec!["bass-management report is missing".to_string()];
    };
    if !report.enabled {
        failures.push("bass management is not enabled in its report".to_string());
    }
    if report.redirected_bass_enabled != expectation.redirected {
        failures.push(format!(
            "redirected-bass report mismatch: expected {}, got {}",
            expectation.redirected, report.redirected_bass_enabled
        ));
    }
    if expectation.redirected && report.redirected_bass_channel_count == 0 {
        failures.push("redirected bass has no routed source channels".to_string());
    }
    if !expectation.redirected && report.redirected_bass_channel_count != 0 {
        failures.push("LFE-only case unexpectedly redirects main-channel bass".to_string());
    }

    let lfe_low_pass_hz = report.lfe.as_ref().map(|lfe| lfe.low_pass_hz);
    match report.routing_graph.as_ref() {
        Some(graph) => {
            let has_lfe_route = graph
                .routes
                .iter()
                .any(|route| route.route_kind == "lfe_lowpass_to_sub");
            let has_redirect = graph
                .routes
                .iter()
                .any(|route| route.route_kind == "redirected_bass_lowpass_to_sub");
            if !has_lfe_route {
                failures.push("bass routing graph has no LFE-to-sub route".to_string());
            }
            for route in graph
                .routes
                .iter()
                .filter(|route| route.route_kind == "lfe_lowpass_to_sub")
            {
                if route.low_pass_hz.is_none_or(|frequency| {
                    lfe_low_pass_hz.is_none_or(|expected| (frequency - expected).abs() > 1.0e-6)
                }) {
                    failures.push(format!(
                        "LFE route '{}' uses {:?} Hz instead of the configured {:.3} Hz programme cutoff",
                        route.source_channel,
                        route.low_pass_hz,
                        lfe_low_pass_hz.unwrap_or_default()
                    ));
                }
            }
            if has_redirect != expectation.redirected {
                failures.push(format!(
                    "bass routing graph redirected route mismatch: expected {}",
                    expectation.redirected
                ));
            }
            if graph
                .advisories
                .iter()
                .any(|advisory| advisory == "post_dsp_input_levels_aligned_down")
            {
                if graph.input_trim_db.is_empty() {
                    failures
                        .push("post-DSP input alignment has no recorded input trims".to_string());
                }
                for (channel, trim_db) in &graph.input_trim_db {
                    if !trim_db.is_finite() || *trim_db > 1.0e-9 {
                        failures.push(format!(
                            "post-DSP input trim for '{channel}' is not finite/down-only: {trim_db}"
                        ));
                    }
                }
                for route in graph.routes.iter().filter(|route| {
                    matches!(
                        route.route_kind.as_str(),
                        "redirected_bass_lowpass_to_sub" | "lfe_lowpass_to_sub"
                    )
                }) {
                    let expected_gain = 10.0_f64.powf(route.gain_db / 20.0);
                    if (route.gain_linear - expected_gain).abs() > 1.0e-9
                        || (route.matrix_gain - expected_gain).abs() > 1.0e-9
                    {
                        failures.push(format!(
                            "calibrated route gain mismatch for '{}' -> '{}'",
                            route.source_channel, route.destination
                        ));
                    }
                }
            }
        }
        None => failures.push("bass routing graph is missing".to_string()),
    }

    match report.headroom_simulation.as_ref() {
        Some(simulation) => {
            // This simulation intentionally precedes physical-output safety
            // gains. The caller separately replays the complete delivered graph.
            if !simulation.margin_db.is_finite() {
                failures.push(format!(
                    "bass headroom simulation failed with {:.2} dB margin",
                    simulation.margin_db
                ));
            }
            for output in &simulation.per_output {
                if !output.margin_db.is_finite() {
                    failures.push(format!(
                        "bass output '{}' failed headroom with {:.2} dB margin",
                        output.output_role, output.margin_db
                    ));
                }
            }
        }
        None => failures.push("bass headroom simulation is missing".to_string()),
    }
    if report
        .optimization
        .as_ref()
        .is_some_and(|optimization| optimization.phase_required && !optimization.phase_available)
    {
        let advisories = report
            .optimization
            .as_ref()
            .map(|optimization| optimization.advisories.join(", "))
            .unwrap_or_default();
        failures.push(format!(
            "bass optimization required phase but phase was unavailable ({advisories})"
        ));
    }
    if let Some(optimization) = report.optimization.as_ref() {
        for group in &report.groups {
            if let Some(selected) = group.selected_crossover_hz
                && let Some((minimum, maximum)) = configured_group_crossover_bounds(
                    config,
                    &group.group_id,
                    optimization.crossover_range_hz,
                )
                && !(minimum - 1.0e-6..=maximum + 1.0e-6).contains(&selected)
            {
                failures.push(format!(
                    "bass group '{}' selected {:.3} Hz outside configured [{:.3}, {:.3}] Hz",
                    group.group_id, selected, minimum, maximum
                ));
            }
            if require_objective_progress
                && let (Some(before), Some(after)) = (group.objective_before, group.objective_after)
                && after > before + 1.0e-9
            {
                failures.push(format!(
                    "bass group '{}' regressed its objective: {:.4} -> {:.4}",
                    group.group_id, before, after
                ));
            }
        }
    }
    if let Some(optimization) = report.optimization.as_ref()
        && expectation.redirected
    {
        let redirected_sources: std::collections::BTreeSet<&str> = report
            .routing_graph
            .as_ref()
            .into_iter()
            .flat_map(|graph| graph.routes.iter())
            .filter(|route| route.route_kind == "redirected_bass_lowpass_to_sub")
            .map(|route| route.source_channel.as_str())
            .collect();
        for source_channel in redirected_sources {
            let Some(source) = optimization
                .source_results
                .iter()
                .find(|source| source.source_channel == source_channel)
            else {
                failures.push(format!(
                    "bass source '{source_channel}' has no per-source optimization result"
                ));
                continue;
            };
            // A safety-restoring acceptance is the documented cost of
            // repairing excessive crossover underfill (baseline unsafe,
            // candidate fully acceptable), not an optimizer defect: exempt
            // exactly that recorded basis, nothing else.
            if source.accepted && source.safety_restored {
                continue;
            }
            if require_objective_progress {
                match (source.objective_before, source.objective_after) {
                    (Some(before), Some(after))
                        if before.is_finite()
                            && after.is_finite()
                            && after <= before + (before.abs() * 0.01).max(1.0e-9) => {}
                    (Some(before), Some(after)) => failures.push(format!(
                        "bass source '{source_channel}' regressed objective beyond tolerance: {before:.4} -> {after:.4}"
                    )),
                    _ => failures.push(format!(
                        "bass source '{source_channel}' is missing objective evidence"
                    )),
                }
            }
        }

        if let Some(graph) = report.routing_graph.as_ref() {
            for source in &optimization.source_results {
                let main_route = graph.routes.iter().find(|route| {
                    route.source_channel == source.source_channel
                        && route.route_kind == "main_highpass_to_self"
                });
                if main_route
                    .is_none_or(|route| (route.delay_ms - source.main_delay_ms).abs() > 1.0e-9)
                {
                    failures.push(format!(
                        "bass source '{}' main-route delay does not match optimizer metadata",
                        source.source_channel
                    ));
                }
                for route in graph.routes.iter().filter(|route| {
                    route.source_channel == source.source_channel
                        && route.route_kind == "redirected_bass_lowpass_to_sub"
                }) {
                    let Some(output) = optimization
                        .sub_output_results
                        .iter()
                        .find(|output| output.output_role == route.destination)
                    else {
                        failures.push(format!(
                            "bass route '{}' -> '{}' has no physical-sub metadata",
                            source.source_channel, route.destination
                        ));
                        continue;
                    };
                    let input_trim_db = graph
                        .input_trim_db
                        .get(&source.source_channel)
                        .copied()
                        .unwrap_or(0.0);
                    if !route_reconstructs_optimizer_metadata(
                        route.gain_db,
                        route.delay_ms,
                        route.polarity_inverted,
                        source.trim_db,
                        source.bass_route_delay_ms,
                        source.polarity_inverted,
                        output.gain_db,
                        output.delay_ms,
                        output.polarity_inverted,
                        input_trim_db,
                    ) {
                        failures.push(format!(
                            "bass route '{}' -> '{}' does not reconstruct optimizer metadata",
                            source.source_channel, route.destination
                        ));
                    }
                }
            }
        }
    }

    failures
}

pub(super) fn validate_hybrid_realization(result: &RoomOptimizationResult) -> Vec<String> {
    use roomeq_engine::topology::{CORRECTION_STAGE_PARAMETER, HYBRID_CROSSOVER_CORRECTION_STAGE};

    let mut failures = Vec::new();
    let mut complete_blocks = 0;
    let supporting_source_outputs: std::collections::BTreeSet<_> = result
        .metadata
        .supporting_source
        .iter()
        .flat_map(|reports| reports.values())
        .flat_map(|report| {
            [
                report.primary_output.as_str(),
                report.support_output.as_str(),
            ]
        })
        .collect();
    for (name, chain) in &result.channels {
        if supporting_source_outputs.contains(name.as_str()) {
            continue;
        }
        let hybrid_plugins: Vec<_> = chain
            .plugins
            .iter()
            .filter(|plugin| {
                plugin
                    .parameters
                    .get(CORRECTION_STAGE_PARAMETER)
                    .and_then(serde_json::Value::as_str)
                    == Some(HYBRID_CROSSOVER_CORRECTION_STAGE)
            })
            .collect();
        let has_split_or_merge = chain
            .plugins
            .iter()
            .any(|plugin| matches!(plugin.plugin_type.as_str(), "band_split" | "band_merge"));

        if hybrid_plugins.is_empty() {
            if has_split_or_merge {
                failures.push(format!(
                    "hybrid channel '{name}' contains a partial or unowned split/merge block"
                ));
            } else if !hybrid_stage_was_atomically_reverted(result, name) {
                failures.push(format!(
                    "hybrid channel '{name}' has neither a complete correction block nor an atomic safety revert"
                ));
            }
            continue;
        }

        let count = |plugin_type: &str| {
            hybrid_plugins
                .iter()
                .filter(|plugin| plugin.plugin_type == plugin_type)
                .count()
        };
        let has_alignment_delay = hybrid_plugins.iter().any(|plugin| {
            plugin.plugin_type == "delay"
                && plugin
                    .parameters
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    == Some("hybrid_fir_latency_alignment")
        });
        // The builder deliberately omits the `eq` plugin when the IIR
        // stage yields zero filters (e.g. a non-overlapping IIR band on a
        // range-limited channel): an EQ-less block is a complete chain,
        // not a dropped stage. Zero or one `eq` is accepted; everything
        // else about the atomic block stays exact.
        let complete = hybrid_plugins
            .first()
            .is_some_and(|plugin| plugin.plugin_type == "band_split")
            && hybrid_plugins
                .last()
                .is_some_and(|plugin| plugin.plugin_type == "band_merge")
            && count("band_split") == 1
            && count("convolution") == 1
            && has_alignment_delay
            && count("eq") <= 1
            && count("band_merge") == 1;
        if complete {
            complete_blocks += 1;
        } else {
            failures.push(format!(
                "hybrid channel '{name}' has an incomplete correction block: [{}]",
                hybrid_plugins
                    .iter()
                    .map(|plugin| plugin.plugin_type.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    if complete_blocks == 0 {
        failures.push("hybrid result contains no complete FIR/IIR correction block".to_string());
    }
    failures
}

pub(super) fn validate_realized_main_crossovers(
    result: &RoomOptimizationResult,
    report: &BassManagementReport,
) -> Vec<String> {
    let mut failures = Vec::new();
    let Some(graph) = report.routing_graph.as_ref() else {
        return failures;
    };
    for route in graph
        .routes
        .iter()
        .filter(|route| route.route_kind == "main_highpass_to_self")
    {
        let Some(expected_hz) = route.high_pass_hz else {
            failures.push(format!(
                "main route '{}' has no high-pass frequency",
                route.source_channel
            ));
            continue;
        };
        let realized = result
            .channels
            .get(&route.source_channel)
            .is_some_and(|chain| {
                chain.plugins.iter().any(|plugin| {
                    plugin.plugin_type == "crossover"
                        && plugin
                            .parameters
                            .get("output")
                            .and_then(serde_json::Value::as_str)
                            == Some("high")
                        && plugin
                            .parameters
                            .get("room_eq_stage")
                            .and_then(serde_json::Value::as_str)
                            == Some("route_owned")
                        && plugin
                            .parameters
                            .get("frequency")
                            .and_then(serde_json::Value::as_f64)
                            .is_some_and(|actual_hz| (actual_hz - expected_hz).abs() <= 1.0e-6)
                })
            });
        if !realized {
            let actual = result
                .channels
                .get(&route.source_channel)
                .map(|chain| {
                    chain
                        .plugins
                        .iter()
                        .map(|plugin| {
                            format!(
                                "type={}, output={:?}, stage={:?}, frequency={:?}",
                                plugin.plugin_type,
                                plugin.parameters.get("output"),
                                plugin.parameters.get("room_eq_stage"),
                                plugin.parameters.get("frequency")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("; ")
                })
                .unwrap_or_else(|| "channel missing".to_string());
            failures.push(format!(
                "main channel '{}' does not realize its {:.3} Hz route-owned crossover (actual: {})",
                route.source_channel, expected_hz, actual
            ));
        }
    }
    failures
}

pub(in super::super) fn validate_home_cinema_result(
    result: &RoomOptimizationResult,
    config: &RoomConfig,
    method: ProcessingMethod,
    expectations: HomeCinemaExpectations,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
) -> Vec<String> {
    let mut failures = Vec::new();
    let correction_decision = result
        .metadata
        .correction_acceptance
        .as_ref()
        .map(|acceptance| &acceptance.decision);
    let partially_reverted = matches!(correction_decision, Some(CorrectionDecision::RevertedStage));
    let safely_reverted = expectations.allow_safe_revert
        && matches!(
            correction_decision,
            Some(
                CorrectionDecision::RevertedStage
                    | CorrectionDecision::IdentityFallback
                    | CorrectionDecision::SafeFallback
            )
        );

    let delivered_electrical = expectations.bass_routing.map(|_| {
        super::delivered_safety::validate(
            &result.to_dsp_chain_output(),
            sample_rate,
            sidecar_dir,
            &config.optimizer.finalization,
        )
    });
    let verified_fallback = expectations.allow_safe_revert
        && matches!(
            correction_decision,
            Some(CorrectionDecision::IdentityFallback | CorrectionDecision::SafeFallback)
        )
        && delivered_electrical.as_ref().is_some_and(Result::is_ok);
    if let Some(Err(error)) = delivered_electrical {
        failures.push(format!("delivered electrical replay failed: {error}"));
    }

    if let Some(expected_phase) = expectations.fir_phase {
        match config.optimizer.fir.as_ref() {
            Some(fir) if fir.phase == expected_phase => {}
            Some(fir) => failures.push(format!(
                "FIR phase policy mismatch: expected {expected_phase}, got {}",
                fir.phase
            )),
            None => failures.push(format!(
                "FIR phase policy {expected_phase} requested but FIR config is missing"
            )),
        }
    }

    if let Some(expected) = expectations.channel_count
        && result.channels.len() != expected
    {
        failures.push(format!(
            "channel topology mismatch: expected {expected} logical channels, got {}",
            result.channels.len()
        ));
    }

    if let Some(expected) = expectations.physical_sub_count {
        let actual = result
            .channels
            .values()
            .filter_map(|chain| chain.drivers.as_ref())
            .map(Vec::len)
            .max()
            .unwrap_or(1);
        if actual != expected {
            failures.push(format!(
                "physical sub topology mismatch: expected {expected}, got {actual}"
            ));
        }
    }

    match result.metadata.correction_acceptance.as_ref() {
        Some(acceptance) => {
            if !acceptance.accepted && !partially_reverted && !safely_reverted {
                if expectations.allow_safe_revert {
                    if acceptance.reverted_stages.is_empty() {
                        failures.push(format!(
                            "correction was rejected without reverting unsafe stages: {}",
                            acceptance.violations.join(", ")
                        ));
                    }
                } else {
                    failures.push(format!(
                        "correction acceptance rejected output: {}",
                        acceptance.violations.join(", ")
                    ));
                }
            }
            if !expectations.allow_safe_revert
                && !partially_reverted
                && !acceptance.reverted_stages.is_empty()
            {
                failures.push(format!(
                    "correction stages were reverted: {}",
                    acceptance.reverted_stages.join(", ")
                ));
            }
        }
        None => failures.push("correction-acceptance report is missing".to_string()),
    }
    failures.extend(validate_stage_outcomes(
        &result.metadata.stage_outcomes,
        expectations.height_alignment,
        expectations.allow_safe_revert || partially_reverted,
        verified_fallback,
    ));

    if expectations.channel_matching
        && !result.metadata.stage_outcomes.iter().any(|outcome| {
            outcome.stage == "inter_channel_timbre_matching"
                && outcome.status == StageStatus::Applied
        })
    {
        failures.push("inter-channel timbre matching was not applied".to_string());
    }

    if expectations.timing_alignment {
        match result.metadata.timing_diagnostics.as_ref() {
            Some(timing)
                if timing.arrival_spread_before_ms.is_finite()
                    && timing.arrival_spread_after_ms.is_finite()
                    && timing.arrival_spread_after_ms <= timing.arrival_spread_before_ms + 0.05 => {
            }
            Some(timing) => failures.push(format!(
                "timing alignment did not reduce finite arrival spread: {:.3}ms -> {:.3}ms",
                timing.arrival_spread_before_ms, timing.arrival_spread_after_ms
            )),
            None => {
                let mut channels: Vec<&str> = result.channels.keys().map(String::as_str).collect();
                channels.sort_unstable();
                failures.push(format!(
                    "timing-diagnostics report is missing (output channels: {})",
                    channels.join(", ")
                ));
            }
        }
    }

    if expectations.excursion_protection {
        if !config
            .optimizer
            .excursion_protection
            .as_ref()
            .is_some_and(|feature| feature.enabled)
        {
            failures.push("excursion protection is not enabled in the merged config".to_string());
        }
        if !has_eq_filter_type(result, "highpass")
            && !has_eq_filter_type(result, "highpassvariableq")
        {
            failures.push("excursion protection emitted no realized high-pass filter".to_string());
        }
    }

    if expectations.schroeder_split {
        if !config
            .optimizer
            .schroeder_split
            .as_ref()
            .is_some_and(|feature| feature.enabled)
        {
            failures.push("Schroeder split is not enabled in the merged config".to_string());
        }
        if !has_plugin(result, "eq") {
            failures.push("Schroeder-split case emitted no realized EQ".to_string());
        }
    }

    if expectations.modal_basis
        && !config.optimizer.multi_seat.as_ref().is_some_and(|policy| {
            policy.enabled && policy.strategy == MultiSeatStrategy::ModalBasis
        })
    {
        failures.push("modal-basis SFM is not enabled in the merged config".to_string());
    }

    if let Some(bass) = expectations.bass_routing {
        failures.extend(validate_bass_management(
            result.metadata.bass_management.as_ref(),
            config,
            bass,
            !verified_fallback,
        ));
        if let Some(report) = result.metadata.bass_management.as_ref() {
            failures.extend(validate_realized_main_crossovers(result, report));
        }
    }

    if expectations.adaptive_allpass {
        match result.metadata.group_delay.as_ref() {
            Some(group_delay) => {
                if group_delay.advisory.contains("missing_coherence") {
                    failures.push(format!(
                        "group-delay optimization ignored coherence: {}",
                        group_delay.advisory
                    ));
                }
                if group_delay.mean_coherence < 0.8 {
                    failures.push(format!(
                        "group-delay mean coherence {:.3} is below 0.8",
                        group_delay.mean_coherence
                    ));
                }
                if !group_delay.applied {
                    failures
                        .push("group-delay controls were not applied to exported DSP".to_string());
                }
            }
            None => failures.push("group-delay optimization report is missing".to_string()),
        }
    }

    if expectations.all_channel_multi_seat || expectations.multi_seat_attempted {
        match result.metadata.multi_seat_coverage.as_ref() {
            Some(coverage) => {
                if !coverage.all_channel_correction_ready
                    || coverage.non_sub_channels_with_multiple_measurements
                        != coverage.non_sub_channel_count
                    || coverage.max_seat_count < 5
                {
                    failures.push(format!(
                        "incomplete all-channel multi-seat coverage: {}/{} non-sub channels, {} seats, scope {}",
                        coverage.non_sub_channels_with_multiple_measurements,
                        coverage.non_sub_channel_count,
                        coverage.max_seat_count,
                        coverage.recommended_scope
                    ));
                }
            }
            None => failures.push("multi-seat coverage report is missing".to_string()),
        }
        match result.metadata.multi_seat_correction.as_ref() {
            Some(correction) => {
                if !correction.enabled || correction.seat_count < 5 {
                    failures.push(format!(
                        "all-channel multi-seat correction was not attempted across five seats (enabled={}, applied={}, seats={})",
                        correction.enabled, correction.applied, correction.seat_count
                    ));
                }
                if correction.channels.is_empty() {
                    failures
                        .push("multi-seat correction report has no channel attempts".to_string());
                }
                if expectations.all_channel_multi_seat {
                    if !correction.applied {
                        failures
                            .push("all-channel multi-seat correction was not applied".to_string());
                    }
                    for group in &correction.role_groups {
                        if !group.pass {
                            failures.push(format!(
                                "multi-seat role group {:?} failed acceptance: rms={:?}, max_deviation={:?}, advisories={}",
                                group.role_group,
                                group.worst_rms_target_error_db,
                                group.worst_max_abs_deviation_db,
                                group.advisories.join(", ")
                            ));
                        }
                    }
                    for channel in &correction.channels {
                        if channel.primary_pass == Some(false)
                            || channel.non_primary_pass == Some(false)
                        {
                            failures.push(format!(
                                "multi-seat channel '{}' failed seat acceptance: status={}, rms={:?}, max_deviation={:?}, advisories={}",
                                channel.channel,
                                channel.status,
                                channel.rms_target_error_db,
                                channel.max_abs_deviation_db,
                                channel.advisories.join(", ")
                            ));
                        }
                    }
                }
            }
            None => failures.push("multi-seat correction report is missing".to_string()),
        }
    }

    if expectations.multi_sub {
        let has_multiple_driver_chains = result.channels.values().any(|chain| {
            chain
                .drivers
                .as_ref()
                .is_some_and(|drivers| drivers.len() >= 2)
        });
        if !has_multiple_driver_chains {
            failures.push("multi-sub case has no channel with multiple driver chains".to_string());
        }
    }

    if method == ProcessingMethod::Mixed && !safely_reverted {
        failures.extend(validate_hybrid_realization(result));
    }

    if !safely_reverted {
        match method {
            ProcessingMethod::Fir if !has_plugin(result, "convolution") => {
                failures.push("phase-linear FIR case emitted no convolution plugin".to_string());
            }
            ProcessingMethod::Mixed => {
                if !has_plugin(result, "eq") || !has_plugin(result, "convolution") {
                    failures.push(
                        "hybrid case did not emit both EQ and convolution plugins".to_string(),
                    );
                }
            }
            ProcessingMethod::MixedPhase => {
                if !has_plugin(result, "eq") || !has_plugin(result, "convolution") {
                    failures.push(
                        "mixed-phase case did not emit both EQ and excess-phase convolution"
                            .to_string(),
                    );
                }
                if result
                    .metadata
                    .mixed_phase_per_channel
                    .as_ref()
                    .is_none_or(|reports| reports.is_empty())
                {
                    failures.push("mixed-phase correction report is missing".to_string());
                }
            }
            ProcessingMethod::Iir | ProcessingMethod::Fir => {}
        }
    }
    failures
}
