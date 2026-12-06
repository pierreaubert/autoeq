
use super::super::helpers::invalid;
use super::super::*;
use super::configured::configured_bass_graph;

/// Restore configured physical low-passes for every input, including LFE.
pub(in super::super) fn restore_physical_sub_crossovers(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
) -> Result<bool> {
    let Some(subs) = config
        .system
        .as_ref()
        .and_then(|system| system.subwoofers.as_ref())
    else {
        return Ok(false);
    };
    let Some(roomeq_model::SubwooferCrossoverRef::PerSub(keys)) = &subs.crossover else {
        return Ok(false);
    };
    // The engine treats one-element lists as the legacy shared crossover,
    // not a physical-output filter. The frozen graph must use the same rule.
    if keys.len() < 2 {
        return Ok(false);
    }
    let Some(graph) = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
    else {
        return Ok(false);
    };
    // A legacy group alias does not enumerate physical outputs; that path
    // retains the configured route-owned crossover rather than inventing IDs.
    if graph.physical_sub_outputs.len() != subs.outputs.len()
        || !subs
            .outputs
            .iter()
            .all(|output| graph.physical_sub_outputs.contains(&output.id))
    {
        return Ok(false);
    }
    for (index, output) in subs.outputs.iter().enumerate() {
        let crossover = keys
            .get(index)
            .and_then(|key| config.crossovers.as_ref()?.get(key))
            .ok_or_else(|| invalid("configured physical sub crossover unavailable"))?;
        let frequency = crossover
            .frequency
            .or_else(|| crossover.frequency_range.map(|(lo, hi)| (lo * hi).sqrt()))
            .ok_or_else(|| invalid("configured physical sub crossover frequency unavailable"))?;
        let kind = roomeq_engine::topology::bass_management_crossover_type_candidates(
            &crossover.crossover_type,
        )
        .into_iter()
        .next()
        .ok_or_else(|| invalid("configured physical sub crossover family unavailable"))?;
        let plugin = PluginConfigWrapper {
            plugin_type: "crossover".into(),
            parameters: serde_json::json!({
                "type":kind,"frequency":frequency,"output":"low","room_eq_stage":"post_route"
            }),
        };
        let mut installed = false;
        for (owner, chain) in &mut result.channels {
            if let Some(driver) = chain
                .drivers
                .as_mut()
                .and_then(|drivers| drivers.iter_mut().find(|driver| driver.name == output.id))
            {
                driver.plugins.push(plugin.clone());
                installed = true;
                break;
            }
            if *owner == output.id && chain.drivers.is_none() {
                chain.plugins.push(plugin.clone());
                installed = true;
                break;
            }
        }
        if !installed {
            return Err(invalid(format!(
                "configured physical sub '{}' has no output owner",
                output.id
            )));
        }
    }
    Ok(true)
}

pub(super) fn reference_graph(
    result: &RoomOptimizationResult,
    config: &RoomConfig,
) -> Result<RoomOptimizationResult> {
    // The configured reference replays per-channel chains only; a global
    // CTC stage is not part of that comparison and must not void it.
    // Cardioid and DBA are physical sub-array topologies whose delivered
    // result is ordinary per-channel driver chains, exactly like MultiSub:
    // excluding them made the configured comparison (and therefore final
    // candidate selection) unavailable for every cardioid/DBA system.
    // SupportingSource keeps its own workflow and stays excluded.
    if config.speakers.values().any(|speaker| {
        !matches!(
            speaker,
            SpeakerConfig::Single(_)
                | SpeakerConfig::Group(_)
                | SpeakerConfig::MultiSub(_)
                | SpeakerConfig::Topology(_)
                | SpeakerConfig::Dba(_)
                | SpeakerConfig::Cardioid(_)
        )
    }) {
        return Err(invalid(
            "configured comparison requires explicit Single/Group/MultiSub/Topology/Dba/Cardioid physical topology",
        ));
    }
    let mut reference = result.clone();
    for chain in reference.channels.values_mut() {
        // Explicit physical calibration is configuration, not an optimized
        // correction or derived channel alignment. A reference that discards
        // it cannot be published as a configured fallback on the same plane.
        chain.plugins.retain(|plugin| {
            matches!(plugin.plugin_type.as_str(), "gain" | "delay")
                && matches!(
                    plugin.parameters["label"].as_str(),
                    Some("speaker_calibration" | "configured_sub_gain")
                )
        });
        if let Some(drivers) = &mut chain.drivers {
            // Joint array steering is structural for this comparison: the
            // finalization candidates being judged never scale the plain
            // per-driver gain/delay controls (only EQ/FIR kernels and
            // explicitly labeled refinement trims), and the joint stage
            // already accepted them. Keep those controls on the reference
            // so the comparison judges the correction actually under
            // selection, on the same plane as final-seat replay.
            let keep_array_steering = chain.joint_sub.is_some();
            for driver in drivers {
                if keep_array_steering {
                    driver.plugins.retain(|plugin| {
                        matches!(plugin.plugin_type.as_str(), "gain" | "delay")
                            && plugin
                                .parameters
                                .get("room_eq_correction_gain")
                                .and_then(serde_json::Value::as_bool)
                                != Some(true)
                            && plugin
                                .parameters
                                .get("room_eq_correction_delay")
                                .and_then(serde_json::Value::as_bool)
                                != Some(true)
                            && plugin
                                .parameters
                                .get("label")
                                .and_then(serde_json::Value::as_str)
                                .is_none()
                    });
                } else {
                    driver.plugins.clear();
                }
            }
        }
    }
    for channel in reference.channel_results.values_mut() {
        channel.biquads.clear();
        channel.fir_coeffs = None;
    }
    restore_configured_driver_crossovers(&mut reference, config)?;
    let physical_per_sub = restore_physical_sub_crossovers(&mut reference, config)?;
    if let Some(bass) = reference.metadata.bass_management.as_mut()
        && bass.routing_graph.is_some()
    {
        let mut graph = configured_bass_graph(config, physical_per_sub)?;
        graph.post_dsp_main_alignment_band_hz = bass
            .routing_graph
            .as_ref()
            .and_then(|previous| previous.post_dsp_main_alignment_band_hz)
            .or(graph.post_dsp_main_alignment_band_hz);
        if bass.routing_graph.as_ref().is_some_and(|previous| {
            previous
                .advisories
                .iter()
                .any(|value| value == "post_dsp_input_levels_aligned_down")
        }) && !graph
            .advisories
            .iter()
            .any(|value| value == "post_dsp_input_levels_aligned_down")
        {
            graph
                .advisories
                .push("post_dsp_input_levels_aligned_down".into());
        }
        let effective = roomeq_engine::home_cinema::effective_bass_management(config);
        let physical_lfe_gain = effective
            .as_ref()
            .filter(|management| management.config.apply_lfe_gain_to_chain)
            .map_or(0.0, |management| management.config.lfe_playback_gain_db);
        let (gain, _) =
            roomeq_engine::home_cinema::limited_sub_gain(physical_lfe_gain, effective.as_ref());
        if gain.abs() > 1e-12 {
            let mut owners = std::collections::BTreeSet::new();
            for output in &graph.physical_sub_outputs {
                let owner = reference
                    .channels
                    .iter()
                    .find(|(name, chain)| {
                        *name == output
                            || chain.drivers.as_ref().is_some_and(|drivers| {
                                drivers.iter().any(|driver| driver.name == *output)
                            })
                    })
                    .map(|(name, _)| name.clone())
                    .ok_or_else(|| invalid("configured sub output owner unavailable"))?;
                owners.insert(owner);
            }
            for owner in owners {
                let mut plugin = roomeq_engine::output::create_gain_plugin(gain);
                plugin.parameters["room_eq_stage"] = serde_json::json!("post_route");
                reference
                    .channels
                    .get_mut(&owner)
                    .expect("checked configured owner")
                    .plugins
                    .push(plugin);
            }
        }
        bass.routing_graph = Some(graph);
    }
    Ok(reference)
}

pub(super) fn restore_configured_driver_crossovers(
    reference: &mut RoomOptimizationResult,
    config: &RoomConfig,
) -> Result<()> {
    for (input, chain) in &mut reference.channels {
        let key = config
            .system
            .as_ref()
            .and_then(|system| system.speakers.get(input))
            .map_or(input.as_str(), String::as_str);
        // Legacy groups declare no explicit bands; the processing adapter
        // already drives them through the synthesized legacy topology, so
        // restore their configured crossovers on that same identity plane.
        let topology = match config.speakers.get(key) {
            Some(SpeakerConfig::Topology(topology)) => topology.clone(),
            Some(SpeakerConfig::Group(group)) => group.to_legacy_topology(),
            _ => continue,
        };
        let bands = topology.acoustic_bands().map_err(invalid)?;
        let drivers = chain
            .drivers
            .as_mut()
            .ok_or_else(|| invalid("configured topology physical drivers unavailable"))?;
        if drivers.len() != topology.drivers.len()
            || topology.drivers.iter().any(|declared| {
                drivers
                    .iter()
                    .filter(|driver| driver.name == declared.id)
                    .count()
                    != 1
            })
        {
            return Err(invalid(
                "configured topology physical driver identities differ",
            ));
        }
        if bands.len() < 2 {
            continue;
        }
        let crossover = topology
            .crossover
            .as_ref()
            .and_then(|key| config.crossovers.as_ref()?.get(key))
            .ok_or_else(|| invalid("configured topology crossover unavailable"))?;
        let frequencies = crossover
            .frequencies
            .clone()
            .or_else(|| {
                crossover
                    .frequency
                    .or_else(|| {
                        crossover
                            .frequency_range
                            .map(|(low, high)| (low * high).sqrt())
                    })
                    .map(|frequency| vec![frequency])
            })
            .ok_or_else(|| invalid("configured topology crossover frequencies unavailable"))?;
        if frequencies.len() != bands.len() - 1
            || frequencies
                .iter()
                .any(|frequency| !frequency.is_finite() || *frequency <= 0.0)
            || frequencies.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(invalid(
                "configured topology crossover frequencies do not cover ordered bands",
            ));
        }
        let family = roomeq_engine::topology::bass_management_crossover_type_candidates(
            &crossover.crossover_type,
        )
        .first()
        .cloned()
        .ok_or_else(|| invalid("configured topology crossover family unavailable"))?;
        for (band_index, band) in bands.iter().enumerate() {
            for index in band {
                let id = &topology.drivers[*index].id;
                let driver = drivers
                    .iter_mut()
                    .find(|driver| driver.name == *id)
                    .expect("checked configured driver identity");
                if band_index > 0 {
                    driver
                        .plugins
                        .push(roomeq_engine::output::create_crossover_plugin(
                            &family,
                            frequencies[band_index - 1],
                            "high",
                        ));
                }
                if band_index < frequencies.len() {
                    driver
                        .plugins
                        .push(roomeq_engine::output::create_crossover_plugin(
                            &family,
                            frequencies[band_index],
                            "low",
                        ));
                }
            }
        }
    }
    Ok(())
}

/// Freeze protection from declared, snapshotted source data.
pub(super) fn restore_configured_excursion(
    reference: &mut RoomOptimizationResult,
    config: &RoomConfig,
    fs: f64,
) -> Result<BTreeMap<String, Vec<math_audio_iir_fir::Biquad>>> {
    let mut conditioning = BTreeMap::new();
    let routed = reference
        .metadata
        .bass_management
        .as_ref()
        .is_some_and(|bass| bass.routing_graph.is_some());
    if !config
        .optimizer
        .excursion_protection
        .as_ref()
        .is_some_and(|protection| protection.enabled)
    {
        return Ok(conditioning);
    }
    for (input, chain) in &mut reference.channels {
        let key = config
            .system
            .as_ref()
            .and_then(|system| system.speakers.get(input))
            .or_else(|| {
                config
                    .system
                    .as_ref()?
                    .subwoofers
                    .as_ref()?
                    .outputs
                    .iter()
                    .find(|output| output.id == *input)
                    .map(|output| &output.speaker)
            })
            .map_or(input.as_str(), String::as_str);
        let Some(SpeakerConfig::Single(source)) = config.speakers.get(key) else {
            continue;
        };
        let measurement = autoeq_measurements::read::load_source(source)
            .map_err(|error| invalid(format!("configured excursion source {input}: {error}")))?;
        let filters = roomeq_engine::channel_preprocessing::generate_excursion_filters(
            config,
            &measurement,
            fs,
        );
        if !filters.is_empty() {
            let mut plugin =
                roomeq_engine::output::create_labeled_eq_plugin(&filters, "excursion_protection");
            if routed {
                // Protect the physical output after bass routing; do not
                // filter redirected bass with the main speaker's protection.
                plugin = roomeq_engine::topology::mark_plugin_stage(plugin, "post_route");
            } else {
                // Only direct inputs have a target conditioned by one filter
                // stack. Routed targets use the complete reference replay.
                conditioning.insert(input.clone(), filters);
            }
            chain.plugins.push(plugin);
        }
    }
    Ok(conditioning)
}
