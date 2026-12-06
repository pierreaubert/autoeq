
use super::super::*;
use super::failed::failed;
use super::failed::headroom_input_chain;
use super::helpers::insert_gain_before_limiter;

/// Fit a conservative cut-only common electrical correction. Applying the same
/// transfer before all branches of each logical input preserves its splice.
/// The section-gain sum is an upper bound on the added attenuation, not a claim
/// about total output headroom: the full graph is replayed after every section.
pub(super) fn install_spectral_attenuation(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    use math_audio_iir_fir::BiquadFilterType;
    if !matches!(
        config.optimizer.processing_mode,
        ProcessingMode::LowLatency | ProcessingMode::MixedPhase | ProcessingMode::Hybrid
    ) {
        return Err(failed(
            "PEQ headroom refinement requires an IIR or Hybrid processing mode",
        ));
    }
    // This is a shared cut-only safety transfer, installed before every
    // branch of a logical input. Hybrid permits it outside its bass EQ band
    // because all branches receive identical magnitude and phase; full seat,
    // pre-ringing, group-delay and headroom validation still gate the trial.
    let policy = &config.optimizer.finalization;
    let routed = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref());
    let inputs: Vec<_> = routed
        .map(|graph| graph.input_channels.clone())
        .unwrap_or_else(|| result.channels.keys().cloned().collect());
    let is_routed = routed.is_some();
    let mut total_cut = 0.0;
    for _ in 0..12 {
        let outputs = crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            fs,
            dir,
            policy,
        )?;
        let electrical = outputs
            .iter()
            .filter(|output| output.peak_dbfs.is_some())
            .max_by(|a, b| a.peak_dbfs.unwrap().total_cmp(&b.peak_dbfs.unwrap()))
            .map(|worst| {
                (
                    worst.peak_dbfs.unwrap() - policy.output_ceiling_dbfs,
                    worst.peak_frequency_hz,
                )
            });
        let physical = super::physical_drive::requirements(result, config, fs, dir)?;
        let worst = electrical
            .into_iter()
            .chain(
                physical
                    .values()
                    .map(|value| (value.attenuation_db, value.frequency_hz)),
            )
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let Some((needed, peak_frequency_hz)) = worst else {
            return Ok(());
        };
        if needed <= 1e-6 && physical.values().all(|value| value.attenuation_db == 0.0) {
            return Ok(());
        }
        let cut = needed + 0.05;
        total_cut += cut;
        if total_cut > policy.max_attenuation_db {
            let margin = total_cut - policy.max_attenuation_db;
            result.metadata.stage_outcomes.push(StageOutcome {
                stage: "spectral_headroom_attenuation_budget".into(),
                status: StageStatus::Degraded,
                advisories: Vec::new(),
                checks: vec![StageCheck {
                    id: "spectral_headroom_attenuation_budget".into(),
                    kind: StageCheckKind::Safety,
                    passed: false,
                    observed: Some(total_cut),
                    limit: Some(policy.max_attenuation_db),
                    diagnostic: Some(
                        serde_json::json!({
                            "comparison": "at_most", "unit": "dB",
                            "signed_violation_margin": margin,
                            "peak_frequency_hz": peak_frequency_hz,
                            "scope": "cumulative added section cuts for sampled headroom protection"
                        })
                        .to_string(),
                    ),
                }],
            });
            return Err(failed(format!(
                "frequency-selective headroom correction exceeds attenuation budget: observed_cut_db={total_cut:.9}; limit_db={:.9}; signed_violation_margin_db={margin:.9}; peak_frequency_hz={peak_frequency_hz:.9}",
                policy.max_attenuation_db,
            )));
        }
        let lo = config.optimizer.min_freq.max(1.0);
        let hi = config.optimizer.max_freq.min(fs * 0.45);
        if lo >= hi {
            return Err(failed("no supported band for electrical shelf correction"));
        }
        // Out-of-band electrical overload still needs a bound. Shelves are
        // anchored at the measured band edge; no unmeasured acoustic response
        // is invented, and the delivered in-band effect is checked at all seats.
        let (kind, frequency) = if peak_frequency_hz < lo {
            (BiquadFilterType::Lowshelf, lo)
        } else if peak_frequency_hz >= hi {
            (BiquadFilterType::Highshelf, hi)
        } else {
            (BiquadFilterType::Peak, peak_frequency_hz)
        };
        let filter = Biquad::new(kind, frequency, fs, 0.7, -cut);
        let mut plugin = roomeq_engine::output::create_eq_plugin(&[filter]);
        plugin.parameters["label"] = serde_json::json!("final_electrical_headroom_spectral");
        if is_routed {
            plugin.parameters["room_eq_stage"] = serde_json::json!("pre_route");
        }
        for input in &inputs {
            headroom_input_chain(result, input, is_routed)?
                .plugins
                .insert(0, plugin.clone());
        }
    }
    Err(failed(
        "frequency-selective headroom correction did not converge within 12 sections",
    ))
}

pub(super) fn install_attenuation(
    result: &mut RoomOptimizationResult,
    attenuation: f64,
) -> Result<()> {
    let routed_inputs = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .map(|graph| graph.input_channels.clone());
    let inputs = routed_inputs
        .clone()
        .unwrap_or_else(|| result.channels.keys().cloned().collect());
    for input in inputs {
        let chain = headroom_input_chain(result, &input, routed_inputs.is_some())?;
        let mut gain = roomeq_engine::output::create_gain_plugin(-attenuation);
        gain.parameters["room_eq_correction_gain"] = serde_json::json!(true);
        gain.parameters["room_eq_safety_gain"] = serde_json::json!(true);
        gain.parameters["label"] = serde_json::json!("final_electrical_headroom");
        if routed_inputs.is_some() {
            gain.parameters["room_eq_stage"] = serde_json::json!("pre_route");
        }
        chain.plugins.insert(0, gain);
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn install_output_attenuation(
    result: &mut RoomOptimizationResult,
    outputs: &[roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak],
    ceiling: f64,
) -> Result<()> {
    let required =
        super::physical_drive::combined_attenuations(outputs, &Default::default(), ceiling);
    install_output_attenuation_requirements(result, &required)
}

pub(super) fn install_output_attenuation_requirements(
    result: &mut RoomOptimizationResult,
    required: &std::collections::BTreeMap<String, f64>,
) -> Result<()> {
    let routed = result
        .metadata
        .bass_management
        .as_ref()
        .and_then(|bass| bass.routing_graph.as_ref())
        .is_some();
    let independent = crate::electrical_headroom::independent_graph_output_ports(&result.channels);
    for (output, attenuation) in required {
        if *attenuation <= 0.0 {
            continue;
        }
        let mut gain = roomeq_engine::output::create_gain_plugin(-attenuation - 1e-6);
        gain.parameters["room_eq_correction_gain"] = serde_json::json!(true);
        gain.parameters["room_eq_safety_gain"] = serde_json::json!(true);
        gain.parameters["label"] = serde_json::json!("final_electrical_headroom");
        if routed {
            gain.parameters["room_eq_stage"] = serde_json::json!("post_route");
        }
        let mut installed = false;
        for (name, chain) in &mut result.channels {
            if let Some(drivers) = &mut chain.drivers {
                for driver in drivers {
                    let matches = if routed {
                        driver.name == *output
                    } else {
                        independent.get(&(name.clone(), Some(driver.name.clone()))) == Some(output)
                    };
                    if matches {
                        insert_gain_before_limiter(&mut driver.plugins, gain.clone());
                        installed = true;
                    }
                }
            } else {
                let matches = if routed {
                    *name == *output
                } else {
                    independent.get(&(name.clone(), None)) == Some(output)
                };
                if matches {
                    insert_gain_before_limiter(&mut chain.plugins, gain.clone());
                    installed = true;
                }
            }
        }
        if !installed {
            return Err(failed(format!(
                "missing electrical output owner '{}'",
                output
            )));
        }
    }
    Ok(())
}
