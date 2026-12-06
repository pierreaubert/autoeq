
use super::super::helpers::invalid;
use super::super::helpers::measured;
use super::super::physical::physical_captures;
use super::super::replay::replay;
use super::super::types::ReplayContext;
use super::super::*;
pub(super) use super::lfe_target::LfeTargetReference;
use super::helpers::METHOD;
use super::helpers::graph_hash;
use super::helpers::observation_config;
use super::restore::reference_graph;
use super::restore::restore_configured_excursion;
use super::types::PreparedBaseline;
use super::types::PreparedBaselineResult;
use roomeq_model::{ConfiguredBaselineComparison, ConfiguredBaselineResidual};

/// Share one configured reference across parallel finalization trials.
#[derive(Debug)]
pub(in super::super::super) struct ConfiguredComparison<'a> {
    pub(super) config: &'a RoomConfig,
    pub(super) fs: f64,
    pub(super) dir: &'a Path,
    pub(super) reference: std::result::Result<RoomOptimizationResult, String>,
    pub(super) lfe_target: Option<LfeTargetReference>,
    pub(super) excursion: BTreeMap<String, Vec<math_audio_iir_fir::Biquad>>,
    pub(super) digest: Option<String>,
    pub(super) training: std::result::Result<BTreeMap<String, Vec<Curve>>, String>,
    pub(super) held_out: BTreeMap<String, Vec<Curve>>,
    pub(super) resources: std::result::Result<roomeq_engine::eq::EqResources, String>,
    pub(super) baselines:
        std::sync::Mutex<BTreeMap<(String, String, usize), PreparedBaselineResult>>,
    /// Safety attenuation the source graph already carries, per channel.
    /// It is delivered program protection, not a candidate change, so the
    /// level match below must not match it away.
    pub(super) source_safety_db: BTreeMap<String, f64>,
}

impl<'a> ConfiguredComparison<'a> {
    pub(in super::super::super) fn new(
        result: &RoomOptimizationResult,
        captures: &[Capture],
        held_out: &HashMap<String, Vec<Curve>>,
        config: &'a RoomConfig,
        fs: f64,
        dir: &'a Path,
    ) -> Self {
        let mut excursion = BTreeMap::new();
        let reference = reference_graph(result, config)
            .and_then(|mut reference| {
                excursion = restore_configured_excursion(&mut reference, config, fs)?;
                Ok(reference)
            })
            .map_err(|error| error.to_string());
        let digest = reference
            .as_ref()
            .ok()
            .and_then(|reference| graph_hash(reference).ok());
        let lfe_target = reference
            .as_ref()
            .ok()
            .and_then(|reference| LfeTargetReference::from_configured(reference, config));
        Self {
            config,
            fs,
            dir,
            reference,
            lfe_target,
            excursion,
            digest,
            training: physical_captures(captures, result).map_err(|error| error.to_string()),
            held_out: held_out
                .iter()
                .map(|(name, curves)| (name.clone(), curves.clone()))
                .collect(),
            resources: crate::prepare_eq_resources(&config.optimizer, config.target_curve.as_ref())
                .map_err(|error| error.to_string()),
            baselines: Default::default(),
            source_safety_db: result
                .channels
                .iter()
                .map(|(name, chain)| {
                    let sum = chain
                        .plugins
                        .iter()
                        .chain(
                            chain
                                .drivers
                                .iter()
                                .flatten()
                                .flat_map(|driver| driver.plugins.iter()),
                        )
                        .filter(|plugin| {
                            plugin.plugin_type == "gain"
                                && plugin
                                    .parameters
                                    .get("room_eq_safety_gain")
                                    .and_then(serde_json::Value::as_bool)
                                    == Some(true)
                        })
                        .filter_map(|plugin| {
                            plugin
                                .parameters
                                .get("gain_db")
                                .and_then(serde_json::Value::as_f64)
                                .filter(|value| value.is_finite())
                        })
                        .sum();
                    (name.clone(), sum)
                })
                .collect(),
        }
    }

    /// Materialize configured controls with measurement-derived display carriers.
    pub(in super::super::super) fn fallback_graph(&self) -> Result<RoomOptimizationResult> {
        let mut reference = self
            .reference
            .as_ref()
            .map_err(|error| invalid(error.clone()))?
            .clone();
        let physical = self.physical("training")?;
        // The routed replay uses physical captures directly. Display reconstruction
        // also needs carriers belonging to these configured controls, rather than
        // the discarded optimized driver sum. Common gains are applied later.
        let mut aggregate = reference.clone();
        aggregate.metadata.bass_management = None;
        for chain in aggregate.channels.values_mut() {
            chain.plugins.clear();
        }
        let context = ReplayContext {
            config: self.config,
            partition: "training",
            fs: self.fs,
            dir: self.dir,
        };
        for (input, chain) in &mut reference.channels {
            let (summed, _) = replay(&aggregate, physical, input, 0, false, &context)?;
            chain.initial_curve = Some((&summed.curve).into());
            chain.final_curve = None;
            chain.eq_response = None;
            if let Some(drivers) = &mut chain.drivers {
                for driver in drivers {
                    let raw = physical
                        .get(&driver.name)
                        .and_then(|curves| curves.first())
                        .ok_or_else(|| {
                            invalid(format!(
                                "configured fallback capture unavailable: {}",
                                driver.name
                            ))
                        })?;
                    driver.initial_curve = Some(raw.into());
                }
            }
            if let Some(channel) = reference.channel_results.get_mut(input) {
                channel.final_curve = summed.curve;
            }
        }
        reference
            .metadata
            .stage_outcomes
            .retain(|stage| stage.stage != "configured_fallback_carriers");
        reference.metadata.stage_outcomes.push(roomeq_model::StageOutcome {
            stage: "configured_fallback_carriers".into(),
            status: roomeq_model::StageStatus::Applied,
            checks: Vec::new(),
            advisories: vec!["playback_carriers_rebuilt_from_physical_captures; original_input_conditioning_preserved".into()],
        });
        reference.deployed_source_curves.clear();
        if let Some(bass) = reference.metadata.bass_management.as_mut() {
            // The new routing graph owns the controls. Do not let optimized
            // summaries supply obsolete settings to reconstruction or export.
            let graph = bass.routing_graph.take();
            *bass = roomeq_engine::home_cinema::bass_management_report(self.config, None, false)
                .ok_or_else(|| invalid("configured fallback bass-management report unavailable"))?;
            bass.routing_graph = graph;
            bass.advisory = "configured_controls_restored_for_fallback".into();
        }
        Ok(reference)
    }

    pub(super) fn physical(&self, partition: &str) -> Result<&BTreeMap<String, Vec<Curve>>> {
        if partition == "training" {
            self.training
                .as_ref()
                .map_err(|error| invalid(error.clone()))
        } else {
            Ok(&self.held_out)
        }
    }

    pub(super) fn prepare_baseline(
        &self,
        partition: &str,
        input: &str,
        seat: usize,
    ) -> PreparedBaselineResult {
        (|| -> Result<std::sync::Arc<PreparedBaseline>> {
            let reference = self
                .reference
                .as_ref()
                .map_err(|error| invalid(error.clone()))?;
            let resources = self
                .resources
                .as_ref()
                .map_err(|error| invalid(error.clone()))?;
            let physical = self.physical(partition)?;
            let mut observation =
                observation_config(self.config, reference, physical, input, seat)?;
            // Comparison targets use observed support, never mode-specific EQ bounds.
            observation.optimizer.correction_band = None;
            let context = ReplayContext {
                config: &observation,
                partition,
                fs: self.fs,
                dir: self.dir,
            };
            let (pre, outputs) = replay(reference, physical, input, seat, false, &context)?;
            // A direct physical target is already calibrated to this complete
            // input. A routed main-only carrier does not describe the coherent
            // main-plus-sub reference, so that comparison uses its frozen fit.
            let direct_physical_target = reference
                .metadata
                .bass_management
                .as_ref()
                .and_then(|bass| bass.routing_graph.as_ref())
                .is_none()
                .then(|| {
                    reference
                        .channels
                        .get(input)
                        .and_then(|chain| chain.physical_correction_target.as_ref())
                })
                .flatten();
            // Broadband level is relative unless a direct physical target
            // already calibrates this complete input. That includes LFE:
            // its forwarded target freezes the configured structural
            // shape, while delivered sub level is set by bass management
            // (applied sub gain), not by the correction under selection.
            // Scoring LFE absolute would judge that structural gain as
            // target error on the LFE input alone while seat validation
            // and the mains paths judge shape on the relative plane.
            let normalize_level = direct_physical_target.is_none();
            let target_measurement = if self.excursion.contains_key(input) {
                measured(physical, input, seat)?
            } else {
                &pre.curve
            };
            let lfe_target = self
                .lfe_target
                .as_ref()
                .map(|reference| reference.target(physical, input, seat, &context, resources))
                .transpose()?
                .flatten();
            let target = lfe_target
                .or_else(|| direct_physical_target.map(|target| Curve::from(target.curve.clone())))
                .unwrap_or_else(|| {
                    let target = roomeq_engine::fir::prepared_fir_target_curve(
                        target_measurement,
                        observation.optimizer.active_correction_band(),
                        resources,
                    );
                    match self.excursion.get(input) {
                        Some(filters) => {
                            roomeq_engine::channel_preprocessing::apply_excursion_filters_to_curve(
                                target, filters, self.fs,
                            )
                        }
                        None => target,
                    }
                });
            Ok(std::sync::Arc::new(PreparedBaseline {
                observation,
                pre,
                outputs,
                target,
                normalize_level,
            }))
        })()
        .map_err(|error| error.to_string())
    }

    pub(in super::super::super) fn attach(&self, result: &mut RoomOptimizationResult) {
        // Routed comparisons must score the delivered logical-input transfer,
        // including its calibration before the main/bass split. Removing a
        // gain by label would rank a different playback graph and can turn an
        // improving delivered response into a reported regression. Direct
        // channels retain their existing calibrated physical-target plane.
        let routed = result
            .metadata
            .bass_management
            .as_ref()
            .and_then(|bass| bass.routing_graph.as_ref())
            .is_some();
        // The direct configured baseline is replayed from unprocessed captures, so
        // it carries no level-alignment gains. Judge every graph on that
        // same plane: strip alignment gains from the replayed candidate
        // instead of counting the intentional inter-channel level shift as
        // per-channel target error. Alignment itself is verified by the
        // final channel-level alignment stage and by seat validation
        // against the pre-alignment frozen baseline.
        let mut replay_result = result.clone();
        for chain in replay_result.channels.values_mut().filter(|_| !routed) {
            chain.plugins.retain(|plugin| {
                !matches!(
                    plugin
                        .parameters
                        .get("label")
                        .and_then(serde_json::Value::as_str),
                    Some(
                        "automatic_input_level_alignment"
                            | "post_dsp_input_level_alignment"
                            | "final_channel_level_alignment"
                    )
                )
            });
            if let Some(drivers) = &mut chain.drivers {
                for driver in drivers {
                    driver.plugins.retain(|plugin| {
                        !matches!(
                            plugin
                                .parameters
                                .get("label")
                                .and_then(serde_json::Value::as_str),
                            Some(
                                "automatic_input_level_alignment"
                                    | "post_dsp_input_level_alignment"
                                    | "final_channel_level_alignment"
                            )
                        )
                    });
                }
            }
        }
        let Some(seats) = result
            .metadata
            .correction_acceptance
            .as_ref()
            .and_then(|report| report.acoustic_quality.as_ref())
            .map(|score| score.final_seats.clone())
        else {
            return;
        };
        let empty = || ConfiguredBaselineComparison {
            method: METHOD.into(),
            playback_graph_sha256: self.digest.clone(),
            residuals: Vec::new(),
            unavailable: Vec::new(),
        };
        let mut training = empty();
        let mut validation = empty();
        for seat in seats {
            let partition = if seat.partition == "training" {
                &mut training
            } else {
                &mut validation
            };
            let attempt = (|| -> Result<ConfiguredBaselineResidual> {
                let key = (
                    seat.partition.clone(),
                    seat.logical_input.clone(),
                    seat.seat_index,
                );
                // Only raw reference preparation is serialized. Release the lock
                // before expensive candidate DSP replay; failures are cached too.
                let baseline = self
                    .baselines
                    .lock()
                    .expect("configured baseline cache poisoned")
                    .entry(key)
                    .or_insert_with(|| {
                        self.prepare_baseline(&seat.partition, &seat.logical_input, seat.seat_index)
                    })
                    .clone()
                    .map_err(invalid)?;
                let physical = self.physical(&seat.partition)?;
                let context = ReplayContext {
                    config: &baseline.observation,
                    partition: &seat.partition,
                    fs: self.fs,
                    dir: self.dir,
                };
                let (mut post, delivered_outputs) = replay(
                    &replay_result,
                    physical,
                    &seat.logical_input,
                    seat.seat_index,
                    false,
                    &context,
                )?;
                // When the configured target's absolute level is relative
                // (`normalize_level`), a common level shift is not target
                // error: match the candidate's broadband level to the
                // baseline over the evaluated band before scoring, so the
                // configured metric ranks shape. Absolute targets keep
                // the unshifted candidate. Safety attenuation the source
                // graph already carries is excluded from the match: it is
                // delivered protection, and matching it away would credit
                // the candidate with level it does not deliver. The applied
                // shift is recorded in the residual's
                // post-reference gain below, so a pure broadband change
                // still registers as a playback change.
                let mut level_match_db = 0.0_f64;
                if baseline.normalize_level {
                    let aligned_post =
                        autoeq_core::interpolate_log_space(&baseline.pre.curve.freq, &post.curve);
                    let (mut sum, mut count) = (0.0_f64, 0usize);
                    for ((freq, pre_level), post_level) in baseline
                        .pre
                        .curve
                        .freq
                        .iter()
                        .zip(baseline.pre.curve.spl.iter())
                        .zip(aligned_post.spl.iter())
                    {
                        if *freq >= baseline.observation.optimizer.min_freq
                            && *freq <= baseline.observation.optimizer.max_freq
                        {
                            sum += pre_level - post_level;
                            count += 1;
                        }
                    }
                    if count > 0 {
                        let source_safety = self
                            .source_safety_db
                            .get(&seat.logical_input)
                            .copied()
                            .unwrap_or(0.0);
                        let shift = sum / count as f64 + source_safety;
                        if shift.is_finite() && shift.abs() > 1e-9 {
                            post.curve.spl.mapv_inplace(|level| level + shift);
                            level_match_db = shift;
                        }
                    }
                }
                // Actual routing may drive different captured branches; both
                // memberships remain explicit on the same configured reference.
                let score = roomeq_engine::quality::evaluate_acoustic_quality_with_permitted_gain(
                    std::slice::from_ref(&baseline.pre.curve),
                    std::slice::from_ref(&post.curve),
                    &[],
                    &[],
                    Some(&baseline.target),
                    roomeq_engine::quality::QualityEvaluationConfig {
                        min_freq_hz: baseline.observation.optimizer.min_freq,
                        max_freq_hz: baseline.observation.optimizer.max_freq,
                        schroeder_hz: None,
                        normalize_level: baseline.normalize_level,
                    },
                    Default::default(),
                    self.config
                        .optimizer
                        .permitted_output_gain_db
                        .get(&seat.logical_input)
                        .copied()
                        .unwrap_or(0.0),
                )
                .map_err(invalid)?;
                let mut residual = score
                    .training
                    .frozen_grid_residual
                    .into_iter()
                    .next()
                    .ok_or_else(|| invalid("configured comparison residual unavailable"))?;
                residual.logical_input = Some(seat.logical_input.clone());
                residual.curve_index = partition.residuals.len();
                let level_matched_epa = roomeq_engine::output::compute_level_matched_epa(
                    &(&baseline.pre.curve).into(),
                    &(&post.curve).into(),
                    &self.config.optimizer.epa_config.clone().unwrap_or_default(),
                );
                let epa_unavailable = level_matched_epa.is_none().then(|| {
                    "invalid response or insufficient shared 1–2 kHz matching-band support".into()
                });
                residual.post_reference_gain_db += level_match_db;
                let epa_spectral_flatness = Some(
                    roomeq_engine::output::compute_epa_spectral_flatness_with_correction_band(
                        &baseline.pre.curve,
                        &post.curve,
                        Some(&baseline.target),
                        &residual,
                        &self.config.optimizer.epa_config.clone().unwrap_or_default(),
                        self.config.optimizer.active_correction_band(),
                    )
                    .unwrap_or_else(|error| roomeq_model::StageCheck {
                        id: "epa_spectral_flatness_unavailable".into(),
                        kind: roomeq_model::StageCheckKind::Quality,
                        passed: false,
                        observed: None,
                        limit: None,
                        diagnostic: Some(error),
                    }),
                );
                Ok(ConfiguredBaselineResidual {
                    seat_index: seat.seat_index,
                    physical_outputs: baseline.outputs.clone(),
                    delivered_physical_outputs: delivered_outputs,
                    score: residual,
                    baseline_support: baseline.pre.support.clone(),
                    delivered_support: post.support,
                    level_matched_epa,
                    epa_unavailable,
                    epa_spectral_flatness,
                })
            })();
            match attempt {
                Ok(residual) => partition.residuals.push(residual),
                Err(error) => partition.unavailable.push(format!(
                    "{} seat {}: {error}",
                    seat.logical_input, seat.seat_index
                )),
            }
        }
        if let Some(score) = result
            .metadata
            .correction_acceptance
            .as_mut()
            .and_then(|report| report.acoustic_quality.as_mut())
        {
            score.training.configured_baseline = Some(training);
            if let Some(held_out) = score.held_out.as_mut() {
                held_out.configured_baseline = Some(validation);
            }
        }
    }
}

pub(in super::super::super) fn attach_configured_comparison(
    result: &mut RoomOptimizationResult,
    captures: &[Capture],
    held_out: &HashMap<String, Vec<Curve>>,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) {
    ConfiguredComparison::new(result, captures, held_out, config, fs, dir).attach(result);
}
