
use super::super::bass_management::*;
use super::super::supporting_source::process_supporting_source_channels_with_frequency_samples;
use super::super::types::{WorkflowAssembly, WorkflowExecutor};
use super::super::workflow::{workflow_progress_callback, workflow_search_callback};
use super::consts::BASS_MANAGEMENT_LOG_TARGET;
use super::helpers::canonical_main_roles;
use super::helpers::capture_crossover_cancellation_baseline;
use super::helpers::configured_crossover_phase_advisories;
use super::helpers::supporting_only_home_cinema_result;
use super::optimize::optimize_home_cinema_no_sub;
use super::optimize::optimize_home_cinema_with_sub;
use super::physical::physical_sub_speaker_config;
use crate::measurement::load_source_with_frequency_samples;
use log::info;
use roomeq_engine::error::{AutoeqError, Result};
use roomeq_engine::home_cinema as engine_home_cinema;
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::{SpeakerConfig, SystemModel};
use std::collections::HashMap;

pub(in super::super) struct HomeCinemaExecutor;

impl WorkflowExecutor for HomeCinemaExecutor {
    fn execute<'cfg, 'p, 's>(
        &self,
        assembly: &mut WorkflowAssembly<'cfg, 'p, 's>,
    ) -> Result<RoomOptimizationResult> {
        let config = assembly.config;
        let sys = assembly.sys;
        let sample_rate = assembly.sample_rate;
        let output_dir = assembly.output_dir;

        let sub_role = engine_home_cinema::bass_output_role(config, sys);
        let physical_sub_config = physical_sub_speaker_config(config, sys)?;
        let has_sub = physical_sub_config.is_some();

        // Classify channels into main and sub
        let main_roles = canonical_main_roles(sys, &sub_role);

        // Partition mains into single-source and supporting-source channels.
        let mut single_roles: Vec<String> = Vec::new();
        let mut supporting_roles: Vec<String> = Vec::new();
        let mut curves = HashMap::new();
        for role in &main_roles {
            let meas_key = sys
                .speakers
                .get(role)
                .ok_or(AutoeqError::InvalidConfiguration {
                    message: format!("Missing speaker mapping for '{}'", role),
                })?;
            let cfg = config
                .speakers
                .get(meas_key)
                .ok_or(AutoeqError::InvalidConfiguration {
                    message: format!("Missing speaker config for key '{}'", meas_key),
                })?;
            match cfg {
                SpeakerConfig::Single(s) => {
                    let curve = load_source_with_frequency_samples(s, assembly.frequency_samples)
                        .map_err(|e| AutoeqError::InvalidMeasurement {
                        message: e.to_string(),
                    })?;
                    curves.insert(role.clone(), curve);
                    single_roles.push(role.clone());
                }
                SpeakerConfig::SupportingSource(_) => {
                    supporting_roles.push(role.clone());
                }
                _ => {
                    return Err(AutoeqError::InvalidConfiguration {
                        message: format!(
                            "'{}' must be a Single or SupportingSource speaker config in home cinema workflow",
                            role
                        ),
                    });
                }
            };
        }

        let layout = if matches!(sys.model, SystemModel::Stereo) {
            "Stereo"
        } else {
            "Home cinema"
        };
        info!(target: BASS_MANAGEMENT_LOG_TARGET,
            "{layout} bass management ({} single mains, {} supporting sources, {} physical sub outputs)",
            single_roles.len(),
            supporting_roles.len(),
            sys.subwoofers.as_ref().map_or(0, |subs| subs.outputs.len()),
        );

        // Bass-management and score aggregation require a primary main. Do
        // not let a schema-valid supporting-only layout reach `main_roles[0]`.
        if single_roles.is_empty() && has_sub {
            return Err(AutoeqError::InvalidConfiguration {
                message: "Home-cinema supporting-source layouts with bass management require at least one Single main channel to establish a crossover reference".to_string(),
            });
        }

        if single_roles.is_empty() {
            let mut result = supporting_only_home_cinema_result(config);
            process_supporting_source_channels_with_frequency_samples(
                config,
                sys,
                sample_rate,
                output_dir,
                &mut result.channels,
                &mut result.channel_results,
                &mut result.metadata,
                assembly.frequency_samples,
            )?;
            return Ok(result);
        }

        // Check raw evidence before any phase-sensitive sub-array optimization
        // or baseline prediction, not only before the final crossover search.
        let phase_quality_advisories = if has_sub {
            configured_crossover_phase_advisories(config, sys)?
        } else {
            Vec::new()
        };

        // Freeze raw configured routing before sub-array optimization or EQ.
        let mut routed_config = config.clone();
        routed_config.optimizer.crossover_cancellation_baseline =
            Some(capture_crossover_cancellation_baseline(
                config,
                &curves,
                sample_rate,
                assembly.frequency_samples,
            )?);

        // Load bass output if present (handles Single, MultiSub/MSO, Cardioid, DBA)
        let sub_preprocess = if has_sub {
            let sub_sys = sys
                .subwoofers
                .as_ref()
                .ok_or(AutoeqError::InvalidConfiguration {
                    message: format!(
                        "Missing subwoofers configuration for home cinema with '{}'",
                        sub_role
                    ),
                })?;
            let sub_callback = workflow_progress_callback(
                &assembly.progress_factory,
                &sub_role,
                single_roles.len(),
                single_roles.len() + 1,
                config.optimizer.max_iter,
            )
            .map(workflow_search_callback);
            let mut sp = preprocess_sub_with_callback(
                physical_sub_config
                    .as_ref()
                    .expect("has_sub proves physical sub configuration exists"),
                &sub_sys.config,
                &config.optimizer,
                sample_rate,
                assembly.frequency_samples,
                sub_callback,
            )?;
            if let Some(drivers) = sp.drivers.as_mut() {
                // A lone legacy declaration names the owning group channel;
                // additional physical branches keep their generated driver IDs.
                // Multiple declarations instead enumerate physical outputs and
                // must cover every branch exactly once.
                if sub_sys.outputs.len() > 1 && drivers.len() != sub_sys.outputs.len() {
                    return Err(AutoeqError::InvalidConfiguration {
                        message: format!(
                            "preprocessed sub group has {} physical drivers but {} outputs were declared",
                            drivers.len(),
                            sub_sys.outputs.len()
                        ),
                    });
                }
                for (driver, output) in drivers.iter_mut().zip(&sub_sys.outputs) {
                    driver.name = output.id.clone();
                }
            }
            curves.insert(sub_role.clone(), sp.combined_curve.clone());
            Some(sp)
        } else {
            None
        };

        let mut result = if has_sub {
            let total_channels = single_roles.len() + 1;
            optimize_home_cinema_with_sub(
                &routed_config,
                sys,
                &single_roles,
                &curves,
                sub_preprocess.unwrap(),
                phase_quality_advisories,
                sample_rate,
                output_dir,
                assembly,
                total_channels,
            )
        } else {
            let total_channels = single_roles.len();
            optimize_home_cinema_no_sub(
                config,
                sys,
                &single_roles,
                &curves,
                sample_rate,
                output_dir,
                assembly,
                total_channels,
            )
        }?;

        if !supporting_roles.is_empty() {
            info!(target: BASS_MANAGEMENT_LOG_TARGET,
                "Processing {} supporting-source channel(s) after mains",
                supporting_roles.len()
            );
            process_supporting_source_channels_with_frequency_samples(
                config,
                sys,
                sample_rate,
                output_dir,
                &mut result.channels,
                &mut result.channel_results,
                &mut result.metadata,
                assembly.frequency_samples,
            )?;
        }

        Ok(result)
    }
}
