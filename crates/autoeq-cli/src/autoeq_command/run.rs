use super::cli::cli_candidate_within_bounds;
use super::cli::cli_checkpoint_callback;
use super::cli::cli_config_identity;
use super::cli::cli_product_identity;
use super::cli_checkpoint_identity::CliCheckpointIdentity;
use super::helpers::product_renderer_capabilities_json;
use super::max::max_finite_filter_transfer_delta_db;
use super::runopt;
use super::validate::validate_checkpoint_mode;
use super::validate::validate_product_config_dispatch;
use anyhow::{Context, Result, anyhow};
use autoeq_workflow::plot;
use clap::Parser;
use log::warn;
use log::{error, info};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// A command-line tool to find optimal IIR filters to match a frequency curve.
#[tokio::main]
pub async fn run_command() -> Result<()> {
    // Initialize logger
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut args = crate::cli::Args::parse();

    if args.product_renderer_capabilities {
        let raw_args = std::env::args_os().skip(1).collect::<Vec<_>>();
        let capabilities = product_renderer_capabilities_json(&raw_args)?;
        println!("{capabilities}");
        return Ok(());
    }

    // Apply preset (if specified) before processing other flags
    args.apply_preset();
    if let Some(summary) = args.resolved_search_budget_summary() {
        log::info!("{summary}");
    }

    // Check if user wants to see algorithm list
    if args.algo_list {
        crate::cli::display_algorithm_list();
    }

    // Check if user wants to see strategy list
    if args.strategy_list {
        crate::cli::display_strategy_list();
    }

    // Check if user wants to see PEQ model list
    if args.peq_model_list {
        crate::cli::display_peq_model_list();
    }

    // Check if user wants to list MIDI ports for RME ADI-2
    if args.rme_list_ports {
        return super::rme_adi2::display_rme_midi_ports();
    }

    // Validate CLI arguments
    crate::cli::validate_args_or_exit(&args);

    // Run the main logic
    if let Err(e) = run(args).await {
        error!("Application error: {:#}", e);
        std::process::exit(1);
    }

    Ok(())
}

pub(super) async fn run(mut args: crate::cli::Args) -> Result<()> {
    validate_product_config_dispatch(&args)?;
    validate_checkpoint_mode(&args)?;
    // Check if this is multi-driver mode
    if args.loss == autoeq::LossType::DriversFlat {
        if args.resume_state.is_some() || args.checkpoint_state.is_some() {
            return Err(anyhow!(
                "warm-start checkpoints are not supported for multi-driver optimization yet"
            ));
        }
        return run_multi_driver_optimization(&args).await;
    }

    let rme_cfg = super::rme_adi2::prepare_rme_adi2_config(&mut args)?;

    // Product manifests select and preserve a distinct source/target lineage.
    // The old flag-based path remains unchanged when no manifest is supplied.
    let mut optim_params = autoeq::OptimParams::from(&args);
    if let Some(cfg) = rme_cfg.as_ref() {
        optim_params.hardware_eq = Some(cfg.profile.clone());
    }
    let product_input = if let Some(path) = args.product_config.as_deref() {
        if args.curve.is_some()
            || args.target.is_some()
            || args.speaker.is_some()
            || args.version.is_some()
            || args.measurement.is_some()
        {
            return Err(anyhow!(
                "--product-config owns source and target selection; do not combine it with --curve, --target, --speaker, --version, or --measurement"
            ));
        }
        Some(
            super::load::load_product_config(path, &optim_params)
                .await
                .map_err(|error| anyhow!("{error}"))
                .context("Failed to load product workflow configuration")?,
        )
    } else {
        None
    };
    let (standard_freq, input_curve, target_curve, deviation_curve, spin_data) =
        if let Some(product) = product_input.as_ref() {
            (
                product.curves.standard_freq.clone(),
                product.curves.input_curve.clone(),
                product.curves.target_curve.clone(),
                product.curves.deviation_curve.clone(),
                product.curves.spin_curves.clone(),
            )
        } else {
            super::load::load_and_prepare(&args)
                .await
                .map_err(|error| anyhow!("{error}"))
                .context("Failed to load and prepare input data")?
        };

    // Keep the search band inside the measured grid's actual frequency support
    // so band-limited measurements (subwoofers or sparse CSVs) do not waste
    // optimizer evaluations in zero-gradient dead zones.
    if let (Some(&grid_lo), Some(&grid_hi)) = (standard_freq.first(), standard_freq.last()) {
        let clamped_lo = optim_params.min_freq.max(grid_lo);
        let clamped_hi = optim_params.max_freq.min(grid_hi);
        if clamped_hi > clamped_lo * 1.01 {
            optim_params.min_freq = clamped_lo;
            optim_params.max_freq = clamped_hi;
        }
    }

    // Objective data
    let (objective_data, use_cea) = autoeq::workflow::setup_objective_data(
        &optim_params,
        &input_curve,
        &target_curve,
        &deviation_curve,
        &spin_data,
    )
    .map_err(|e| anyhow!("{}", e))
    .context("Failed to setup objective data")?;

    // Checkpoint identity binds both the prepared measurement and all current
    // settings/data that can change search or correction behavior.
    let measurement_identity = input_curve.content_hash()?;
    let normalization_hash = measurement_identity.clone();
    let product_identity = product_input
        .as_ref()
        .map(|product| {
            cli_product_identity(
                &product.request,
                &product.prepared.source_record,
                &product.prepared.target_profile.record,
                &product.prepared.target_compatibility,
            )
        })
        .transpose()?;
    let config_identity = cli_config_identity(
        &optim_params,
        &input_curve,
        &target_curve,
        &deviation_curve,
        spin_data.as_ref(),
        product_identity.as_deref(),
    )?;
    let algorithm_identity =
        autoeq::workflow::resume::canonical_optimizer_identity(&optim_params.algo)
            .map_err(|error| anyhow!("{error}"))?;
    let (lower_bounds, upper_bounds) = autoeq::workflow::setup_bounds(&optim_params);
    let checkpoint_identity = CliCheckpointIdentity {
        measurement: measurement_identity.clone(),
        config: config_identity.clone(),
        normalization: normalization_hash.clone(),
        sample_rate: optim_params.sample_rate,
        lower_bounds: lower_bounds.clone(),
        upper_bounds: upper_bounds.clone(),
        algorithm: algorithm_identity.clone(),
        algorithm_version: autoeq::optim::OPTIMIZER_IMPLEMENTATION_VERSION.to_owned(),
        budget: optim_params.maxeval,
        seed: optim_params.seed,
    };
    let identity = checkpoint_identity.as_identity();
    let exact_run_identity = checkpoint_identity.exact_run_identity();
    let warm_state = match args.resume_state.as_ref() {
        Some(path) => {
            let state = autoeq::workflow::resume::load_optimizer_state(path)
                .map_err(|error| anyhow!("failed to load warm-start checkpoint: {error}"))?
                .ok_or_else(|| {
                    anyhow!(
                        "requested warm-start checkpoint {} does not exist",
                        path.display()
                    )
                })?;
            state
                .check_warm_start_compatible(&identity)
                .map_err(|reason| anyhow!("warm-start checkpoint rejected: {reason}"))?;
            Some(state)
        }
        None => None,
    };
    let exact_state = match args.resume_exact.as_ref() {
        Some(path) => {
            let state = autoeq::workflow::exact_resume::load_exact_optimizer_state(path)
                .map_err(|error| anyhow!("failed to load exact DE checkpoint: {error}"))?
                .ok_or_else(|| {
                    anyhow!(
                        "requested exact DE checkpoint {} does not exist",
                        path.display()
                    )
                })?;
            state
                .check_compatible(&exact_run_identity)
                .map_err(|reason| anyhow!("exact DE checkpoint rejected: {reason}"))?;
            Some(state)
        }
        None => None,
    };
    let constraint_spec = autoeq::optim::OwnedConstraintSpec::from_params(&optim_params)
        .map_err(|reason| anyhow!("invalid current optimizer constraints: {reason}"))?;
    let warm_candidate = match warm_state.as_ref() {
        Some(state) => {
            let finalized = autoeq::optim::finalize_candidate(
                "cli-warm-start",
                &state.best_params,
                &objective_data,
                &constraint_spec.as_spec(),
            )
            .map_err(|reason| {
                anyhow!("warm-start candidate failed current constraint validation: {reason}")
            })?;
            if !cli_candidate_within_bounds(&finalized.params, &lower_bounds, &upper_bounds) {
                return Err(anyhow!(
                    "warm-start candidate is outside current optimizer bounds after constraint validation"
                ));
            }
            Some(finalized.params)
        }
        None => None,
    };
    if warm_candidate.is_some() {
        let backend = autoeq::optim::registry::resolve(&optim_params.algo)
            .ok_or_else(|| anyhow!("unknown optimizer backend: {}", optim_params.algo))?;
        if !backend.supports_initial_candidate() {
            return Err(anyhow!(
                "warm-start reuse is unsupported for {} because this optimizer path does not use the supplied initial candidate",
                backend.name()
            ));
        }
    }

    // Save a feasible candidate before the potentially long run. AutoEQ DE
    // also exposes full parameter snapshots, so it can replace this state
    // periodically; other backends only produce a final replacement.
    let checkpoint_best_loss = Arc::new(Mutex::new(None));
    let supports_candidate_progress = algorithm_identity.eq_ignore_ascii_case("autoeq:de");
    if args.checkpoint_state.is_some() && !supports_candidate_progress {
        warn!(
            "{} does not expose candidate snapshots; checkpoints retain the initial candidate until the final result",
            algorithm_identity
        );
    }
    if let Some(path) = args.checkpoint_state.as_ref() {
        let candidate = match warm_candidate.as_ref() {
            Some(candidate) => candidate.clone(),
            None => autoeq::workflow::initial_guess(&optim_params, &lower_bounds, &upper_bounds),
        };
        let finalized = autoeq::optim::finalize_candidate(
            "cli-checkpoint-start",
            &candidate,
            &objective_data,
            &constraint_spec.as_spec(),
        )
        .map_err(|reason| anyhow!("cannot checkpoint starting candidate: {reason}"))?;
        let state = autoeq::workflow::resume::OptimizerState::from_candidate(
            &finalized.params,
            finalized.loss,
            0,
            optim_params.maxeval,
            false,
            optim_params.seed,
            true,
            &identity,
        );
        autoeq::workflow::resume::save_optimizer_state(&state, path)
            .map_err(|error| anyhow!("failed to write warm-start checkpoint: {error}"))?;
        *checkpoint_best_loss
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(finalized.loss);
    }

    // A saved candidate seeds a fresh optimizer population and random stream;
    // this path does not restore exact optimizer continuation state.
    if warm_candidate.is_some() {
        info!("Starting optimization from a saved candidate with a fresh optimizer run...");
    } else {
        info!("🚀 Starting optimization...");
    }
    let exact_checkpoint_path = args
        .checkpoint_exact
        .clone()
        .or_else(|| args.resume_exact.clone());
    let opt_result = if let Some(path) = exact_checkpoint_path {
        let identity_for_save = exact_run_identity.clone();
        let checkpoint_for_resume = exact_state.as_ref().map(|state| state.checkpoint.clone());
        let save_callback = Box::new(move |checkpoint: &autoeq::de::DECheckpoint| {
            let state = autoeq::workflow::exact_resume::ExactOptimizerState::from_checkpoint(
                checkpoint.clone(),
                &identity_for_save,
            )?;
            autoeq::workflow::exact_resume::save_exact_optimizer_state(&state, &path)
                .map_err(|error| error.to_string())
        });
        let continuation = autoeq::optim::setup::ExactDECheckpointOptions {
            checkpoint: checkpoint_for_resume,
            run_identity: exact_run_identity.clone(),
            save_callback,
        };
        super::runopt::perform_optimization_with_exact_checkpoint(
            &optim_params,
            &objective_data,
            continuation,
        )
    } else if let Some(path) = args
        .checkpoint_state
        .as_ref()
        .filter(|_| supports_candidate_progress)
    {
        let callback = cli_checkpoint_callback(
            path.clone(),
            checkpoint_identity.clone(),
            objective_data.clone(),
            constraint_spec.clone(),
            Arc::clone(&checkpoint_best_loss),
        );
        super::runopt::perform_optimization_with_progress_callback(
            &optim_params,
            &objective_data,
            None,
            warm_candidate.as_deref(),
            callback,
        )
    } else {
        match warm_candidate.as_deref() {
            Some(candidate) => super::runopt::perform_optimization_with_candidate(
                &optim_params,
                &objective_data,
                None,
                candidate,
            ),
            None => super::runopt::perform_optimization(&optim_params, &objective_data),
        }
    }
    .map_err(|e| anyhow!("{}", e))
    .context("Optimization failed")?;
    if let Some(path) = args.checkpoint_state.as_ref() {
        let finalized = autoeq::optim::finalize_candidate(
            "cli-checkpoint-final",
            &opt_result.params,
            &objective_data,
            &constraint_spec.as_spec(),
        )
        .map_err(|reason| {
            anyhow!("final optimizer candidate failed constraint validation: {reason}")
        })?;
        let selected_iteration = opt_result
            .optimizer_evidence
            .iter()
            .find(|evidence| evidence.selected_for_output)
            .and_then(|evidence| evidence.evaluation_count)
            .unwrap_or(optim_params.maxeval)
            .min(optim_params.maxeval);
        let checkpoint_loss = *checkpoint_best_loss
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if checkpoint_loss.is_none_or(|best_loss| finalized.loss < best_loss) {
            let state = autoeq::workflow::resume::OptimizerState::from_candidate(
                &finalized.params,
                finalized.loss,
                selected_iteration,
                optim_params.maxeval,
                opt_result.converged,
                optim_params.seed,
                true,
                &identity,
            );
            autoeq::workflow::resume::save_optimizer_state(&state, path)
                .map_err(|error| anyhow!("failed to write final warm-start checkpoint: {error}"))?;
        }
    }
    for evidence in &opt_result.optimizer_evidence {
        log::debug!(
            "Optimizer evidence: {} termination={:?} confidence={:?} selected={} status={}",
            evidence.algorithm,
            evidence.termination,
            evidence.confidence,
            evidence.selected_for_output,
            evidence.status
        );
    }

    // Exact-state validation includes the executable build and solver state,
    // so defer diagnostic scoring until optimization has returned successfully.
    let pre_metrics = super::prescore::compute_pre_optimization_metrics(
        &args,
        &objective_data,
        use_cea,
        &deviation_curve,
        &spin_data,
    )
    .await
    .map_err(|e| anyhow!("{}", e))
    .context("Failed to compute pre-optimization metrics")?;

    // Compute post-optimization metrics
    let post_metrics = super::postscore::compute_post_optimization_metrics(
        &args,
        &objective_data,
        use_cea,
        &opt_result.params,
        &standard_freq,
        &target_curve,
        &input_curve,
        &spin_data,
        pre_metrics.cea2034_metrics,
        pre_metrics.headphone_loss,
    )
    .await
    .map_err(|e| anyhow!("{}", e))
    .context("Failed to compute post-optimization metrics")?;

    // QA diagnostic: compare the selected vector's optimizer components with
    // the independently reported CEA score, without changing either result.
    if args.qa.is_some()
        && objective_data.loss_type == autoeq::LossType::SpeakerScore
        && let Some(score_data) = objective_data.speaker_score_data.as_ref()
    {
        let ctx = autoeq::optim::loss::ObjectiveContext {
            freqs: objective_data.freqs.as_ref(),
            target: objective_data.target.as_ref(),
            deviation: objective_data.deviation.as_ref(),
            srate: objective_data.srate,
            peq_model: objective_data.peq_model,
            min_freq: objective_data.min_freq,
            max_freq: objective_data.max_freq,
            smooth: objective_data.smooth,
            smooth_n: objective_data.smooth_n,
            audibility_deadband: objective_data.audibility_deadband.as_ref(),
            smoothness_penalty: objective_data.smoothness_penalty.as_ref(),
        };
        let response = ctx.peq_spl(&opt_result.params);
        let optimizer_score = autoeq::loss::speaker_score_loss(score_data, ctx.freqs, &response);
        let error = &response - ctx.deviation;
        let flatness = autoeq::loss::flat_loss(
            ctx.freqs,
            &ctx.apply_deadband(&error),
            ctx.min_freq,
            ctx.max_freq,
        ) / 3.0;
        let smoothness = ctx.smoothness_penalty(&response);
        let reported_cea = post_metrics
            .cea2034_metrics
            .as_ref()
            .map(|metrics| metrics.pref_score);
        info!(
            "QA selected-x speaker components: optimizer_score={:.9} flatness_third={:.9} smoothness={:.9} recomposed_base_objective={:.9} reported_cea={:?} selected_objective={:?}",
            optimizer_score,
            flatness,
            smoothness,
            100.0 - optimizer_score + flatness + smoothness,
            reported_cea,
            opt_result.post_objective,
        );
    }

    // Print pre and post optimization scores
    super::postscore::print_optimization_scores(
        &args,
        &post_metrics,
        opt_result.pre_objective,
        opt_result.post_objective,
    );

    // Extract scores for QA summary
    let (pre_score, post_score) = match objective_data.loss_type {
        autoeq::LossType::HeadphoneFlat | autoeq::LossType::HeadphoneScore => {
            (post_metrics.pre_headphone_loss, post_metrics.headphone_loss)
        }
        autoeq::LossType::SpeakerFlat
        | autoeq::LossType::SpeakerFlatAsymmetric
        | autoeq::LossType::SpeakerScore => (
            post_metrics.pre_cea2034.as_ref().map(|m| m.pref_score),
            post_metrics.cea2034_metrics.as_ref().map(|m| m.pref_score),
        ),
        autoeq::LossType::Epa => (None, None),
        autoeq::LossType::DriversFlat | autoeq::LossType::MultiSubFlat => {
            // Unreachable: DriversFlat mode uses a separate code path
            unreachable!("DriversFlat mode should not reach this point");
        }
    };

    // Check spacing constraints
    let spacing_ok = super::spacing::check_spacing_constraints(&opt_result.params, &optim_params);

    // Output QA summary if in QA mode
    if let Some(qa_threshold) = args.qa {
        let converge_str = if opt_result.converged {
            "true"
        } else {
            "false"
        };
        let spacing_str = if spacing_ok { "ok" } else { "ko" };

        // Use scores if available, otherwise use objective function values
        let (pre_str, post_str) = if let (Some(pre), Some(post)) = (pre_score, post_score) {
            (format!("{:.3}", pre), format!("{:.3}", post))
        } else {
            // Fall back to objective function values
            let pre_obj = opt_result.pre_objective.unwrap_or(f64::NAN);
            let post_obj = opt_result.post_objective.unwrap_or(f64::NAN);
            (format!("{:.6}", pre_obj), format!("{:.6}", post_obj))
        };

        // Always output the standard QA summary line for backward compatibility
        // This uses println! because it is the "result" output for scripts
        println!(
            "Converge: {} | Spacing: {} | Pre: {} | Post: {}",
            converge_str, spacing_str, pre_str, post_str
        );

        // Perform additional QA analysis if threshold was provided
        // Mirror the summary fallback below: score metrics compare upward,
        // while the fallback minimization objectives compare downward.
        let (qa_pre, qa_post, lower_is_better) = match (pre_score, post_score) {
            (Some(pre), Some(post)) => (Some(pre), Some(post), false),
            _ => (opt_result.pre_objective, opt_result.post_objective, true),
        };
        let qa_result = super::qa::perform_qa_analysis(
            opt_result.converged,
            spacing_ok,
            qa_pre,
            qa_post,
            qa_threshold,
            lower_is_better,
        );
        if !spacing_ok {
            super::spacing::print_freq_spacing(&opt_result.params, &optim_params, "qa-final");
        }
        super::qa::display_qa_analysis(&qa_result);
        if let Some(path) = std::env::var_os("AUTOEQ_QA_EVIDENCE_PATH") {
            let evidence = serde_json::json!({
                "schema": 1,
                "selected_x": &opt_result.params,
                "optimizer_evidence": &opt_result.optimizer_evidence,
                "global_de_completion": opt_result.global_de_completion.as_ref().map(|completion| serde_json::json!({
                    "success": completion.success,
                    "message": &completion.message,
                    "generations": completion.generations,
                    "generation_limit": completion.generation_limit,
                    "evaluations": completion.evaluations,
                })),
                "selected_de_completion": opt_result.optimizer_evidence.first()
                    .filter(|evidence| evidence.selected_for_output
                        && evidence.confidence != autoeq::optim::OptimizerConfidence::Unusable)
                    .and(opt_result.global_de_completion.as_ref())
                    .map(|completion| serde_json::json!({
                        "success": completion.success,
                        "message": &completion.message,
                        "generations": completion.generations,
                        "generation_limit": completion.generation_limit,
                        "evaluations": completion.evaluations,
                    })),
                "model": opt_result.effective_envelope.peq_model.to_string(),
                "loss": format!("{:?}", opt_result.effective_envelope.loss_type),
                "sample_rate_hz": opt_result.effective_envelope.sample_rate_hz,
                "lower_bounds": &opt_result.effective_envelope.lower_bounds,
                "upper_bounds": &opt_result.effective_envelope.upper_bounds,
                "min_spacing_oct": optim_params.min_spacing_oct,
                "selected_spacing_violation_oct": autoeq::constraints::viol_spacing_from_xs(
                    &opt_result.params,
                    opt_result.effective_envelope.peq_model,
                    optim_params.min_spacing_oct,
                ),
                "maxeval": optim_params.maxeval,
                "seed": optim_params.seed,
                "converged": opt_result.converged,
                "spacing_ok": spacing_ok,
                "pre_score": pre_score,
                "post_score": post_score,
                "qa_threshold": qa_threshold,
                "qa_improvement_ok": qa_result.improvement_ok,
                "qa_spacing_ok": qa_result.spacing_ok,
                "qa_converge_ok": qa_result.converge_ok,
            });
            std::fs::write(&path, serde_json::to_vec_pretty(&evidence)?).with_context(|| {
                format!(
                    "failed to write AutoEQ QA evidence to {}",
                    PathBuf::from(path).display()
                )
            })?;
        }
        super::qa::require_qa_pass(&qa_result)?;

        return Ok(());
    }

    // Normal mode: plot and report
    let output_path = args.output.clone().unwrap_or_else(|| {
        let mut path = PathBuf::from("data_generated");
        path.push("autoeq");
        if let Some(speaker) = &args.speaker {
            // Use speaker name for default filename
            let safe_name = speaker.replace(['/', '\\', ':', '*', '?', '"', '<', '>', '|'], "_");
            path.push(format!("autoeq_{}", safe_name));
        } else {
            path.push("autoeq_results");
        }
        path
    });

    {
        info!(
            "📊 Generating report: {}",
            output_path.with_extension("html").display()
        );
        if let Err(e) = plot::plot_results(
            &autoeq_workflow::plot::PlotConfig::from(&args),
            &opt_result.params,
            &input_curve,
            &target_curve,
            &deviation_curve,
            &spin_data,
            &output_path,
        ) {
            if args.output.is_some() {
                return Err(anyhow!("failed to generate requested report: {e}"));
            }
            warn!("Failed to generate plots: {}", e);
        } else {
            info!("✅ Plots generated successfully");
        }
    }

    // The shipped preset serializes frequencies to integer Hz; surface
    // any drift between the optimizer response and the serialized one.
    if let Some(gap) = opt_result.apo_roundtrip_gap {
        if gap > super::runopt::APO_ROUNDTRIP_WARN_THRESHOLD {
            log::warn!(
                "APO serialization drifted the objective by {:.6} (> {:.0e}); \
                 reported evidence reflects the optimizer response, the preset \
                 the integer-Hz response",
                gap,
                runopt::APO_ROUNDTRIP_WARN_THRESHOLD
            );
        } else {
            log::debug!("APO round-trip objective gap: {:.3e}", gap);
        }
    }

    // Save PEQ settings to APO format file
    if let Some(product) = product_input.as_ref() {
        let designed_filters = autoeq::x2peq::x2peq(
            &opt_result.params,
            args.sample_rate,
            args.effective_peq_model(),
        )
        .into_iter()
        .map(|(_, filter)| filter)
        .collect::<Vec<_>>();
        let profile = &product.request.device_profile;
        profile
            .validate_filters(args.sample_rate, &designed_filters)
            .map_err(|error| anyhow!("device profile rejected designed filters: {error}"))?;
        let serialized_filters = profile
            .apo_serialized_filters(args.sample_rate, &designed_filters)
            .map_err(|error| anyhow!("device profile rejected APO serialization: {error}"))?;
        let serialized_preamp = profile
            .apo_serialized_preamp_db()
            .map_err(|error| anyhow!("device profile rejected APO preamp: {error}"))?;
        let verification_frequencies_hz = standard_freq
            .as_slice()
            .ok_or_else(|| anyhow!("APO transfer comparison frequency grid is not contiguous"))?;
        let max_filter_transfer_delta_db = max_finite_filter_transfer_delta_db(
            verification_frequencies_hz,
            &designed_filters,
            &serialized_filters,
        )?;
        info!(
            "APO quantization max filter-response delta: {:.6} dB; explicit preamp: {:.1} dB",
            max_filter_transfer_delta_db, serialized_preamp
        );
        super::save::save_profiled_apo_to_file(
            &args,
            &serialized_filters,
            serialized_preamp,
            &output_path,
            &objective_data.loss_type,
            super::save::ProductExportContext {
                request: &product.request,
                prepared: &product.prepared,
                compatibility: &product.prepared.target_compatibility,
                source_parameters: &opt_result.params,
                effective_envelope: &opt_result.effective_envelope,
                max_filter_transfer_delta_db,
                verification_frequencies_hz,
            },
        )
        .await
        .map_err(|error| anyhow!("{error}"))
        .context("Failed to save verified Equalizer APO profile")?;
    } else {
        super::save::save_peq_to_file(
            &args,
            &opt_result.params,
            &output_path,
            &objective_data.loss_type,
            None,
        )
        .await
        .map_err(|error| anyhow!("{error}"))
        .context("Failed to save PEQ file")?;
    }

    if let Some(cfg) = rme_cfg.as_ref() {
        super::rme_adi2::emit_rme_adi2_outputs(&args, cfg, &opt_result.params, &output_path)?;
    }

    Ok(())
}

/// Run multi-driver crossover optimization
pub(super) async fn run_multi_driver_optimization(args: &crate::cli::Args) -> Result<()> {
    info!("🎵 Multi-driver crossover optimization mode");

    // Collect driver file paths
    let driver_paths: Vec<_> = [&args.driver1, &args.driver2, &args.driver3, &args.driver4]
        .iter()
        .filter_map(|p| p.as_ref())
        .cloned()
        .collect();

    if driver_paths.len() < 2 {
        return Err(anyhow!(
            "At least 2 driver files are required for multi-driver optimization"
        ));
    }

    // Load driver measurements
    let measurements = autoeq::workflow::load_driver_measurements_from_files(&driver_paths)
        .map_err(|e| anyhow!("{}", e))
        .context("Failed to load driver measurements")?;

    // Parse crossover type
    let crossover_type: autoeq::loss::CrossoverType = args
        .crossover_type
        .parse()
        .map_err(|e: String| anyhow!("{}", e))?;

    // Create DriversLossData
    let drivers_data = autoeq::loss::DriversLossData::new(measurements, crossover_type);

    info!(
        "✓ Initialized {} drivers with {:?} crossover",
        drivers_data.drivers.len(),
        drivers_data.crossover_type
    );

    info!("📊 Drivers sorted by frequency (lowest to highest):");
    for (i, driver) in drivers_data.drivers.iter().enumerate() {
        let (min_f, max_f) = driver.freq_range();
        info!(
            "   Driver {}: {:.0} Hz - {:.0} Hz (mean: {:.0} Hz)",
            i + 1,
            min_f,
            max_f,
            driver.mean_freq()
        );
    }

    info!("🎯 Optimization parameters:");
    info!(
        "   {} driver gains + {} crossover frequencies = {} parameters",
        drivers_data.drivers.len(),
        drivers_data.drivers.len() - 1,
        drivers_data.drivers.len() + (drivers_data.drivers.len() - 1)
    );
    info!(
        "   Gain bounds: [{:.1}, {:.1}] dB",
        -args.max_db, args.max_db
    );

    // Optimize using shared function
    info!("🚀 Starting optimization...");
    let smoothness_penalty = autoeq::OptimParams::from(args).smoothness_penalty;
    let result = autoeq::workflow::optimize_drivers_crossover_with_smoothness(
        drivers_data.clone(),
        args.min_freq,
        args.max_freq,
        args.sample_rate,
        &args.algo,
        args.maxeval,
        args.population,
        args.min_db,
        args.max_db,
        None, // No fixed crossover frequencies - optimize them
        args.seed,
        smoothness_penalty,
    )
    .map_err(|e| anyhow!("{}", e))
    .context("Driver optimization failed")?;

    // Extract results
    let gains = &result.gains;
    let delays = &result.delays;
    let xover_freqs = &result.crossover_freqs;

    // Display results
    info!("✅ Optimization complete!");
    info!("📊 Results:");
    info!("Driver Gains:");
    for (i, gain) in gains.iter().enumerate() {
        info!("   Driver {}: {:+.2} dB", i + 1, gain);
    }
    info!("Driver Delays:");
    for (i, delay) in delays.iter().enumerate() {
        info!("   Driver {}: {:.2} ms", i + 1, delay);
    }
    info!("Crossover Frequencies:");
    for (i, freq) in xover_freqs.iter().enumerate() {
        info!("   Between Driver {} and {}: {:.0} Hz", i + 1, i + 2, freq);
    }
    info!("Crossover Type: {:?}", drivers_data.crossover_type);

    // Display pre and post objective values
    info!("Loss (RMS deviation from flat):");
    info!("   Before optimization: {:.6} dB", result.pre_objective);
    info!("   After optimization:  {:.6} dB", result.post_objective);
    info!(
        "   Improvement: {:.2}%",
        (result.pre_objective - result.post_objective) / result.pre_objective * 100.0
    );

    // Generate plot
    let output_path = args.output.clone().unwrap_or_else(|| {
        let mut path = std::path::PathBuf::from("data_generated");
        path.push("autoeq");
        path.push("drivers_crossover_results");
        path
    });

    {
        info!(
            "📊 Generating report: {}",
            output_path.with_extension("html").display()
        );
        if let Err(e) = autoeq_workflow::plot::plot_drivers_results(
            &drivers_data,
            gains,
            xover_freqs,
            Some(delays),
            args.sample_rate,
            &output_path,
        ) {
            if args.output.is_some() {
                return Err(anyhow!("failed to generate requested report: {e}"));
            }
            warn!("Failed to generate plots: {}", e);
        } else {
            info!("✅ Plots generated successfully");
        }
    }

    // QA mode output
    if let Some(_qa_threshold) = args.qa {
        let converge_str = if result.converged { "true" } else { "false" };

        println!(
            "Converge: {} | Pre: {:.6} | Post: {:.6}",
            converge_str, result.pre_objective, result.post_objective
        );
    }

    Ok(())
}
