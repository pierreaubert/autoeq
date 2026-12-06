
use super::super::consts::SAMPLE_RATE;
use super::helpers::channel_biquads_for;
use super::helpers::interp_db;
use super::helpers::residual_in_band;
use super::helpers::unmatched_injected;
use super::roundtrip_report::RoundtripReport;
use super::types::ChannelVerdict;
use super::types::CurveSource;
use super::types::final_curve_for;
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::Curve;
use roomeq_model::RoomConfig;
use roomeq_model::synthetic::RoundtripCase;
use std::time::Instant;

/// One direct workflow run with a fixed seed (no median-seed search).
pub(super) fn run_once(config: &RoomConfig) -> anyhow::Result<RoomOptimizationResult> {
    let id =
        super::super::consts::TEMP_DIR_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temp_dir =
        std::env::temp_dir().join(format!("roomeq_qa_roundtrip_{}_{}", std::process::id(), id));
    std::fs::create_dir_all(&temp_dir)?;
    let result = if let Some(root) = std::env::var_os("ROUNDTRIP_DIAGNOSTICS") {
        struct Trace(std::path::PathBuf);
        impl roomeq_workflow::pipeline::FinalizationDiagnosticSink for Trace {
            fn write_event(&self, name: &str, json: &[u8]) -> std::io::Result<()> {
                let mut file = tempfile::NamedTempFile::new_in(&self.0)?;
                std::io::Write::write_all(&mut file, json)?;
                file.as_file().sync_all()?;
                file.persist_noclobber(self.0.join(format!("{name}.json")))
                    .map_err(|error| error.error)?;
                Ok(())
            }
        }
        let directory =
            std::path::PathBuf::from(root).join(format!("run-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&directory)?;
        let trace = Trace(directory);
        roomeq_workflow::pipeline::RoomPipeline::new(
            roomeq_workflow::pipeline::RoomPipelineRequest {
                config,
                sample_rate: SAMPLE_RATE,
                output_dir: Some(&temp_dir),
                probe_arrival_overrides: None,
            },
        )
        .with_finalization_diagnostic_sink(
            roomeq_workflow::pipeline::FinalizationDiagnosticTrial::ZeroStrengthOutput,
            &trace,
        )
        .run(None)
    } else {
        roomeq_workflow::optimize_room(config, SAMPLE_RATE, None, Some(&temp_dir))
    }
    .map_err(|error| anyhow::anyhow!(error.to_string()));
    let _ = std::fs::remove_dir_all(&temp_dir);
    result
}

/// Run one round-trip case and grade every channel against its ideal.
pub(in super::super) fn run_roundtrip_case(
    case: &RoundtripCase,
    config: &RoomConfig,
    mso_ideal: Option<&Curve>,
) -> RoundtripReport {
    let started = Instant::now();
    let mut available_keys = Vec::new();
    let result = match run_once(config) {
        Ok(result) => result,
        Err(error) => {
            return RoundtripReport {
                case_name: case.name.clone(),
                verdicts: Vec::new(),
                pre_score: f64::NAN,
                post_score: f64::NAN,
                elapsed_ms: started.elapsed().as_millis(),
                error: Some(format!("optimization failed: {error:#}")),
                available_keys,
                corrections: Vec::new(),
            };
        }
    };
    available_keys.extend(result.deployed_source_curves.keys().cloned());
    available_keys.extend(result.channel_results.keys().cloned());
    available_keys.extend(result.channels.keys().cloned());
    available_keys.sort();
    available_keys.dedup();
    if std::env::var("ROUNDTRIP_STAGES").is_ok() {
        for outcome in result.metadata.stage_outcomes.iter() {
            eprintln!(
                "STAGE {}: {:?} checks={:?} advisories={:?}",
                outcome.stage, outcome.status, outcome.checks, outcome.advisories
            );
        }
        eprintln!("ACCEPTANCE: {:?}", result.metadata.correction_acceptance);
        eprintln!(
            "DEPLOYED-KEYS: {:?}",
            result.deployed_source_curves.keys().collect::<Vec<_>>()
        );
        for (name, channel) in result.channel_results.iter() {
            let filters: Vec<String> = channel
                .biquads
                .iter()
                .map(|biquad| {
                    format!(
                        "{:.0}Hz/Q{:.1}/{:+.1}dB",
                        biquad.freq, biquad.q, biquad.db_gain
                    )
                })
                .collect();
            eprintln!("BIQUADS {name}: [{}]", filters.join(", "));
        }
        for (name, chain) in result.channels.iter() {
            let labels: Vec<String> = chain
                .plugins
                .iter()
                .map(|plugin| {
                    let label = plugin
                        .parameters
                        .get("label")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("?");
                    let values = plugin
                        .parameters
                        .as_object()
                        .map(|map| {
                            map.iter()
                                .filter(|(key, _)| {
                                    !["label", "filter_type", "filters", "stages"]
                                        .contains(&key.as_str())
                                })
                                .map(|(key, value)| format!("{key}={value}"))
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                        .unwrap_or_default();
                    format!("{}/{label} {values}", plugin.plugin_type)
                })
                .collect();
            eprintln!("CHAIN {name}: plugins=[{}]", labels.join(", "));
        }
    }
    let mut corrections: Vec<String> = result
        .channel_results
        .iter()
        .map(|(name, channel)| {
            let filters: Vec<String> = channel
                .biquads
                .iter()
                .map(|biquad| {
                    format!(
                        "{:.0}Hz/Q{:.1}/{:+.1}dB",
                        biquad.freq, biquad.q, biquad.db_gain
                    )
                })
                .collect();
            let evidence: Vec<String> = channel
                .optimizer_evidence
                .iter()
                .map(|run| {
                    format!(
                        "{} conv={} evals={:?}/{} {}",
                        run.algorithm,
                        run.converged,
                        run.evaluation_count,
                        run.evaluation_limit,
                        run.status
                    )
                })
                .collect();
            format!(
                "correction {name}: pre={:.3} post={:.3} [{}] runs=[{}] vetoes={}",
                channel.pre_score,
                channel.post_score,
                filters.join(", "),
                evidence.join("; "),
                channel.audibility_veto.len(),
            )
        })
        .collect();
    corrections.sort();

    let mut verdicts = Vec::with_capacity(case.channels.len());
    for channel in &case.channels {
        let Some((source, corrected)) = final_curve_for(&result, &channel.key, &channel.role)
        else {
            verdicts.push(ChannelVerdict {
                key: channel.key.clone(),
                role: channel.role.clone(),
                source: None,
                rms_db: None,
                max_db: None,
                filter_match: None,
                passed: false,
                detail: "no corrected curve published for channel".to_string(),
            });
            continue;
        };
        // Deployed (post-routing) curves grade against the splice target when
        // the fixture declares one; raw channel curves grade against the
        // channel's own ideal. MSO subs share one flat bass ideal.
        let is_sub_key = channel.key == "lfe" || channel.key.starts_with("lfe_");
        let ideal = if is_sub_key {
            mso_ideal.unwrap_or(&channel.ideal)
        } else if source == CurveSource::Deployed {
            channel.deployed_ideal.as_ref().unwrap_or(&channel.ideal)
        } else {
            &channel.ideal
        };
        if std::env::var("ROUNDTRIP_SPLICE").is_ok() {
            eprintln!("SPLICE {} (source={source:?}):", channel.key);
            for (frequency, level) in corrected.freq.iter().zip(corrected.spl.iter()) {
                if *frequency < 40.0 || *frequency > 150.0 {
                    continue;
                }
                let expected = interp_db(ideal, *frequency).unwrap_or(f64::NAN);
                let raw = interp_db(&channel.deformed, *frequency).unwrap_or(f64::NAN);
                eprintln!(
                    "  {frequency:7.1}Hz deployed={level:+7.2} ideal={expected:+7.2} raw={raw:+7.2}"
                );
            }
        }
        // Attribution check: when per-channel biquads are published, the
        // recovered filters must invert this channel's injected peaks.
        // Skipped where the path publishes no per-channel biquads.
        let recovered = channel_biquads_for(&result, &channel.key, &channel.role);
        let (filter_match, filters_ok) = if recovered.is_empty() || channel.injected.is_empty() {
            (None, true)
        } else {
            let unmatched = unmatched_injected(&channel.injected, &recovered);
            if unmatched.is_empty() {
                (Some("match".to_string()), true)
            } else {
                (Some(format!("UNMATCHED [{}]", unmatched.join(", "))), false)
            }
        };
        match residual_in_band(&corrected, ideal, channel.band_hz) {
            None => verdicts.push(ChannelVerdict {
                key: channel.key.clone(),
                role: channel.role.clone(),
                source: Some(source),
                rms_db: None,
                max_db: None,
                filter_match,
                passed: false,
                detail: format!(
                    "fewer than 3 corrected points in band {:?}",
                    channel.band_hz
                ),
            }),
            Some((rms, max, worst_freq, worst_signed)) => {
                let passed = rms <= channel.max_rms_db && max <= channel.max_abs_db && filters_ok;
                verdicts.push(ChannelVerdict {
                    key: channel.key.clone(),
                    role: channel.role.clone(),
                    source: Some(source),
                    rms_db: Some(rms),
                    max_db: Some(max),
                    filter_match,
                    passed,
                    detail: format!(
                        "limits rms<={:.2}dB max<={:.2}dB band={:?} worst={:.0}Hz ({:+.2}dB)",
                        channel.max_rms_db,
                        channel.max_abs_db,
                        channel.band_hz,
                        worst_freq,
                        worst_signed
                    ),
                });
            }
        }
    }

    RoundtripReport {
        case_name: case.name.clone(),
        verdicts,
        pre_score: result.combined_pre_score,
        post_score: result.combined_post_score,
        elapsed_ms: started.elapsed().as_millis(),
        error: None,
        available_keys,
        corrections,
    }
}
