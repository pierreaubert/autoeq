use super::consts::CTC_POSITIVE_OUTCOME;
use super::consts::CTC_REFUSAL_OUTCOME;
use super::consts::DBA_POSITIVE_OUTCOME;
use super::consts::DBA_REFUSAL_OUTCOME;
use super::consts::MULTIWAY_POSITIVE_OUTCOME;
use super::consts::MULTIWAY_REFUSAL_OUTCOME;
use super::consts::SUPPORT_POSITIVE_OUTCOME;
use super::consts::SUPPORT_REFUSAL_OUTCOME;
use super::ctc::ctc_config;
use super::fixture_file::fixture_files;
use super::fixture_file::input_identity;
use super::helpers::branch_response_db;
use super::helpers::compare_dba_transfer;
use super::helpers::optimizer_config;
use super::helpers::require;
use super::helpers::room_config;
use super::helpers::sha256_hex;
use super::helpers::workflow_kind_name;
use super::parse::parse_curve;
use super::parse::parse_file;
use super::scratch_directory::ScratchDirectory;
use super::types::FixtureFile;
use super::types::ObservedOutcome;
use super::types::WorkflowCaseReport;
use super::types::record_outcome;
use super::write::write_fixture_files;
use autoeq_qa::roomeq_qa::registry::{
    PublicWorkflowCaseSpec, PublicWorkflowKind, WorkflowEvidenceClass,
};
use roomeq_engine::dsp_realization::{NoConvolutionIr, RealizedDsp};
use roomeq_model::{
    CrossoverConfig, DBAConfig, DriverCrossoverBand, MeasurementSource, OptimizerConfig,
    RoomConfig, SpeakerConfig, SpeakerDriver, SpeakerDriverRole, SpeakerTopology,
    SupportingSourceConfig, SupportingSourceDecorrelation, SystemConfig, SystemModel,
};
use roomeq_workflow::{dba, optimize_room};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

pub(super) fn execute_positive(
    spec: &PublicWorkflowCaseSpec,
    files: &[FixtureFile],
) -> Result<ObservedOutcome, String> {
    match spec.kind {
        PublicWorkflowKind::Ctc => execute_ctc_positive(spec, files),
        PublicWorkflowKind::Dba => execute_dba_positive(spec, files),
        PublicWorkflowKind::SupportingSource => execute_support_positive(spec, files),
        PublicWorkflowKind::Multiway => execute_multiway_positive(spec, files),
    }
}

pub(super) fn execute_refusal(
    spec: &PublicWorkflowCaseSpec,
    files: &[FixtureFile],
) -> Result<ObservedOutcome, String> {
    match spec.kind {
        PublicWorkflowKind::Ctc => execute_ctc_refusal(spec, files),
        PublicWorkflowKind::Dba => execute_dba_refusal(spec, files),
        PublicWorkflowKind::SupportingSource => execute_support_refusal(spec, files),
        PublicWorkflowKind::Multiway => execute_multiway_refusal(spec, files),
    }
}

pub(super) fn execute_ctc_positive(
    spec: &PublicWorkflowCaseSpec,
    files: &[FixtureFile],
) -> Result<ObservedOutcome, String> {
    let scratch = ScratchDirectory::create("ctc-positive")?;
    let paths = write_fixture_files(scratch.path(), files)?;
    let left = parse_curve(&fs::read(&paths["left.csv"]).map_err(|error| error.to_string())?)?;
    let right = parse_curve(&fs::read(&paths["right.csv"]).map_err(|error| error.to_string())?)?;
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(left)),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(right)),
    );
    let system = SystemConfig {
        model: SystemModel::Stereo,
        speakers: HashMap::from([
            ("L".to_string(), "left".to_string()),
            ("R".to_string(), "right".to_string()),
        ]),
        ..Default::default()
    };
    let mut config = room_config(optimizer_config(spec)?, speakers, Some(system));
    config.ctc = Some(ctc_config(spec, &paths)?);
    let result = optimize_room(&config, spec.sample_rate_hz, None, Some(scratch.path()))
        .map_err(|error| format!("public CTC workflow failed: {error}"))?;
    let ctc = result
        .metadata
        .ctc
        .as_ref()
        .ok_or_else(|| "public CTC workflow did not return CTC metadata".to_string())?;
    let artifact_path = PathBuf::from(&ctc.artifact);
    let artifact_bytes = fs::read(&artifact_path).map_err(|error| {
        format!(
            "read CTC recommendation {}: {error}",
            artifact_path.display()
        )
    })?;
    let artifact: Value = serde_json::from_slice(&artifact_bytes)
        .map_err(|error| format!("parse CTC recommendation: {error}"))?;
    require(
        artifact["version"] == "ctc-recommended-v1",
        "CTC recommendation version changed",
    )?;
    require(
        artifact["filters"]
            .as_array()
            .is_some_and(|filters| filters.len() == 4),
        "CTC artifact must retain both ears for both speakers",
    )?;
    let delivered = artifact
        .get("delivered_response")
        .and_then(Value::as_object)
        .ok_or_else(|| "CTC artifact is missing delivered-response metrics".to_string())?;
    let crosstalk = delivered
        .get("mean_crosstalk_db")
        .and_then(Value::as_f64)
        .ok_or_else(|| "CTC delivered response is missing mean_crosstalk_db".to_string())?;
    require(
        crosstalk.is_finite(),
        "CTC delivered response contains non-finite crosstalk",
    )?;
    let acceptance = result
        .metadata
        .correction_acceptance
        .as_ref()
        .ok_or_else(|| "CTC workflow with room captures lost its room assessment".to_string())?;
    require(
        !acceptance
            .violations
            .iter()
            .any(|violation| violation == "ctc_final_seat_evidence_insufficient"),
        "provided room captures must not be classified as absent CTC-only evidence",
    )?;
    let final_seats = acceptance
        .acoustic_quality
        .as_ref()
        .map(|quality| quality.final_seats.as_slice())
        .unwrap_or_default();
    require(
        ["L", "R"].iter().all(|input| {
            final_seats
                .iter()
                .any(|seat| seat.partition == "training" && seat.logical_input == *input)
        }),
        "CTC workflow must retain replay evidence for both supplied room inputs",
    )?;
    require(
        artifact["room_eq_correction_applied"] == json!(ctc.room_eq_correction_applied)
            && artifact["room_eq_correction_channels"] == json!(ctc.room_eq_correction_channels),
        "CTC artifact and report disagree about applied room correction",
    )?;
    require(
        ctc.room_eq_correction_channels.iter().all(|name| {
            result
                .channels
                .get(name)
                .is_some_and(|chain| !chain.plugins.is_empty())
        }),
        "CTC correction references an absent physical output chain",
    )?;
    let output = result.to_dsp_chain_output();
    let graph_bytes = serde_json::to_vec(&output).map_err(|error| error.to_string())?;
    Ok(ObservedOutcome {
        label: CTC_POSITIVE_OUTCOME.to_string(),
        artifact_sha256: Some(sha256_hex(&artifact_bytes)),
        details: json!({
            "contract_scope": "workflow_artifact_and_reported_diagnostic; independent_transfer_accuracy_is_covered_by_RE23",
            "artifact_file": artifact_path.file_name().and_then(|name| name.to_str()),
            "artifact_version": artifact["version"],
            "filter_count": artifact["filters"].as_array().map(Vec::len),
            "delivered_mean_crosstalk_db": crosstalk,
            "room_graph_sha256": sha256_hex(&graph_bytes),
            "sample_rate_hz": spec.sample_rate_hz,
            "optimizer": serde_json::to_value(config.optimizer).unwrap_or(Value::Null),
            "ctc_controls": serde_json::to_value(config.ctc).unwrap_or(Value::Null),
            "final_seat_evidence": "provided_room_captures_replayed",
            "room_eq_correction_decision": acceptance.decision,
            "room_eq_final_seat_count": final_seats.len(),
            "room_eq_correction_applied": ctc.room_eq_correction_applied,
            "room_eq_correction_channels": ctc.room_eq_correction_channels
        }),
    })
}

pub(super) fn execute_ctc_refusal(
    spec: &PublicWorkflowCaseSpec,
    files: &[FixtureFile],
) -> Result<ObservedOutcome, String> {
    let scratch = ScratchDirectory::create("ctc-refusal")?;
    let paths = write_fixture_files(scratch.path(), files)?;
    let left = parse_curve(&fs::read(&paths["left.csv"]).map_err(|error| error.to_string())?)?;
    let right = parse_curve(&fs::read(&paths["right.csv"]).map_err(|error| error.to_string())?)?;
    let speakers = HashMap::from([
        (
            "left".to_string(),
            SpeakerConfig::Single(MeasurementSource::InMemory(left)),
        ),
        (
            "right".to_string(),
            SpeakerConfig::Single(MeasurementSource::InMemory(right)),
        ),
    ]);
    let mut config = room_config(optimizer_config(spec)?, speakers, None);
    config.ctc = Some(ctc_config(spec, &paths)?);
    let error = optimize_room(&config, spec.sample_rate_hz, None, Some(scratch.path()))
        .expect_err("CTC without declared system speaker roles must be refused");
    let message = error.to_string();
    require(
        message.contains("ctc.enabled requires system.speakers"),
        &format!("unexpected CTC refusal: {message}"),
    )?;
    Ok(ObservedOutcome {
        label: CTC_REFUSAL_OUTCOME.to_string(),
        artifact_sha256: None,
        details: json!({ "production_error": message, "system_roles": "omitted" }),
    })
}

pub(super) fn execute_dba_positive(
    spec: &PublicWorkflowCaseSpec,
    files: &[FixtureFile],
) -> Result<ObservedOutcome, String> {
    let front = parse_file(files, "front.csv")?;
    let rear = parse_file(files, "rear.csv")?;
    require(
        front.phase.is_some() && rear.phase.is_some(),
        "DBA positive fixture lost phase",
    )?;
    let frequency_samples = spec
        .controls
        .dba
        .as_ref()
        .ok_or_else(|| "missing DBA controls".to_string())?
        .frequency_samples;
    let config = DBAConfig {
        name: "analytic-a16-dba".to_string(),
        speaker_name: None,
        front: vec![MeasurementSource::InMemory(front.clone())],
        rear: vec![MeasurementSource::InMemory(rear.clone())],
    };
    let optimizer = optimizer_config(spec)?;
    let result = dba::optimize_dba_detailed_with_frequency_samples(
        &config,
        &optimizer,
        spec.sample_rate_hz,
        frequency_samples,
    )
    .map_err(|error| format!("public DBA workflow failed: {error}"))?;
    require(
        result.driver.gains.len() == 2 && result.driver.delays.len() == 2,
        "DBA did not return front/rear controls",
    )?;
    let rear_min = optimizer.min_db;
    require(
        result.driver.gains[0].is_finite()
            && (-0.01..=0.01).contains(&result.driver.gains[0])
            && result.driver.gains[1].is_finite()
            && (rear_min..=0.0).contains(&result.driver.gains[1])
            && result.driver.delays[0].is_finite()
            && (0.0..=0.001).contains(&result.driver.delays[0])
            && result.driver.delays[1].is_finite()
            && (0.0..=100.0).contains(&result.driver.delays[1]),
        "DBA emitted controls outside its configured hard bounds",
    )?;
    require(
        result.driver.pre_objective.is_finite() && result.driver.post_objective.is_finite(),
        "DBA emitted non-finite objective values",
    )?;
    let (matched_points, max_magnitude_error_db, max_phase_error_deg) =
        compare_dba_transfer(&front, &rear, &result)?;
    require(
        matched_points == result.combined_curve.freq.len(),
        "DBA transfer audit skipped output bins",
    )?;
    require(
        max_magnitude_error_db < 1e-9 && max_phase_error_deg < 1e-9,
        "DBA reported transfer does not match its returned gains/delays",
    )?;
    let summary = json!({
        "gains_db": result.driver.gains,
        "delays_ms": result.driver.delays,
        "gain_bounds_db": [[-0.01, 0.01], [rear_min, 0.0]],
        "delay_bounds_ms": [[0.0, 0.001], [0.0, 100.0]],
        "objective_before": result.driver.pre_objective,
        "objective_after": result.driver.post_objective,
        "frequency_samples": frequency_samples,
        "transfer_bins_recomputed": matched_points,
        "max_magnitude_error_db": max_magnitude_error_db,
        "max_phase_error_deg": max_phase_error_deg,
        "optimizer_evidence": serde_json::to_value(&result.optimizer_evidence)
            .map_err(|error| error.to_string())?
    });
    let bytes = serde_json::to_vec(&summary).map_err(|error| error.to_string())?;
    Ok(ObservedOutcome {
        label: DBA_POSITIVE_OUTCOME.to_string(),
        artifact_sha256: Some(sha256_hex(&bytes)),
        details: summary,
    })
}

pub(super) fn execute_dba_refusal(
    spec: &PublicWorkflowCaseSpec,
    files: &[FixtureFile],
) -> Result<ObservedOutcome, String> {
    let front = parse_file(files, "front.csv")?;
    let rear = parse_file(files, "rear.csv")?;
    let config = DBAConfig {
        name: "analytic-a16-dba-magnitude-only".to_string(),
        speaker_name: None,
        front: vec![MeasurementSource::InMemory(front)],
        rear: vec![MeasurementSource::InMemory(rear)],
    };
    let error = dba::optimize_dba_detailed_with_frequency_samples(
        &config,
        &optimizer_config(spec)?,
        spec.sample_rate_hz,
        spec.controls
            .dba
            .as_ref()
            .ok_or_else(|| "missing DBA controls".to_string())?
            .frequency_samples,
    )
    .err()
    .ok_or_else(|| "DBA without measured phase must be refused".to_string())?;
    let message = error.to_string();
    require(
        message.contains("requires phase data"),
        &format!("unexpected DBA refusal: {message}"),
    )?;
    Ok(ObservedOutcome {
        label: DBA_REFUSAL_OUTCOME.to_string(),
        artifact_sha256: None,
        details: json!({ "production_error": message, "phase": "omitted" }),
    })
}

pub(super) fn execute_support_positive(
    spec: &PublicWorkflowCaseSpec,
    files: &[FixtureFile],
) -> Result<ObservedOutcome, String> {
    let controls = spec
        .controls
        .supporting_source
        .as_ref()
        .ok_or_else(|| "missing support controls".to_string())?;
    let primary = parse_file(files, "primary.csv")?;
    let support = parse_file(files, "support.csv")?;
    let right = parse_file(files, "right.csv")?;
    let mut group = roomeq_model::SupportingSourceGroup {
        name: "analytic-primary-and-support".to_string(),
        speaker_name: None,
        primary: MeasurementSource::InMemory(primary),
        support: MeasurementSource::InMemory(support),
        supporting_source: SupportingSourceConfig {
            allow_unverified_acoustics: true,
            delay_ms: controls.delay_ms,
            fir_taps: controls.fir_taps,
            decorrelation: SupportingSourceDecorrelation::None,
            ..Default::default()
        },
    };
    let mut speakers = HashMap::from([
        (
            "left".to_string(),
            SpeakerConfig::SupportingSource(group.clone()),
        ),
        (
            "right".to_string(),
            SpeakerConfig::Single(MeasurementSource::InMemory(right)),
        ),
    ]);
    // The cloned group makes the input explicit in the execution record while
    // keeping the public config's source identical to the hashed fixture.
    group.supporting_source.allow_unverified_acoustics = true;
    speakers.insert("left".to_string(), SpeakerConfig::SupportingSource(group));
    let system = SystemConfig {
        model: SystemModel::Stereo,
        speakers: HashMap::from([
            ("L".to_string(), "left".to_string()),
            ("R".to_string(), "right".to_string()),
        ]),
        ..Default::default()
    };
    let optimizer = OptimizerConfig {
        allow_delay: Some(true),
        ..OptimizerConfig::default()
    };
    let config = room_config(optimizer.clone(), speakers, Some(system));
    let scratch = ScratchDirectory::create("support-positive")?;
    let result = optimize_room(&config, spec.sample_rate_hz, None, Some(scratch.path()))
        .map_err(|error| format!("public supporting-source workflow failed: {error}"))?;
    let report = result
        .metadata
        .supporting_source
        .as_ref()
        .and_then(|reports| reports.get("L"))
        .ok_or_else(|| "supporting-source report for logical output L is missing".to_string())?;
    require(
        report.enabled && report.primary_output == "L" && report.support_output == "L_support",
        "supporting-source report does not describe the delivered output pair",
    )?;
    require(
        report.fir_length == controls.fir_taps,
        "supporting-source report FIR length differs from configured taps",
    )?;
    require(
        report
            .advisories
            .iter()
            .any(|advisory| advisory == "coherent_sum_unverified"),
        "synthetic supporting-source input must retain its unverified coherent-sum advisory",
    )?;
    require(
        report
            .advisories
            .iter()
            .any(|advisory| advisory == "acoustic_arrival_unverified_electrical_delay_only"),
        "synthetic supporting-source input must retain its unverified arrival advisory",
    )?;
    let chain = result
        .channels
        .get("L_support")
        .ok_or_else(|| "support FIR output channel is missing".to_string())?;
    let convolution = chain
        .plugins
        .iter()
        .find(|plugin| plugin.plugin_type == "convolution")
        .ok_or_else(|| "support output chain has no convolution plugin".to_string())?;
    require(
        convolution.parameters["room_eq_stage"] == "post_route",
        "support convolution is not assigned to the final route stage",
    )?;
    let sidecar_name = convolution.parameters["ir_file"]
        .as_str()
        .ok_or_else(|| "support convolution has no IR file".to_string())?;
    let sidecar = scratch.path().join(sidecar_name);
    let sidecar_bytes = fs::read(&sidecar)
        .map_err(|error| format!("read support FIR sidecar {}: {error}", sidecar.display()))?;
    require(
        sidecar_bytes.get(0..4) == Some(b"RIFF") && sidecar_bytes.get(8..12) == Some(b"WAVE"),
        "support FIR sidecar is not a WAV artifact",
    )?;
    let support_result = result
        .channel_results
        .get("L_support")
        .ok_or_else(|| "support optimization result is missing".to_string())?;
    let fir_coeffs = support_result
        .fir_coeffs
        .as_ref()
        .ok_or_else(|| "support result did not retain its FIR coefficients".to_string())?;
    require(
        fir_coeffs.len() == controls.fir_taps,
        "retained support FIR tap count differs from configured taps",
    )?;
    require(
        support_result.final_curve.freq.len() > 1
            && support_result.final_curve.freq.len() == support_result.final_curve.spl.len(),
        "support final transfer has inconsistent dimensions",
    )?;
    require(
        support_result
            .final_curve
            .spl
            .iter()
            .all(|level| level.is_finite()),
        "support final transfer contains non-finite SPL",
    )?;
    let graph = result.to_dsp_chain_output();
    let graph_bytes = serde_json::to_vec(&graph).map_err(|error| error.to_string())?;
    Ok(ObservedOutcome {
        label: SUPPORT_POSITIVE_OUTCOME.to_string(),
        artifact_sha256: Some(sha256_hex(&sidecar_bytes)),
        details: json!({
            "sidecar_file": sidecar_name,
            "sidecar_bytes": sidecar_bytes.len(),
            "fir_taps": fir_coeffs.len(),
            "delivered_curve_points": support_result.final_curve.freq.len(),
            "support_delay_ms": controls.delay_ms,
            "advisories": report.advisories,
            "coherent_sum_available": report.coherent_sum.is_some(),
            "room_graph_sha256": sha256_hex(&graph_bytes),
            "optimizer_context": serde_json::to_value(optimizer).unwrap_or(Value::Null)
        }),
    })
}

pub(super) fn execute_support_refusal(
    spec: &PublicWorkflowCaseSpec,
    files: &[FixtureFile],
) -> Result<ObservedOutcome, String> {
    let controls = spec
        .controls
        .supporting_source
        .as_ref()
        .ok_or_else(|| "missing support controls".to_string())?;
    let mut group = roomeq_model::SupportingSourceGroup {
        name: "analytic-primary-and-support-no-ack".to_string(),
        speaker_name: None,
        primary: MeasurementSource::InMemory(parse_file(files, "primary.csv")?),
        support: MeasurementSource::InMemory(parse_file(files, "support.csv")?),
        supporting_source: SupportingSourceConfig {
            allow_unverified_acoustics: false,
            delay_ms: controls.delay_ms,
            fir_taps: controls.fir_taps,
            decorrelation: SupportingSourceDecorrelation::None,
            ..Default::default()
        },
    };
    group.supporting_source.shared_phase_reference = false;
    let right = parse_file(files, "right.csv")?;
    let speakers = HashMap::from([
        ("left".to_string(), SpeakerConfig::SupportingSource(group)),
        (
            "right".to_string(),
            SpeakerConfig::Single(MeasurementSource::InMemory(right)),
        ),
    ]);
    let system = SystemConfig {
        model: SystemModel::Stereo,
        speakers: HashMap::from([
            ("L".to_string(), "left".to_string()),
            ("R".to_string(), "right".to_string()),
        ]),
        ..Default::default()
    };
    let optimizer = OptimizerConfig {
        allow_delay: Some(true),
        ..OptimizerConfig::default()
    };
    let config = room_config(optimizer, speakers, Some(system));
    let scratch = ScratchDirectory::create("support-refusal")?;
    let error = optimize_room(&config, spec.sample_rate_hz, None, Some(scratch.path()))
        .expect_err("support without acoustic opt-in or timing evidence must be refused");
    let message = error.to_string();
    require(
        message.contains("acoustic_arrival_offset_ms"),
        &format!("unexpected supporting-source refusal: {message}"),
    )?;
    require(
        !scratch.path().join("L_support_fir.wav").exists(),
        "support refusal wrote a FIR sidecar before validating acoustic inputs",
    )?;
    Ok(ObservedOutcome {
        label: SUPPORT_REFUSAL_OUTCOME.to_string(),
        artifact_sha256: None,
        details: json!({ "production_error": message, "allow_unverified_acoustics": false, "shared_phase_reference": false }),
    })
}

pub(super) fn execute_multiway_positive(
    spec: &PublicWorkflowCaseSpec,
    files: &[FixtureFile],
) -> Result<ObservedOutcome, String> {
    let multiway = spec
        .controls
        .multiway
        .as_ref()
        .ok_or_else(|| "missing multiway controls".to_string())?;
    let woofer = parse_file(files, "woofer.csv")?;
    let tweeter = parse_file(files, "tweeter.csv")?;
    require(
        woofer.phase.is_some() && tweeter.phase.is_some(),
        "known-phase multiway fixture lost phase",
    )?;
    let topology = SpeakerTopology {
        name: "analytic-a16-two-way".to_string(),
        speaker_name: None,
        drivers: vec![
            SpeakerDriver {
                id: "woofer".to_string(),
                role: SpeakerDriverRole::Woofer,
                measurement: MeasurementSource::InMemory(woofer),
                crossover_band: Some(DriverCrossoverBand {
                    min_hz: 20.0,
                    max_hz: multiway.crossover_frequency_hz,
                }),
            },
            SpeakerDriver {
                id: "tweeter".to_string(),
                role: SpeakerDriverRole::Tweeter,
                measurement: MeasurementSource::InMemory(tweeter),
                crossover_band: Some(DriverCrossoverBand {
                    min_hz: multiway.crossover_frequency_hz,
                    max_hz: 20_000.0,
                }),
            },
        ],
        parallel_groups: Vec::new(),
        crossover: Some("analytic-xover".to_string()),
    };
    let mut speakers = HashMap::new();
    speakers.insert("left".to_string(), SpeakerConfig::Topology(topology));
    let mut config = room_config(optimizer_config(spec)?, speakers, None);
    config.crossovers = Some(HashMap::from([(
        "analytic-xover".to_string(),
        CrossoverConfig {
            crossover_type: multiway.crossover_type.clone(),
            frequency: Some(multiway.crossover_frequency_hz),
            frequencies: None,
            frequency_range: None,
        },
    )]));
    let scratch = ScratchDirectory::create("multiway-positive")?;
    let result = optimize_room(&config, spec.sample_rate_hz, None, Some(scratch.path()))
        .map_err(|error| format!("public multiway workflow failed: {error}"))?;
    let chain = result
        .channels
        .get("left")
        .ok_or_else(|| "multiway result omitted the left channel".to_string())?;
    let drivers = chain
        .drivers
        .as_ref()
        .ok_or_else(|| "multiway result omitted driver chains".to_string())?;
    require(
        drivers.len() == 2,
        "multiway result did not retain both driver branches",
    )?;
    require(
        drivers[0].name == "woofer" && drivers[1].name == "tweeter",
        "multiway result changed declared driver order",
    )?;
    for (driver, expected_output) in drivers.iter().zip(["low", "high"]) {
        let crossover = driver
            .plugins
            .iter()
            .find(|plugin| plugin.plugin_type == "crossover")
            .ok_or_else(|| "multiway branch omitted its crossover plugin".to_string())?;
        require(
            crossover.parameters["type"].as_str() == Some(multiway.crossover_type.as_str()),
            "multiway crossover type differs from the registered control",
        )?;
        let emitted_frequency_hz = crossover.parameters["frequency"]
            .as_f64()
            .ok_or_else(|| "multiway crossover frequency is missing or not numeric".to_string())?;
        require(
            emitted_frequency_hz.is_finite()
                && (emitted_frequency_hz - multiway.crossover_frequency_hz).abs() <= 1e-12,
            "multiway crossover frequency differs from the registered control",
        )?;
        require(
            crossover.parameters["output"].as_str() == Some(expected_output),
            "multiway crossover output direction differs from the declared topology",
        )?;
    }
    let low = branch_response_db(chain, &drivers[0], 100.0, spec.sample_rate_hz)?;
    let high = branch_response_db(chain, &drivers[1], 100.0, spec.sample_rate_hz)?;
    let low_high = branch_response_db(chain, &drivers[0], 10_000.0, spec.sample_rate_hz)?;
    let high_high = branch_response_db(chain, &drivers[1], 10_000.0, spec.sample_rate_hz)?;
    require(
        low > high,
        "realized topology does not send more low-band response to the woofer branch",
    )?;
    require(
        high_high > low_high,
        "realized topology does not send more high-band response to the tweeter branch",
    )?;
    let grid = [100.0, multiway.crossover_frequency_hz, 10_000.0];
    let mut no_convolution = NoConvolutionIr;
    let mut realized = RealizedDsp::new(chain, spec.sample_rate_hz, &mut no_convolution)
        .map_err(|error| format!("construct multiway response evaluator: {error}"))?;
    let response = realized
        .response_grid(&grid)
        .map_err(|error| format!("evaluate multiway topology response: {error}"))?;
    require(
        response.len() == grid.len(),
        "multiway response evaluator returned the wrong grid length",
    )?;
    let response_db = response
        .iter()
        .map(|value| {
            if value.norm().is_finite() && value.norm() > 0.0 {
                20.0 * value.norm().log10()
            } else {
                f64::NAN
            }
        })
        .collect::<Vec<_>>();
    require(
        response_db.iter().all(|value| value.is_finite()),
        "realized multiway transfer contains a zero or non-finite response",
    )?;
    let output_bytes =
        serde_json::to_vec(&result.to_dsp_chain_output()).map_err(|error| error.to_string())?;
    Ok(ObservedOutcome {
        label: MULTIWAY_POSITIVE_OUTCOME.to_string(),
        artifact_sha256: Some(sha256_hex(&output_bytes)),
        details: json!({
            "driver_order": drivers.iter().map(|driver| driver.name.as_str()).collect::<Vec<_>>(),
            "crossover_type": multiway.crossover_type,
            "crossover_frequency_hz": multiway.crossover_frequency_hz,
            "response_frequency_hz": grid,
            "realized_response_db": response_db,
            "woofer_at_100_hz_db": low,
            "tweeter_at_100_hz_db": high,
            "woofer_at_10khz_db": low_high,
            "tweeter_at_10khz_db": high_high,
            "sample_rate_hz": spec.sample_rate_hz,
            "optimizer": serde_json::to_value(config.optimizer).unwrap_or(Value::Null)
        }),
    })
}

pub(super) fn execute_multiway_refusal(
    spec: &PublicWorkflowCaseSpec,
    files: &[FixtureFile],
) -> Result<ObservedOutcome, String> {
    let multiway = spec
        .controls
        .multiway
        .as_ref()
        .ok_or_else(|| "missing multiway controls".to_string())?;
    let woofer = parse_file(files, "woofer.csv")?;
    let tweeter = parse_file(files, "tweeter.csv")?;
    require(
        woofer.phase.is_none() && tweeter.phase.is_none(),
        "magnitude-only refusal fixture unexpectedly contains phase",
    )?;
    let topology = SpeakerTopology {
        name: "analytic-a16-two-way-magnitude-only".to_string(),
        speaker_name: None,
        drivers: vec![
            SpeakerDriver {
                id: "woofer".to_string(),
                role: SpeakerDriverRole::Woofer,
                measurement: MeasurementSource::InMemory(woofer),
                crossover_band: None,
            },
            SpeakerDriver {
                id: "tweeter".to_string(),
                role: SpeakerDriverRole::Tweeter,
                measurement: MeasurementSource::InMemory(tweeter),
                crossover_band: None,
            },
        ],
        parallel_groups: Vec::new(),
        crossover: Some("analytic-xover".to_string()),
    };
    let config = RoomConfig {
        speakers: HashMap::from([("left".to_string(), SpeakerConfig::Topology(topology))]),
        crossovers: Some(HashMap::from([(
            "analytic-xover".to_string(),
            CrossoverConfig {
                crossover_type: multiway.crossover_type.clone(),
                frequency: Some(multiway.crossover_frequency_hz),
                frequencies: None,
                frequency_range: None,
            },
        )])),
        optimizer: optimizer_config(spec)?,
        ..RoomConfig::default()
    };
    let scratch = ScratchDirectory::create("multiway-refusal")?;
    let result = optimize_room(&config, spec.sample_rate_hz, None, Some(scratch.path())).map_err(
        |error| {
            format!("magnitude-only diagnostic workflow errored before its refusal report: {error}")
        },
    )?;
    let acceptance = result
        .metadata
        .correction_acceptance
        .as_ref()
        .ok_or_else(|| {
            "magnitude-only topology result omitted correction acceptance".to_string()
        })?;
    require(
        !acceptance.accepted,
        "magnitude-only topology was incorrectly approved for playback",
    )?;
    require(
        format!("{:?}", acceptance.outcome)
            .to_ascii_lowercase()
            .contains("insufficient"),
        "magnitude-only topology was not labeled insufficient evidence",
    )?;
    require(
        acceptance
            .violations
            .iter()
            .any(|violation| violation.to_ascii_lowercase().contains("phase")),
        "magnitude-only refusal did not retain its phase-evidence violation",
    )?;
    let chain = result
        .channels
        .get("left")
        .ok_or_else(|| "refused multiway diagnostic lost the topology channel".to_string())?;
    require(
        chain
            .drivers
            .as_ref()
            .is_some_and(|drivers| drivers.len() == 2),
        "refused multiway diagnostic did not retain both driver branches",
    )?;
    let graph =
        serde_json::to_vec(&result.to_dsp_chain_output()).map_err(|error| error.to_string())?;
    Ok(ObservedOutcome {
        label: MULTIWAY_REFUSAL_OUTCOME.to_string(),
        artifact_sha256: Some(sha256_hex(&graph)),
        details: json!({
            "accepted": acceptance.accepted,
            "outcome": format!("{:?}", acceptance.outcome),
            "violations": acceptance.violations,
            "diagnostic_topology_drivers": chain.drivers.as_ref().map(Vec::len),
            "diagnostic_graph_sha256": sha256_hex(&graph)
        }),
    })
}

pub(super) fn execute_case(spec: &PublicWorkflowCaseSpec) -> WorkflowCaseReport {
    let positive_files = fixture_files(spec.kind, false);
    let refusal_files = fixture_files(spec.kind, true);
    let actual_input_sha256 = input_identity(&positive_files);
    let actual_refusal_sha256 = input_identity(&refusal_files);
    let positive = record_outcome(
        "positive_artifact",
        &spec.expected_positive_artifact,
        &spec.fixture_id,
        &spec.input_sha256,
        &actual_input_sha256,
        || execute_positive(spec, &positive_files),
    );
    let refusal = record_outcome(
        "intentional_refusal",
        &spec.expected_refusal,
        &spec.refusal_fixture_id,
        &spec.refusal_input_sha256,
        &actual_refusal_sha256,
        || execute_refusal(spec, &refusal_files),
    );
    WorkflowCaseReport {
        case_id: spec.id.clone(),
        kind: workflow_kind_name(spec.kind).to_string(),
        evidence_class: match spec.evidence_class {
            WorkflowEvidenceClass::SyntheticAnalytic => "synthetic_analytic".to_string(),
        },
        sample_rate_hz: spec.sample_rate_hz,
        seed: spec.seed,
        controls: serde_json::to_value(spec).unwrap_or(Value::Null),
        fixture_id: spec.fixture_id.clone(),
        expected_input_sha256: spec.input_sha256.clone(),
        actual_input_sha256,
        refusal_fixture_id: spec.refusal_fixture_id.clone(),
        refusal_trigger: spec.refusal_trigger.clone(),
        expected_refusal_input_sha256: spec.refusal_input_sha256.clone(),
        actual_refusal_input_sha256: actual_refusal_sha256,
        positive,
        refusal,
    }
}
