//! Recalibration provenance for independently replayed corpus baselines.

use super::*;
use roomeq_model::quality::{
    AcousticBaselineInput, AcousticBaselineRecalibration, AcousticBaselineReplayPartition,
};
use std::path::Path;

fn partition_metrics(
    scorecard: &AcousticQualityScorecard,
    partition: QualityBaselinePartition,
) -> Option<QualityBaselineMetrics> {
    let score = match partition {
        QualityBaselinePartition::Training => &scorecard.training,
        QualityBaselinePartition::HeldOut => scorecard.held_out.as_ref()?,
    };
    Some(QualityBaselineMetrics {
        partition,
        post_weighted_rms_median_db: score.post_weighted_rms_median_db,
        post_p95_abs_residual_db: score.post_p95_abs_residual_db,
        improvement_median_db: score.improvement_median_db,
        max_boost_db: scorecard.max_boost_db,
        induced_group_delay_rms_ms: scorecard.induced_group_delay_rms_ms,
        bass_modal_roughness_db_per_octave2: score.bass_post_modal_roughness_db_per_octave2,
    })
}

fn portable_inputs(inputs: &[InputFileIdentity]) -> Vec<AcousticBaselineInput> {
    let mut inputs: Vec<_> = inputs
        .iter()
        .map(|input| AcousticBaselineInput {
            role: input.role.clone(),
            sha256: input.sha256.clone(),
            size_bytes: input.size_bytes,
        })
        .collect();
    inputs.sort_by(|a, b| {
        (&a.role, &a.sha256, a.size_bytes).cmp(&(&b.role, &b.sha256, b.size_bytes))
    });
    inputs
}

fn recalibration(
    scenario: &ScenarioReport,
    report: &CorpusReport,
    report_directory: &Path,
    baseline_directory: &Path,
) -> Result<AcousticBaselineRecalibration> {
    let executable_sha256 = report
        .executable_sha256
        .clone()
        .context("missing running executable identity")?;
    let seed = scenario
        .selected_seed
        .context("recalibration requires a deterministic selected seed")?;
    let graph_path = scenario
        .frozen_graph
        .path_in(report_directory)
        .context("recalibration requires a retained native bundle")?;
    let graph = roomeq_workflow::load_output_bundle_frozen(&graph_path)
        .map_err(|error| anyhow!("{error}"))?;
    scenario
        .frozen_graph
        .verify(&graph, scenario.sample_rate_hz)
        .with_context(|| {
            format!(
                "retained native graph changed before recalibration for {}",
                scenario.id
            )
        })?;
    let inputs = portable_inputs(&scenario.input_files);
    let inventory_sha256 = sha256_hex(&serde_json::to_vec(&inputs)?);
    let mut partitions = Vec::new();
    for (name, partition) in [
        ("training", QualityBaselinePartition::Training),
        ("held_out", QualityBaselinePartition::HeldOut),
    ] {
        let seats: Vec<_> = scenario
            .playback_evidence
            .iter()
            .filter(|seat| seat.partition == name)
            .collect();
        let metrics = partition_metrics(&scenario.scorecard, partition);
        if metrics.is_none() && seats.is_empty() {
            continue;
        }
        let metrics =
            metrics.with_context(|| format!("{name} replay has no score for {}", scenario.id))?;
        anyhow::ensure!(
            !seats.is_empty(),
            "{name} score has no retained replay for {}",
            scenario.id
        );
        partitions.push(AcousticBaselineReplayPartition {
            partition: name.into(),
            seat_count: seats.len(),
            replay_sha256: sha256_hex(&serde_json::to_vec(&seats)?),
            metrics,
        });
    }
    anyhow::ensure!(
        partitions.iter().any(|p| p.partition == "training"),
        "training replay missing for {}",
        scenario.id
    );
    anyhow::ensure!(
        scenario.held_out_measurements.is_empty()
            || partitions.iter().any(|p| p.partition == "held_out"),
        "reserved replay missing for {}",
        scenario.id
    );
    Ok(AcousticBaselineRecalibration {
        version: "roomeq-acoustic-baseline-provenance/v1".into(),
        executable_sha256,
        manifest_sha256: report.manifest_input.sha256.clone(),
        inputs,
        input_inventory_sha256: inventory_sha256,
        scoring_protocol: "roomeq-acoustic-native-physical-seat-score/v1".into(),
        holdout_protocol: "freeze-before-reserved-native-replay/v1".into(),
        tier: report.tier.clone(),
        sample_rate_hz: scenario.sample_rate_hz,
        dsp_identity_version: scenario.frozen_graph.dsp_identity_version,
        graph_dsp_sha256: scenario.frozen_graph.dsp_sha256.clone(),
        graph_bundle_sha256: scenario.frozen_graph.bundle_json_sha256.clone(),
        graph_bundle_path: graph_reference(&graph_path, baseline_directory)?
            .to_string_lossy()
            .into_owned(),
        selected_seed: seed,
        partitions,
    })
}

fn require_passing_gate(id: &str, gate: &QualityGateReport) -> Result<()> {
    anyhow::ensure!(
        gate.passed && gate.violations.is_empty(),
        "baseline recalibration refused failed absolute quality gate for {id}: {:?}",
        gate.violations
    );
    Ok(())
}

fn lock_unchanged_baseline(path: &Path, expected_sha256: &str) -> Result<std::fs::File> {
    let name = path.file_name().context("baseline path has no file name")?;
    let mut lock_name = name.to_os_string();
    lock_name.push(".lock");
    let lock_path = path.with_file_name(lock_name);
    let lock = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)?;
    lock.lock()?;
    anyhow::ensure!(
        sha256_hex(&std::fs::read(path)?) == expected_sha256,
        "baseline changed since scoring; refusing concurrent recalibration"
    );
    Ok(lock)
}

pub(super) fn write_recalibrated_baseline(
    path: &Path,
    report: &CorpusReport,
    report_directory: &Path,
) -> Result<()> {
    anyhow::ensure!(
        !report.scenarios.is_empty(),
        "baseline recalibration has no completed scenarios"
    );
    for scenario in &report.scenarios {
        require_passing_gate(&scenario.id, &scenario.gate)?;
    }
    let baseline_directory = path.parent().context("baseline has no parent directory")?;
    let recalibrated = report
        .scenarios
        .iter()
        .map(|scenario| {
            let partition = if scenario.scorecard.held_out.is_some() {
                QualityBaselinePartition::HeldOut
            } else {
                QualityBaselinePartition::Training
            };
            Ok(AcousticCorpusBaselineEntry {
                id: scenario.id.clone(),
                metrics: partition_metrics(&scenario.scorecard, partition).unwrap(),
                recalibration: Some(recalibration(
                    scenario,
                    report,
                    report_directory,
                    baseline_directory,
                )?),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    // All cooperating writers lock the same stable sidecar through replacement.
    let _lock = lock_unchanged_baseline(path, &report.baseline_input.sha256)?;
    let mut scenarios = if path.exists() {
        AcousticCorpusBaseline::load(path)
            .map_err(|error| anyhow!(error))?
            .scenarios
    } else {
        Vec::new()
    };
    merge_baseline_entries(&mut scenarios, recalibrated);
    let baseline = AcousticCorpusBaseline {
        version: report.version.clone(),
        platform: report.platform.clone(),
        generated_with_rustc: report.rustc_version.clone(),
        scenarios,
    };
    let directory = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(directory)?;
    let mut staged = tempfile::NamedTempFile::new_in(directory)?;
    std::io::Write::write_all(
        &mut staged,
        serde_json::to_string_pretty(&baseline)?.as_bytes(),
    )?;
    staged.as_file().sync_all()?;
    staged
        .persist(path)
        .map_err(|error| anyhow!("failed to replace baseline: {error}"))?;
    Ok(())
}

pub(super) fn merge_baseline_entries(
    scenarios: &mut Vec<AcousticCorpusBaselineEntry>,
    recalibrated: Vec<AcousticCorpusBaselineEntry>,
) {
    for entry in recalibrated {
        if let Some(existing) = scenarios.iter_mut().find(|item| item.id == entry.id) {
            *existing = entry;
        } else {
            scenarios.push(entry);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roomeq_model::DspIdentityVersion;

    fn input(role: &str, path: &str, sha: &str) -> InputFileIdentity {
        InputFileIdentity {
            role: role.into(),
            path: path.into(),
            sha256: sha.into(),
            size_bytes: 7,
        }
    }

    #[test]
    fn content_inventory_is_path_independent_and_role_qualified() {
        let first = portable_inputs(&[
            input("training:L:0", "/first/tree/a.csv", "a"),
            input("held_out:L:0", "/first/tree/b.csv", "b"),
        ]);
        let relocated = portable_inputs(&[
            input("held_out:L:0", "/another/tree/b.csv", "b"),
            input("training:L:0", "/another/tree/a.csv", "a"),
        ]);
        assert_eq!(first, relocated);
        assert_ne!(
            first,
            portable_inputs(&[
                input("held_out:L:0", "a.csv", "a"),
                input("training:L:0", "b.csv", "b")
            ])
        );
    }

    #[test]
    fn legacy_entries_load_and_partial_merge_retains_other_provenance() {
        let old = r#"{"id":"old","partition":"training","post_weighted_rms_median_db":1.0,"post_p95_abs_residual_db":2.0,"improvement_median_db":0.5,"max_boost_db":1.0}"#;
        let legacy: AcousticCorpusBaselineEntry = serde_json::from_str(old).unwrap();
        assert!(legacy.recalibration.is_none());
        let mut protected = legacy.clone();
        protected.id = "unselected".into();
        protected.recalibration = Some(AcousticBaselineRecalibration {
            version: "v1".into(),
            executable_sha256: "exe".into(),
            manifest_sha256: "manifest".into(),
            inputs: vec![],
            input_inventory_sha256: "inputs".into(),
            scoring_protocol: "score".into(),
            holdout_protocol: "holdout".into(),
            tier: "pr".into(),
            sample_rate_hz: 48000.0,
            dsp_identity_version: DspIdentityVersion::V1,
            graph_dsp_sha256: "dsp".into(),
            graph_bundle_sha256: "bundle".into(),
            graph_bundle_path: "retained".into(),
            selected_seed: 42,
            partitions: vec![],
        });
        let mut historical = serde_json::to_value(&protected).unwrap();
        historical["recalibration"]
            .as_object_mut()
            .unwrap()
            .remove("dsp_identity_version");
        assert_eq!(
            serde_json::from_value::<AcousticCorpusBaselineEntry>(historical).unwrap(),
            protected
        );
        let mut entries = vec![legacy.clone(), protected.clone()];
        let mut update = legacy;
        update.metrics.post_weighted_rms_median_db = 3.0;
        merge_baseline_entries(&mut entries, vec![update]);
        assert_eq!(entries[0].metrics.post_weighted_rms_median_db, 3.0);
        assert_eq!(entries[1], protected);
        let roundtrip: Vec<AcousticCorpusBaselineEntry> =
            serde_json::from_slice(&serde_json::to_vec(&entries).unwrap()).unwrap();
        assert_eq!(roundtrip, entries);
    }

    #[test]
    fn report_only_violations_cannot_recalibrate() {
        let mut gate = QualityGateReport {
            passed: true,
            enforced: false,
            violations: vec![],
            advisories: vec!["baseline comparison ignored".into()],
        };
        assert!(require_passing_gate("case", &gate).is_ok());
        gate.violations
            .push("held_out_improvement_below_threshold".into());
        assert!(
            require_passing_gate("case", &gate)
                .unwrap_err()
                .to_string()
                .contains("held_out_improvement_below_threshold")
        );
    }

    #[test]
    fn stale_scoped_writer_refuses_to_replace_a_new_baseline() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("baseline.json");
        std::fs::write(&path, b"first").unwrap();
        let first_hash = sha256_hex(b"first");
        let lock = lock_unchanged_baseline(&path, &first_hash).unwrap();
        std::fs::write(&path, b"updated by first writer").unwrap();
        drop(lock);
        assert!(
            lock_unchanged_baseline(&path, &first_hash)
                .unwrap_err()
                .to_string()
                .contains("baseline changed")
        );
        assert_eq!(std::fs::read(path).unwrap(), b"updated by first writer");
    }
}
