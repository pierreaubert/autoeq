//! Reads a saved commissioning report and rechecks its session files.

// Rust guideline compliant 2026-10-09

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Component, Path};

use autoeq_core::payload_binding::PayloadBinding;
use autoeq_report_wasm::field_verification::{FieldAttachment, graph_binding};
use autoeq_report_wasm::report_dataset::ReportDatasetOptions;
use autoeq_report_wasm::report_document::ReportDocument;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{LoadedReportInput, ReportInputError};

/// Pass/Warn verdict for closed-loop physical room verification (§5.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldVerificationVerdict {
    Pass,
    Warn,
}

/// Raw pre-EQ, predicted post-EQ, and physically recaptured post-EQ curves for one seat (§5.7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldSeatRecaptureInput {
    pub seat_id: String,
    #[serde(default)]
    pub is_reserved_seat: bool,
    pub freqs_hz: Vec<f64>,
    pub predicted_post_spl_db: Vec<f64>,
    pub recaptured_post_spl_db: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_eq_spl_db: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_spl_db: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_modal_t30_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_post_modal_t30_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recaptured_post_modal_t30_s: Option<f64>,
}

/// Per-seat predicted-vs-recaptured diagnostics (§5.7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeatVerificationDiff {
    pub seat_id: String,
    pub is_reserved_seat: bool,
    /// Level-matched predicted vs. recaptured magnitude RMS in `20–250 Hz` (dB).
    pub lf_pred_vs_recapture_rms_db: f64,
    /// Level-matched predicted vs. recaptured magnitude RMS in `250 Hz–8 kHz` (dB).
    pub hf_pred_vs_recapture_rms_db: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_target_rms_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recaptured_post_target_rms_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_modal_t30_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_modal_t30_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recaptured_modal_t30_s: Option<f64>,
}

/// Closed-loop "Verify in Room" summary persisted after physical post-EQ recapture (§5.7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldVerificationDiff {
    /// Primary training seat `20–250 Hz` predicted vs. recaptured RMS error (dB).
    pub primary_lf_rms_db: f64,
    /// Primary training seat `250 Hz–8 kHz` predicted vs. recaptured RMS error (dB).
    pub primary_hf_rms_db: f64,
    /// Reserved validation seat `20–250 Hz` predicted vs. recaptured RMS error (dB).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserved_seat_lf_rms_db: Option<f64>,
    /// Reserved validation seat `250 Hz–8 kHz` predicted vs. recaptured RMS error (dB).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reserved_seat_hf_rms_db: Option<f64>,
    /// True if every reserved validation seat did not regress in `20–250 Hz` target deviation.
    pub reserved_seat_non_regression: bool,
    /// Predicted modal $T_{30}$ reduction in seconds (`pre - predicted_post`, positive = shorter decay).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_t30_reduction_s: Option<f64>,
    /// Physically recaptured modal $T_{30}$ reduction in seconds (`pre - recaptured_post`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recaptured_t30_reduction_s: Option<f64>,
    /// Per-seat verification details.
    pub seats: Vec<SeatVerificationDiff>,
    /// Overall `Pass` (`< 1.5 dB` LF prediction error & reserved-seat non-regression) or `Warn`.
    pub verdict: FieldVerificationVerdict,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl LoadedReportInput {
    /// Resolve report-provided protected-seat requests against the saved graph.
    ///
    /// # Errors
    /// Rejects a stale report, missing evidence, or invalid report data.
    pub fn field_retake_requests(
        &self,
        path: &Path,
    ) -> Result<Vec<autoeq_report_wasm::field_verification::FieldRetakeRequest>, ReportInputError>
    {
        let graph = self.raw_graph();
        let attachment = load_field_report(path, graph)?;
        let mut provenance = crate::live::report_provenance(graph);
        provenance["field_graph_sha256"] = graph_binding(
            graph,
            autoeq_report_wasm::field_verification::DISPLAY_GRAPH_CONTEXT,
        )
        .sha256
        .into();
        let prepared = autoeq_report_wasm::PreparedReportData::new(
            self.hydrated_report_json()?,
            Some(provenance),
            self.measurement_index().cloned(),
            self.symmetric_pairs().cloned(),
            crate::live::target_snapshot(graph),
            None,
        )
        .map_err(ReportInputError::Preparation)?;
        autoeq_report_wasm::field_verification::retake_requests(&attachment, &prepared)
            .map_err(ReportInputError::Preparation)
    }
    /// Compose a saved preset and its commissioning report for native or HTML display.
    ///
    /// # Errors
    /// Returns an error for malformed inputs, unreadable reports, or invalid dashboard data.
    pub fn field_report_document(&self, path: &Path) -> Result<ReportDocument, ReportInputError> {
        let graph = self.raw_graph();
        let attachment = load_field_report(path, graph)?;
        let mut provenance = crate::live::report_provenance(graph);
        provenance["field_graph_sha256"] = graph_binding(
            graph,
            autoeq_report_wasm::field_verification::DISPLAY_GRAPH_CONTEXT,
        )
        .sha256
        .into();
        let prepared = autoeq_report_wasm::PreparedReportData::new(
            self.hydrated_report_json()?,
            Some(provenance),
            self.measurement_index().cloned(),
            self.symmetric_pairs().cloned(),
            crate::live::target_snapshot(graph),
            None,
        )
        .map_err(ReportInputError::Preparation)?;
        let options = ReportDatasetOptions {
            field_verification: Some(attachment),
            ..Default::default()
        };
        autoeq_report_wasm::report_dataset_payload::build_report_document(&prepared, &options)
            .map_err(ReportInputError::Preparation)
    }
}

/// Attach a commissioning report to the native graph selected by the user.
///
/// Supply the saved graph before measurement sidecars are hydrated. Session file
/// names are relative to the report's directory. Missing or changed files produce
/// an unavailable comparison in the shared dashboard.
///
/// # Errors
/// Returns an error when the report cannot be read or its envelope is malformed.
pub fn load_field_report(path: &Path, graph: &Value) -> io::Result<FieldAttachment> {
    let path = path.canonicalize()?;
    let root = path
        .parent()
        .ok_or_else(|| io::Error::other("Missing session directory"))?;
    let report: Value = serde_json::from_reader(BufReader::new(File::open(&path)?))?;
    let data = &report["payload"];
    let candidate = data["candidate_graph"].as_str().unwrap_or_default();
    let loaded_graph = graph_binding(graph, candidate);
    let mut files = BTreeMap::new();
    let binding: Option<PayloadBinding> =
        serde_json::from_value(report["payload_binding"].clone()).ok();
    if report["version"] == "roomeq.field-session-report/v1"
        && binding.is_some_and(|binding| binding.matches(data, candidate))
    {
        for item in data["dependencies"].as_array().into_iter().flatten() {
            if let Some(name) = item["path"].as_str() {
                files
                    .entry(name.to_owned())
                    .or_insert_with(|| hash_member(root, name));
            }
        }
    }
    Ok(FieldAttachment {
        report,
        loaded_graph,
        files,
    })
}

fn hash_member(root: &Path, name: &str) -> Option<String> {
    let relative = Path::new(name);
    if !relative
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
    {
        return None;
    }
    let path = root.join(relative).canonicalize().ok()?;
    if !path.starts_with(root) || !path.is_file() {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let mut hash = Sha256::new();
    let mut buffer = [0_u8; 16 * 1024];
    loop {
        let count = file.read(&mut buffer).ok()?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Some(
        hash.finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    )
}

/// Maximum allowed `20–250 Hz` prediction-vs-recapture RMS discrepancy in dB for a `Pass` verdict (§5.7.2).
pub const MAX_LF_PREDICTION_VS_RECAPTURE_RMS_DB: f64 = 1.5;

/// Compute [`FieldVerificationDiff`] across primary and reserved validation seats (§5.7).
#[must_use]
pub fn compute_field_verification_diff(seats: &[FieldSeatRecaptureInput]) -> FieldVerificationDiff {
    let mut seat_diffs = Vec::with_capacity(seats.len());
    let mut warnings = Vec::new();
    let mut primary_lf_rms_db = 0.0_f64;
    let mut primary_hf_rms_db = 0.0_f64;
    let mut primary_set = false;

    let mut reserved_lf_max: Option<f64> = None;
    let mut reserved_hf_max: Option<f64> = None;
    let mut reserved_seat_non_regression = true;

    let mut pred_t30_reductions = Vec::new();
    let mut recap_t30_reductions = Vec::new();

    for seat in seats {
        let lf_rms = level_matched_band_rms_db(
            &seat.freqs_hz,
            &seat.predicted_post_spl_db,
            &seat.recaptured_post_spl_db,
            20.0,
            250.0,
        );
        let hf_rms = level_matched_band_rms_db(
            &seat.freqs_hz,
            &seat.predicted_post_spl_db,
            &seat.recaptured_post_spl_db,
            250.0,
            8_000.0,
        );

        let (pre_target_rms_db, recaptured_post_target_rms_db) =
            match (&seat.pre_eq_spl_db, &seat.target_spl_db) {
                (Some(pre), Some(tgt)) => (
                    Some(level_matched_band_rms_db(
                        &seat.freqs_hz,
                        pre,
                        tgt,
                        20.0,
                        250.0,
                    )),
                    Some(level_matched_band_rms_db(
                        &seat.freqs_hz,
                        &seat.recaptured_post_spl_db,
                        tgt,
                        20.0,
                        250.0,
                    )),
                ),
                (Some(pre), None) => {
                    // Compare dispersion around flat band mean when explicit target is omitted.
                    let flat = vec![0.0; seat.freqs_hz.len()];
                    (
                        Some(level_matched_band_rms_db(
                            &seat.freqs_hz,
                            pre,
                            &flat,
                            20.0,
                            250.0,
                        )),
                        Some(level_matched_band_rms_db(
                            &seat.freqs_hz,
                            &seat.recaptured_post_spl_db,
                            &flat,
                            20.0,
                            250.0,
                        )),
                    )
                }
                _ => (None, None),
            };

        if seat.is_reserved_seat {
            reserved_lf_max = Some(reserved_lf_max.map_or(lf_rms, |cur| cur.max(lf_rms)));
            reserved_hf_max = Some(reserved_hf_max.map_or(hf_rms, |cur| cur.max(hf_rms)));
            if let (Some(pre_rms), Some(post_rms)) =
                (pre_target_rms_db, recaptured_post_target_rms_db)
                && post_rms > pre_rms + 0.35
            {
                reserved_seat_non_regression = false;
                warnings.push(format!(
                    "Reserved seat '{}' regressed in 20-250 Hz RMS ({pre_rms:.2} dB -> {post_rms:.2} dB)",
                    seat.seat_id
                ));
            }
        } else if !primary_set {
            primary_lf_rms_db = lf_rms;
            primary_hf_rms_db = hf_rms;
            primary_set = true;
        }

        if lf_rms > MAX_LF_PREDICTION_VS_RECAPTURE_RMS_DB {
            warnings.push(format!(
                "Seat '{}' 20-250 Hz prediction-vs-recapture RMS ({lf_rms:.2} dB) exceeds {:.2} dB gate",
                seat.seat_id, MAX_LF_PREDICTION_VS_RECAPTURE_RMS_DB
            ));
        }

        if let (Some(pre_t30), Some(pred_t30)) =
            (seat.pre_modal_t30_s, seat.predicted_post_modal_t30_s)
            && pre_t30.is_finite()
            && pred_t30.is_finite()
        {
            pred_t30_reductions.push(pre_t30 - pred_t30);
        }
        if let (Some(pre_t30), Some(recap_t30)) =
            (seat.pre_modal_t30_s, seat.recaptured_post_modal_t30_s)
            && pre_t30.is_finite()
            && recap_t30.is_finite()
        {
            let reduction = pre_t30 - recap_t30;
            recap_t30_reductions.push(reduction);
            if reduction < -0.05 {
                warnings.push(format!(
                    "Seat '{}' recaptured modal T30 lengthened ({pre_t30:.3}s -> {recap_t30:.3}s)",
                    seat.seat_id
                ));
            }
        }

        seat_diffs.push(SeatVerificationDiff {
            seat_id: seat.seat_id.clone(),
            is_reserved_seat: seat.is_reserved_seat,
            lf_pred_vs_recapture_rms_db: lf_rms,
            hf_pred_vs_recapture_rms_db: hf_rms,
            pre_target_rms_db,
            recaptured_post_target_rms_db,
            pre_modal_t30_s: seat.pre_modal_t30_s,
            predicted_modal_t30_s: seat.predicted_post_modal_t30_s,
            recaptured_modal_t30_s: seat.recaptured_post_modal_t30_s,
        });
    }

    if !primary_set && let Some(first) = seat_diffs.first() {
        primary_lf_rms_db = first.lf_pred_vs_recapture_rms_db;
        primary_hf_rms_db = first.hf_pred_vs_recapture_rms_db;
    }

    let predicted_t30_reduction_s = (!pred_t30_reductions.is_empty())
        .then(|| pred_t30_reductions.iter().sum::<f64>() / pred_t30_reductions.len() as f64);
    let recaptured_t30_reduction_s = (!recap_t30_reductions.is_empty())
        .then(|| recap_t30_reductions.iter().sum::<f64>() / recap_t30_reductions.len() as f64);

    let all_lf_within_gate = seat_diffs
        .iter()
        .all(|s| s.lf_pred_vs_recapture_rms_db <= MAX_LF_PREDICTION_VS_RECAPTURE_RMS_DB);
    let verdict = if !seat_diffs.is_empty()
        && all_lf_within_gate
        && reserved_seat_non_regression
        && warnings.is_empty()
    {
        FieldVerificationVerdict::Pass
    } else {
        FieldVerificationVerdict::Warn
    };

    FieldVerificationDiff {
        primary_lf_rms_db,
        primary_hf_rms_db,
        reserved_seat_lf_rms_db: reserved_lf_max,
        reserved_seat_hf_rms_db: reserved_hf_max,
        reserved_seat_non_regression,
        predicted_t30_reduction_s,
        recaptured_t30_reduction_s,
        seats: seat_diffs,
        verdict,
        warnings,
    }
}

/// Extract or compute [`FieldVerificationDiff`] from a loaded [`FieldAttachment`]
/// without mutating its cryptographically bound `payload`.
#[must_use]
pub fn extract_field_verification_diff(
    attachment: &FieldAttachment,
) -> Option<FieldVerificationDiff> {
    if let Some(existing) = attachment
        .report
        .get("field_verification_diff")
        .or_else(|| attachment.report["payload"].get("field_verification_diff"))
        .and_then(|v| serde_json::from_value::<FieldVerificationDiff>(v.clone()).ok())
    {
        return Some(existing);
    }
    let seats_val = attachment
        .report
        .get("recaptured_seats")
        .or_else(|| attachment.report["payload"].get("recaptured_seats"))?;
    let seats: Vec<FieldSeatRecaptureInput> = serde_json::from_value(seats_val.clone()).ok()?;
    (!seats.is_empty()).then(|| compute_field_verification_diff(&seats))
}

/// Load a commissioning field report alongside its scored reserved-seat [`FieldVerificationDiff`] (§5.7).
///
/// # Errors
/// Returns an I/O error if the report file cannot be opened or parsed.
pub fn load_field_report_with_diff(
    path: &Path,
    graph: &Value,
) -> io::Result<(FieldAttachment, Option<FieldVerificationDiff>)> {
    let attachment = load_field_report(path, graph)?;
    let diff = extract_field_verification_diff(&attachment);
    Ok((attachment, diff))
}

/// Atomically persist a [`FieldVerificationDiff`] JSON record to disk.
///
/// # Errors
/// Returns an I/O error if parent directories or the destination file cannot be written.
pub fn persist_field_verification_diff(
    path: &Path,
    diff: &FieldVerificationDiff,
) -> io::Result<()> {
    let bytes = serde_json::to_vec_pretty(diff).map_err(io::Error::other)?;
    roomeq_workflow::artifacts::write_file_atomically(path, &bytes)
}

fn level_matched_band_rms_db(
    freqs_hz: &[f64],
    a_db: &[f64],
    b_db: &[f64],
    f_min_hz: f64,
    f_max_hz: f64,
) -> f64 {
    let n = freqs_hz.len().min(a_db.len()).min(b_db.len());
    if n == 0 {
        return 0.0;
    }
    let mut diffs = Vec::new();
    for i in 0..n {
        let f = freqs_hz[i];
        let av = a_db[i];
        let bv = b_db[i];
        if f.is_finite() && av.is_finite() && bv.is_finite() && f >= f_min_hz && f <= f_max_hz {
            diffs.push(av - bv);
        }
    }
    if diffs.is_empty() {
        return 0.0;
    }
    let mean_offset = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let mse = diffs
        .iter()
        .map(|&d| {
            let c = d - mean_offset;
            c * c
        })
        .sum::<f64>()
        / diffs.len() as f64;
    mse.sqrt()
}

#[cfg(test)]
mod field_diff_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn scores_primary_and_reserved_seat_recapture_and_roundtrips_via_load_field_report() {
        let freqs: Vec<f64> = (0..120)
            .map(|i| 20.0 * (400.0_f64).powf(i as f64 / 119.0))
            .collect();
        let target = vec![75.0; freqs.len()];
        let pre_primary: Vec<f64> = freqs
            .iter()
            .map(|&f| 75.0 + 7.0 * (-((f - 58.0) / 8.0).powi(2)).exp())
            .collect();
        let pred_primary: Vec<f64> = freqs
            .iter()
            .map(|&f| 75.0 + 0.4 * ((f * 0.05).sin()))
            .collect();
        let recap_primary: Vec<f64> = pred_primary
            .iter()
            .enumerate()
            .map(|(i, &v)| v + 0.35 * ((i as f64 * 0.7).cos()))
            .collect();

        let pre_reserved: Vec<f64> = freqs
            .iter()
            .map(|&f| 74.0 + 5.5 * (-((f - 58.0) / 9.0).powi(2)).exp())
            .collect();
        let pred_reserved: Vec<f64> = freqs
            .iter()
            .map(|&f| 74.0 + 0.8 * (-((f - 58.0) / 9.0).powi(2)).exp())
            .collect();
        let recap_reserved: Vec<f64> = pred_reserved
            .iter()
            .enumerate()
            .map(|(i, &v)| v + 0.45 * ((i as f64 * 0.5).sin()))
            .collect();

        let seats = vec![
            FieldSeatRecaptureInput {
                seat_id: "primary_mlp".to_string(),
                is_reserved_seat: false,
                freqs_hz: freqs.clone(),
                predicted_post_spl_db: pred_primary,
                recaptured_post_spl_db: recap_primary,
                pre_eq_spl_db: Some(pre_primary),
                target_spl_db: Some(target.clone()),
                pre_modal_t30_s: Some(0.68),
                predicted_post_modal_t30_s: Some(0.49),
                recaptured_post_modal_t30_s: Some(0.51),
            },
            FieldSeatRecaptureInput {
                seat_id: "reserved_sofa_right".to_string(),
                is_reserved_seat: true,
                freqs_hz: freqs,
                predicted_post_spl_db: pred_reserved,
                recaptured_post_spl_db: recap_reserved,
                pre_eq_spl_db: Some(pre_reserved),
                target_spl_db: Some(target),
                pre_modal_t30_s: Some(0.71),
                predicted_post_modal_t30_s: Some(0.55),
                recaptured_post_modal_t30_s: Some(0.57),
            },
        ];

        let diff = compute_field_verification_diff(&seats);
        assert_eq!(diff.verdict, FieldVerificationVerdict::Pass);
        assert!(diff.primary_lf_rms_db < 1.5);
        assert!(diff.reserved_seat_lf_rms_db.unwrap() < 1.5);
        assert!(diff.reserved_seat_non_regression);
        assert!(diff.recaptured_t30_reduction_s.unwrap() > 0.12);

        let tmp = tempfile::tempdir().unwrap();
        let diff_path = tmp.path().join("field_verification_diff.json");
        persist_field_verification_diff(&diff_path, &diff).unwrap();

        let report_path = tmp.path().join("field_report.json");
        let graph = json!({"version": "1.3.0", "channels": {}});
        let payload = json!({
            "candidate_graph": "cand_v1",
            "recaptured_seats": seats,
        });
        let report_envelope = json!({
            "version": "roomeq.field-session-report/v1",
            "payload": payload,
        });
        std::fs::write(
            &report_path,
            serde_json::to_vec_pretty(&report_envelope).unwrap(),
        )
        .unwrap();

        let (_, loaded_diff) = load_field_report_with_diff(&report_path, &graph).unwrap();
        let loaded_diff = loaded_diff.expect("extracts FieldVerificationDiff from report");
        assert_eq!(loaded_diff.verdict, FieldVerificationVerdict::Pass);
        assert!((loaded_diff.primary_lf_rms_db - diff.primary_lf_rms_db).abs() < 1e-12);
    }
}
