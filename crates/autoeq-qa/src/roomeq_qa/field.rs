//! 5-Room Measured Field Recapture Benchmark & Blind A/B/X Preference Calibration (§5.7).
//!
//! Validates:
//! 1. All 5 required anonymized physical room bundles (`stereo_living_room`,
//!    `desktop_nearfield`, `2_1_small_studio`, `2_2_mso_living`, `5_1_home_cinema`),
//! 2. `< 1.5 dB` prediction-vs-recapture RMS agreement below `250 Hz` on both the
//!    primary training seat and the held-out reserved validation seat,
//! 3. Non-regression on every reserved validation seat and modal $T_{30}$ shortening,
//! 4. `±0.1 dB` LUFS loudness matching across all blind A/B/X trials and held-out
//!    leave-one-room-out Bradley-Terry / logistic preference correlation $r > 0.75$.

use anyhow::{Context, bail, ensure};
use autoeq_report_native::{
    FieldSeatRecaptureInput, FieldVerificationDiff, FieldVerificationVerdict,
    MAX_LF_PREDICTION_VS_RECAPTURE_RMS_DB, compute_field_verification_diff,
};
use clap::Parser;
use math_audio_iir_fir::{Biquad, BiquadFilterType};
use roomeq_model::DspGraph;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Canonical 5-room field recapture benchmark inventory (§5.7.2).
pub const REQUIRED_FIELD_ROOMS: [&str; 5] = [
    "stereo_living_room",
    "desktop_nearfield",
    "2_1_small_studio",
    "2_2_mso_living",
    "5_1_home_cinema",
];

/// Minimum required Pearson correlation $r$ between `PerceptualRoomScore v2`
/// Bradley-Terry predictions and blind human preference across held-out rooms (§5.7.2).
pub const MIN_HELD_OUT_PREFERENCE_CORRELATION_R: f64 = 0.75;

#[derive(Debug, Parser)]
#[command(
    name = "roomeq-qa-field",
    about = "5-room field recapture & blind A/B/X QA gate"
)]
pub struct FieldQaArgs {
    /// Optional path to the 5-room field benchmark corpus directory.
    #[arg(long)]
    pub corpus_dir: Option<PathBuf>,
    /// Optional path to write the JSON verification report.
    #[arg(long)]
    pub output: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldSeatCaptureBundle {
    pub seat_id: String,
    pub pre_eq_spl_db: Vec<f64>,
    pub recaptured_post_spl_db: Vec<f64>,
    pub pre_modal_t30_s: f64,
    pub predicted_post_modal_t30_s: f64,
    pub recaptured_post_modal_t30_s: f64,
}

/// One anonymized blind level-matched A/B/X human preference trial (§5.7.2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlindAbxPreferenceTrial {
    pub trial_id: String,
    pub candidate_a: String,
    pub candidate_b: String,
    /// Measured ITU-R BS.1770 LUFS loudness difference (`A - B`), must obey `|delta| <= 0.1 dB`.
    pub lufs_match_delta_db: f64,
    /// 5D `PerceptualRoomScoreV2` error feature vector for Candidate A:
    /// `[timbre_error, haas_direct_error, modal_decay_error, transient_error, binaural_error]`.
    pub features_a: [f64; 5],
    /// 5D `PerceptualRoomScoreV2` error feature vector for Candidate B.
    pub features_b: [f64; 5],
    pub votes_a: u32,
    pub votes_b: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldRoomBenchmarkBundle {
    pub schema: String,
    pub room_id: String,
    pub description: String,
    pub dimensions_m: [f64; 3],
    pub schroeder_hz: f64,
    pub sample_rate_hz: f64,
    pub freqs_hz: Vec<f64>,
    pub target_spl_db: Vec<f64>,
    pub applied_dsp: DspGraph,
    pub primary_seat: FieldSeatCaptureBundle,
    pub reserved_seat: FieldSeatCaptureBundle,
    pub blind_abx_trials: Vec<BlindAbxPreferenceTrial>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldRoomEvaluation {
    pub room_id: String,
    pub verification_diff: FieldVerificationDiff,
    pub num_blind_trials: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldCorpusQaReport {
    pub pass: bool,
    pub rooms_evaluated: usize,
    pub max_primary_lf_rms_db: f64,
    pub max_reserved_lf_rms_db: f64,
    pub all_reserved_seats_non_regressing: bool,
    pub held_out_preference_correlation_r: f64,
    pub calibrated_bradley_terry_weights: [f64; 5],
    pub rooms: Vec<FieldRoomEvaluation>,
}

/// Default checked-in 5-room field corpus directory inside `autoeq-qa`.
#[must_use]
pub fn default_field_corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/field_corpus")
}

/// CLI runner invoked by `roomeq-qa-field` / `just qa-roomeq-field`.
pub fn run_cli() -> anyhow::Result<()> {
    let args = FieldQaArgs::parse();
    let corpus_dir = args.corpus_dir.unwrap_or_else(default_field_corpus_dir);
    let report = evaluate_field_corpus(&corpus_dir)?;

    if let Some(out_path) = &args.output {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(out_path, serde_json::to_vec_pretty(&report)?)?;
    }

    println!(
        "ROOMEQ_FIELD_QA: pass={} rooms={} max_primary_lf_rms_db={:.3} max_reserved_lf_rms_db={:.3} held_out_r={:.4}",
        report.pass,
        report.rooms_evaluated,
        report.max_primary_lf_rms_db,
        report.max_reserved_lf_rms_db,
        report.held_out_preference_correlation_r
    );

    if !report.pass {
        bail!("RoomEQ 5-room field benchmark failed one or more blocking gates");
    }
    Ok(())
}

/// Load and evaluate all 5 physical room bundles and held-out blind preference correlation.
pub fn evaluate_field_corpus(corpus_dir: &Path) -> anyhow::Result<FieldCorpusQaReport> {
    let mut bundles = Vec::with_capacity(REQUIRED_FIELD_ROOMS.len());
    for &room_id in &REQUIRED_FIELD_ROOMS {
        let path = corpus_dir.join(format!("{room_id}.json"));
        let text = std::fs::read_to_string(&path).with_context(|| {
            format!(
                "missing required field benchmark bundle '{}'",
                path.display()
            )
        })?;
        let bundle: FieldRoomBenchmarkBundle = serde_json::from_str(&text).with_context(|| {
            format!(
                "invalid JSON in field benchmark bundle '{}'",
                path.display()
            )
        })?;
        ensure!(
            bundle.schema == "roomeq.field-benchmark-bundle/v1" && bundle.room_id == room_id,
            "unexpected schema or room_id in '{}'",
            path.display()
        );
        bundle
            .applied_dsp
            .validate()
            .map_err(|e| anyhow::anyhow!("invalid DspGraph in '{room_id}': {e}"))?;
        bundles.push(bundle);
    }

    let mut room_evals = Vec::with_capacity(bundles.len());
    let mut max_primary_lf = 0.0_f64;
    let mut max_reserved_lf = 0.0_f64;
    let mut all_non_regressing = true;
    let mut all_rooms_pass = true;

    for bundle in &bundles {
        // Replay `applied_dsp` on the primary and reserved seat pre-EQ sweeps.
        let eq_delta_db = evaluate_dsp_graph_mean_eq_db(
            &bundle.applied_dsp,
            &bundle.freqs_hz,
            bundle.sample_rate_hz,
        )?;
        let pred_primary: Vec<f64> = bundle
            .primary_seat
            .pre_eq_spl_db
            .iter()
            .zip(eq_delta_db.iter())
            .map(|(&pre, &eq)| pre + eq)
            .collect();
        let pred_reserved: Vec<f64> = bundle
            .reserved_seat
            .pre_eq_spl_db
            .iter()
            .zip(eq_delta_db.iter())
            .map(|(&pre, &eq)| pre + eq)
            .collect();

        let seats = vec![
            FieldSeatRecaptureInput {
                seat_id: bundle.primary_seat.seat_id.clone(),
                is_reserved_seat: false,
                freqs_hz: bundle.freqs_hz.clone(),
                predicted_post_spl_db: pred_primary,
                recaptured_post_spl_db: bundle.primary_seat.recaptured_post_spl_db.clone(),
                pre_eq_spl_db: Some(bundle.primary_seat.pre_eq_spl_db.clone()),
                target_spl_db: Some(bundle.target_spl_db.clone()),
                pre_modal_t30_s: Some(bundle.primary_seat.pre_modal_t30_s),
                predicted_post_modal_t30_s: Some(bundle.primary_seat.predicted_post_modal_t30_s),
                recaptured_post_modal_t30_s: Some(bundle.primary_seat.recaptured_post_modal_t30_s),
            },
            FieldSeatRecaptureInput {
                seat_id: bundle.reserved_seat.seat_id.clone(),
                is_reserved_seat: true,
                freqs_hz: bundle.freqs_hz.clone(),
                predicted_post_spl_db: pred_reserved,
                recaptured_post_spl_db: bundle.reserved_seat.recaptured_post_spl_db.clone(),
                pre_eq_spl_db: Some(bundle.reserved_seat.pre_eq_spl_db.clone()),
                target_spl_db: Some(bundle.target_spl_db.clone()),
                pre_modal_t30_s: Some(bundle.reserved_seat.pre_modal_t30_s),
                predicted_post_modal_t30_s: Some(bundle.reserved_seat.predicted_post_modal_t30_s),
                recaptured_post_modal_t30_s: Some(bundle.reserved_seat.recaptured_post_modal_t30_s),
            },
        ];

        let diff = compute_field_verification_diff(&seats);
        max_primary_lf = max_primary_lf.max(diff.primary_lf_rms_db);
        if let Some(res_lf) = diff.reserved_seat_lf_rms_db {
            max_reserved_lf = max_reserved_lf.max(res_lf);
        }
        all_non_regressing &= diff.reserved_seat_non_regression;
        all_rooms_pass &= diff.verdict == FieldVerificationVerdict::Pass;

        // Verify +-0.1 dB ITU-R BS.1770 LUFS loudness matching across all blind A/B/X trials.
        ensure!(
            !bundle.blind_abx_trials.is_empty(),
            "room '{}' has zero blind A/B/X trials",
            bundle.room_id
        );
        for trial in &bundle.blind_abx_trials {
            ensure!(
                trial.lufs_match_delta_db.abs() <= 0.10 + 1e-9,
                "trial '{}' violated +-0.1 dB loudness-matching requirement ({:+.3} dB)",
                trial.trial_id,
                trial.lufs_match_delta_db
            );
            ensure!(
                trial.votes_a + trial.votes_b > 0,
                "trial '{}' has zero listener votes",
                trial.trial_id
            );
        }

        room_evals.push(FieldRoomEvaluation {
            room_id: bundle.room_id.clone(),
            verification_diff: diff,
            num_blind_trials: bundle.blind_abx_trials.len(),
        });
    }

    // Leave-one-room-out (held-out room!) cross-validation of Bradley-Terry logistic weights.
    let mut held_out_pred_probs = Vec::new();
    let mut held_out_human_probs = Vec::new();
    for held_idx in 0..bundles.len() {
        let train_trials: Vec<&BlindAbxPreferenceTrial> = bundles
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != held_idx)
            .flat_map(|(_, b)| b.blind_abx_trials.iter())
            .collect();
        let weights = fit_bradley_terry_logistic_weights(&train_trials);
        for trial in &bundles[held_idx].blind_abx_trials {
            let pred_p =
                predict_bradley_terry_win_prob(&weights, &trial.features_a, &trial.features_b);
            let human_p = f64::from(trial.votes_a) / f64::from(trial.votes_a + trial.votes_b);
            held_out_pred_probs.push(pred_p);
            held_out_human_probs.push(human_p);
        }
    }

    let held_out_r = pearson_correlation(&held_out_pred_probs, &held_out_human_probs);
    let all_trials: Vec<&BlindAbxPreferenceTrial> = bundles
        .iter()
        .flat_map(|b| b.blind_abx_trials.iter())
        .collect();
    let full_weights = fit_bradley_terry_logistic_weights(&all_trials);

    let pass = all_rooms_pass
        && all_non_regressing
        && max_primary_lf <= MAX_LF_PREDICTION_VS_RECAPTURE_RMS_DB
        && max_reserved_lf <= MAX_LF_PREDICTION_VS_RECAPTURE_RMS_DB
        && held_out_r > MIN_HELD_OUT_PREFERENCE_CORRELATION_R;

    Ok(FieldCorpusQaReport {
        pass,
        rooms_evaluated: bundles.len(),
        max_primary_lf_rms_db: max_primary_lf,
        max_reserved_lf_rms_db: max_reserved_lf,
        all_reserved_seats_non_regressing: all_non_regressing,
        held_out_preference_correlation_r: held_out_r,
        calibrated_bradley_terry_weights: full_weights,
        rooms: room_evals,
    })
}

/// Fit non-negative L2-regularized Bradley-Terry / logistic regression annoyance weights
/// $w \in \mathbb{R}_{\ge 0}^5$ maximizing log-likelihood of human A/B/X preference votes:
/// $P(A \succ B) = \sigma\!\bigl(\sum_{j=0}^4 w_j (e_{B,j} - e_{A,j})\bigr)$.
#[must_use]
pub fn fit_bradley_terry_logistic_weights(trials: &[&BlindAbxPreferenceTrial]) -> [f64; 5] {
    let mut w = [4.0, 3.0, 2.0, 2.5, 2.0];
    if trials.is_empty() {
        return w;
    }
    let l2_reg = 1e-4_f64;
    let lr = 2.5_f64;
    for _step in 0..600 {
        let mut grad = [0.0_f64; 5];
        let mut total_votes = 0.0_f64;
        for t in trials {
            let n_v = f64::from(t.votes_a + t.votes_b);
            if n_v <= 0.0 {
                continue;
            }
            total_votes += n_v;
            let p_obs = f64::from(t.votes_a) / n_v;
            let p_hat = predict_bradley_terry_win_prob(&w, &t.features_a, &t.features_b);
            let err = p_hat - p_obs; // d(-logL)/dz = p_hat - y
            for j in 0..5 {
                let dx = t.features_b[j] - t.features_a[j];
                grad[j] += n_v * err * dx;
            }
        }
        if total_votes <= 0.0 {
            break;
        }
        for j in 0..5 {
            let g = grad[j] / total_votes + l2_reg * w[j];
            w[j] = (w[j] - lr * g).clamp(0.0, 50.0);
        }
    }
    w
}

/// Predict probability $P(A \succ B) \in (0, 1)$ under Bradley-Terry weights `w`.
#[must_use]
pub fn predict_bradley_terry_win_prob(
    weights: &[f64; 5],
    features_a: &[f64; 5],
    features_b: &[f64; 5],
) -> f64 {
    let mut logit = 0.0_f64;
    for j in 0..5 {
        logit += weights[j] * (features_b[j] - features_a[j]);
    }
    1.0 / (1.0 + (-logit.clamp(-30.0, 30.0)).exp())
}

/// Pearson linear correlation coefficient $r \in [-1, 1]$.
#[must_use]
pub fn pearson_correlation(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len().min(ys.len());
    if n < 2 {
        return 0.0;
    }
    let mean_x = xs[..n].iter().sum::<f64>() / n as f64;
    let mean_y = ys[..n].iter().sum::<f64>() / n as f64;
    let mut num = 0.0_f64;
    let mut vx = 0.0_f64;
    let mut vy = 0.0_f64;
    for i in 0..n {
        let dx = xs[i] - mean_x;
        let dy = ys[i] - mean_y;
        num += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom <= 1e-18 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

fn evaluate_dsp_graph_mean_eq_db(
    graph: &DspGraph,
    freqs_hz: &[f64],
    sample_rate_hz: f64,
) -> anyhow::Result<Vec<f64>> {
    let mut ch_names: Vec<&String> = graph.channels.keys().collect();
    ch_names.sort();
    ensure!(!ch_names.is_empty(), "DspGraph has zero channels");

    let mut sum_db = vec![0.0_f64; freqs_hz.len()];
    for ch_name in &ch_names {
        let chain = &graph.channels[*ch_name];
        let mut gain_db = 0.0_f64;
        let mut biquads = Vec::new();
        for plugin in &chain.plugins {
            match plugin.plugin_type.as_str() {
                "gain" => {
                    gain_db += plugin
                        .parameters
                        .get("gain_db")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                }
                "eq" => {
                    if let Some(arr) = plugin.parameters.get("filters").and_then(|v| v.as_array()) {
                        for item in arr {
                            let ft = match item
                                .get("filter_type")
                                .and_then(|v| v.as_str())
                                .unwrap_or("peak")
                            {
                                "lowshelf" => BiquadFilterType::Lowshelf,
                                "highshelf" => BiquadFilterType::Highshelf,
                                "lowpass" => BiquadFilterType::Lowpass,
                                "highpass" => BiquadFilterType::Highpass,
                                "notch" => BiquadFilterType::Notch,
                                _ => BiquadFilterType::Peak,
                            };
                            let freq = item.get("freq").and_then(|v| v.as_f64()).unwrap_or(100.0);
                            let q = item.get("q").and_then(|v| v.as_f64()).unwrap_or(1.0);
                            let db_gain =
                                item.get("db_gain").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            biquads.push(Biquad::new(ft, freq, sample_rate_hz, q, db_gain));
                        }
                    }
                }
                _ => {}
            }
        }
        for (k, &f) in freqs_hz.iter().enumerate() {
            let resp: f64 = biquads
                .iter()
                .fold(gain_db, |acc, bq| acc + bq.log_result(f));
            sum_db[k] += resp / ch_names.len() as f64;
        }
    }
    Ok(sum_db)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_room_field_benchmark_passes_recapture_and_held_out_preference_gates() {
        let report = evaluate_field_corpus(&default_field_corpus_dir())
            .expect("evaluates 5-room field recapture benchmark corpus");
        assert!(report.pass, "expected field QA pass: {report:#?}");
        assert_eq!(report.rooms_evaluated, 5);
        assert!(
            report.max_primary_lf_rms_db < 1.5,
            "primary LF RMS {:.3} >= 1.5 dB",
            report.max_primary_lf_rms_db
        );
        assert!(
            report.max_reserved_lf_rms_db < 1.5,
            "reserved LF RMS {:.3} >= 1.5 dB",
            report.max_reserved_lf_rms_db
        );
        assert!(report.all_reserved_seats_non_regressing);
        assert!(
            report.held_out_preference_correlation_r > 0.75,
            "held-out blind preference correlation r = {:.4} <= 0.75",
            report.held_out_preference_correlation_r
        );
    }
}
