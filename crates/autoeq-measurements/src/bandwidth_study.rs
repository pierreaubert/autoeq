//! Input bundle for the upper-correction-frequency (bandwidth) study.
//!
//! One bundle carries everything a bandwidth policy may look at for one
//! speaker in one room: the in-room response, optionally a gated
//! direct-sound curve with its capture facts and an anechoic reference,
//! all aligned to one frequency grid with capture provenance attached.
//! The usable lower frequency of the direct-sound window is derived
//! from the recorded gate, never assumed. Speakers and rooms held out
//! from policy selection are marked so evaluation cannot silently train
//! on them.

use crate::Curve;
use crate::error::{AutoeqError, Result};
use crate::read::interpolate_log_space;
use autoeq_core::direct_sound::DirectSoundCaptureFacts;
use serde::{Deserialize, Serialize};

/// Cycles of the lowest frequency that must fit inside the gate for the
/// direct-sound estimate to count as supported there.
pub const DIRECT_SOUND_CYCLES_REQUIRED: f64 = 2.0;

/// Aligned inputs for one speaker/room cell of the bandwidth study.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandwidthStudyInput {
    pub speaker_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room_id: Option<String>,
    /// Capture provenance references (fixture, capture, or analysis IDs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub provenance: Vec<String>,
    /// Measured in-room response on the bundle grid.
    pub in_room: Curve,
    /// Gated direct-sound response on the bundle grid, when measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direct_sound: Option<Curve>,
    /// Capture facts behind `direct_sound` (gate, paths, angular coverage).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direct_facts: Option<DirectSoundCaptureFacts>,
    /// Anechoic reference (e.g. on-axis) on the bundle grid, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anechoic: Option<Curve>,
    /// True when this speaker and room were excluded from policy
    /// selection and may only be used for evaluation.
    pub held_out: bool,
}

fn invalid(message: impl Into<String>) -> AutoeqError {
    AutoeqError::InvalidMeasurement {
        message: message.into(),
    }
}

impl BandwidthStudyInput {
    /// Align every present curve to the in-room grid by log-frequency
    /// interpolation. Curves already on the grid pass through unchanged.
    pub fn aligned(mut self) -> Self {
        let grid = self.in_room.freq.clone();
        for curve in [&mut self.direct_sound, &mut self.anechoic]
            .into_iter()
            .flatten()
        {
            if curve.freq != grid {
                *curve = interpolate_log_space(&grid, curve);
            }
        }
        self
    }

    /// Validate identities, grids, and the direct-sound facts pairing.
    ///
    /// # Errors
    /// Empty speaker identity, curves off the bundle grid, non-finite
    /// samples, direct-sound facts without a direct curve, or a gate
    /// that does not fit its reflection-free interval.
    pub fn validate(&self) -> Result<()> {
        if self.speaker_id.trim().is_empty() {
            return Err(invalid("bandwidth study input needs a speaker identity"));
        }
        let grid = &self.in_room.freq;
        if grid.len() < 2 || grid.iter().any(|f| !f.is_finite() || *f <= 0.0) {
            return Err(invalid("bandwidth study grid must be finite and positive"));
        }
        for (name, curve) in [
            ("direct_sound", self.direct_sound.as_ref()),
            ("anechoic", self.anechoic.as_ref()),
        ]
        .into_iter()
        .filter_map(|(name, curve)| curve.map(|c| (name, c)))
        {
            if curve.freq != *grid {
                return Err(invalid(format!(
                    "{name} curve is not aligned to the bundle grid"
                )));
            }
        }
        for curve in [&self.in_room]
            .into_iter()
            .chain(self.direct_sound.iter())
            .chain(self.anechoic.iter())
        {
            if curve.spl.iter().any(|v| !v.is_finite()) {
                return Err(invalid("bandwidth study curve carries non-finite SPL"));
            }
        }
        if self.direct_facts.is_some() && self.direct_sound.is_none() {
            return Err(invalid(
                "direct-sound capture facts without a direct-sound curve",
            ));
        }
        if let Some(facts) = &self.direct_facts
            && facts.gate_fits_interval() == Some(false)
        {
            return Err(invalid(
                "direct-sound gate exceeds its reflection-free interval",
            ));
        }
        Ok(())
    }

    /// Frequency band supported by every input the bundle carries.
    ///
    /// The lower edge is the grid edge raised to the direct-sound
    /// window's usable lower bound when direct evidence is present;
    /// the upper edge is the grid edge lowered to the capture Nyquist
    /// when a sample rate is recorded. `None` when nothing remains.
    pub fn valid_band_hz(&self) -> Option<[f64; 2]> {
        let grid = &self.in_room.freq;
        let mut lo = *grid.first()?;
        let mut hi = *grid.last()?;
        if self.direct_sound.is_some()
            && let Some(facts) = &self.direct_facts
            && let Some(lower) = facts.valid_lower_bound_hz(DIRECT_SOUND_CYCLES_REQUIRED)
        {
            lo = lo.max(lower);
        }
        if let Some(rate) = self
            .direct_facts
            .as_ref()
            .and_then(|facts| facts.sample_rate_hz)
        {
            hi = hi.min(rate / 2.0);
        }
        (lo < hi).then_some([lo, hi])
    }

    /// Whether direct-sound evidence exists at `freq_hz` under the
    /// recorded gate. Unknown gate facts never read as support.
    pub fn direct_sound_supported_at(&self, freq_hz: f64) -> bool {
        if self.direct_sound.is_none() {
            return false;
        }
        match self
            .direct_facts
            .as_ref()
            .and_then(|facts| facts.valid_lower_bound_hz(DIRECT_SOUND_CYCLES_REQUIRED))
        {
            Some(lower) => freq_hz >= lower,
            None => false,
        }
    }
}

/// Candidate upper-correction-frequency policies for the study harness.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BandwidthPolicy {
    /// Correct from in-room data up to this fixed limit.
    FixedLimit(f64),
    /// Extend only while the cumulative in-room/direct deviation from
    /// the valid-band lower edge stays within this RMS budget.
    DeviationBudget { max_rms_db: f64 },
}

/// One policy scored on one bundle. `risk` is how much in-room-derived
/// EQ would distort the direct reference inside the corrected band;
/// `leftover` is the direct reference's own deviation from flat that a
/// lower limit leaves uncorrected above the limit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandwidthPolicyScore {
    pub speaker_id: String,
    pub held_out: bool,
    pub limit_hz: f64,
    pub risk_rms_db: f64,
    pub leftover_rms_db: f64,
    pub total_rms_db: f64,
}

fn rms(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
}

/// Score one policy on one bundle against its direct/anechoic reference.
///
/// Returns `None` when the bundle has no reference curve or no valid
/// band: missing angular/direct evidence never reads as a score.
pub fn score_bandwidth_policy(
    bundle: &BandwidthStudyInput,
    policy: BandwidthPolicy,
) -> Option<BandwidthPolicyScore> {
    let reference = bundle.direct_sound.as_ref().or(bundle.anechoic.as_ref())?;
    let [lo, hi] = bundle.valid_band_hz()?;
    let freqs = &bundle.in_room.freq;
    let deviation: Vec<f64> = bundle
        .in_room
        .spl
        .iter()
        .zip(reference.spl.iter())
        .map(|(room, direct)| room - direct)
        .collect();
    let limit_hz = match policy {
        BandwidthPolicy::FixedLimit(limit) => limit.clamp(lo, hi),
        BandwidthPolicy::DeviationBudget { max_rms_db } => {
            let mut limit = lo;
            let mut window: Vec<f64> = Vec::new();
            for (i, &freq) in freqs.iter().enumerate() {
                if freq < lo || freq > hi {
                    continue;
                }
                window.push(deviation[i]);
                if rms(&window) > max_rms_db {
                    break;
                }
                limit = freq;
            }
            limit
        }
    };
    let reference_mean = {
        let band: Vec<f64> = freqs
            .iter()
            .zip(reference.spl.iter())
            .filter(|(f, _)| **f >= lo && **f <= hi)
            .map(|(_, spl)| *spl)
            .collect();
        band.iter().sum::<f64>() / band.len().max(1) as f64
    };
    // Both components are RMS over the full valid band (zero outside
    // their region) so totals stay comparable across limits; scoring
    // the leftover over only the shrinking remainder would penalize
    // every extension of the limit by construction.
    let risk: Vec<f64> = freqs
        .iter()
        .enumerate()
        .filter(|(_, f)| **f >= lo && **f <= hi)
        .map(|(i, f)| if *f <= limit_hz { deviation[i] } else { 0.0 })
        .collect();
    let leftover: Vec<f64> = freqs
        .iter()
        .enumerate()
        .filter(|(_, f)| **f >= lo && **f <= hi)
        .map(|(i, f)| {
            if *f > limit_hz {
                reference.spl[i] - reference_mean
            } else {
                0.0
            }
        })
        .collect();
    let risk_rms_db = rms(&risk);
    let leftover_rms_db = rms(&leftover);
    Some(BandwidthPolicyScore {
        speaker_id: bundle.speaker_id.clone(),
        held_out: bundle.held_out,
        limit_hz,
        risk_rms_db,
        leftover_rms_db,
        total_rms_db: (risk_rms_db.powi(2) + leftover_rms_db.powi(2)).sqrt(),
    })
}

/// Mean held-out and selection totals per policy, best held-out first.
/// Policies are ranked only on held-out bundles; selection-set means
/// are reported alongside so an overfit policy is visible as such.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandwidthPolicyRanking {
    pub policy_index: usize,
    pub held_out_mean_total_db: Option<f64>,
    pub selection_mean_total_db: Option<f64>,
    pub scores: Vec<BandwidthPolicyScore>,
}

pub fn rank_bandwidth_policies(
    bundles: &[BandwidthStudyInput],
    policies: &[BandwidthPolicy],
) -> Vec<BandwidthPolicyRanking> {
    let mut rankings: Vec<_> = policies
        .iter()
        .enumerate()
        .map(|(policy_index, policy)| {
            let scores: Vec<_> = bundles
                .iter()
                .filter_map(|bundle| score_bandwidth_policy(bundle, *policy))
                .collect();
            let mean = |held_out: bool| {
                let selected: Vec<f64> = scores
                    .iter()
                    .filter(|score| score.held_out == held_out)
                    .map(|score| score.total_rms_db)
                    .collect();
                (!selected.is_empty()).then(|| selected.iter().sum::<f64>() / selected.len() as f64)
            };
            BandwidthPolicyRanking {
                policy_index,
                held_out_mean_total_db: mean(true),
                selection_mean_total_db: mean(false),
                scores,
            }
        })
        .collect();
    rankings.sort_by(|a, b| {
        a.held_out_mean_total_db
            .unwrap_or(f64::INFINITY)
            .total_cmp(&b.held_out_mean_total_db.unwrap_or(f64::INFINITY))
    });
    rankings
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    fn curve(freqs: &[f64], offset: f64) -> Curve {
        Curve {
            freq: Array1::from_vec(freqs.to_vec()),
            spl: Array1::from_elem(freqs.len(), 80.0 + offset),
            ..Default::default()
        }
    }

    fn bundle() -> BandwidthStudyInput {
        let freqs = vec![20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 5000.0, 20000.0];
        let facts = DirectSoundCaptureFacts {
            gate_s: Some(0.005),
            sample_rate_hz: Some(48_000.0),
            ..Default::default()
        };
        BandwidthStudyInput {
            speaker_id: "speaker-a".into(),
            room_id: Some("room-1".into()),
            provenance: vec!["capture-1".into()],
            in_room: curve(&freqs, 0.0),
            direct_sound: Some(curve(&freqs, -1.0)),
            direct_facts: Some(facts),
            anechoic: Some(curve(&freqs, 1.0)),
            held_out: true,
        }
    }

    fn study_bundle(id: &str, held_out: bool, wobble_phase: f64) -> BandwidthStudyInput {
        let freqs: Vec<f64> = (0..128)
            .map(|i| 20.0 * (1000.0f64).powf(i as f64 / 127.0))
            .collect();
        let direct: Vec<f64> = freqs
            .iter()
            .map(|f| {
                let bump = (f / 3000.0).log2();
                let dip = (f / 500.0).log2();
                80.0 + 4.0 * (-bump * bump / (2.0 * 0.5 * 0.5)).exp()
                    - 3.0 * (-dip * dip / (2.0 * 0.4 * 0.4)).exp()
            })
            .collect();
        let in_room: Vec<f64> = freqs
            .iter()
            .zip(&direct)
            .map(|(f, direct)| {
                // Room deviation is negligible below ~300 Hz and grows
                // into several-dB wobble above it.
                let growth = (f / 300.0).log2().max(0.0);
                direct + growth * 1.8 * (f.ln() * 2.0 + wobble_phase).sin()
            })
            .collect();
        let make = |spl: Vec<f64>| Curve {
            freq: Array1::from_vec(freqs.clone()),
            spl: Array1::from_vec(spl),
            ..Default::default()
        };
        BandwidthStudyInput {
            speaker_id: id.into(),
            room_id: Some("room".into()),
            provenance: vec!["synthetic".into()],
            in_room: make(in_room),
            direct_sound: Some(make(direct)),
            direct_facts: None,
            anechoic: None,
            held_out,
        }
    }

    #[test]
    fn deviation_budget_policy_wins_on_held_out_speakers() {
        let bundles = vec![
            study_bundle("selection-a", false, 0.0),
            study_bundle("held-out-b", true, 1.7),
            study_bundle("held-out-c", true, 3.9),
        ];
        let policies = [
            BandwidthPolicy::FixedLimit(20_000.0),
            BandwidthPolicy::FixedLimit(100.0),
            BandwidthPolicy::DeviationBudget { max_rms_db: 0.5 },
        ];
        let rankings = rank_bandwidth_policies(&bundles, &policies);
        assert_eq!(rankings[0].policy_index, 2, "{rankings:?}");
        let adaptive = &rankings[0];
        for score in &adaptive.scores {
            assert!(
                (150.0..1_500.0).contains(&score.limit_hz),
                "adaptive limit {} Hz for {}",
                score.limit_hz,
                score.speaker_id
            );
            assert!(score.risk_rms_db <= 0.5 + 1e-9);
        }
        // Missing direct evidence never reads as a score.
        let mut blind = study_bundle("blind", true, 0.0);
        blind.direct_sound = None;
        assert!(score_bandwidth_policy(&blind, policies[2]).is_none());
    }

    #[test]
    fn valid_band_respects_the_direct_sound_gate() {
        let input = bundle();
        input.validate().unwrap();
        // 5 ms gate, 2 cycles: usable from 400 Hz.
        assert_eq!(input.valid_band_hz(), Some([400.0, 20_000.0]));
        assert!(!input.direct_sound_supported_at(200.0));
        assert!(input.direct_sound_supported_at(500.0));
    }

    #[test]
    fn alignment_resamples_off_grid_curves_and_validation_catches_drift() {
        let mut input = bundle();
        input.anechoic = Some(curve(&[25.0, 90.0, 400.0, 3000.0, 18000.0], 1.0));
        assert!(input.validate().is_err());
        let aligned = input.aligned();
        aligned.validate().unwrap();
        assert_eq!(aligned.anechoic.unwrap().freq, aligned.in_room.freq);
    }

    #[test]
    fn unknown_gate_never_reads_as_direct_support() {
        let mut input = bundle();
        input.direct_facts = None;
        assert!(!input.direct_sound_supported_at(1000.0));
        assert_eq!(input.valid_band_hz(), Some([20.0, 20_000.0]));
        let mut facts_without_curve = bundle();
        facts_without_curve.direct_sound = None;
        assert!(facts_without_curve.validate().is_err());
    }
}
