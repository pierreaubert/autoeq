use roomeq_model::quality::electrical_headroom::SampledElectricalOutputPeak;

pub(super) type ElectricalAssessment = Result<Vec<SampledElectricalOutputPeak>, String>;

/// All metrics for one optimization run, used for multi-dimensional QA.
#[derive(Debug, Clone)]
pub(super) struct MetricScorecard {
    /// Flat loss (combined_post_score) — the original single metric.
    pub(super) flat_loss: f64,
    /// Maximum positive deviation (peak) across channels in passband (dB).
    pub(super) peak_residual_db: f64,
    /// Required attenuation for the sampled delivered electrical output peak.
    /// Infinity means replay failed; it must never fall back to section gain.
    pub(super) max_boost_db: f64,
    pub(super) max_section_gain_db: f64,
    pub(super) electrical: Option<ElectricalAssessment>,
    pub(super) replay_bundle: Option<std::path::PathBuf>,
    /// Runtime safety replaced some or all of the requested correction.
    pub(super) correction_reverted: bool,
    /// Average EPA preference score across channels (higher = better).
    pub(super) epa_preference: Option<f64>,
    /// Average Zwicker sharpness across channels (acum).
    pub(super) epa_sharpness: Option<f64>,
    /// Average roughness across channels.
    pub(super) epa_roughness: Option<f64>,
    /// Maximum group-delay standard deviation across channels (ms).
    pub(super) group_delay_std_ms: Option<f64>,
}

impl std::fmt::Display for MetricScorecard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "flat={:.4} peak={:.2}dB sampled_electrical={:.2}dB",
            self.flat_loss, self.peak_residual_db, self.max_boost_db
        )?;
        write!(f, " section={:.2}dB", self.max_section_gain_db)?;
        if let Some(Err(error)) = &self.electrical {
            write!(f, " electrical_unassessed={error}")?;
        }
        if let Some(v) = self.epa_preference {
            write!(f, " epa={:.2}", v)?;
        }
        if let Some(v) = self.epa_sharpness {
            write!(f, " sharp={:.2}", v)?;
        }
        if let Some(v) = self.epa_roughness {
            write!(f, " rough={:.2}", v)?;
        }
        if let Some(v) = self.group_delay_std_ms {
            write!(f, " gd={:.1}ms", v)?;
        }
        if self.correction_reverted {
            write!(f, " REVERTED")?;
        }
        Ok(())
    }
}

pub(super) struct TestResult {
    pub(super) label: String,
    pub(super) pre_score: f64,
    pub(super) scorecard: MetricScorecard,
    pub(super) pass: bool,
    pub(super) reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum QaOutcome {
    Passed,
    Reverted,
    Failed,
}

impl TestResult {
    pub(super) fn outcome(&self) -> QaOutcome {
        if self.scorecard.correction_reverted || self.reason.to_ascii_lowercase().contains("revert")
        {
            QaOutcome::Reverted
        } else if self.pass {
            QaOutcome::Passed
        } else {
            QaOutcome::Failed
        }
    }
}
