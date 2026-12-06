
use super::helpers::display_cell;
use super::types::CaptureQualityBand;
use super::types::CaptureQualityFinding;
use super::types::CaptureQualitySource;
use super::types::CaptureQualityThreshold;
use super::types::CaptureStimulusMetadata;

pub(super) fn source_row(
    source: &CaptureQualitySource,
    finding: Option<&CaptureQualityFinding>,
) -> Vec<String> {
    let mut row = vec![
        source.source_id.clone(),
        display_cell(source.channel.as_deref()),
        display_cell(source.mic.as_deref()),
        display_cell(source.position.as_deref()),
        display_cell(source.take.map(|take| take.to_string()).as_deref()),
        display_cell(source.stimulus.as_ref().map(format_stimulus).as_deref()),
    ];
    if let Some(finding) = finding {
        row.extend([
            display_cell(finding.policy.as_deref()),
            finding.metric.label().into(),
            finding.status.label().into(),
            display_cell(
                finding
                    .value
                    .map(|value| format!("{value} {}", finding.unit))
                    .as_deref(),
            ),
            display_cell(finding.band.map(format_band).as_deref()),
            display_cell(finding.method.as_deref()),
            display_cell(finding.threshold.as_ref().map(format_threshold).as_deref()),
            format_evidence(finding),
        ]);
    } else {
        row.extend(["—", "—", "No findings", "—", "—", "—", "—", "—"].map(String::from));
    }
    row
}

pub(super) fn format_stimulus(stimulus: &CaptureStimulusMetadata) -> String {
    let mut parts = vec![stimulus.signal_type.clone()];
    if let Some(sample_rate_hz) = stimulus.sample_rate_hz {
        parts.push(format!("{sample_rate_hz} Hz"));
    }
    if let Some(duration_secs) = stimulus.duration_secs {
        parts.push(format!("{duration_secs:.3} s"));
    }
    if let Some(band) = stimulus.band {
        parts.push(format_band(band));
    }
    if let Some(level_dbfs) = stimulus.level_dbfs {
        parts.push(format!("{level_dbfs:.2} dBFS"));
    }
    parts.join(" · ")
}

pub(super) fn format_band(band: CaptureQualityBand) -> String {
    format!("{}–{} Hz", band.low_hz, band.high_hz)
}

pub(super) fn format_threshold(threshold: &CaptureQualityThreshold) -> String {
    format!(
        "{} {} {}",
        threshold.comparison.symbol(),
        threshold.value,
        threshold.unit
    )
}

pub(super) fn format_evidence(finding: &CaptureQualityFinding) -> String {
    let mut parts = Vec::new();
    if let Some(reason) = &finding.unknown_reason {
        parts.push(format!("Unknown reason: {reason}"));
    }
    if let Some(recommendation) = &finding.recommendation {
        parts.push(format!("Recommendation: {recommendation}"));
    }
    if parts.is_empty() {
        "—".to_string()
    } else {
        parts.join("; ")
    }
}
