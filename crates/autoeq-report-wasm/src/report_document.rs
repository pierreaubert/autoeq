//! Shared assembled report content and the projection to the browser format.


use crate::capture_quality::{
    CaptureQualityReport, CaptureQualityReportError, capture_quality_section,
};
use serde_json::Value;

#[path = "report_document/consts.rs"]
mod consts;
#[path = "report_document/decode.rs"]
mod decode;
#[path = "report_document/diagnostic.rs"]
mod diagnostic;
#[path = "report_document/diagnostic_section.rs"]
mod diagnostic_section;
#[path = "report_document/epa_delta.rs"]
mod epa_delta;
#[path = "report_document/filter_section.rs"]
mod filter_section;
#[path = "report_document/metric_cell.rs"]
mod metric_cell;
#[path = "report_document/metric_tone.rs"]
mod metric_tone;
#[path = "report_document/helpers.rs"]
mod helpers;
#[path = "report_document/playback.rs"]
mod playback;
#[path = "report_document/project.rs"]
mod project;
#[path = "report_document/render.rs"]
mod render;
#[path = "report_document/resonance_evidence.rs"]
mod resonance_evidence;
#[path = "report_document/table_group_section.rs"]
mod table_group_section;
#[path = "report_document/table_section.rs"]
mod table_section;
#[path = "report_document/table_style.rs"]
mod table_style;
#[path = "report_document/text_format.rs"]
mod text_format;
#[path = "report_document/text_section.rs"]
mod text_section;
#[path = "report_document/types.rs"]
mod types;
#[path = "report_document/write.rs"]
mod write;

pub use consts::*;
pub(crate) use diagnostic::*;
pub use diagnostic_section::*;
pub use epa_delta::*;
pub use filter_section::*;
pub use metric_cell::*;
pub use metric_tone::*;
pub use helpers::*;
pub(crate) use playback::*;
pub(crate) use project::*;
pub(crate) use render::*;
pub use resonance_evidence::*;
pub use table_group_section::*;
pub use table_section::*;
pub(crate) use table_style::*;
pub(crate) use text_format::*;
pub use text_section::*;
pub use types::*;

use decode::decode_diagnostics;
use decode::decode_filter_section;
use decode::decode_notices;
use decode::decode_table_group;
use decode::decode_table_section;
use decode::decode_text_section;
use playback::playback_browser_section;

/// An assembled report with sections in dashboard order.
#[derive(Debug, Clone)]
pub struct ReportDocument {
    header: Value,
    /// Ordered sections, including dashboard and channel placement.
    pub sections: Vec<ReportSection>,
    /// Reasons that report preparation could not supply particular evidence.
    pub preparation_status: Value,
}

impl ReportDocument {
    pub(crate) fn from_assembled(
        mut header: Value,
        preparation_status: Value,
    ) -> Result<Self, String> {
        let Value::Array(sections) = header["sections"].take() else {
            return Err("assembled report requires an array of sections".into());
        };
        let sections = sections
            .into_iter()
            .map(|section| match section["kind"].as_str() {
                Some("table") => decode_table_section(section).map(ReportSection::Table),
                Some("crossover_tables") => decode_table_group(section).map(ReportSection::Tables),
                Some("text") => decode_text_section(section).map(ReportSection::Text),
                Some("diagnostics") => decode_diagnostics(section).map(ReportSection::Diagnostics),
                Some("eq_filters") => decode_filter_section(section).map(ReportSection::Filters),
                Some("playback_notices") => {
                    decode_notices(section).map(ReportSection::PlaybackNotices)
                }
                _ => Ok(ReportSection::Legacy(section)),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            header,
            sections,
            preparation_status,
        })
    }

    /// Returns the report title.
    pub fn title(&self) -> &str {
        self.header["title"].as_str().unwrap_or("Room EQ")
    }

    /// Adds validated capture evidence in the DSP dashboard.
    ///
    /// # Errors
    /// Returns an error if the evidence uses an unsupported schema or is invalid.
    pub fn add_capture_quality(
        &mut self,
        report: &CaptureQualityReport,
    ) -> Result<(), CaptureQualityReportError> {
        if let Some(section) = capture_quality_section(report)? {
            self.sections.push(ReportSection::CaptureQuality(section));
        }
        Ok(())
    }

    /// Projects the document to the existing standalone report payload.
    pub fn browser_payload(&self) -> Value {
        let mut output = self.header.clone();
        output["sections"] = Value::Array(
            self.sections
                .iter()
                .map(|section| match section {
                    ReportSection::Table(section) => section.browser_section(),
                    ReportSection::Tables(section) => section.browser_section(),
                    ReportSection::Text(section) => section.browser_section(),
                    ReportSection::Diagnostics(section) => section.browser_section(),
                    ReportSection::Filters(section) => section.browser_section(),
                    ReportSection::PlaybackNotices(notices) => playback_browser_section(notices),
                    ReportSection::CaptureQuality(section) => section.browser_section(),
                    ReportSection::Legacy(value) => value.clone(),
                })
                .collect(),
        );
        output
    }
}
