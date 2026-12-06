
use super::helpers::is_chart;
use super::types::Content;
use super::types::DisplaySection;
use autoeq_report_wasm::{
    field_verification::FieldRetakeRequest,
    report_document::{DiagnosticBlock, ReportDocument, ReportSection},
};
use std::sync::Arc;

/// Report data prepared for a native window without touching GPUI state.
pub struct NativeReport {
    pub(super) document: Arc<ReportDocument>,
    pub(super) sections: Vec<DisplaySection>,
    pub(super) dashboards: Vec<String>,
    pub(super) retake_requests: Vec<FieldRetakeRequest>,
}

impl NativeReport {
    /// Attach validated protected-seat retake actions to this report.
    #[must_use]
    pub fn with_retake_requests(mut self, requests: Vec<FieldRetakeRequest>) -> Self {
        self.retake_requests = requests;
        self
    }
    /// Prepares the document's charts and dashboard navigation.
    pub fn new(document: Arc<ReportDocument>) -> Self {
        let mut dashboards = Vec::<String>::new();
        let mut sections = Vec::new();
        for (index, section) in document.sections.iter().enumerate() {
            let (bucket, heading, channel, content) = match section {
                ReportSection::Table(table) => {
                    (table.bucket(), table.subhead(), table.tab(), Content::Table)
                }
                ReportSection::Tables(group) => {
                    (group.bucket(), group.subhead(), group.tab(), Content::Table)
                }
                ReportSection::Text(text) => {
                    (text.bucket(), text.subhead(), text.tab(), Content::Text)
                }
                ReportSection::Diagnostics(section) => {
                    let charts = section
                        .blocks
                        .iter()
                        .map(|block| match block {
                            DiagnosticBlock::Chart(value)
                            | DiagnosticBlock::AcceptanceChart(value)
                            | DiagnosticBlock::CaptureChart(value)
                            | DiagnosticBlock::CaptureArrival {
                                chart: Some(value), ..
                            } => {
                                let kind = value["kind"].as_str();
                                if !is_chart(kind) {
                                    return Err(());
                                }
                                serde_json::from_value(value.clone())
                                    .map(|chart| Some(Arc::new(chart)))
                                    .map_err(|_| ())
                            }
                            _ => Ok(None),
                        })
                        .collect::<Result<Vec<_>, _>>();
                    (
                        section.bucket(),
                        section.subhead(),
                        section.tab(),
                        charts.map(Content::Diagnostics).unwrap_or(Content::Browser),
                    )
                }
                ReportSection::Filters(section) => (
                    section.bucket(),
                    section.subhead(),
                    section.tab(),
                    Content::Filters,
                ),
                ReportSection::PlaybackNotices(_) => (None, None, None, Content::Notices),
                ReportSection::CaptureQuality(_) => (
                    Some("DSP analysis"),
                    Some("Capture quality"),
                    None,
                    Content::Table,
                ),
                ReportSection::Legacy(value) => {
                    let content = if is_chart(value["kind"].as_str()) {
                        serde_json::from_value(value.clone())
                            .map(|section| Content::Chart(Arc::new(section)))
                            .unwrap_or(Content::Browser)
                    } else {
                        Content::Browser
                    };
                    (
                        value["bucket"].as_str(),
                        value["subhead"].as_str(),
                        value["tab"].as_str(),
                        content,
                    )
                }
            };
            let bucket = bucket.unwrap_or("Report status");
            let dashboard = dashboards
                .iter()
                .position(|name| name == bucket)
                .unwrap_or_else(|| {
                    dashboards.push(bucket.into());
                    dashboards.len() - 1
                });
            sections.push(DisplaySection {
                index,
                dashboard,
                heading: heading.map(str::to_owned),
                channel: channel.map(str::to_owned),
                content,
            });
        }
        Self {
            document,
            sections,
            dashboards,
            retake_requests: Vec::new(),
        }
    }

    /// Prepares a native report when every section can be displayed.
    ///
    /// Legacy HTML takes the browser route before chart data is decoded.
    pub fn try_complete(document: Arc<ReportDocument>) -> Option<Self> {
        if document.sections.iter().any(|section| {
            matches!(section, ReportSection::Legacy(value) if !is_chart(value["kind"].as_str()))
        }) {
            return None;
        }
        let report = Self::new(document);
        report.is_complete().then_some(report)
    }

    /// Returns whether all report sections have native renderers.
    pub fn is_complete(&self) -> bool {
        !self.sections.is_empty()
            && self
                .sections
                .iter()
                .all(|section| !matches!(section.content, Content::Browser))
    }

    /// Returns the source document for standalone export.
    pub fn document(&self) -> &Arc<ReportDocument> {
        &self.document
    }
}
