
use super::consts::CAPTURE_QUALITY_BUCKET;
use super::consts::CAPTURE_QUALITY_SUBHEAD;
use super::helpers::escape_html_into;
use super::helpers::push_cell;
use crate::report_table::ReportTable;

/// Capture findings and the source identifiers for browser actions.
#[derive(Debug, Clone)]
pub struct CaptureQualitySection {
    /// Findings in source order.
    pub table: ReportTable,
    pub(super) action_sources: Vec<Option<String>>,
}

impl CaptureQualitySection {
    pub(crate) fn browser_section(&self) -> serde_json::Value {
        serde_json::json!({
            "kind": "html",
            "html": self.html(),
            "tab": null,
            "bucket": CAPTURE_QUALITY_BUCKET,
            "subhead": CAPTURE_QUALITY_SUBHEAD,
        })
    }

    pub(super) fn html(&self) -> String {
        let mut html = String::from("<section class=\"capture-quality\"><h2>");
        escape_html_into(&mut html, &self.table.title);
        html.push_str("</h2><table><thead><tr>");
        for column in &self.table.columns {
            html.push_str("<th>");
            escape_html_into(&mut html, column);
            html.push_str("</th>");
        }
        html.push_str("<th>Actions</th></tr></thead><tbody>");
        for (row, source) in self.table.rows.iter().zip(&self.action_sources) {
            html.push_str("<tr>");
            for cell in row {
                push_cell(&mut html, cell);
            }
            html.push_str("<td>");
            if let Some(source) = source {
                html.push_str(
                    "<div class=\"capture-quality-actions\" hidden data-capture-source-id=\"",
                );
                escape_html_into(&mut html, source);
                html.push_str("\"><button type=\"button\" data-report-capture-action=\"select\" disabled>Select</button><button type=\"button\" data-report-capture-action=\"retake\" disabled>Review retake</button></div>");
            }
            html.push_str("</td></tr>");
        }
        html.push_str("</tbody></table></section>");
        html
    }
}
