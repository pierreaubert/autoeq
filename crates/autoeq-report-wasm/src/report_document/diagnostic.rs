
use super::consts::ARRIVAL_PLOT_NOTE;
use super::helpers::embedded_report_figure;
use super::helpers::json_python_separators;
use super::helpers::verification_status_detail;
use super::types::DiagnosticBlock;
use super::write::write_curve_table;
use super::write::write_decision_table;
use super::write::write_diagnostic_matrix;
use super::write::write_epa_scores;
use super::write::write_evidence_list;
use super::write::write_mixed_phase;
use super::write::write_resonance_summary;
use super::write::write_results_summary;
use serde_json::{Value, json};

pub(crate) fn diagnostic_html(blocks: &[DiagnosticBlock]) -> String {
    use crate::report_helpers::escape_html;
    use std::fmt::Write as _;
    let mut html = String::new();
    for block in blocks {
        match block {
            DiagnosticBlock::MajorHeading(text) => {
                let _ = write!(html, "<h2>{}</h2>", escape_html(text));
            }
            DiagnosticBlock::VerificationStatus {
                status,
                count,
                exit_code,
            } => {
                let _ = write!(
                    html,
                    "<p>Recorded capture verification status: <strong>{}</strong>{}</p>",
                    escape_html(status),
                    verification_status_detail(*count, *exit_code)
                );
            }
            DiagnosticBlock::PreformattedDisclosure { title, text } => {
                let _ = write!(
                    html,
                    "<details><summary>{}</summary><pre>{}</pre></details>",
                    escape_html(title),
                    escape_html(text)
                );
            }
            DiagnosticBlock::Heading(text) => {
                let _ = write!(html, "<h3>{}</h3>", escape_html(text));
            }
            DiagnosticBlock::Subheading(text) => {
                let _ = write!(html, "<h4>{}</h4>", escape_html(text));
            }
            DiagnosticBlock::Paragraph(text) => {
                let _ = write!(html, "<p>{}</p>", escape_html(text));
            }
            DiagnosticBlock::Caption(text) => {
                let _ = write!(html, "<p class=\"epa-footer\">{}</p>", escape_html(text));
            }
            DiagnosticBlock::Emphasis(text) => {
                let _ = write!(html, "<p><strong>{}</strong></p>", escape_html(text));
            }
            DiagnosticBlock::Reference { text, label, url } => {
                let _ = write!(
                    html,
                    "<p class=\"epa-footer\">{} <a href=\"{}\">{}</a>.</p>",
                    escape_html(text),
                    escape_html(url),
                    escape_html(label),
                );
            }
            DiagnosticBlock::EvidenceTable(table) => {
                if !table.note.is_empty() {
                    html.push_str("<div class=\"filters-section\">");
                }
                let _ = write!(html, "<h3>{}</h3>", escape_html(&table.title));
                if !table.note.is_empty() {
                    let _ = write!(
                        html,
                        "<p class=\"epa-footer\">{}</p>",
                        escape_html(&table.note)
                    );
                }
                crate::report_table::write_table_html(&mut html, table, "epa-table", "");
                if !table.note.is_empty() {
                    html.push_str("</div>");
                }
            }
            DiagnosticBlock::CurveTable {
                table,
                dim_unavailable,
            } => {
                write_curve_table(&mut html, table, *dim_unavailable);
            }
            DiagnosticBlock::EvidencePanel(panel) => {
                let _ = write!(
                    html,
                    "<div class=\"filters-section\"><h3>{}</h3>",
                    escape_html(&panel.title)
                );
                for paragraph in &panel.paragraphs {
                    let _ = write!(html, "<p>{}</p>", escape_html(paragraph));
                }
                for group in &panel.groups {
                    let _ = write!(html, "<h4>{}</h4>", escape_html(&group.title));
                    if group.rows.is_empty() {
                        let _ = write!(html, "<p>{}</p>", escape_html(&group.note));
                    } else {
                        crate::report_table::write_table_html(&mut html, group, "epa-table", "");
                    }
                }
                html.push_str("</div>");
            }
            DiagnosticBlock::SignalFlowStages(stages) => {
                html.push_str("<table><thead><tr><th>Node</th><th>Stage</th><th>Saved parameters</th></tr></thead><tbody>");
                for stage in stages {
                    let _ = write!(
                        html,
                        "<tr><td>{}</td><td>{}</td><td><details><summary>{}</summary><pre>{}</pre></details></td></tr>",
                        stage.number,
                        escape_html(&stage.label),
                        escape_html(&stage.heading),
                        escape_html(&stage.parameters),
                    );
                }
                html.push_str("</tbody></table>");
            }
            DiagnosticBlock::EpaScores(rows) => write_epa_scores(&mut html, rows),
            DiagnosticBlock::MixedPhaseTable(table) => write_mixed_phase(&mut html, table),
            DiagnosticBlock::ResonanceSummary { columns, rows } => {
                write_resonance_summary(&mut html, *columns, rows);
            }
            DiagnosticBlock::DecisionTable(table) => write_decision_table(&mut html, table),
            DiagnosticBlock::EvidenceList(items) => write_evidence_list(&mut html, items, ""),
            DiagnosticBlock::AcceptanceSets(items) => {
                write_evidence_list(&mut html, items, " class=\"acceptance-sets\"");
            }
            DiagnosticBlock::StageHistory { title, note, items } => {
                let _ = write!(
                    html,
                    "<details><summary>{}</summary><p>{}</p>",
                    escape_html(title),
                    escape_html(note),
                );
                write_evidence_list(&mut html, items, "");
                html.push_str("</details>");
            }
            DiagnosticBlock::ResultsSummary(rows) => write_results_summary(&mut html, rows),
            DiagnosticBlock::CaptureArrival { table, chart } => {
                let _ = write!(
                    html,
                    "<section class=\"capture-reflections\"><h3>{}</h3><p>{}</p>",
                    escape_html(&table.title),
                    escape_html(&table.note),
                );
                if let Some(chart) = chart {
                    html.push_str(&embedded_report_figure(chart));
                    let _ = write!(html, "<p>{ARRIVAL_PLOT_NOTE}</p>");
                }
                crate::report_table::write_table_html(&mut html, table, "summary-table", "");
                html.push_str("</section>");
            }
            DiagnosticBlock::Matrix(table) => write_diagnostic_matrix(&mut html, table),
            DiagnosticBlock::Table(table) => {
                html.push_str("<table>");
                if !table.title.is_empty() {
                    let _ = write!(html, "<caption>{}</caption>", escape_html(&table.title));
                }
                html.push_str("<tr>");
                for column in &table.columns {
                    let _ = write!(html, "<th>{}</th>", escape_html(column));
                }
                html.push_str("</tr>");
                for row in &table.rows {
                    html.push_str("<tr>");
                    for cell in row {
                        let _ = write!(html, "<td>{}</td>", escape_html(cell));
                    }
                    html.push_str("</tr>");
                }
                html.push_str("</table>");
            }
            DiagnosticBlock::CaptureChart(chart) => {
                html.push_str(&embedded_report_figure(chart));
            }
            DiagnosticBlock::AcceptanceChart(chart) => {
                let _ = write!(
                    html,
                    "<div class=\"report-figure\" data-section=\"{}\"></div>",
                    escape_html(&json_python_separators(chart)),
                );
            }
            DiagnosticBlock::Chart(chart) => html.push_str(&embedded_report_figure(chart)),
        }
    }
    html
}

pub(crate) fn diagnostic_section(blocks: Vec<DiagnosticBlock>) -> Value {
    json!({"kind":"diagnostics","blocks":blocks,"tab":null})
}
