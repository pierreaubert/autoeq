
use super::consts::EPA_FIELDS;
use super::helpers::delta;
use super::helpers::number;
use super::helpers::populated;
use crate::report_document::{DiagnosticBlock, EpaScoreRow};
use serde_json::{Value, json};

pub(crate) fn epa_channel_block(epa: &Value) -> Option<DiagnosticBlock> {
    let (pre, post) = (&epa["pre"], &epa["post"]);
    if !populated(pre) && !populated(post) {
        return None;
    }
    let rows = EPA_FIELDS
        .iter()
        .map(|(field, label, precision)| {
            let formatted = |value: &Value| {
                number(value)
                    .map(|value| format!("{value:+.precision$}"))
                    .unwrap_or_else(|| "-".into())
            };
            EpaScoreRow {
                metric: (*label).into(),
                before: formatted(&pre[*field]),
                after: formatted(&post[*field]),
                delta: delta(field, &pre[*field], &post[*field]),
            }
        })
        .collect();
    Some(DiagnosticBlock::EpaScores(rows))
}

pub(super) fn epa_summary(metadata: &Value) -> Value {
    let mean = |side: &str| {
        let values: Vec<_> = metadata["epa_per_channel"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(_, entry)| number(&entry[side]["preference"]))
            .collect();
        if values.is_empty() {
            Value::Null
        } else {
            json!(values.iter().sum::<f64>() / values.len() as f64)
        }
    };
    json!([mean("pre"), mean("post")])
}
