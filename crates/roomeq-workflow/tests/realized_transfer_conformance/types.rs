
use super::helpers::multisub_fixture;
use num_complex::Complex64;
use roomeq_workflow::export_formats::ExportFormat;
use roomeq_workflow::export_formats::render_dsp_graph as render_dsp_chain;
use roomeq_model::DspGraph;
use std::collections::HashMap;

/// One `- channel:` source row inside a mixer mapping.
pub(super) struct MixerSource {
    pub(super) channel: usize,
    pub(super) gain_db: f64,
    pub(super) inverted: bool,
}

pub(super) enum PipelineStep {
    Filter { channel: usize, names: Vec<String> },
    Mixer { name: String },
}

/// Everything reconstructed from the rendered YAML document.
pub(super) struct RealizedDocument {
    /// output -> input -> response per frequency.
    pub(super) transfer: HashMap<String, HashMap<String, Vec<Complex64>>>,
    /// Per-input pre-route chain responses (drive normalization).
    pub(super) pre: Vec<Vec<Complex64>>,
    /// Per-output post-route chain responses.
    pub(super) post: Vec<Vec<Complex64>>,
}

/// Rendered multi-sub fixture with its IR registry and channel order.
pub(super) type RoutedFixture = (
    DspGraph,
    HashMap<String, Vec<f64>>,
    String,
    Vec<String>,
    Vec<String>,
);

pub(super) fn render_routed(sub_count: usize, sample_rate: f64) -> RoutedFixture {
    let (graph, registry) = multisub_fixture(sub_count);
    let yaml = render_dsp_chain(&graph, ExportFormat::CamillaDsp, sample_rate)
        .expect("supported multi-sub fixture must render");
    let routing = graph
        .metadata
        .as_ref()
        .unwrap()
        .bass_management
        .as_ref()
        .unwrap()
        .routing_graph
        .as_ref()
        .unwrap();
    let input_channels = routing.input_channels.clone();
    let output_channels = routing.output_channels.clone();
    (graph, registry, yaml, input_channels, output_channels)
}
