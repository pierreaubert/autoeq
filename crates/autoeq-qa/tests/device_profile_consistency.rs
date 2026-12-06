//! Cross-workflow device-profile consistency (plan L110).
//!
//! The individual-speaker workflow gates optimizer settings against a
//! caller-declared `DeviceProfile`; the RoomEQ exporter decides routed
//! graph delivery per format. Shared endpoint semantics — sample rate,
//! filter slots, supported filter types — must surface the same
//! mismatch in both workflows, while routed-graph decisions stay with
//! the RoomEQ exporter alone.

use autoeq_workflow::workflow::product::{DeviceProfile, DeviceRange, ProductRenderer};
use autoeq_workflow::{OptimParams, OptimizationConfig};
use roomeq_workflow::export_formats::{ExportFormat, query_export_capability_at_sample_rate};
use roomeq_model::DspGraph;
use serde_json::json;

fn profile() -> DeviceProfile {
    DeviceProfile {
        id: "bench-apo".into(),
        playback_device_id: "bench-apo-playback".into(),
        renderer: ProductRenderer::EqualizerApo,
        sample_rate_hz: 48_000.0,
        maximum_filter_count: 10,
        supported_peq_models: vec!["pk".into()],
        supported_filter_types: vec!["PK".into()],
        frequency_hz: DeviceRange {
            minimum: 20.0,
            maximum: 20_000.0,
        },
        q: DeviceRange {
            minimum: 0.5,
            maximum: 10.0,
        },
        gain_db: DeviceRange {
            minimum: -12.0,
            maximum: 12.0,
        },
        preamp_db: Some(-3.5),
    }
}

fn graph_with_peaks(peaks: usize) -> DspGraph {
    let filters: Vec<_> = (0..peaks)
        .map(|i| {
            json!({
                "filter_type": "peak",
                "freq": 100.0 * (i as f64 + 1.0),
                "q": 1.0,
                "db_gain": -3.0
            })
        })
        .collect();
    serde_json::from_value(json!({
        "version": "1.3.0",
        "global_plugins": [],
        "channels": {
            "left": {
                "channel": "left",
                "plugins": [{"plugin_type": "eq", "parameters": {"filters": filters}}]
            }
        }
    }))
    .expect("minimal serial graph")
}

#[test]
fn sample_rate_mismatch_is_refused_by_both_workflows() {
    let mut params = OptimParams::from(&OptimizationConfig::speaker_defaults());
    params.sample_rate = 44_100.0;
    let error = profile()
        .validate_for_optimizer(&params)
        .expect_err("individual-speaker workflow must refuse the rate mismatch");
    assert!(error.contains("sample rate"), "{error}");

    // The exporter has no device rate to match against, but the same
    // invalid-rate semantics apply: a non-finite or non-positive rate is
    // refused with the sample-rate reason instead of rendering.
    let graph = graph_with_peaks(1);
    let capability =
        query_export_capability_at_sample_rate(&graph, ExportFormat::EqualizerApo, f64::NAN);
    assert!(!capability.supported);
    assert!(
        capability
            .reasons
            .iter()
            .any(|reason| format!("{:?}", reason.code).contains("SampleRate")),
        "{capability:?}"
    );
}

#[test]
fn filter_slot_overflow_is_refused_by_both_workflows() {
    // Individual-speaker workflow: more filters than the device allows.
    let mut params = OptimParams::from(&OptimizationConfig::speaker_defaults());
    params.sample_rate = 48_000.0;
    params.num_filters = 23;
    let mut small_profile = profile();
    small_profile.maximum_filter_count = 22;
    let error = small_profile
        .validate_for_optimizer(&params)
        .expect_err("optimizer request exceeds the device slot count");
    assert!(error.contains("allows at most"), "{error}");

    // RoomEQ exporter: the same overflow against the REW Generic
    // 22-slot sheet is refused, while the slot-free CamillaDSP target
    // still accepts the identical graph (routed/format decisions stay
    // with the exporter).
    let graph = graph_with_peaks(23);
    let rew = query_export_capability_at_sample_rate(&graph, ExportFormat::Rew, 48_000.0);
    assert!(!rew.supported, "{rew:?}");
    let camilla =
        query_export_capability_at_sample_rate(&graph, ExportFormat::CamillaDsp, 48_000.0);
    assert!(camilla.supported, "{camilla:?}");
}

#[test]
fn matching_profile_passes_the_optimizer_gate() {
    let mut params = OptimParams::from(&OptimizationConfig::speaker_defaults());
    params.sample_rate = 48_000.0;
    params.num_filters = 5;
    profile()
        .validate_for_optimizer(&params)
        .expect("matching profile must pass");
}
