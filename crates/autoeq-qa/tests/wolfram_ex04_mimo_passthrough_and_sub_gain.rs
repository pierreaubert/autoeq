//! Wolfram cross-check: MIMO active-damping non-primary passthrough (CamillaDSP & PipeWire)
//! and home-cinema routed subwoofer training-branch gain accounting (EX02).
//!
//! Oracle: `wolfram/ex04_mimo_passthrough_and_sub_gain.wls`.
//! Verifies:
//! 1. Both CamillaDSP and PipeWire MIMO exports preserve diagonal passthrough (`LFE -> LFE`)
//!    when a non-primary channel (`LFE`) receives an off-diagonal support route (`FL -> LFE`),
//!    reproducing the exact 3x3 transfer matrix `Y(z) = W(z) X(z)`.
//! 2. `routed_sub_training_gain_adjust_db` equals `sub_gain_post - route_applied_sub_gain_db`
//!    (not double-subtracting `sub_gain_raw`).

use autoeq_qa::{QaResult, assert_case_id, emit_result, provenance, require_reference};
use num_complex::Complex64;
use roomeq_engine::output::create_dsp_chain_output;
use roomeq_model::{DspGraph, MimoActiveDampingReport, MimoRoutingEntry, OptimizationMetadata};
use roomeq_workflow::export_formats::{ConvolutionResource, ExportFormat, build_export_package};
use roomeq_workflow::topology::routed_sub_training_gain_adjust_db;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;

const CASE: &str = "ex04_mimo_passthrough_and_sub_gain";
const CASE_ID: &str = "autoeq-qa.ex04-mimo-passthrough-and-sub-gain.v1";
const TOL: f64 = 1e-9;

fn fir_eval(taps: &[f64], freq: f64, sr: f64) -> Complex64 {
    let w = 2.0 * std::f64::consts::PI * freq / sr;
    taps.iter()
        .enumerate()
        .map(|(k, &h)| Complex64::from_polar(h, -w * k as f64))
        .sum()
}

/// Parse the exported CamillaDSP YAML (`roomeq_mimo_expand`, `filters`, `pipeline`, `roomeq_mimo_sum`)
/// and evaluate the realized 3x3 transfer matrix `W(f) * X` at frequency `freq`.
fn eval_camilladsp_mimo_yaml(
    yml: &str,
    wav_taps: &HashMap<&str, Vec<f64>>,
    freq: f64,
    sr: f64,
    x_in: [Complex64; 3],
) -> [Complex64; 3] {
    // Parse filter name -> wav filename
    let mut filter_wav: HashMap<String, String> = HashMap::new();
    let mut in_filters = false;
    let mut cur_filter: Option<String> = None;
    for line in yml.lines() {
        let trimmed = line.trim();
        if !line.starts_with(' ') && trimmed.ends_with(':') {
            in_filters = trimmed == "filters:";
            cur_filter = None;
            continue;
        }
        if in_filters {
            if line.starts_with("  ") && !line.starts_with("    ") && trimmed.ends_with(':') {
                cur_filter = Some(trimmed.trim_end_matches(':').to_string());
            } else if let (Some(fname), Some(rest)) =
                (&cur_filter, trimmed.strip_prefix("filename:"))
            {
                let wav = rest.trim().trim_matches('"').to_string();
                filter_wav.insert(fname.clone(), wav);
            }
        }
    }

    // Parse mixer mappings: roomeq_mimo_expand and roomeq_mimo_sum
    let mut expand_src: HashMap<usize, usize> = HashMap::new(); // leg -> input ch
    let mut sum_sources: HashMap<usize, Vec<usize>> = HashMap::new(); // output ch -> vec of legs
    let mut cur_mixer: Option<&str> = None;
    let mut cur_dest: Option<usize> = None;
    for line in yml.lines() {
        let trimmed = line.trim();
        if trimmed == "roomeq_mimo_expand:" {
            cur_mixer = Some("expand");
            cur_dest = None;
        } else if trimmed == "roomeq_mimo_sum:" {
            cur_mixer = Some("sum");
            cur_dest = None;
        } else if !line.starts_with(' ') && trimmed.ends_with(':') {
            cur_mixer = None;
            cur_dest = None;
        } else if let Some(mixer) = cur_mixer {
            if let Some(rest) = trimmed.strip_prefix("- dest:") {
                cur_dest = rest.trim().parse::<usize>().ok();
            } else if let (Some(dest), Some(rest)) = (cur_dest, trimmed.strip_prefix("- channel:"))
                && let Ok(ch) = rest.trim().parse::<usize>()
            {
                if mixer == "expand" {
                    expand_src.insert(dest, ch);
                } else {
                    sum_sources.entry(dest).or_default().push(ch);
                }
            }
        }
    }

    // Parse pipeline filter stages applied to each expanded leg
    let mut leg_filters: HashMap<usize, Vec<String>> = HashMap::new();
    let mut in_pipeline = false;
    let mut in_channels = false;
    let mut in_names = false;
    let mut cur_ch: Option<usize> = None;
    for line in yml.lines() {
        let trimmed = line.trim();
        if trimmed == "pipeline:" {
            in_pipeline = true;
            continue;
        }
        if !in_pipeline {
            continue;
        }
        if trimmed.starts_with("- bypassed:") || trimmed.starts_with("- type:") {
            in_channels = false;
            in_names = false;
            cur_ch = None;
        } else if trimmed == "channels:" {
            in_channels = true;
            in_names = false;
        } else if trimmed == "names:" {
            in_channels = false;
            in_names = true;
        } else if trimmed.starts_with("type:") {
            in_channels = false;
            in_names = false;
        } else if let Some(rest) = trimmed.strip_prefix("- ") {
            if in_channels {
                cur_ch = rest.trim().parse::<usize>().ok();
            } else if in_names
                && let Some(ch) = cur_ch
            {
                leg_filters
                    .entry(ch)
                    .or_default()
                    .push(rest.trim().to_string());
            }
        }
    }

    let n_legs = expand_src.len();
    let mut leg_vals = vec![Complex64::new(0.0, 0.0); n_legs];
    for (&leg, &src) in &expand_src {
        let mut val = x_in[src];
        if let Some(fnames) = leg_filters.get(&leg) {
            for fname in fnames {
                if let Some(wav) = filter_wav.get(fname)
                    && let Some(taps) = wav_taps.get(wav.as_str())
                {
                    val *= fir_eval(taps, freq, sr);
                }
            }
        }
        leg_vals[leg] = val;
    }

    let mut y_out = [Complex64::new(0.0, 0.0); 3];
    for (ch, out) in y_out.iter_mut().enumerate() {
        if let Some(legs) = sum_sources.get(&ch) {
            for &leg in legs {
                *out += leg_vals[leg];
            }
        }
    }
    y_out
}

#[test]
fn wolfram_ex04_mimo_passthrough_and_sub_gain() {
    let ref_json = require_reference(CASE, "ex04_mimo_passthrough_and_sub_gain.wls");
    assert_case_id(&ref_json, CASE_ID, CASE);
    let mut max_err = 0.0_f64;

    let sr = ref_json["sample_rate_hz"].as_f64().unwrap();
    let probe_freqs: Vec<f64> = serde_json::from_value(ref_json["probe_freqs_hz"].clone()).unwrap();

    // Build 3-channel MIMO graph matching FL, FR, LFE with FL->LFE support route and no LFE->LFE route
    let mut base = DspGraph::new("1.3.0");
    base.add_channel("FL", vec![]);
    base.add_channel("FR", vec![]);
    base.add_channel("LFE", vec![]);
    let h00 = vec![1.0, 0.0];
    let h10 = vec![0.0, -0.25];
    let h20 = vec![0.0, -0.35];
    let h11 = vec![1.0, 0.0];
    let metadata = OptimizationMetadata {
        mimo_active_damping: Some(MimoActiveDampingReport {
            enabled: true,
            max_freq_hz: 150.0,
            max_support_level_db: -6.0,
            tap_length: 2,
            pre_spatial_variance_db2: 9.0,
            post_spatial_variance_db2: 1.5,
            variance_reduction_ratio: 0.83,
            pre_modal_t30_s: vec![0.75],
            post_modal_t30_s: vec![0.60],
            pre_ringing_compliant: true,
            routes: vec![
                MimoRoutingEntry {
                    input_channel: "FL".to_string(),
                    output_channel: "FL".to_string(),
                    is_primary: true,
                    max_freq_hz: 150.0,
                    rms_level_db: 0.0,
                    onset_delay_ms: 0.0,
                    fir_wav_path: Some("mimo_FL_to_FL.wav".to_string()),
                    fir_taps: h00.clone(),
                },
                MimoRoutingEntry {
                    input_channel: "FL".to_string(),
                    output_channel: "FR".to_string(),
                    is_primary: false,
                    max_freq_hz: 150.0,
                    rms_level_db: -12.0,
                    onset_delay_ms: 0.0,
                    fir_wav_path: Some("mimo_FL_to_FR.wav".to_string()),
                    fir_taps: h10.clone(),
                },
                MimoRoutingEntry {
                    input_channel: "FL".to_string(),
                    output_channel: "LFE".to_string(),
                    is_primary: false,
                    max_freq_hz: 150.0,
                    rms_level_db: -9.0,
                    onset_delay_ms: 0.0,
                    fir_wav_path: Some("mimo_FL_to_LFE.wav".to_string()),
                    fir_taps: h20.clone(),
                },
                MimoRoutingEntry {
                    input_channel: "FR".to_string(),
                    output_channel: "FR".to_string(),
                    is_primary: true,
                    max_freq_hz: 150.0,
                    rms_level_db: 0.0,
                    onset_delay_ms: 0.0,
                    fir_wav_path: Some("mimo_FR_to_FR.wav".to_string()),
                    fir_taps: h11.clone(),
                },
            ],
        }),
        ..OptimizationMetadata::default()
    };
    let graph = create_dsp_chain_output(base.channels, Some(metadata));
    let resources = vec![
        ConvolutionResource {
            reference: "mimo_FL_to_FL.wav".to_string(),
            bytes: Arc::from(&b"RIFF00"[..]),
        },
        ConvolutionResource {
            reference: "mimo_FL_to_FR.wav".to_string(),
            bytes: Arc::from(&b"RIFF10"[..]),
        },
        ConvolutionResource {
            reference: "mimo_FL_to_LFE.wav".to_string(),
            bytes: Arc::from(&b"RIFF20"[..]),
        },
        ConvolutionResource {
            reference: "mimo_FR_to_FR.wav".to_string(),
            bytes: Arc::from(&b"RIFF11"[..]),
        },
    ];
    let mut wav_taps: HashMap<&str, Vec<f64>> = HashMap::new();
    wav_taps.insert("mimo_FL_to_FL.wav", h00);
    wav_taps.insert("mimo_FL_to_FR.wav", h10);
    wav_taps.insert("mimo_FL_to_LFE.wav", h20);
    wav_taps.insert("mimo_FR_to_FR.wav", h11);

    let camilla_pkg = build_export_package(
        &graph,
        ExportFormat::CamillaDsp,
        Path::new("camilladsp.yml"),
        sr,
        &resources,
        &BTreeSet::new(),
        &HashMap::new(),
    )
    .unwrap();
    let camilla_yml = std::str::from_utf8(
        &camilla_pkg
            .member(Path::new("camilladsp.yml"))
            .unwrap()
            .bytes,
    )
    .unwrap();

    let pw_pkg = build_export_package(
        &graph,
        ExportFormat::PipeWire,
        Path::new("roomeq-pipewire.conf"),
        sr,
        &resources,
        &BTreeSet::new(),
        &HashMap::new(),
    )
    .unwrap();
    let pw_conf = std::str::from_utf8(
        &pw_pkg
            .member(Path::new("roomeq-pipewire.conf"))
            .unwrap()
            .bytes,
    )
    .unwrap();

    // Verify PipeWire links `in_2_LFE:Out` into the LFE summer (never dangling!).
    assert!(
        pw_conf.contains("output = \"in_2_LFE:Out\""),
        "{CASE}: PipeWire MIMO export silently disconnected in_2_LFE:Out!\n{pw_conf}"
    );
    assert!(
        pw_conf.contains("mimo_sum_LFE"),
        "{CASE}: PipeWire MIMO export must sum in_2_LFE:Out with mimo_route_2_FL_to_LFE:Out"
    );

    // Verify CamillaDSP 3x3 realized transfer matrix against Wolfram golden
    let want_lfe_only: Vec<[[f64; 2]; 3]> =
        serde_json::from_value(ref_json["y_lfe_only_re_im"].clone()).unwrap();
    let want_fl_lfe: Vec<[[f64; 2]; 3]> =
        serde_json::from_value(ref_json["y_fl_plus_lfe_re_im"].clone()).unwrap();

    let x_lfe = [
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
    ];
    let x_fl_lfe = [
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
    ];

    for (fi, &freq) in probe_freqs.iter().enumerate() {
        let got_lfe = eval_camilladsp_mimo_yaml(camilla_yml, &wav_taps, freq, sr, x_lfe);
        for ch in 0..3 {
            let want = Complex64::new(want_lfe_only[fi][ch][0], want_lfe_only[fi][ch][1]);
            let err = (got_lfe[ch] - want).norm();
            assert!(
                err <= TOL,
                "{CASE}: CamillaDSP Y_lfe_only[{fi}][ch={ch}] at {freq} Hz: rust={:?} expected={:?}",
                got_lfe[ch],
                want
            );
            max_err = max_err.max(err);
        }

        let got_both = eval_camilladsp_mimo_yaml(camilla_yml, &wav_taps, freq, sr, x_fl_lfe);
        for ch in 0..3 {
            let want = Complex64::new(want_fl_lfe[fi][ch][0], want_fl_lfe[fi][ch][1]);
            let err = (got_both[ch] - want).norm();
            assert!(
                err <= TOL,
                "{CASE}: CamillaDSP Y_fl_plus_lfe[{fi}][ch={ch}] at {freq} Hz: rust={:?} expected={:?}",
                got_both[ch],
                want
            );
            max_err = max_err.max(err);
        }
    }

    // --- (b) Home-cinema routed subwoofer training-branch gain adjustment ---
    let l_pre = ref_json["l_pre_db"].as_f64().unwrap();
    let g_raw = ref_json["g_raw_db"].as_f64().unwrap();
    let g_post = ref_json["g_post_db"].as_f64().unwrap();
    let g_route = ref_json["g_route_db"].as_f64().unwrap();
    let want_adj = ref_json["expected_adjust_db"].as_f64().unwrap();
    let want_net = ref_json["expected_net_sub_db"].as_f64().unwrap();

    let got_adj = routed_sub_training_gain_adjust_db(g_post, g_raw, g_route);
    let got_net = l_pre + got_adj + g_route;
    let adj_err = (got_adj - want_adj).abs();
    let net_err = (got_net - want_net).abs();
    assert!(
        adj_err <= TOL && net_err <= TOL,
        "{CASE}: routed_sub_training_gain_adjust_db={got_adj:.6} dB (net={got_net:.6} dB) expected adjust={want_adj:.6} dB (net={want_net:.6} dB)"
    );
    max_err = max_err.max(adj_err).max(net_err);

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        max_rel_error: 0.0,
        max_abs_error: max_err,
        tolerance: TOL,
        tolerance_kind: "abs".to_string(),
        provenance: provenance(),
    });
}
