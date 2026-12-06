//! Render a single channel for manual entry in REW’s Generic equaliser.

// Rust guideline compliant 2026-10-09
use crate::export_formats::channel::{channel_short_name, sorted_channels};
use crate::export_formats::conformance::validate_serial_external_input;
use crate::export_formats::export_format::ExportFormat;
use crate::export_formats::extract::{extract_eq_filters, extract_gain_db};
use roomeq_model::DspGraph;
use std::fmt::Write;

/// Generic in REW 5.40 beta 132 exposes 22 filter slots.
const GENERIC_SLOTS: usize = 22;

pub(super) fn export_rew(graph: &DspGraph, sample_rate: f64) -> anyhow::Result<String> {
    validate_serial_external_input(graph, ExportFormat::Rew)?;
    anyhow::ensure!(
        sample_rate.is_finite() && sample_rate > 0.0,
        "Rew export requires a finite positive sample rate"
    );
    let channels = sorted_channels(graph);
    let (name, chain) = channels
        .first()
        .ok_or_else(|| anyhow::anyhow!("Rew export requires one channel"))?;
    let filters = extract_eq_filters(&chain.plugins)?;
    anyhow::ensure!(
        filters.len() <= GENERIC_SLOTS,
        "Rew Generic EQ provides {GENERIC_SLOTS} filter slots, but this channel requires {}. Use normalized coefficients to keep every section.",
        filters.len()
    );
    let mut out = String::new();
    writeln!(out, "Filter Settings file\n\nEqualiser: Generic")?;
    writeln!(out, "Channel: {}", channel_short_name(name))?;
    writeln!(out, "Sample rate: {sample_rate} Hz")?;
    writeln!(out, "Preamp: {:.9} dB", extract_gain_db(&chain.plugins)?)?;
    for (i, f) in filters.iter().enumerate() {
        let slot = i + 1;
        anyhow::ensure!(
            f.freq < sample_rate / 2.0,
            "Rew filter {slot} frequency {} Hz must be below Nyquist at {sample_rate} Hz",
            f.freq
        );
        // REW's fixed Generic shelves reproduce RoomEQ's S = 1 coefficients.
        // The adjustable variant rounds its Q when saved to a .req file.
        let (kind, gain, q) = match f.filter_type.as_str() {
            "peak" => ("PK", Some(f.gain_db), Some(f.q)),
            "lowshelf" => ("LS", Some(f.gain_db), None),
            "highshelf" => ("HS", Some(f.gain_db), None),
            "lowpass" => ("LP Q", None, Some(f.q)),
            "highpass" | "highpassvariableq" => ("HP Q", None, Some(f.q)),
            "notch" => ("Notch Q", None, Some(f.q)),
            "allpass" => ("All pass", None, Some(f.q)),
            other => anyhow::bail!("Rew export does not support filter type '{other}'"),
        };
        write!(out, "Filter {slot:>2}: ON {kind} Fc {:.9} Hz", f.freq)?;
        if let Some(db) = gain {
            write!(out, " Gain {db:+.9} dB")?;
        }
        if let Some(q) = q {
            write!(out, " Q {q:.9}")?;
        }
        writeln!(out)?;
    }
    Ok(out)
}
