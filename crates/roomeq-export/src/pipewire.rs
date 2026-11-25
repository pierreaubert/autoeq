use super::types::BiquadExport;
use math_audio_iir_fir::peq_linkwitzriley_q;
use std::fmt::Write as _;

/// Map filter type string to PipeWire builtin label.
pub(super) fn pipewire_filter_label(ft: &str) -> anyhow::Result<&'static str> {
    let label = match ft {
        "peak" => "bq_peaking",
        "lowshelf" => "bq_lowshelf",
        "highshelf" => "bq_highshelf",
        "lowpass" => "bq_lowpass",
        "highpass" | "highpassvariableq" => "bq_highpass",
        "notch" => "bq_notch",
        "bandpass" => "bq_bandpass",
        "allpass" => "bq_allpass",
        other => anyhow::bail!("Unsupported PipeWire biquad filter type '{other}'"),
    };

    Ok(label)
}

type NodePorts = (String, &'static str, &'static str);

fn write_pass_nodes(
    out: &mut String,
    name: String,
    label: &str,
    frequency: f64,
    q: f64,
) -> Result<[NodePorts; 2], std::fmt::Error> {
    // PipeWire 1.0.5 maps control r to Q = 1/sqrt(2*(1-sqrt(1-10^(-r/10)))).
    // 1.4.2 uses Q = r. Both give the same denominator at this fixed point.
    let base_q = 0.947_164_542_365_871_4_f64;
    let shape = format!("{name}_shape");
    // At the same frequency, this peak cancels the common denominator and
    // substitutes the requested one. Both nodes track the negotiated clock.
    let peak_q = base_q.sqrt() * q.sqrt();
    let gain_db = 20.0 * (q.log10() - base_q.log10());
    writeln!(
        out,
        "          {{ type = builtin  name = \"{name}\"  label = {label}  control = {{ \"Freq\" = {frequency}  \"Q\" = {base_q} }} }}"
    )?;
    writeln!(
        out,
        "          {{ type = builtin  name = \"{shape}\"  label = bq_peaking  control = {{ \"Freq\" = {frequency}  \"Q\" = {peak_q}  \"Gain\" = {gain_db} }} }}"
    )?;
    Ok([(name, "In", "Out"), (shape, "In", "Out")])
}

pub(super) fn write_eq_nodes(
    out: &mut String,
    name: String,
    filter: &BiquadExport,
    nodes: &mut Vec<NodePorts>,
) -> anyhow::Result<()> {
    let label = pipewire_filter_label(&filter.filter_type)?;
    if matches!(label, "bq_lowpass" | "bq_highpass") {
        nodes.extend(write_pass_nodes(out, name, label, filter.freq, filter.q)?);
    } else {
        // A fixed S=1 shelf has Q=1/sqrt(2) on 1.4.x. 1.0.x fixes S internally.
        let q = if matches!(label, "bq_lowshelf" | "bq_highshelf") {
            std::f64::consts::FRAC_1_SQRT_2
        } else {
            filter.q
        };
        writeln!(
            out,
            "          {{ type = builtin  name = \"{name}\"  label = {label}  control = {{ \"Freq\" = {:.9}  \"Q\" = {q:.9}  \"Gain\" = {:.9} }} }}",
            filter.freq, filter.gain_db
        )?;
        nodes.push((name, "In", "Out"));
    }
    Ok(())
}

pub(super) fn write_crossover_nodes(
    out: &mut String,
    prefix: &str,
    kind: &str,
    highpass: bool,
    frequency: f64,
) -> anyhow::Result<Vec<NodePorts>> {
    let order = match kind.to_ascii_lowercase().as_str() {
        "lr24" | "linkwitzriley4" | "linkwitz-riley-4" => 4,
        "lr48" | "linkwitzriley8" | "linkwitz-riley-8" => 8,
        other => anyhow::bail!("PipeWire export does not support crossover type '{other}'"),
    };
    let label = if highpass {
        "bq_highpass"
    } else {
        "bq_lowpass"
    };
    let mut nodes = Vec::with_capacity(order);
    for (index, q) in peq_linkwitzriley_q(order).into_iter().enumerate() {
        let name = format!("{prefix}_{index}");
        nodes.extend(write_pass_nodes(out, name, label, frequency, q)?);
    }
    Ok(nodes)
}

/// Map channel aliases or explicit SPA positions to canonical PipeWire names.
pub(super) fn pipewire_channel_position(short: &str) -> Option<String> {
    match short.to_ascii_uppercase().as_str() {
        "L" | "FL" | "LEFT" => Some("FL".into()),
        "R" | "FR" | "RIGHT" => Some("FR".into()),
        "C" | "FC" | "CENTER" => Some("FC".into()),
        "LFE" | "SUB" | "SUBWOOFER" | "SUB1" => Some("LFE".into()),
        "SUB2" | "LFE2" => Some("LFE2".into()),
        "SL" | "SURROUND_LEFT" => Some("SL".into()),
        "SR" | "SURROUND_RIGHT" => Some("SR".into()),
        "BL" | "RL" | "BACK_LEFT" => Some("RL".into()),
        "BR" | "RR" | "BACK_RIGHT" => Some("RR".into()),
        name @ ("MONO" | "FLC" | "FRC" | "RC" | "TC" | "TFL" | "TFC" | "TFR" | "TRL" | "TRC"
        | "TRR" | "RLC" | "RRC" | "FLW" | "FRW" | "FLH" | "FCH" | "FRH" | "TFLC"
        | "TFRC" | "TSL" | "TSR" | "LLFE" | "RLFE" | "BC" | "BLC" | "BRC") => Some(name.to_owned()),
        name => {
            let suffix = name.strip_prefix("AUX")?;
            let index = suffix.parse::<u8>().ok()?;
            (index <= 63 && suffix == index.to_string()).then(|| name.to_owned())
        }
    }
}
