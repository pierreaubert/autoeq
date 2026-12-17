//! RME hardware live-upload and dry-run helpers for `roomeq`:
//! - ADI-2 family (`DAC` 0x71, `Pro` 0x72, `2/4 Pro` 0x73) via USB MIDI SysEx v1.2
//! - TotalMix FX Room EQ (`UFX+`, `UFX II/III`, `UCX II`, `802 FS`) via UDP Global OSC

use super::types::Args;
use anyhow::{Context, Result, anyhow};
use log::{info, warn};
use roomeq_engine::rme_totalmix::{
    TOTALMIX_MAX_CHANNELS, encode_totalmix_osc_messages, format_osc_messages,
};
use roomeq_model::DspChainOutput;
use roomeq_workflow::export_formats::{
    dsp_graph_to_rme_adi2_state, dsp_graph_to_rme_totalmix_state,
};
use sotf_audio_player_midi::profiles::rme_adi2::{
    Adi2Client, Adi2DeviceId, Adi2WriteTarget, MidiManagerTransport, concat_syx, encode_write_eq,
    format_sysex_hex, list_midi_ports, sanitize_preset_name,
};
use std::collections::HashMap;
use std::net::UdpSocket;

#[derive(Debug, Clone)]
pub(super) struct RmeMidiOptions {
    pub(super) device_id: Adi2DeviceId,
    pub(super) midi_write: bool,
    pub(super) dry_run: bool,
    pub(super) target: Adi2WriteTarget,
    pub(super) port_filter: Option<String>,
    pub(super) verify: bool,
    pub(super) osc_write: bool,
    pub(super) osc_dry_run: bool,
    pub(super) osc_host: String,
    pub(super) osc_channel_map: HashMap<String, usize>,
}

fn adi2_device_label(id: Adi2DeviceId) -> &'static str {
    match id {
        Adi2DeviceId::Adi2Dac => "ADI-2 DAC",
        Adi2DeviceId::Adi2Pro => "ADI-2 Pro",
        Adi2DeviceId::Adi24Pro => "ADI-2/4 Pro",
    }
}

fn parse_adi2_device_id(s: &str) -> Result<Adi2DeviceId> {
    match s.trim().to_ascii_lowercase().as_str() {
        "dac" | "adi2-dac" | "adi-2-dac" => Ok(Adi2DeviceId::Adi2Dac),
        "pro" | "adi2-pro" | "adi-2-pro" => Ok(Adi2DeviceId::Adi2Pro),
        "2-4-pro" | "2/4-pro" | "adi2-4-pro" | "adi-2-4-pro" | "adi-2/4-pro" => {
            Ok(Adi2DeviceId::Adi24Pro)
        }
        other => anyhow::bail!(
            "invalid --rme-device '{other}': expected 'dac', 'pro', or '2-4-pro'"
        ),
    }
}

fn parse_osc_channel_map(spec: Option<&str>) -> Result<HashMap<String, usize>> {
    let mut map = HashMap::new();
    let Some(spec) = spec else {
        return Ok(map);
    };
    for pair in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let Some((name, idx_str)) = pair.split_once('=') else {
            anyhow::bail!(
                "invalid --rme-osc-channels entry '{pair}': expected NAME=1..20 (e.g. L=1,R=2,Sub1=3)"
            );
        };
        let idx: usize = idx_str.trim().parse().map_err(|_| {
            anyhow!("invalid channel index '{idx_str}' in --rme-osc-channels '{pair}'")
        })?;
        if !(1..=TOTALMIX_MAX_CHANNELS).contains(&idx) {
            anyhow::bail!(
                "TotalMix FX output index {idx} in '{pair}' must be in 1..={TOTALMIX_MAX_CHANNELS}"
            );
        }
        map.insert(name.trim().to_string(), idx);
    }
    Ok(map)
}

impl RmeMidiOptions {
    pub(super) fn from_args(args: &Args) -> Result<Self> {
        let device_id = parse_adi2_device_id(&args.rme_device)?;
        let osc_channel_map = parse_osc_channel_map(args.rme_osc_channels.as_deref())?;
        let mut target: Adi2WriteTarget = args
            .rme_target
            .parse()
            .map_err(|e| anyhow!("invalid --rme-target '{}': {e}", args.rme_target))?;
        if let Some(name) = args.rme_preset_name.as_deref() {
            if !matches!(target, Adi2WriteTarget::Preset { .. }) {
                anyhow::bail!(
                    "--rme-preset-name can only be used with a preset target (e.g. --rme-target preset:1)"
                );
            }
            if name.len() > 14 || !name.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
                anyhow::bail!(
                    "invalid --rme-preset-name '{name}': must be <= 14 printable ASCII characters"
                );
            }
            if let Adi2WriteTarget::Preset {
                name: slot_name, ..
            } = &mut target
            {
                *slot_name = Some(sanitize_preset_name(name));
            }
        } else if let Adi2WriteTarget::Preset {
            name: slot_name, ..
        } = &mut target
        {
            *slot_name = Some("RoomEQ".to_string());
        }
        Ok(Self {
            device_id,
            midi_write: args.rme_midi_write,
            dry_run: args.rme_dry_run,
            target,
            port_filter: args.rme_midi_port.clone(),
            verify: !args.rme_no_verify,
            osc_write: args.rme_osc_write,
            osc_dry_run: args.rme_osc_dry_run,
            osc_host: args.rme_osc_host.clone(),
            osc_channel_map,
        })
    }

    pub(super) fn is_active(&self) -> bool {
        self.midi_write || self.dry_run || self.osc_write || self.osc_dry_run
    }
}

pub(super) fn display_rme_midi_ports() -> Result<()> {
    let listing = list_midi_ports().map_err(|e| anyhow!("failed to enumerate MIDI ports: {e}"))?;
    println!("MIDI Input Ports ({}):", listing.inputs.len());
    for (i, name) in listing.inputs.iter().enumerate() {
        let marker = if name.to_ascii_lowercase().contains("adi-2") {
            "  <-- RME ADI-2"
        } else {
            ""
        };
        println!("  [{i}] {name}{marker}");
    }
    println!("MIDI Output Ports ({}):", listing.outputs.len());
    for (i, name) in listing.outputs.iter().enumerate() {
        let marker = if name.to_ascii_lowercase().contains("adi-2") {
            "  <-- RME ADI-2"
        } else {
            ""
        };
        println!("  [{i}] {name}{marker}");
    }
    Ok(())
}

pub(super) fn send_or_dry_run_rme_adi2(
    dsp_output: &DspChainOutput,
    sample_rate: f64,
    opts: &RmeMidiOptions,
) -> Result<()> {
    if opts.midi_write || opts.dry_run {
        let (state, headroom_db) = dsp_graph_to_rme_adi2_state(dsp_output, sample_rate)?;
        info!("\n{}", state.format_summary());
        if headroom_db > 0.05 {
            warn!(
                "RME {} has no digital preamp register. Peak EQ boost / headroom requirement is +{:.1} dB — \
                 keep DAC volume <= -{:.1} dB to avoid digital clipping.",
                adi2_device_label(opts.device_id),
                headroom_db,
                headroom_db
            );
        }

        let frames = encode_write_eq(opts.device_id, &opts.target, &state)
            .map_err(|e| anyhow!("failed to encode RME ADI-2 SysEx frames: {e}"))?;
        let syx_bytes = concat_syx(&frames);

        if opts.dry_run {
            println!("{}", state.format_summary());
            println!(
                "RME {} SysEx dry-run ({}, {} frames, {} bytes):",
                adi2_device_label(opts.device_id),
                opts.target,
                frames.len(),
                syx_bytes.len()
            );
            println!("{}", format_sysex_hex(&frames));
        } else if opts.midi_write {
            let transport = MidiManagerTransport::connect(opts.port_filter.as_deref())
                .map_err(|e| anyhow!("failed to connect to RME ADI-2 MIDI port: {e}"))?;
            info!(
                "Connected to RME ADI-2 MIDI (in='{}', out='{}')",
                transport.input_port_name(),
                transport.output_port_name()
            );
            let mut client = Adi2Client::new(transport, opts.device_id);
            let report = client.write_eq(&opts.target, &state, opts.verify).map_err(|e| {
                anyhow!(
                    "failed to write EQ to RME {}: {e}",
                    adi2_device_label(opts.device_id)
                )
            })?;
            info!(
                "Uploaded EQ to RME {} {} ({} frames, {} bytes, verified={})",
                adi2_device_label(opts.device_id),
                report.target,
                report.frames_sent,
                report.bytes_sent,
                report.verified
            );
        }
    }

    if opts.osc_write || opts.osc_dry_run {
        let state = dsp_graph_to_rme_totalmix_state(dsp_output, sample_rate)?;
        info!("\n{}", state.format_summary());

        let mut all_msgs = Vec::new();
        for (i, ch) in state.channels.iter().enumerate() {
            let out_idx = opts
                .osc_channel_map
                .get(&ch.channel_name)
                .copied()
                .unwrap_or(i + 1);
            let msgs = encode_totalmix_osc_messages(ch, out_idx)
                .map_err(|e| anyhow!("failed to encode TotalMix OSC for '{}': {e}", ch.channel_name))?;
            all_msgs.extend(msgs);
        }

        if opts.osc_dry_run {
            println!("{}", state.format_summary());
            println!(
                "RME TotalMix FX Global OSC dry-run -> {} ({} messages):",
                opts.osc_host,
                all_msgs.len()
            );
            print!("{}", format_osc_messages(&all_msgs));
        } else if opts.osc_write {
            let socket = UdpSocket::bind("0.0.0.0:0")
                .context("failed to bind local UDP socket for TotalMix FX OSC")?;
            socket
                .connect(&opts.osc_host)
                .with_context(|| format!("failed to connect UDP OSC socket to {}", opts.osc_host))?;
            for msg in &all_msgs {
                socket
                    .send(&msg.to_bytes())
                    .with_context(|| format!("failed to send OSC message {}", msg.address))?;
            }
            info!(
                "Sent {} TotalMix FX Global OSC messages to {} ({} channels)",
                all_msgs.len(),
                opts.osc_host,
                state.channels.len()
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use sotf_audio_player_midi::profiles::rme_adi2::Adi2OutputChannel;

    #[test]
    fn roomeq_rme_cli_args_parse_and_validate() {
        let args = Args::try_parse_from(["roomeq", "--rme-list-ports"]).unwrap();
        assert!(args.rme_list_ports);
        assert!(args.config.is_none());

        let args = Args::try_parse_from([
            "roomeq",
            "--convert",
            "dsp.json",
            "--rme-device",
            "2-4-pro",
            "--rme-dry-run",
            "--rme-target",
            "preset:12",
            "--rme-preset-name",
            "Living Room",
        ])
        .unwrap();
        let opts = RmeMidiOptions::from_args(&args).unwrap();
        assert!(opts.is_active());
        assert_eq!(opts.device_id, Adi2DeviceId::Adi24Pro);
        assert_eq!(
            opts.target,
            Adi2WriteTarget::Preset {
                slot: 12,
                name: Some("Living Room".into()),
            }
        );

        let tm_args = Args::try_parse_from([
            "roomeq",
            "--convert",
            "dsp.json",
            "--export-format",
            "rme-totalmix",
            "--rme-osc-dry-run",
            "--rme-osc-host",
            "127.0.0.1:9001",
            "--rme-osc-channels",
            "L=1,R=2,Sub1=5",
        ])
        .unwrap();
        let tm_opts = RmeMidiOptions::from_args(&tm_args).unwrap();
        assert!(tm_opts.is_active());
        assert!(tm_opts.osc_dry_run);
        assert_eq!(tm_opts.osc_host, "127.0.0.1:9001");
        assert_eq!(tm_opts.osc_channel_map.get("Sub1"), Some(&5));

        let default_args = Args::try_parse_from([
            "roomeq",
            "--convert",
            "dsp.json",
            "--export-format",
            "rme-adi2",
        ])
        .unwrap();
        let opts = RmeMidiOptions::from_args(&default_args).unwrap();
        assert!(!opts.is_active());
        assert_eq!(opts.device_id, Adi2DeviceId::Adi2Dac);
        assert_eq!(
            opts.target,
            Adi2WriteTarget::Live {
                channel: Adi2OutputChannel::LineOut,
            }
        );

        let bad_preset_name = Args::try_parse_from([
            "roomeq",
            "--convert",
            "dsp.json",
            "--rme-target",
            "line",
            "--rme-preset-name",
            "NotAllowed",
        ])
        .unwrap();
        assert!(RmeMidiOptions::from_args(&bad_preset_name).is_err());

        let bad_device = Args::try_parse_from([
            "roomeq",
            "--convert",
            "dsp.json",
            "--rme-device",
            "unknown",
        ])
        .unwrap();
        assert!(RmeMidiOptions::from_args(&bad_device).is_err());
    }
}
