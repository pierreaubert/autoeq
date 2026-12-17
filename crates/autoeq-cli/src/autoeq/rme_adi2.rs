//! RME hardware-constrained optimization and export for `autoeq`:
//! - ADI-2 family (`ADI-2 DAC` 0x71, `ADI-2 Pro` 0x72, `ADI-2/4 Pro` 0x73) via USB MIDI SysEx v1.2 & `.syx`
//! - TotalMix FX Room EQ (`UFX+`, `UFX II/III`, `UCX II`, `802 FS`, `MADIface XT II`) via `.tmreq` XML & Global OSC

use crate::cli::{Args, CliHardwareTarget};
use anyhow::{Context, Result, anyhow};
use autoeq_core::PeqModel;
use autoeq_core::hardware_eq::HardwareEqProfile;
use autoeq_core::optim_types::LossType;
use autoeq_optim::optim::rme_adi2::{
    adi2_dac_profile_5band, adi2_dac_profile_7band, adi2_max_positive_gain_db,
    adi2_state_from_mono_biquads,
};
use autoeq_optim::optim::rme_totalmix::{
    encode_tmreq_preset, encode_totalmix_osc_messages, format_osc_messages,
    totalmix_channel_from_biquads, totalmix_roomeq_profile,
};
use log::{info, warn};
use sotf_audio_player_midi::profiles::rme_adi2::{
    Adi2Client, Adi2DeviceId, Adi2OutputChannel, Adi2WriteTarget, MidiManagerTransport,
    concat_syx, encode_write_eq, format_sysex_hex, list_midi_ports, sanitize_preset_name,
};
use std::net::UdpSocket;
use std::path::Path;

/// Prepared RME hardware configuration attached to an AutoEQ CLI run.
#[derive(Debug, Clone)]
pub(crate) struct RmeAdi2RunConfig {
    pub(crate) profile: HardwareEqProfile,
    pub(crate) kind: RmeRunKind,
}

#[derive(Debug, Clone)]
pub(crate) enum RmeRunKind {
    Adi2 {
        device_id: Adi2DeviceId,
        use_bass_treble: bool,
        target: Adi2WriteTarget,
    },
    TotalMix {
        osc_channel: usize,
    },
}

/// Print all available MIDI input/output ports (marking RME ADI-2 matches) and return.
pub(crate) fn display_rme_midi_ports() -> Result<()> {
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

fn adi2_device_label(id: Adi2DeviceId) -> &'static str {
    match id {
        Adi2DeviceId::Adi2Dac => "ADI-2 DAC",
        Adi2DeviceId::Adi2Pro => "ADI-2 Pro",
        Adi2DeviceId::Adi24Pro => "ADI-2/4 Pro",
    }
}

fn default_preset_name(args: &Args) -> String {
    let raw = args
        .rme_preset_name
        .as_deref()
        .or(args.speaker.as_deref())
        .or_else(|| {
            args.curve
                .as_deref()
                .and_then(|p| p.file_stem())
                .and_then(|s| s.to_str())
        })
        .unwrap_or("AUTOEQ");
    let sanitized = sanitize_preset_name(raw);
    if sanitized.is_empty() {
        "AUTOEQ".to_string()
    } else {
        sanitized
    }
}

fn resolve_adi2_target(args: &Args) -> Result<Adi2WriteTarget> {
    let mut target = match args.rme_target.as_deref() {
        Some(s) => s
            .parse::<Adi2WriteTarget>()
            .map_err(|e| anyhow!("invalid --rme-target '{s}': {e}"))?,
        None => {
            let channel = match args.loss {
                LossType::HeadphoneFlat | LossType::HeadphoneScore => Adi2OutputChannel::Phones12,
                _ => Adi2OutputChannel::LineOut,
            };
            Adi2WriteTarget::Live { channel }
        }
    };
    if let Adi2WriteTarget::Preset { name, .. } = &mut target {
        *name = Some(default_preset_name(args));
    }
    Ok(target)
}

/// Adjust `args` to match the selected RME hardware limits and build the active [`HardwareEqProfile`].
pub(crate) fn prepare_rme_adi2_config(args: &mut Args) -> Result<Option<RmeAdi2RunConfig>> {
    let Some(hw_target) = args.effective_hardware_target() else {
        return Ok(None);
    };

    if hw_target == CliHardwareTarget::RmeTotalMix {
        args.min_freq = args.min_freq.max(20.0);
        args.max_freq = args.max_freq.min(20_000.0);
        args.min_q = args.min_q.max(0.4);
        args.max_q = args.max_q.min(9.9);
        args.min_db = args.min_db.max(-20.0);
        args.max_db = args.max_db.min(20.0);
        let profile = totalmix_roomeq_profile(args.peq_model, args.num_filters)
            .map_err(|e| anyhow!("invalid RME TotalMix FX Room EQ config: {e}"))?;
        info!(
            "🎛️  RME TotalMix FX Room EQ mode: {} ({} bands, peq_model={})",
            profile.id,
            profile.bands.len(),
            args.peq_model
        );
        return Ok(Some(RmeAdi2RunConfig {
            profile,
            kind: RmeRunKind::TotalMix {
                osc_channel: args.rme_osc_channel,
            },
        }));
    }

    let device_id = match hw_target {
        CliHardwareTarget::RmeAdi2Dac => Adi2DeviceId::Adi2Dac,
        CliHardwareTarget::RmeAdi2Pro => Adi2DeviceId::Adi2Pro,
        CliHardwareTarget::RmeAdi24Pro => Adi2DeviceId::Adi24Pro,
        CliHardwareTarget::RmeTotalMix => unreachable!(),
    };

    let target = resolve_adi2_target(args)?;

    // Clamp scalar search bounds into ADI-2 hardware capabilities.
    args.min_freq = args.min_freq.max(20.0);
    args.max_freq = args.max_freq.min(20_000.0);
    args.min_q = args.min_q.max(0.5);
    args.max_q = args.max_q.min(9.9);
    args.min_db = args.min_db.max(-12.0);
    args.max_db = args.max_db.min(12.0);

    let use_bass_treble = !args.rme_no_bass_treble;
    let profile = if use_bass_treble {
        args.peq_model = PeqModel::PkLsHs;
        let mut p = adi2_dac_profile_7band();
        if args.num_filters < 7 {
            let n_peq = args.num_filters.saturating_sub(2);
            let mut bands = p.bands[..n_peq].to_vec();
            bands.push(p.bands[5].clone());
            bands.push(p.bands[6].clone());
            p.bands = bands;
        }
        p
    } else {
        if args.num_filters == 7 {
            info!("RME ADI-2 (--rme-no-bass-treble): using 5 PEQ bands instead of default 7");
            args.num_filters = 5;
        }
        let mut p = adi2_dac_profile_5band(args.peq_model)
            .map_err(|e| anyhow!("invalid RME ADI-2 5-band PEQ model: {e}"))?;
        if args.num_filters < 5 {
            if matches!(args.peq_model, PeqModel::LsPkHs | PeqModel::HpPkLp)
                && args.num_filters >= 2
            {
                let mut bands = p.bands[..args.num_filters - 1].to_vec();
                bands.push(p.bands[4].clone());
                p.bands = bands;
            } else {
                p.bands.truncate(args.num_filters);
            }
        }
        p
    };

    info!(
        "🎛️  RME {} mode: {} ({} bands, peq_model={}, target={})",
        adi2_device_label(device_id),
        profile.id,
        profile.bands.len(),
        args.peq_model,
        target
    );

    Ok(Some(RmeAdi2RunConfig {
        profile,
        kind: RmeRunKind::Adi2 {
            device_id,
            use_bass_treble,
            target,
        },
    }))
}

fn max_biquads_positive_gain_db(biquads: &[autoeq_core::iir::Biquad]) -> f64 {
    let freqs = ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 512);
    let weighted: Vec<(f64, autoeq_core::iir::Biquad)> =
        biquads.iter().map(|b| (1.0, b.clone())).collect();
    autoeq_core::iir::peq_spl(&freqs, &weighted)
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
}

/// Convert optimized parameters into RME hardware outputs (`.syx` / MIDI or `.tmreq` / OSC).
pub(crate) fn emit_rme_adi2_outputs(
    args: &Args,
    cfg: &RmeAdi2RunConfig,
    opt_params: &[f64],
    output_path: &Path,
) -> Result<()> {
    let biquads: Vec<autoeq_core::iir::Biquad> =
        autoeq::x2peq::x2peq(opt_params, args.sample_rate, args.effective_peq_model())
            .into_iter()
            .map(|(_, b)| b)
            .collect();

    match &cfg.kind {
        RmeRunKind::Adi2 {
            device_id,
            use_bass_treble,
            target,
        } => {
            let state = adi2_state_from_mono_biquads(&biquads, *use_bass_treble)
                .map_err(|e| anyhow!("failed to map optimized EQ to RME ADI-2 state: {e}"))?;

            info!("\n{}", state.format_summary());

            let peak_boost_db = adi2_max_positive_gain_db(&state, args.sample_rate);
            if peak_boost_db > 0.05 {
                warn!(
                    "RME {} has no digital preamp register. Peak EQ boost is +{:.1} dB — \
                     keep DAC volume <= -{:.1} dB to avoid digital clipping.",
                    adi2_device_label(*device_id),
                    peak_boost_db,
                    peak_boost_db
                );
            }

            let frames = encode_write_eq(*device_id, target, &state)
                .map_err(|e| anyhow!("failed to encode RME ADI-2 SysEx frames: {e}"))?;
            let syx_bytes = concat_syx(&frames);

            let syx_destination = args
                .rme_syx
                .clone()
                .or_else(|| args.output.as_ref().map(|_| output_path.with_extension("syx")));

            if let Some(syx_path) = syx_destination {
                if let Some(parent) = syx_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent).with_context(|| {
                        format!("failed to create directory for {}", syx_path.display())
                    })?;
                }
                std::fs::write(&syx_path, &syx_bytes).with_context(|| {
                    format!("failed to write RME ADI-2 SysEx to {}", syx_path.display())
                })?;
                info!(
                    "💾 Wrote RME {} SysEx ({} frames, {} bytes) to {}",
                    adi2_device_label(*device_id),
                    frames.len(),
                    syx_bytes.len(),
                    syx_path.display()
                );
            }

            if args.rme_dry_run {
                println!("{}", state.format_summary());
                println!(
                    "RME {} SysEx dry-run ({}, {} frames, {} bytes):",
                    adi2_device_label(*device_id),
                    target,
                    frames.len(),
                    syx_bytes.len()
                );
                println!("{}", format_sysex_hex(&frames));
                return Ok(());
            }

            if args.rme_midi_write {
                let transport = MidiManagerTransport::connect(args.rme_midi_port.as_deref())
                    .map_err(|e| anyhow!("failed to connect to RME ADI-2 MIDI port: {e}"))?;
                info!(
                    "🔌 Connected to RME ADI-2 MIDI (in='{}', out='{}')",
                    transport.input_port_name(),
                    transport.output_port_name()
                );
                let mut client = Adi2Client::new(transport, *device_id);
                let verify = !args.rme_no_verify;
                let report = client.write_eq(target, &state, verify).map_err(|e| {
                    anyhow!(
                        "failed to write EQ to RME {}: {e}",
                        adi2_device_label(*device_id)
                    )
                })?;
                info!(
                    "✅ Uploaded EQ to RME {} {} ({} frames, {} bytes, verified={})",
                    adi2_device_label(*device_id),
                    report.target,
                    report.frames_sent,
                    report.bytes_sent,
                    report.verified
                );
            }
        }
        RmeRunKind::TotalMix { osc_channel } => {
            let peak_boost_db = max_biquads_positive_gain_db(&biquads);
            let vol_cal_db = if peak_boost_db > 0.05 {
                (-peak_boost_db).clamp(-24.0, 0.0)
            } else {
                0.0
            };
            let ch = totalmix_channel_from_biquads("L", &biquads, 0.0, vol_cal_db)
                .map_err(|e| anyhow!("failed to map optimized EQ to RME TotalMix FX: {e}"))?;
            info!("\nRME TotalMix FX Room EQ:\n{}", ch.format_summary());

            let xml = encode_tmreq_preset(&ch, None)
                .map_err(|e| anyhow!("failed to encode TotalMix .tmreq XML: {e}"))?;
            let tmreq_dest = args.rme_tmreq.clone().or_else(|| {
                args.output
                    .as_ref()
                    .map(|_| output_path.with_extension("tmreq"))
            });
            if let Some(tmreq_path) = tmreq_dest {
                if let Some(parent) = tmreq_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent).with_context(|| {
                        format!("failed to create directory for {}", tmreq_path.display())
                    })?;
                }
                std::fs::write(&tmreq_path, &xml).with_context(|| {
                    format!("failed to write TotalMix .tmreq to {}", tmreq_path.display())
                })?;
                info!("💾 Wrote RME TotalMix FX Room EQ preset to {}", tmreq_path.display());
            }

            let osc_msgs = encode_totalmix_osc_messages(&ch, *osc_channel)
                .map_err(|e| anyhow!("failed to encode TotalMix OSC messages: {e}"))?;
            if args.rme_osc_dry_run {
                println!("RME TotalMix FX Global OSC dry-run -> {} (channel {}):", args.rme_osc_host, osc_channel);
                print!("{}", format_osc_messages(&osc_msgs));
                return Ok(());
            }
            if args.rme_osc_write {
                let socket = UdpSocket::bind("0.0.0.0:0")
                    .context("failed to bind local UDP socket for TotalMix FX OSC")?;
                socket
                    .connect(&args.rme_osc_host)
                    .with_context(|| format!("failed to connect UDP OSC socket to {}", args.rme_osc_host))?;
                for msg in &osc_msgs {
                    socket
                        .send(&msg.to_bytes())
                        .with_context(|| format!("failed to send OSC message {}", msg.address))?;
                }
                info!(
                    "✅ Sent {} TotalMix FX Global OSC messages to {} (output channel {})",
                    osc_msgs.len(),
                    args.rme_osc_host,
                    osc_channel
                );
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::validate_args;
    use autoeq_optim::optim::rme_totalmix::parse_tmreq_preset;
    use clap::Parser;
    use sotf_audio_player_midi::profiles::rme_adi2::{
        Adi2StateAssembler, decode_sysex_frame, split_syx,
    };

    #[test]
    fn cli_rme_flags_parse_and_validate() {
        for (hw, expected_hw) in [
            ("rme-adi2-dac", CliHardwareTarget::RmeAdi2Dac),
            ("rme-adi2-pro", CliHardwareTarget::RmeAdi2Pro),
            ("rme-adi2-4-pro", CliHardwareTarget::RmeAdi24Pro),
            ("rme-totalmix", CliHardwareTarget::RmeTotalMix),
        ] {
            let args = Args::try_parse_from(["autoeq", "--hardware-target", hw]).unwrap();
            assert_eq!(args.effective_hardware_target(), Some(expected_hw));
            validate_args(&args).unwrap();
        }

        let bad_target =
            Args::try_parse_from(["autoeq", "--rme-target", "preset:99"]).unwrap();
        assert!(validate_args(&bad_target).is_err());

        let bad_name_on_live = Args::try_parse_from([
            "autoeq",
            "--rme-target",
            "phones",
            "--rme-preset-name",
            "HD650",
        ])
        .unwrap();
        assert!(validate_args(&bad_name_on_live).is_err());

        let too_many_adi2 = Args::try_parse_from([
            "autoeq",
            "--hardware-target",
            "rme-adi2-pro",
            "-n",
            "10",
        ])
        .unwrap();
        assert!(validate_args(&too_many_adi2).is_err());

        let too_many_tm = Args::try_parse_from([
            "autoeq",
            "--hardware-target",
            "rme-totalmix",
            "-n",
            "10",
        ])
        .unwrap();
        assert!(validate_args(&too_many_tm).is_err());
    }

    #[test]
    fn prepare_and_emit_syx_roundtrips_for_adi2_pro() {
        let tmp = tempfile::tempdir().unwrap();
        let syx_path = tmp.path().join("hd650_pro.syx");
        let out_path = tmp.path().join("out");

        let mut args = Args::try_parse_from([
            "autoeq",
            "--hardware-target",
            "rme-adi2-pro",
            "--loss",
            "headphone-flat",
            "--rme-syx",
            syx_path.to_str().unwrap(),
            "--rme-target",
            "preset:5",
            "--rme-preset-name",
            "HD650",
            "--rme-dry-run",
        ])
        .unwrap();
        validate_args(&args).unwrap();
        let cfg = prepare_rme_adi2_config(&mut args).unwrap().unwrap();
        assert_eq!(args.peq_model, PeqModel::PkLsHs);
        assert_eq!(cfg.profile.bands.len(), 7);

        let x = vec![
            60.0_f64.log10(), 2.0, -4.0,
            150.0_f64.log10(), 3.5, -2.5,
            500.0_f64.log10(), 1.2, 1.5,
            2_500.0_f64.log10(), 2.0, -3.0,
            6_000.0_f64.log10(), 1.8, 2.0,
            80.0_f64.log10(), 0.7, 3.5,
            7_000.0_f64.log10(), 0.8, -1.5,
        ];
        emit_rme_adi2_outputs(&args, &cfg, &x, &out_path).unwrap();

        let bytes = std::fs::read(&syx_path).unwrap();
        let frames = split_syx(&bytes).unwrap();
        // Verify DeviceID byte == 0x72 (ADI-2 Pro)!
        assert_eq!(frames[0][4], 0x72);
        let target = Adi2WriteTarget::Preset {
            slot: 5,
            name: Some("HD650".into()),
        };
        let mut asm = Adi2StateAssembler::new(target);
        for f in &frames {
            asm.feed(&decode_sysex_frame(f).unwrap());
        }
        let decoded = asm.finish().unwrap();
        assert_eq!(asm.preset_name(), Some("HD650"));
        assert_eq!(decoded.left.bands[0].freq_hz, 60);
        let bt = decoded.bass_treble.unwrap();
        assert_eq!(bt.bass.freq_hz, 80);
        assert_eq!(bt.treble.freq_hz, 7_000);
    }

    #[test]
    fn prepare_and_emit_totalmix_tmreq_and_osc_dry_run() {
        let tmp = tempfile::tempdir().unwrap();
        let tmreq_path = tmp.path().join("ufx_plus.tmreq");
        let out_path = tmp.path().join("out");

        let mut args = Args::try_parse_from([
            "autoeq",
            "--hardware-target",
            "rme-totalmix",
            "-n",
            "9",
            "--peq-model",
            "ls-pk-hs",
            "--rme-tmreq",
            tmreq_path.to_str().unwrap(),
            "--rme-osc-channel",
            "3",
            "--rme-osc-dry-run",
        ])
        .unwrap();
        validate_args(&args).unwrap();
        let cfg = prepare_rme_adi2_config(&mut args).unwrap().unwrap();
        assert_eq!(cfg.profile.bands.len(), 9);

        let x = vec![
            60.0_f64.log10(), 0.8, 2.0,
            100.0_f64.log10(), 4.0, -5.5,
            200.0_f64.log10(), 3.0, -3.0,
            400.0_f64.log10(), 2.0, 1.0,
            800.0_f64.log10(), 1.5, -1.5,
            1_500.0_f64.log10(), 2.0, 0.5,
            3_000.0_f64.log10(), 1.8, -2.0,
            5_000.0_f64.log10(), 2.2, 1.0,
            8_000.0_f64.log10(), 0.9, -1.0,
        ];
        emit_rme_adi2_outputs(&args, &cfg, &x, &out_path).unwrap();

        let xml = std::fs::read_to_string(&tmreq_path).unwrap();
        let (dec_l, dec_r) = parse_tmreq_preset(&xml).unwrap();
        assert!(dec_r.is_none());
        assert_eq!(dec_l.bands[0].freq_hz, 60);
        assert_eq!(dec_l.bands[8].freq_hz, 8_000);
    }
}
