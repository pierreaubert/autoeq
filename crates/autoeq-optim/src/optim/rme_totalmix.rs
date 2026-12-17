//! RME TotalMix FX Room EQ hardware profile, `.tmreq` preset codec, and Global OSC encoder.
//!
//! Covers all RME interfaces equipped with DSP Room EQ (TotalMix FX v1.90+ / v1.96+):
//! Fireface UFX+, UFX II, UFX III, UCX II, 802 FS, MADIface XT II, and HDSPe MADI FX (v2).
//!
//! Hardware DSP limits per output channel (up to 20 mono / 10 stereo channels):
//! - 9-band PEQ (`20..=20000 Hz`, `1 Hz` step; `Q 0.4..=9.9`, `0.1` step; `Gain -20.0..=+20.0 dB`, `0.1 dB` step)
//! - Band 1: Peak (`0`), Low Shelf (`1`), Low Pass (`2`), High Pass (`3`)
//! - Bands 2–7: Peak (`0`) only
//! - Bands 8–9: Peak (`0`), High Shelf (`1`), Low Pass (`2`), High Pass (`3`)
//! - Per-channel Delay: `0.00..=42.00 ms` (`0.01 ms` step)
//! - Per-channel Volume Calibration (`Chan Gain`): `-24.0..=+3.0 dB` (`0.1 dB` step)

use autoeq_core::PeqModel;
use autoeq_core::hardware_eq::{FreqQuantization, HardwareBandSpec, HardwareEqProfile};
use autoeq_core::iir::{Biquad, BiquadFilterType};
use std::fmt::Write as FmtWrite;

/// Maximum number of simultaneous Room EQ mono output channels on TotalMix FX DSP.
pub const TOTALMIX_MAX_CHANNELS: usize = 20;
/// Maximum per-channel Room EQ delay in milliseconds (`0.00..=42.00 ms`, `0.01 ms` step).
pub const TOTALMIX_MAX_DELAY_MS: f64 = 42.0;
/// Minimum per-channel Volume Calibration in dB.
pub const TOTALMIX_MIN_VOL_CAL_DB: f64 = -24.0;
/// Maximum per-channel Volume Calibration in dB.
pub const TOTALMIX_MAX_VOL_CAL_DB: f64 = 3.0;

/// Filter shape selector for TotalMix FX Room EQ Bands 1, 8, and 9.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TotalMixBandType {
    /// Bell / parametric peak (`0.00`)
    Peak = 0,
    /// Low shelf on Band 1, High shelf on Bands 8–9 (`1.00`)
    Shelf = 1,
    /// 12 dB/oct Low Pass (`2.00`)
    LowPass = 2,
    /// 12 dB/oct High Pass (`3.00`)
    HighPass = 3,
}

impl TotalMixBandType {
    #[must_use]
    pub fn as_wire(self) -> u8 {
        self as u8
    }

    pub fn from_wire(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Peak),
            1 => Ok(Self::Shelf),
            2 => Ok(Self::LowPass),
            3 => Ok(Self::HighPass),
            other => Err(format!("invalid TotalMix Room EQ band type {other} (expected 0..=3)")),
        }
    }
}

/// One quantized TotalMix FX Room EQ band (`1..=9`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TotalMixBand {
    pub band_type: TotalMixBandType,
    pub freq_hz: u16,
    /// Q in tenths (`4..=99`, i.e. `0.4..=9.9`).
    pub q_tenths: u8,
    /// Gain in tenths of a dB (`-200..=200`, i.e. `-20.0..=+20.0 dB`).
    pub gain_tenths_db: i16,
}

impl Default for TotalMixBand {
    fn default() -> Self {
        Self {
            band_type: TotalMixBandType::Peak,
            freq_hz: 1_000,
            q_tenths: 10,
            gain_tenths_db: 0,
        }
    }
}

impl TotalMixBand {
    #[must_use]
    pub fn new(band_type: TotalMixBandType, freq_hz: u16, q_tenths: u8, gain_tenths_db: i16) -> Self {
        Self {
            band_type,
            freq_hz,
            q_tenths,
            gain_tenths_db,
        }
    }

    #[must_use]
    pub fn q(self) -> f64 {
        f64::from(self.q_tenths) * 0.1
    }

    #[must_use]
    pub fn gain_db(self) -> f64 {
        f64::from(self.gain_tenths_db) * 0.1
    }

    pub fn validate(self, slot_1_based: usize) -> Result<(), String> {
        if !(1..=9).contains(&slot_1_based) {
            return Err(format!("TotalMix band slot must be 1..=9, got {slot_1_based}"));
        }
        if (2..=7).contains(&slot_1_based) && self.band_type != TotalMixBandType::Peak {
            return Err(format!(
                "TotalMix Room EQ Band {slot_1_based} supports Peak only, got {:?}",
                self.band_type
            ));
        }
        if !(20..=20_000).contains(&self.freq_hz) {
            return Err(format!(
                "TotalMix Band {slot_1_based} frequency {} Hz out of 20..=20000 Hz",
                self.freq_hz
            ));
        }
        if !(4..=99).contains(&self.q_tenths) {
            return Err(format!(
                "TotalMix Band {slot_1_based} Q {:.1} out of 0.4..=9.9",
                self.q()
            ));
        }
        if !(-200..=200).contains(&self.gain_tenths_db) {
            return Err(format!(
                "TotalMix Band {slot_1_based} gain {:+.1} dB out of -20.0..=+20.0 dB",
                self.gain_db()
            ));
        }
        Ok(())
    }
}

/// Complete Room EQ state for one TotalMix FX output channel.
#[derive(Debug, Clone, PartialEq)]
pub struct TotalMixChannelEq {
    pub channel_name: String,
    pub enabled: bool,
    /// Alignment delay in hundredths of a millisecond (`0..=4200`, i.e. `0.00..=42.00 ms`).
    pub delay_hundredths_ms: u16,
    /// Volume calibration (`Chan Gain`) in tenths of a dB (`-240..=30`, i.e. `-24.0..=+3.0 dB`).
    pub vol_cal_tenths_db: i16,
    pub bands: [TotalMixBand; 9],
}

impl Default for TotalMixChannelEq {
    fn default() -> Self {
        let default_freqs: [u16; 9] = [50, 100, 200, 400, 800, 1_600, 3_200, 6_400, 12_000];
        let mut bands = [TotalMixBand::default(); 9];
        for (b, f) in bands.iter_mut().zip(default_freqs) {
            b.freq_hz = f;
        }
        Self {
            channel_name: "L".into(),
            enabled: true,
            delay_hundredths_ms: 0,
            vol_cal_tenths_db: 0,
            bands,
        }
    }
}

impl TotalMixChannelEq {
    #[must_use]
    pub fn delay_ms(&self) -> f64 {
        f64::from(self.delay_hundredths_ms) * 0.01
    }

    #[must_use]
    pub fn vol_cal_db(&self) -> f64 {
        f64::from(self.vol_cal_tenths_db) * 0.1
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.delay_hundredths_ms > 4_200 {
            return Err(format!(
                "TotalMix channel '{}' delay {:.2} ms exceeds 42.00 ms maximum",
                self.channel_name,
                self.delay_ms()
            ));
        }
        if !(-240..=30).contains(&self.vol_cal_tenths_db) {
            return Err(format!(
                "TotalMix channel '{}' volume calibration {:+.1} dB out of -24.0..=+3.0 dB",
                self.channel_name,
                self.vol_cal_db()
            ));
        }
        for (i, band) in self.bands.iter().enumerate() {
            band.validate(i + 1)?;
        }
        Ok(())
    }

    /// Format a compact human-readable table for terminal logging.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = format!(
            "  [{}] enabled={} delay={:.2} ms vol_cal={:+.1} dB\n",
            self.channel_name,
            if self.enabled { "ON" } else { "OFF" },
            self.delay_ms(),
            self.vol_cal_db(),
        );
        for (i, b) in self.bands.iter().enumerate() {
            let tag = match (i + 1, b.band_type) {
                (_, TotalMixBandType::Peak) => "PK",
                (1, TotalMixBandType::Shelf) => "LS",
                (_, TotalMixBandType::Shelf) => "HS",
                (_, TotalMixBandType::LowPass) => "LP",
                (_, TotalMixBandType::HighPass) => "HP",
            };
            let _ = writeln!(
                out,
                "    Band {}: {:2} {:5} Hz  Q {:3.1}  {:+5.1} dB",
                i + 1,
                tag,
                b.freq_hz,
                b.q(),
                b.gain_db()
            );
        }
        out
    }
}

/// Complete multi-channel TotalMix FX Room EQ state (1..=20 channels).
#[derive(Debug, Clone, PartialEq)]
pub struct TotalMixRoomEqState {
    pub channels: Vec<TotalMixChannelEq>,
}

impl TotalMixRoomEqState {
    pub fn validate(&self) -> Result<(), String> {
        if self.channels.is_empty() || self.channels.len() > TOTALMIX_MAX_CHANNELS {
            return Err(format!(
                "TotalMix Room EQ supports 1..={TOTALMIX_MAX_CHANNELS} channels, got {}",
                self.channels.len()
            ));
        }
        for ch in &self.channels {
            ch.validate()?;
        }
        Ok(())
    }

    #[must_use]
    pub fn format_summary(&self) -> String {
        let mut out = format!(
            "RME TotalMix FX Room EQ ({} channel{}):\n",
            self.channels.len(),
            if self.channels.len() == 1 { "" } else { "s" }
        );
        for ch in &self.channels {
            out.push_str(&ch.format_summary());
        }
        out
    }
}

fn totalmix_band_spec(
    slot: usize,
    allowed_types: Vec<BiquadFilterType>,
    variable_shelf_q: bool,
) -> HardwareBandSpec {
    HardwareBandSpec {
        label: format!("TotalMix Band {slot}"),
        allowed_types,
        freq_min_hz: 20.0,
        freq_max_hz: 20_000.0,
        freq_quantization: FreqQuantization::PiecewiseLinear(vec![(20_000.0, 1.0)]),
        q_min: 0.4,
        q_max: 9.9,
        q_step: Some(0.1),
        gain_min_db: -20.0,
        gain_max_db: 20.0,
        gain_step_db: Some(0.1),
        variable_shelf_q,
    }
}

/// Build the TotalMix FX 9-band (or fewer, `1..=9`) Room EQ [`HardwareEqProfile`].
///
/// Supported PEQ models: `pk`, `ls-pk`, `ls-pk-hs`, `pk-ls-hs`, `hp-pk`, `hp-pk-lp`.
pub fn totalmix_roomeq_profile(
    peq_model: PeqModel,
    num_filters: usize,
) -> Result<HardwareEqProfile, String> {
    if !(1..=9).contains(&num_filters) {
        return Err(format!(
            "RME TotalMix FX Room EQ supports 1..=9 filters per channel, got {num_filters}"
        ));
    }
    let mut bands = Vec::with_capacity(num_filters);
    match peq_model {
        PeqModel::Pk => {
            for i in 0..num_filters {
                bands.push(totalmix_band_spec(i + 1, vec![BiquadFilterType::Peak], false));
            }
        }
        PeqModel::LsPk => {
            bands.push(totalmix_band_spec(1, vec![BiquadFilterType::Lowshelf], true));
            for i in 1..num_filters {
                bands.push(totalmix_band_spec(i + 1, vec![BiquadFilterType::Peak], false));
            }
        }
        PeqModel::LsPkHs => {
            if num_filters < 2 {
                return Err("ls-pk-hs on TotalMix FX requires at least 2 filters".into());
            }
            bands.push(totalmix_band_spec(1, vec![BiquadFilterType::Lowshelf], true));
            for i in 1..num_filters - 1 {
                bands.push(totalmix_band_spec(i + 1, vec![BiquadFilterType::Peak], false));
            }
            bands.push(totalmix_band_spec(
                num_filters,
                vec![BiquadFilterType::Highshelf],
                true,
            ));
        }
        PeqModel::PkLsHs => {
            if num_filters < 2 {
                return Err("pk-ls-hs on TotalMix FX requires at least 2 filters".into());
            }
            let n_pk = num_filters - 2;
            for i in 0..n_pk {
                bands.push(totalmix_band_spec(i + 1, vec![BiquadFilterType::Peak], false));
            }
            bands.push(totalmix_band_spec(
                n_pk + 1,
                vec![BiquadFilterType::Lowshelf],
                true,
            ));
            bands.push(totalmix_band_spec(
                n_pk + 2,
                vec![BiquadFilterType::Highshelf],
                true,
            ));
        }
        PeqModel::HpPk => {
            bands.push(totalmix_band_spec(
                1,
                vec![BiquadFilterType::HighpassVariableQ],
                false,
            ));
            for i in 1..num_filters {
                bands.push(totalmix_band_spec(i + 1, vec![BiquadFilterType::Peak], false));
            }
        }
        PeqModel::HpPkLp => {
            if num_filters < 2 {
                return Err("hp-pk-lp on TotalMix FX requires at least 2 filters".into());
            }
            bands.push(totalmix_band_spec(
                1,
                vec![BiquadFilterType::HighpassVariableQ],
                false,
            ));
            for i in 1..num_filters - 1 {
                bands.push(totalmix_band_spec(i + 1, vec![BiquadFilterType::Peak], false));
            }
            bands.push(totalmix_band_spec(
                num_filters,
                vec![BiquadFilterType::Lowpass],
                false,
            ));
        }
        other => {
            return Err(format!(
                "RME TotalMix FX Room EQ does not support peq_model '{other}'; use pk, ls-pk, ls-pk-hs, pk-ls-hs, hp-pk, or hp-pk-lp"
            ));
        }
    }
    Ok(HardwareEqProfile {
        id: format!("rme-totalmix-{num_filters}band-{peq_model}"),
        peq_model,
        bands,
    })
}

fn quantize_band(b: &Biquad, band_type: TotalMixBandType) -> Result<TotalMixBand, String> {
    if !b.freq.is_finite() || !b.q.is_finite() || !b.db_gain.is_finite() {
        return Err("non-finite biquad parameter cannot be mapped to RME TotalMix FX".into());
    }
    if b.freq < 20.0 - 1e-3 || b.freq > 20_000.0 + 1e-3 {
        return Err(format!(
            "filter frequency {:.2} Hz is outside TotalMix FX range 20..=20000 Hz",
            b.freq
        ));
    }
    if b.q < 0.4 - 1e-3 || b.q > 9.9 + 1e-3 {
        return Err(format!(
            "filter Q {:.3} is outside TotalMix FX range 0.4..=9.9",
            b.q
        ));
    }
    let is_pass = matches!(
        band_type,
        TotalMixBandType::LowPass | TotalMixBandType::HighPass
    );
    if !is_pass && (b.db_gain < -20.0 - 1e-3 || b.db_gain > 20.0 + 1e-3) {
        return Err(format!(
            "filter gain {:+.2} dB is outside TotalMix FX range -20.0..=+20.0 dB",
            b.db_gain
        ));
    }
    let freq_hz = b.freq.round().clamp(20.0, 20_000.0) as u16;
    let q_tenths = (b.q * 10.0).round().clamp(4.0, 99.0) as u8;
    let gain_tenths_db = if is_pass {
        0
    } else {
        (b.db_gain * 10.0).round().clamp(-200.0, 200.0) as i16
    };
    Ok(TotalMixBand::new(band_type, freq_hz, q_tenths, gain_tenths_db))
}

/// Map up to 9 biquads + per-channel delay (`0..=42 ms`) + volume calibration (`-24..=+3 dB`)
/// onto one [`TotalMixChannelEq`].
///
/// Automatically routes:
/// - `Lowshelf` -> Band 1 (`Shelf`)
/// - `Highshelf` -> Band 8 or Band 9 (`Shelf`)
/// - `Highpass` / `HighpassVariableQ` -> Band 1, Band 8, or Band 9 (`HighPass`)
/// - `Lowpass` -> Band 9, Band 8, or Band 1 (`LowPass`)
/// - `Peak` -> remaining slots sorted by ascending frequency
pub fn totalmix_channel_from_biquads(
    channel_name: impl Into<String>,
    filters: &[Biquad],
    delay_ms: f64,
    vol_cal_db: f64,
) -> Result<TotalMixChannelEq, String> {
    let channel_name = channel_name.into();
    if filters.len() > 9 {
        return Err(format!(
            "RME TotalMix FX Room EQ supports at most 9 bands per channel, got {} on '{channel_name}'",
            filters.len()
        ));
    }
    if !delay_ms.is_finite() || delay_ms < -1e-6 || delay_ms > TOTALMIX_MAX_DELAY_MS + 1e-6 {
        return Err(format!(
            "TotalMix FX delay {:.3} ms on '{channel_name}' is outside 0.00..=42.00 ms",
            delay_ms
        ));
    }
    if !vol_cal_db.is_finite()
        || vol_cal_db < TOTALMIX_MIN_VOL_CAL_DB - 1e-3
        || vol_cal_db > TOTALMIX_MAX_VOL_CAL_DB + 1e-3
    {
        return Err(format!(
            "TotalMix FX volume calibration {:+.2} dB on '{channel_name}' is outside -24.0..=+3.0 dB",
            vol_cal_db
        ));
    }

    let mut slots: [Option<TotalMixBand>; 9] = [None; 9];
    let mut peaks: Vec<&Biquad> = Vec::new();
    let mut non_peaks_hp: Vec<&Biquad> = Vec::new();
    let mut non_peaks_lp: Vec<&Biquad> = Vec::new();
    let mut low_shelves: Vec<&Biquad> = Vec::new();
    let mut high_shelves: Vec<&Biquad> = Vec::new();

    for f in filters {
        match f.filter_type {
            BiquadFilterType::Peak | BiquadFilterType::PeakMatched => peaks.push(f),
            BiquadFilterType::Lowshelf => low_shelves.push(f),
            BiquadFilterType::Highshelf => high_shelves.push(f),
            BiquadFilterType::Highpass | BiquadFilterType::HighpassVariableQ => {
                non_peaks_hp.push(f)
            }
            BiquadFilterType::Lowpass => non_peaks_lp.push(f),
            other => {
                return Err(format!(
                    "RME TotalMix FX Room EQ does not support filter type '{other:?}' on '{channel_name}'"
                ));
            }
        }
    }

    // Place LowShelf on Band 1 (slot 0).
    for ls in low_shelves {
        if slots[0].is_some() {
            return Err(format!(
                "RME TotalMix FX Room EQ supports at most one LowShelf (Band 1) on '{channel_name}'"
            ));
        }
        slots[0] = Some(quantize_band(ls, TotalMixBandType::Shelf)?);
    }

    // Place HighShelf on Band 9 (slot 8) then Band 8 (slot 7).
    for hs in high_shelves {
        let target = [8usize, 7].into_iter().find(|&idx| slots[idx].is_none());
        let Some(idx) = target else {
            return Err(format!(
                "RME TotalMix FX Room EQ supports HighShelf only on Bands 8–9 on '{channel_name}'"
            ));
        };
        slots[idx] = Some(quantize_band(hs, TotalMixBandType::Shelf)?);
    }

    // Place HighPass on Band 1, then Band 8, then Band 9.
    for hp in non_peaks_hp {
        let target = [0usize, 7, 8].into_iter().find(|&idx| slots[idx].is_none());
        let Some(idx) = target else {
            return Err(format!(
                "RME TotalMix FX Room EQ ran out of multi-mode slots (Bands 1, 8, 9) for HighPass on '{channel_name}'"
            ));
        };
        slots[idx] = Some(quantize_band(hp, TotalMixBandType::HighPass)?);
    }

    // Place LowPass on Band 9, then Band 8, then Band 1.
    for lp in non_peaks_lp {
        let target = [8usize, 7, 0].into_iter().find(|&idx| slots[idx].is_none());
        let Some(idx) = target else {
            return Err(format!(
                "RME TotalMix FX Room EQ ran out of multi-mode slots (Bands 1, 8, 9) for LowPass on '{channel_name}'"
            ));
        };
        slots[idx] = Some(quantize_band(lp, TotalMixBandType::LowPass)?);
    }

    peaks.sort_by(|a, b| a.freq.total_cmp(&b.freq));
    for p in peaks {
        let Some(idx) = (0..9).find(|&i| slots[i].is_none()) else {
            return Err(format!(
                "RME TotalMix FX Room EQ exceeded 9 bands on '{channel_name}'"
            ));
        };
        slots[idx] = Some(quantize_band(p, TotalMixBandType::Peak)?);
    }

    let mut eq = TotalMixChannelEq {
        channel_name,
        enabled: true,
        delay_hundredths_ms: (delay_ms.max(0.0) * 100.0).round().clamp(0.0, 4_200.0) as u16,
        vol_cal_tenths_db: (vol_cal_db * 10.0).round().clamp(-240.0, 30.0) as i16,
        ..Default::default()
    };
    for (i, slot) in slots.into_iter().enumerate() {
        if let Some(band) = slot {
            eq.bands[i] = band;
        }
    }
    eq.validate()?;
    Ok(eq)
}

fn write_tmreq_channel_block(out: &mut String, tag: &str, ch: &TotalMixChannelEq) {
    let _ = writeln!(out, "  <{tag}>");
    let _ = writeln!(out, "    <Params>");
    let _ = writeln!(out, "      <val e=\"REQ Enable\" v=\"{:.2},\"/>", if ch.enabled { 1.0 } else { 0.0 });
    let _ = writeln!(out, "      <val e=\"REQ Delay\" v=\"{:.2},\"/>", ch.delay_ms());
    // Note TotalMix FX naming quirk: Band 1 has no space (`REQ Band1Type`),
    // while Bands 8 and 9 have a space (`REQ Band8 Type`, `REQ Band9 Type`).
    let _ = writeln!(
        out,
        "      <val e=\"REQ Band1Type\" v=\"{:.2},\"/>",
        f64::from(ch.bands[0].band_type.as_wire())
    );
    for (i, b) in ch.bands.iter().enumerate() {
        let n = i + 1;
        if n == 8 || n == 9 {
            let _ = writeln!(
                out,
                "      <val e=\"REQ Band{n} Type\" v=\"{:.2},\"/>",
                f64::from(b.band_type.as_wire())
            );
        }
        let _ = writeln!(out, "      <val e=\"REQ Band{n} Freq\" v=\"{:.2},\"/>", f64::from(b.freq_hz));
        let _ = writeln!(out, "      <val e=\"REQ Band{n} Q\" v=\"{:.2},\"/>", b.q());
        let _ = writeln!(out, "      <val e=\"REQ Band{n} Gain\" v=\"{:.2},\"/>", b.gain_db());
    }
    let _ = writeln!(out, "      <val e=\"Chan Gain\" v=\"{:.2},\"/>", ch.vol_cal_db());
    let _ = writeln!(out, "    </Params>");
    let _ = writeln!(out, "  </{tag}>");
}

/// Encode 1 (mono) or 2 (stereo L/R) channels into an RME TotalMix FX `.tmreq` preset XML string.
pub fn encode_tmreq_preset(
    left: &TotalMixChannelEq,
    right: Option<&TotalMixChannelEq>,
) -> Result<String, String> {
    left.validate()?;
    if let Some(r) = right {
        r.validate()?;
    }
    let mut out = String::from("<Preset>\n");
    write_tmreq_channel_block(&mut out, "Room EQ L", left);
    if let Some(r) = right {
        write_tmreq_channel_block(&mut out, "Room EQ R", r);
    }
    out.push_str("</Preset>\n");
    Ok(out)
}

/// Parse an RME TotalMix FX `.tmreq` preset XML string back into `(left, optional_right)`.
pub fn parse_tmreq_preset(xml: &str) -> Result<(TotalMixChannelEq, Option<TotalMixChannelEq>), String> {
    let parse_block = |tag: &str, name: &str| -> Result<Option<TotalMixChannelEq>, String> {
        let open = format!("<{tag}>");
        let close = format!("</{tag}>");
        let Some(start) = xml.find(&open) else {
            return Ok(None);
        };
        let rest = &xml[start + open.len()..];
        let Some(end) = rest.find(&close) else {
            return Err(format!("missing closing tag </{tag}> in .tmreq"));
        };
        let body = &rest[..end];
        let mut ch = TotalMixChannelEq {
            channel_name: name.into(),
            ..Default::default()
        };
        for line in body.lines() {
            let line = line.trim();
            let Some(e_start) = line.find("e=\"") else {
                continue;
            };
            let after_e = &line[e_start + 3..];
            let Some(e_end) = after_e.find('"') else {
                continue;
            };
            let key = &after_e[..e_end];
            let Some(v_start) = after_e.find("v=\"") else {
                continue;
            };
            let after_v = &after_e[v_start + 3..];
            let Some(v_end) = after_v.find('"') else {
                continue;
            };
            let val_str = after_v[..v_end].trim().trim_end_matches(',');
            let val: f64 = val_str
                .parse()
                .map_err(|_| format!("invalid numeric value '{val_str}' for '{key}'"))?;

            match key {
                "REQ Enable" => ch.enabled = val >= 0.5,
                "REQ Delay" => {
                    ch.delay_hundredths_ms = (val * 100.0).round().clamp(0.0, 4_200.0) as u16;
                }
                "Chan Gain" => {
                    ch.vol_cal_tenths_db = (val * 10.0).round().clamp(-240.0, 30.0) as i16;
                }
                "REQ Band1Type" => {
                    ch.bands[0].band_type = TotalMixBandType::from_wire(val.round() as u8)?;
                }
                other if other.starts_with("REQ Band") => {
                    let tail = &other["REQ Band".len()..];
                    let Some(digit_ch) = tail.chars().next() else {
                        continue;
                    };
                    let Some(band_num) = digit_ch.to_digit(10).map(|d| d as usize) else {
                        continue;
                    };
                    if !(1..=9).contains(&band_num) {
                        continue;
                    }
                    let field = tail[1..].trim();
                    let band = &mut ch.bands[band_num - 1];
                    match field {
                        "Type" => band.band_type = TotalMixBandType::from_wire(val.round() as u8)?,
                        "Freq" => band.freq_hz = val.round().clamp(20.0, 20_000.0) as u16,
                        "Q" => band.q_tenths = (val * 10.0).round().clamp(4.0, 99.0) as u8,
                        "Gain" => band.gain_tenths_db = (val * 10.0).round().clamp(-200.0, 200.0) as i16,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        ch.validate()?;
        Ok(Some(ch))
    };

    let left = parse_block("Room EQ L", "L")?
        .ok_or_else(|| "missing <Room EQ L> section in .tmreq preset".to_string())?;
    let right = parse_block("Room EQ R", "R")?;
    Ok((left, right))
}

/// One OSC message (address + single scalar argument) targeting RME TotalMix FX Global OSC.
#[derive(Debug, Clone, PartialEq)]
pub struct OscMessage {
    pub address: String,
    pub value: OscArg,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OscArg {
    Float(f32),
    Int(i32),
}

fn push_osc_padded_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(s.as_bytes());
    buf.push(0);
    while !buf.len().is_multiple_of(4) {
        buf.push(0);
    }
}

impl OscMessage {
    /// Encode this message as an OSC 1.0 datagram (RFC-compliant 4-byte aligned binary payload).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.address.len() + 12);
        push_osc_padded_str(&mut out, &self.address);
        match self.value {
            OscArg::Float(f) => {
                push_osc_padded_str(&mut out, ",f");
                out.extend_from_slice(&f.to_be_bytes());
            }
            OscArg::Int(i) => {
                push_osc_padded_str(&mut out, ",i");
                out.extend_from_slice(&i.to_be_bytes());
            }
        }
        out
    }
}

/// Build the sequence of TotalMix FX Global OSC messages to write one channel's
/// 9-band Room EQ, delay, and volume calibration to 1-based hardware output `output_ch` (`1..=20`).
pub fn encode_totalmix_osc_messages(
    ch: &TotalMixChannelEq,
    output_ch: usize,
) -> Result<Vec<OscMessage>, String> {
    if !(1..=TOTALMIX_MAX_CHANNELS).contains(&output_ch) {
        return Err(format!(
            "TotalMix FX output channel index must be 1..={TOTALMIX_MAX_CHANNELS}, got {output_ch}"
        ));
    }
    ch.validate()?;
    let prefix = format!("/output/{output_ch}");
    let mut msgs = Vec::with_capacity(34);
    msgs.push(OscMessage {
        address: format!("{prefix}/roomeq/enabled"),
        value: OscArg::Float(if ch.enabled { 1.0 } else { 0.0 }),
    });
    msgs.push(OscMessage {
        address: format!("{prefix}/roomeq/delay"),
        value: OscArg::Float(ch.delay_ms() as f32),
    });
    msgs.push(OscMessage {
        address: format!("{prefix}/volumecal"),
        value: OscArg::Float(ch.vol_cal_db() as f32),
    });
    for (i, b) in ch.bands.iter().enumerate() {
        let n = i + 1;
        if n == 1 || n == 8 || n == 9 {
            msgs.push(OscMessage {
                address: format!("{prefix}/roomeq/band{n}type"),
                value: OscArg::Int(i32::from(b.band_type.as_wire())),
            });
        }
        msgs.push(OscMessage {
            address: format!("{prefix}/roomeq/band{n}freq"),
            value: OscArg::Float(f32::from(b.freq_hz)),
        });
        msgs.push(OscMessage {
            address: format!("{prefix}/roomeq/band{n}q"),
            value: OscArg::Float(b.q() as f32),
        });
        msgs.push(OscMessage {
            address: format!("{prefix}/roomeq/band{n}gain"),
            value: OscArg::Float(b.gain_db() as f32),
        });
    }
    Ok(msgs)
}

/// Format OSC messages as human-readable lines for `--rme-osc-dry-run`.
#[must_use]
pub fn format_osc_messages(messages: &[OscMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        match m.value {
            OscArg::Float(v) => {
                let _ = writeln!(out, "{}  {v:.2}", m.address);
            }
            OscArg::Int(v) => {
                let _ = writeln!(out, "{}  {v}", m.address);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totalmix_9band_profile_and_tmreq_roundtrip() {
        let profile = totalmix_roomeq_profile(PeqModel::LsPkHs, 9).unwrap();
        assert_eq!(profile.bands.len(), 9);
        assert_eq!(profile.bands[0].allowed_types, vec![BiquadFilterType::Lowshelf]);
        assert_eq!(profile.bands[8].allowed_types, vec![BiquadFilterType::Highshelf]);

        let left_biquads = vec![
            Biquad::new(BiquadFilterType::Lowshelf, 65.0, 48_000.0, 0.7, 2.5),
            Biquad::new(BiquadFilterType::Peak, 110.0, 48_000.0, 4.5, -7.2),
            Biquad::new(BiquadFilterType::Peak, 240.0, 48_000.0, 2.1, -3.4),
            Biquad::new(BiquadFilterType::Peak, 850.0, 48_000.0, 1.4, 1.8),
            Biquad::new(BiquadFilterType::Highshelf, 6_000.0, 48_000.0, 0.8, -1.5),
            Biquad::new(BiquadFilterType::Lowpass, 18_000.0, 48_000.0, 0.7, 0.0),
        ];
        let right_biquads = vec![
            Biquad::new(BiquadFilterType::HighpassVariableQ, 35.0, 48_000.0, 0.7, 0.0),
            Biquad::new(BiquadFilterType::Peak, 92.0, 48_000.0, 5.0, -6.0),
        ];

        let left = totalmix_channel_from_biquads("L", &left_biquads, 1.25, -2.5).unwrap();
        let right = totalmix_channel_from_biquads("R", &right_biquads, 0.0, 0.0).unwrap();

        assert_eq!(left.bands[0].band_type, TotalMixBandType::Shelf);
        assert_eq!(left.bands[8].band_type, TotalMixBandType::Shelf);
        assert_eq!(left.bands[7].band_type, TotalMixBandType::LowPass);
        assert_eq!(right.bands[0].band_type, TotalMixBandType::HighPass);

        let xml = encode_tmreq_preset(&left, Some(&right)).unwrap();
        assert!(xml.contains("REQ Band1Type"));
        assert!(xml.contains("REQ Band8 Type"));
        assert!(xml.contains("REQ Band9 Type"));
        assert!(xml.contains("v=\"1.25,\""));

        let (dec_l, dec_r) = parse_tmreq_preset(&xml).unwrap();
        assert_eq!(dec_l, left);
        assert_eq!(dec_r.unwrap(), right);
    }

    #[test]
    fn osc_encoding_is_4byte_aligned_and_well_formed() {
        let ch = totalmix_channel_from_biquads(
            "L",
            &[Biquad::new(BiquadFilterType::Peak, 80.0, 48_000.0, 3.0, -5.5)],
            2.50,
            -1.0,
        )
        .unwrap();
        let msgs = encode_totalmix_osc_messages(&ch, 1).unwrap();
        assert_eq!(msgs.len(), 3 + 3 + 27); // enable + delay + volcal + 3 band types + 9*(freq,q,gain)
        for m in &msgs {
            let bytes = m.to_bytes();
            assert_eq!(bytes.len() % 4, 0, "OSC packet must be 4-byte aligned: {:?}", m);
            assert!(bytes.starts_with(b"/output/1/"));
        }
    }

    #[test]
    fn rejects_out_of_range_delay_and_vol_cal() {
        let eq = [Biquad::new(BiquadFilterType::Peak, 100.0, 48_000.0, 2.0, -3.0)];
        assert!(totalmix_channel_from_biquads("L", &eq, 42.5, 0.0).is_err());
        assert!(totalmix_channel_from_biquads("L", &eq, 0.0, 3.5).is_err());
        assert!(totalmix_channel_from_biquads("L", &eq, 0.0, -24.5).is_err());
    }
}
