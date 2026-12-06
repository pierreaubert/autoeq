use math_audio_iir_fir::BiquadFilterType;

/// Map filter type string to CamillaDSP filter type
pub(super) fn camilladsp_filter_type(ft: &str) -> &str {
    match ft {
        "peak" => "Peaking",
        "lowshelf" => "Lowshelf",
        "highshelf" => "Highshelf",
        "lowpass" => "Lowpass",
        "highpass" | "highpassvariableq" => "Highpass",
        "notch" => "Notch",
        "bandpass" => "Bandpass",
        "allpass" => "Allpass",
        other => other,
    }
}

pub(super) fn camilladsp_crossover_filter_type(
    crossover_type: &str,
    output: &str,
) -> anyhow::Result<(&'static str, u32)> {
    let suffix = match output.to_ascii_lowercase().as_str() {
        "low" | "lowpass" => "Lowpass",
        "high" | "highpass" => "Highpass",
        other => anyhow::bail!("Unsupported crossover output '{other}'"),
    };
    let (family, order) = match crossover_type.to_ascii_lowercase().as_str() {
        "lr24" | "lr4" | "linkwitzriley24" | "linkwitz-riley24" => ("LinkwitzRiley", 4),
        "lr48" | "lr8" | "linkwitzriley48" | "linkwitz-riley48" => ("LinkwitzRiley", 8),
        "butterworth12" | "bw12" => ("Butterworth", 2),
        "butterworth24" | "bw24" => ("Butterworth", 4),
        "linearphase" | "linear_phase" | "linear-phase" | "linearphasefir" | "fir" | "lpfir" => {
            anyhow::bail!("CamillaDSP external export does not support FIR crossover plugins yet")
        }
        other => anyhow::bail!("Unsupported crossover type '{other}' for CamillaDSP export"),
    };
    let filter_type = match (family, suffix) {
        ("LinkwitzRiley", "Lowpass") => "LinkwitzRileyLowpass",
        ("LinkwitzRiley", "Highpass") => "LinkwitzRileyHighpass",
        ("Butterworth", "Lowpass") => "ButterworthLowpass",
        ("Butterworth", "Highpass") => "ButterworthHighpass",
        _ => anyhow::bail!(
            "Unsupported CamillaDSP crossover family/output combination: {family}/{suffix}"
        ),
    };
    Ok((filter_type, order))
}

/// Map filter type string to APO filter abbreviation
pub(super) fn apo_filter_type(ft: &str) -> &str {
    match ft {
        "peak" => "PK",
        "lowshelf" => "LSC",
        "highshelf" => "HSC",
        "lowpass" => "LPQ",
        "highpass" | "highpassvariableq" => "HPQ",
        "notch" => "NO",
        "bandpass" => "BP",
        "allpass" => "AP",
        other => other,
    }
}

/// Encode one LSP APO direct-form band, including the mandatory gain-only slot.
pub(super) fn easyeffects_band(
    filter: Option<&super::types::BiquadExport>,
    max_hz: f64,
) -> anyhow::Result<serde_json::Value> {
    let (kind, frequency, q, gain) = if let Some(f) = filter {
        let shelf_q = std::f64::consts::FRAC_1_SQRT_2;
        let (kind, q, gain) = match f.filter_type.as_str() {
            "peak" => ("Bell", f.q, f.gain_db),
            "lowshelf" => ("Lo-shelf", shelf_q, f.gain_db),
            "highshelf" => ("Hi-shelf", shelf_q, f.gain_db),
            "lowpass" => ("Lo-pass", f.q, 0.0),
            "highpass" | "highpassvariableq" => ("Hi-pass", f.q, 0.0),
            "notch" => ("Notch", f.q, 0.0),
            "bandpass" => ("Bandpass", f.q, 0.0),
            "allpass" => ("Allpass", f.q, 0.0),
            other => anyhow::bail!("EasyEffects does not support filter type '{other}'"),
        };
        anyhow::ensure!(
            (10.0..=max_hz).contains(&f.freq),
            "EasyEffects {kind} frequency {} Hz is outside 10 to {max_hz} Hz at this playback rate",
            f.freq
        );
        anyhow::ensure!(
            (0.1..=100.0).contains(&q),
            "EasyEffects {kind} Q {q} is outside 0.1 to 100"
        );
        anyhow::ensure!(
            (-36.0..=36.0).contains(&gain),
            "EasyEffects {kind} gain {gain} dB is outside -36 to +36 dB"
        );
        (kind, f.freq, q, gain)
    } else {
        ("Off", 1000.0, 1.0, 0.0)
    };
    Ok(serde_json::json!({
        "type": kind, "mode": "APO (DR)", "slope": "x1", "frequency": frequency,
        "q": q, "gain": gain, "width": 4.0, "mute": false, "solo": false,
    }))
}

/// Integer centers required by Wavelet's AutoEq profile importer.
/// See <https://pittvandewitt.github.io/Wavelet/Import/>.
pub(super) const WAVELET_BANDS: [u16; 127] = [
    20, 21, 22, 23, 24, 26, 27, 29, 30, 32, 34, 36, 38, 40, 43, 45, 48, 50, 53, 56, 59, 63, 66, 70,
    74, 78, 83, 87, 92, 97, 103, 109, 115, 121, 128, 136, 143, 151, 160, 169, 178, 188, 199, 210,
    222, 235, 248, 262, 277, 292, 309, 326, 345, 364, 385, 406, 429, 453, 479, 506, 534, 565, 596,
    630, 665, 703, 743, 784, 829, 875, 924, 977, 1_032, 1_090, 1_151, 1_216, 1_284, 1_357, 1_433,
    1_514, 1_599, 1_689, 1_784, 1_885, 1_991, 2_103, 2_221, 2_347, 2_479, 2_618, 2_766, 2_921,
    3_086, 3_260, 3_443, 3_637, 3_842, 4_058, 4_287, 4_528, 4_783, 5_052, 5_337, 5_637, 5_955,
    6_290, 6_644, 7_018, 7_414, 7_831, 8_272, 8_738, 9_230, 9_749, 10_298, 10_878, 11_490, 12_137,
    12_821, 13_543, 14_305, 15_110, 15_961, 16_860, 17_809, 18_812, 19_871,
];

/// Parse filter type string to BiquadFilterType enum
pub fn parse_biquad_filter_type(ft: &str) -> anyhow::Result<BiquadFilterType> {
    let filter_type = match ft {
        "peak" => BiquadFilterType::Peak,
        "lowshelf" => BiquadFilterType::Lowshelf,
        "highshelf" => BiquadFilterType::Highshelf,
        "lowpass" => BiquadFilterType::Lowpass,
        "highpass" => BiquadFilterType::Highpass,
        "highpassvariableq" => BiquadFilterType::HighpassVariableQ,
        "notch" => BiquadFilterType::Notch,
        "bandpass" => BiquadFilterType::Bandpass,
        "allpass" => BiquadFilterType::AllPass,
        "lowshelforf" => BiquadFilterType::LowshelfOrf,
        "highshelforf" => BiquadFilterType::HighshelfOrf,
        "peakmatched" => BiquadFilterType::PeakMatched,
        other => anyhow::bail!("Unsupported biquad filter type '{other}'"),
    };

    Ok(filter_type)
}

/// Map filter type string to Roon parametric EQ type
pub(super) fn roon_filter_type(ft: &str) -> anyhow::Result<&str> {
    Ok(match ft {
        "peak" => "Peak/Dip",
        "lowshelf" => "Low Shelf",
        "highshelf" => "High Shelf",
        "lowpass" => "Low Pass",
        "highpass" | "highpassvariableq" => "High Pass",
        "bandpass" => "Band Pass",
        "notch" => "Band Stop",
        "allpass" => anyhow::bail!("Roon cannot represent all-pass filters"),
        other => anyhow::bail!("Roon does not support filter type '{other}'"),
    })
}
