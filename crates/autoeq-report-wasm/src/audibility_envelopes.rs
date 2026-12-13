//! Seven peer-reviewed psychoacoustic audibility threshold envelopes for
//! RoomEQ report plots (`autoeq-report-data-v1`).
//!
//! Each helper emits [`BandSeries`] or [`YRangeMark`] overlays with scientific
//! citations and plain-English tooltips so both amateurs and acoustic engineers
//! can immediately see which deviations are audible and which were deliberately
//! left untouched.

use crate::schema::{BandSeries, YRangeMark};

/// 1. Group Delay Audibility Threshold Envelope (`20 Hz – 20 kHz`).
///
/// - **Inner corridor (Critical Studio / Transient)**:
///   Blauert & Laws (1978), Liski, Mäkivirta & Välimäki (2021):
///   $\tau_{\text{crit}}(f) = \sqrt{(0.65\text{ ms})^2 + (1200/f)^2}$.
/// - **Outer corridor (Typical Room / Music)**:
///   $\tau_{\text{room}}(f) = \sqrt{(1.5\text{ ms})^2 + (1800/f)^2}$.
pub fn group_delay_audibility_bands(freqs_hz: &[f64]) -> Vec<BandSeries> {
    let room_hi: Vec<Option<f64>> = freqs_hz
        .iter()
        .map(|&f| {
            let f = f.max(10.0);
            Some((1.5_f64.powi(2) + (1800.0 / f).powi(2)).sqrt())
        })
        .collect();
    let room_lo: Vec<Option<f64>> = room_hi.iter().map(|v| v.map(|x| -x)).collect();

    let crit_hi: Vec<Option<f64>> = freqs_hz
        .iter()
        .map(|&f| {
            let f = f.max(10.0);
            Some((0.65_f64.powi(2) + (1200.0 / f).powi(2)).sqrt())
        })
        .collect();
    let crit_lo: Vec<Option<f64>> = crit_hi.iter().map(|v| v.map(|x| -x)).collect();

    vec![
        BandSeries {
            name: "Inaudible GD corridor (Room / Music)".into(),
            x: freqs_hz.to_vec(),
            y_low: room_lo,
            y_high: room_hi,
            fill_color: "rgba(46, 160, 67, 0.14)".into(),
            stroke_color: Some("rgba(46, 160, 67, 0.55)".into()),
            y_axis: 0,
            tooltip: Some(
                "Typical loudspeaker-in-room music group-delay JND (Blauert & Laws 1978; Liski, Mäkivirta & Välimäki 2021). Variations inside this green band are inaudible."
                    .into(),
            ),
        },
        BandSeries {
            name: "Critical transient GD threshold (Studio)".into(),
            x: freqs_hz.to_vec(),
            y_low: crit_lo,
            y_high: crit_hi,
            fill_color: "rgba(46, 160, 67, 0.08)".into(),
            stroke_color: Some("rgba(46, 160, 67, 0.85)".into()),
            y_axis: 0,
            tooltip: Some(
                "Critical anechoic transient group-delay threshold (~0.65 ms midband, ~1.2 wave cycles in bass)."
                    .into(),
            ),
        },
    ]
}

/// 2. Asymmetric Peak vs. Dip Resonance JND Corridor around `target_db`
/// (`Toole & Olive 1988; Bücklein 1981`).
///
/// Tighter on the upper (peak) side (`+1.0 dB` below `schroeder_hz`, `+1.25 dB`
/// above) than the lower (dip) side (`-2.0 dB` below, `-3.5 dB` above), showing
/// visually why narrow dips are left unboosted while peaks are cut.
pub fn magnitude_asymmetric_jnd_band(
    freqs_hz: &[f64],
    target_db: &[f64],
    schroeder_hz: f64,
) -> BandSeries {
    let mut y_low = Vec::with_capacity(freqs_hz.len());
    let mut y_high = Vec::with_capacity(freqs_hz.len());
    for (&f, &t) in freqs_hz.iter().zip(target_db.iter()) {
        if !t.is_finite() {
            y_low.push(None);
            y_high.push(None);
            continue;
        }
        let above = f > schroeder_hz;
        let peak_tol = if above { 1.25 } else { 1.0 };
        let dip_tol = if above { 3.5 } else { 2.0 };
        y_low.push(Some(t - dip_tol));
        y_high.push(Some(t + peak_tol));
    }
    BandSeries {
        name: "Inaudible peak/dip JND corridor (Toole & Olive 1988)".into(),
        x: freqs_hz.to_vec(),
        y_low,
        y_high,
        fill_color: "rgba(46, 160, 67, 0.12)".into(),
        stroke_color: Some("rgba(46, 160, 67, 0.40)".into()),
        y_axis: 0,
        tooltip: Some(
            "Asymmetric human hearing tolerance (Toole & Olive 1988; Bücklein 1981): peaks are audible at +1.0 to +1.25 dB, whereas narrow dips up to -3.5 dB are masked."
                .into(),
        ),
    }
}

/// 3. Low-Frequency Modal Decay Audibility Threshold (`32–250 Hz`,
/// Fazenda, Stephenson & Goldberg 2015).
pub fn lf_modal_decay_threshold_band() -> BandSeries {
    let x = vec![32.0, 45.0, 63.0, 90.0, 125.0, 180.0, 250.0];
    let y_high = vec![
        Some(0.75),
        Some(0.62),
        Some(0.51),
        Some(0.35),
        Some(0.22),
        Some(0.15),
        Some(0.12),
    ];
    let y_low = vec![Some(0.0); x.len()];
    BandSeries {
        name: "Music-masked LF modal decay limit (Fazenda et al. 2015)".into(),
        x,
        y_low,
        y_high,
        fill_color: "rgba(46, 160, 67, 0.14)".into(),
        stroke_color: Some("rgba(46, 160, 67, 0.70)".into()),
        y_axis: 0,
        tooltip: Some(
            "Below this curve, bass modal ringing is masked by normal music (Fazenda, Stephenson & Goldberg 2015, JASA 137(3))."
                .into(),
        ),
    }
}

/// 4. Early Reflection Detection & Echo Thresholds on Log-dB ETC (`0–50 ms`,
/// Olive & Toole 1989; Litovsky et al. 1999).
pub fn early_reflection_etc_bands() -> Vec<BandSeries> {
    let x = vec![0.0, 1.5, 5.0, 15.0, 25.0, 35.0, 50.0];
    // Below -15 dB (dropping to -25 dB at 50 ms) is typically inaudible on music.
    let inaudible_hi = vec![
        Some(-12.0),
        Some(-14.0),
        Some(-15.0),
        Some(-15.0),
        Some(-18.0),
        Some(-22.0),
        Some(-26.0),
    ];
    let floor = vec![Some(-60.0); x.len()];
    // Image-shift / echo risk above -6 dB (1.5-25 ms) dropping to -20 dB at 50 ms.
    let image_shift_lo = vec![
        Some(-3.0),
        Some(-5.0),
        Some(-6.0),
        Some(-8.0),
        Some(-12.0),
        Some(-16.0),
        Some(-20.0),
    ];
    let ceiling = vec![Some(0.0); x.len()];

    vec![
        BandSeries {
            name: "Inaudible reflection zone (Olive & Toole 1989)".into(),
            x: x.clone(),
            y_low: floor,
            y_high: inaudible_hi,
            fill_color: "rgba(46, 160, 67, 0.12)".into(),
            stroke_color: Some("rgba(46, 160, 67, 0.50)".into()),
            y_axis: 0,
            tooltip: Some(
                "Early reflections below this boundary are masked during music playback (Olive & Toole 1989, JAES 37)."
                    .into(),
            ),
        },
        BandSeries {
            name: "Image-shift / discrete echo risk zone".into(),
            x,
            y_low: image_shift_lo,
            y_high: ceiling,
            fill_color: "rgba(215, 58, 73, 0.10)".into(),
            stroke_color: Some("rgba(215, 58, 73, 0.50)".into()),
            y_axis: 0,
            tooltip: Some(
                "Strong reflections in this zone shift phantom stereo imaging or become audible as discrete echoes."
                    .into(),
            ),
        },
    ]
}

/// 5. Temporal Backward & Forward Masking Envelope on Log-dB FIR IR
/// (`-25 ms to +80 ms`, Fastl & Zwicker 2007 Ch. 4).
pub fn temporal_masking_ir_band() -> BandSeries {
    let x = vec![
        -25.0, -20.0, -15.0, -10.0, -5.0, -1.0, 0.0, 5.0, 20.0, 50.0, 80.0,
    ];
    let y_high = vec![
        Some(-65.0),
        Some(-60.0),
        Some(-55.0),
        Some(-37.5),
        Some(-25.0),
        Some(-6.0),
        Some(0.0),
        Some(-8.0),
        Some(-20.0),
        Some(-35.0),
        Some(-45.0),
    ];
    let y_low = vec![Some(-80.0); x.len()];
    BandSeries {
        name: "Temporal backward/forward masking tent (Fastl & Zwicker 2007)".into(),
        x,
        y_low,
        y_high,
        fill_color: "rgba(46, 160, 67, 0.13)".into(),
        stroke_color: Some("rgba(46, 160, 67, 0.65)".into()),
        y_axis: 0,
        tooltip: Some(
            "Pre-echo and post-ringing beneath this asymmetric masking tent are masked by the main transient (Fastl & Zwicker 2007)."
                .into(),
        ),
    }
}

/// 6a. Binaural ILD Phantom-Center Stability Corridor (`±0.75 dB`, Blauert 1997).
pub fn binaural_ild_corridor() -> YRangeMark {
    YRangeMark {
        y0: -0.75,
        y1: 0.75,
        color: "rgba(46, 160, 67, 0.14)".into(),
        label: Some("Phantom-center ILD stability corridor (±0.75 dB, Blauert 1997)".into()),
    }
}

/// 6b. Binaural Acoustic ToF / ITD Localization Corridor (`±0.50 ms`).
pub fn binaural_itd_corridor() -> YRangeMark {
    YRangeMark {
        y0: -0.50,
        y1: 0.50,
        color: "rgba(46, 160, 67, 0.14)".into(),
        label: Some("Acoustic arrival fusion corridor (±0.50 ms)".into()),
    }
}

/// 7. ISO 226:2023 Hearing Threshold in Quiet (`20 Hz – 20 kHz`, dB SPL).
pub fn iso226_quiet_threshold_band() -> BandSeries {
    let x = vec![
        20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 160.0, 250.0, 500.0, 1000.0, 2000.0,
        4000.0, 8000.0, 12500.0, 16000.0,
    ];
    // Approximate ISO 226:2023 threshold of hearing in quiet (dB SPL).
    let y_high = vec![
        Some(78.1),
        Some(68.7),
        Some(59.5),
        Some(51.1),
        Some(44.0),
        Some(37.5),
        Some(31.5),
        Some(26.5),
        Some(17.7),
        Some(11.4),
        Some(4.4),
        Some(2.4),
        Some(-1.3),
        Some(-3.9),
        Some(15.3),
        Some(11.3),
        Some(40.2),
    ];
    let y_low = vec![Some(-10.0); x.len()];
    BandSeries {
        name: "ISO 226:2023 hearing threshold in quiet".into(),
        x,
        y_low,
        y_high,
        fill_color: "rgba(128, 128, 128, 0.14)".into(),
        stroke_color: Some("rgba(128, 128, 128, 0.55)".into()),
        y_axis: 0,
        tooltip: Some(
            "Sounds below the ISO 226:2023 threshold in quiet are inaudible to human hearing."
                .into(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_seven_audibility_envelopes_produce_valid_data() {
        let freqs = vec![20.0, 63.0, 200.0, 1000.0, 4000.0, 16000.0];
        let target = vec![75.0; freqs.len()];

        let gd = group_delay_audibility_bands(&freqs);
        assert_eq!(gd.len(), 2);
        assert!(gd[0].y_high[0].unwrap() > gd[0].y_high[3].unwrap());

        let mag = magnitude_asymmetric_jnd_band(&freqs, &target, 250.0);
        assert_eq!(mag.y_high.len(), freqs.len());
        // Dip tolerance is wider than peak tolerance.
        let peak_span = mag.y_high[4].unwrap() - 75.0;
        let dip_span = 75.0 - mag.y_low[4].unwrap();
        assert!(dip_span > peak_span);

        let lf = lf_modal_decay_threshold_band();
        assert_eq!(lf.x.len(), lf.y_high.len());

        let etc = early_reflection_etc_bands();
        assert_eq!(etc.len(), 2);

        let ir = temporal_masking_ir_band();
        assert_eq!(ir.x.len(), ir.y_high.len());

        let ild = binaural_ild_corridor();
        assert_eq!(ild.y0, -0.75);
        assert_eq!(ild.y1, 0.75);

        let itd = binaural_itd_corridor();
        assert_eq!(itd.y0, -0.50);
        assert_eq!(itd.y1, 0.50);

        let iso = iso226_quiet_threshold_band();
        assert!(iso.y_high[0].unwrap() > 70.0); // 20 Hz threshold > 70 dB SPL
    }
}
