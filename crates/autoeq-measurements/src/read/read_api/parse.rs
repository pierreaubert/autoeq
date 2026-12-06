use ndarray::Array1;
use std::error::Error;

/// Parse an angle string from trace names (e.g., "-60°", "0° (ON)", "10°")
///
/// # Arguments
/// * `name` - The trace name containing an angle
///
/// # Returns
/// * Some(angle) if the angle could be parsed, None otherwise
#[cfg(feature = "api")]
pub(super) fn parse_angle_from_trace_name(name: &str) -> Option<f64> {
    let normalized = name.replace('\u{2212}', "-").replace('°', " ");

    if normalized.trim().eq_ignore_ascii_case("ON") {
        return Some(0.0);
    }

    normalized
        .split(|c: char| c.is_whitespace() || c == '(' || c == ')' || c == ',' || c == ':')
        .find_map(|token| token.parse::<f64>().ok())
}

/// Parse headphone frequency response CSV from the spinorama API.
///
/// Format: 4-column CSV with multiple header rows:
/// ```text
/// "Frequency Response Reference 425 Hz @ 94 dBSPL",,,
/// "Left (94 dB)",,Right,
/// X,Y,X,Y
/// Hz,dBSPL,Hz,dBSPL
/// 19.23,104.00,19.23,102.33
/// ...
/// ```
/// Non-numeric header rows are skipped. L/R channels are aligned and averaged.
pub(super) fn parse_headphone_csv(csv_text: &str) -> Result<crate::Curve, Box<dyn Error>> {
    let mut frequencies = Vec::new();
    let mut spl_values = Vec::new();
    let mut right_frequencies = Vec::new();
    let mut right_spl_values = Vec::new();
    let mut stereo = None;

    for line in csv_text.lines() {
        let line = line.trim().trim_matches('"');
        if line.is_empty() {
            continue;
        }

        let parts: Vec<&str> = line
            .split(',')
            .map(|s| s.trim().trim_matches('"'))
            .collect();

        let Ok(freq) = parts[0].parse::<f64>() else {
            continue;
        };
        if parts.len() == 3 {
            return Err("headphone CSV data rows need two or four columns".into());
        }
        let is_stereo = parts.len() >= 4;
        if stereo.is_some_and(|previous| previous != is_stereo) {
            return Err("headphone CSV mixes mono and stereo data rows".into());
        }
        stereo = Some(is_stereo);
        let spl = parts
            .get(1)
            .ok_or("missing headphone SPL")?
            .parse::<f64>()?;
        frequencies.push(freq);
        spl_values.push(spl);
        if is_stereo {
            right_frequencies.push(parts[2].parse::<f64>()?);
            right_spl_values.push(parts[3].parse::<f64>()?);
        }
    }

    if frequencies.is_empty() {
        return Err("No valid frequency response data found in CSV".into());
    }

    let left = crate::Curve {
        freq: Array1::from(frequencies),
        spl: Array1::from(spl_values),
        ..Default::default()
    };
    left.validate("headphone left measurement")?;
    if stereo == Some(true) {
        let right = crate::Curve {
            freq: Array1::from(right_frequencies),
            spl: Array1::from(right_spl_values),
            ..Default::default()
        };
        right.validate("headphone right measurement")?;
        let average = crate::StereoCurves { left, right }.averaged();
        average.validate("headphone stereo overlap")?;
        Ok(average)
    } else {
        Ok(left)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "api")]
    fn parse_angle_from_trace_name_accepts_spinorama_directivity_labels() {
        assert_eq!(parse_angle_from_trace_name("-60°"), Some(-60.0));
        assert_eq!(parse_angle_from_trace_name("−60°"), Some(-60.0));
        assert_eq!(parse_angle_from_trace_name("0° (ON)"), Some(0.0));
        assert_eq!(parse_angle_from_trace_name("ON"), Some(0.0));
        assert_eq!(parse_angle_from_trace_name("10°"), Some(10.0));
    }

    #[test]
    fn parse_headphone_csv_averages_left_right() {
        let csv = r#""Frequency Response",,,
"Left",,Right,
X,Y,X,Y
Hz,dBSPL,Hz,dBSPL
20,100,20,104
100,90,100,92
"#;
        let curve = parse_headphone_csv(csv).unwrap();
        assert_eq!(curve.freq.len(), 2);
        assert!((curve.spl[0] - 102.0).abs() < 1e-9);
        assert!((curve.spl[1] - 91.0).abs() < 1e-9);
    }

    #[test]
    fn headphone_ears_are_averaged_on_the_same_frequency() {
        let csv = "100,0,50,0\n200,0,100,10\n400,0,400,30\n";
        let curve = parse_headphone_csv(csv).unwrap();
        assert_eq!(curve.freq.to_vec(), vec![100.0, 200.0, 400.0]);
        assert!((curve.spl[1] - 10.0).abs() < 1e-10);
    }

    #[test]
    fn headphone_csv_rejects_disjoint_ears_and_nonfinite_data() {
        assert!(parse_headphone_csv("100,0,400,0\n200,0,800,0\n").is_err());
        assert!(parse_headphone_csv("100,NaN\n200,0\n").is_err());
    }

    #[test]
    fn parse_headphone_csv_two_column() {
        let csv = "freq,spl\n20,100\n100,90\n";
        let curve = parse_headphone_csv(csv).unwrap();
        assert_eq!(curve.freq.len(), 2);
        assert!((curve.spl[1] - 90.0).abs() < 1e-9);
    }

    #[test]
    fn parse_headphone_csv_no_data_errors() {
        let csv = "header,header\n";
        assert!(parse_headphone_csv(csv).is_err());
    }
}
