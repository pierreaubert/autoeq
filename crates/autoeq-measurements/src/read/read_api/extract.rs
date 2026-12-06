use super::helpers::collect_trace_names;
use super::helpers::decode_typed_array;
use super::helpers::is_target_trace_name;
#[cfg(feature = "api")]
use super::parse::parse_angle_from_trace_name;
#[cfg(feature = "api")]
use super::types::ContourPlotData;
use crate::Curve;
#[cfg(feature = "api")]
use crate::DirectivityCurve;
use crate::cea2034::SpinoramaBundleBuilder;
use crate::read::interpolate::interpolate;
use ndarray::Array1;
use serde_json::Value;
use std::collections::HashMap;
use std::error::Error;

/// Extract a single curve from a previously-fetched Plotly JSON object
///
/// # Arguments
/// * `plot_data` - The Plotly JSON data
/// * `measurement` - Measurement type (e.g., "CEA2034")
/// * `curve_name` - Name of the specific curve to extract
///
/// # Returns
/// * Result containing a Curve struct or an error
pub fn extract_curve_by_name(
    plot_data: &Value,
    measurement: &str,
    curve_name: &str,
) -> Result<crate::Curve, Box<dyn Error>> {
    // Extract frequency and SPL data from the Plotly JSON structure
    let mut freqs = Vec::new();
    let mut spls = Vec::new();
    let mut phases = Vec::new();

    // Look for the trace with the expected name and extract x and y data
    if let Some(data) = plot_data.get("data").and_then(|d| d.as_array()) {
        // First pass: find SPL (magnitude)
        for trace in data {
            // Check if this is the SPL trace (not DI or other traces)
            let is_spl_trace = trace
                .get("name")
                .and_then(|n| n.as_str())
                .map(|name| is_target_trace_name(measurement, curve_name, name))
                .unwrap_or(false);

            if is_spl_trace {
                // Try to extract x and y data - supports both typed arrays and plain arrays
                let x_val = trace.get("x");
                let y_val = trace.get("y");

                if let (Some(x_data), Some(y_data)) = (x_val, y_val) {
                    // Try typed array format first (object with dtype/bdata)
                    if let (Some(x_obj), Some(y_obj)) = (x_data.as_object(), y_data.as_object()) {
                        // Decode x values (frequency)
                        if let (Some(dtype), Some(bdata)) = (
                            x_obj.get("dtype").and_then(|d| d.as_str()),
                            x_obj.get("bdata").and_then(|b| b.as_str()),
                        ) {
                            freqs = decode_typed_array(bdata, dtype)?;
                        }

                        // Decode y values (SPL)
                        if let (Some(dtype), Some(bdata)) = (
                            y_obj.get("dtype").and_then(|d| d.as_str()),
                            y_obj.get("bdata").and_then(|b| b.as_str()),
                        ) {
                            spls = decode_typed_array(bdata, dtype)?;
                        }
                    }

                    // Fallback: try plain array format
                    if freqs.is_empty()
                        && let (Some(x_arr), Some(y_arr)) = (x_data.as_array(), y_data.as_array())
                    {
                        freqs = x_arr.iter().filter_map(|v| v.as_f64()).collect();
                        spls = y_arr.iter().filter_map(|v| v.as_f64()).collect();
                    }
                }
                if !freqs.is_empty() {
                    break;
                }
            }
        }

        // Second pass: find phase (if available)
        let phase_name = format!("{} Phase", curve_name);
        for trace in data {
            let is_phase_trace = trace
                .get("name")
                .and_then(|n| n.as_str())
                .map(|name| name == phase_name)
                .unwrap_or(false);

            if is_phase_trace {
                let y_val = trace.get("y");
                if let Some(y_data) = y_val {
                    if let Some(y_obj) = y_data.as_object() {
                        if let (Some(dtype), Some(bdata)) = (
                            y_obj.get("dtype").and_then(|d| d.as_str()),
                            y_obj.get("bdata").and_then(|b| b.as_str()),
                        ) {
                            phases = decode_typed_array(bdata, dtype)?;
                        }
                    } else if let Some(y_arr) = y_data.as_array() {
                        phases = y_arr.iter().filter_map(|v| v.as_f64()).collect();
                    }
                }
                if !phases.is_empty() {
                    break;
                }
            }
        }
    }

    if freqs.is_empty() {
        let available = collect_trace_names(plot_data);
        return Err(format!(
            "Failed to extract frequency and SPL data for curve '{}' in measurement '{}'. Available traces: {:?}",
            curve_name, measurement, available
        ).into());
    }

    let mut curve = crate::Curve {
        freq: Array1::from(freqs),
        spl: Array1::from(spls),
        phase: if !phases.is_empty() {
            Some(Array1::from(phases))
        } else {
            None
        },
        ..Default::default()
    };
    // GD-1d: populate min-phase / excess-phase cache at the network-load boundary.
    // No-op when phase is absent. See docs/gd_opt_v2_plan.md §2.4 and §2.11 Q3.
    curve.decompose_into_cache();
    Ok(curve)
}

/// Extract all CEA2034 curves from plot data using the original frequency grid
///
/// # Arguments
/// * `plot_data` - The Plotly JSON data containing CEA2034 measurements
/// * `measurement` - Measurement type (e.g., "CEA2034")
///
/// # Returns
/// * HashMap of curve names to Curve structs with original frequency grid
///
/// # Details
/// Extracts standard CEA2034 curves (On Axis, Listening Window, Early Reflections,
/// Sound Power, etc.) using the original frequency grid from the measurement data.
/// This is preferred for score calculations to match the Python implementation.
pub fn extract_cea2034_curves_original(
    plot_data: &Value,
    measurement: &str,
) -> Result<HashMap<String, Curve>, Box<dyn Error>> {
    let mut curves = HashMap::new();

    // List of CEA2034 curves to extract
    let curve_names = [
        "On Axis",
        "Listening Window",
        "Early Reflections",
        "Sound Power",
        "Early Reflections DI",
        "Sound Power DI",
    ];

    // Extract each curve with its original frequency grid
    for name in &curve_names {
        match extract_curve_by_name(plot_data, measurement, name) {
            Ok(curve) => {
                curves.insert(name.to_string(), curve);
            }
            Err(e) => {
                let available = collect_trace_names(plot_data);
                return Err(format!(
                    "Could not extract curve '{}' for measurement '{}': {}. Available traces: {:?}",
                    name, measurement, e, available
                )
                .into());
            }
        }
    }

    // Compute the PIR and derived directivity indices through the spinorama
    // bundle builder, then return the complete curve map.
    let bundle = SpinoramaBundleBuilder::new()
        .curves(curves)
        .build()
        .map_err(|e| -> Box<dyn Error> { e.into() })?;
    Ok(bundle.curves)
}

/// Extract all CEA2034 curves from plot data and interpolate to target frequency grid
///
/// # Arguments
/// * `plot_data` - The Plotly JSON data containing CEA2034 measurements
/// * `measurement` - Measurement type (e.g., "CEA2034")
/// * `freq` - Target frequency grid for interpolation
///
/// # Returns
/// * HashMap of curve names to interpolated Curve structs
///
/// # Details
/// Extracts standard CEA2034 curves (On Axis, Listening Window, Early Reflections,
/// Sound Power, etc.) and interpolates them to the specified frequency grid.
pub fn extract_cea2034_curves(
    plot_data: &Value,
    measurement: &str,
    freq: &Array1<f64>,
) -> Result<HashMap<String, Curve>, Box<dyn Error>> {
    let mut curves = HashMap::new();

    // List of CEA2034 curves to extract
    let curve_names = [
        "On Axis",
        "Listening Window",
        "Early Reflections",
        "Sound Power",
        "Early Reflections DI",
        "Sound Power DI",
    ];

    // Extract each curve
    for name in &curve_names {
        match extract_curve_by_name(plot_data, measurement, name) {
            Ok(curve) => {
                // Interpolate to the target frequency grid
                let interpolated = interpolate(freq, &curve);
                curves.insert(
                    name.to_string(),
                    Curve {
                        freq: freq.clone(),
                        spl: interpolated.spl,
                        phase: None,
                        ..Default::default()
                    },
                );
            }
            Err(e) => {
                let available = collect_trace_names(plot_data);
                return Err(format!(
                    "Could not extract curve '{}' for measurement '{}': {}. Available traces: {:?}",
                    name, measurement, e, available
                )
                .into());
            }
        }
    }

    // Compute the PIR and derived directivity indices through the spinorama
    // bundle builder, then return the complete curve map.
    let bundle = SpinoramaBundleBuilder::new()
        .curves(curves)
        .build()
        .map_err(|e| -> Box<dyn Error> { e.into() })?;
    Ok(bundle.curves)
}

/// Extract all directivity curves from a measurement plot
///
/// # Arguments
/// * `plot_data` - The Plotly JSON data containing directivity measurements
///
/// # Returns
/// * Vector of DirectivityCurve structs, sorted by angle
#[cfg(feature = "api")]
pub(super) fn extract_directivity_curves(
    plot_data: &Value,
) -> Result<Vec<DirectivityCurve>, Box<dyn Error>> {
    let mut curves = Vec::new();

    if let Some(data) = plot_data.get("data").and_then(|d| d.as_array()) {
        for trace in data {
            // Get the trace name
            let name = match trace.get("name").and_then(|n| n.as_str()) {
                Some(n) => n,
                None => continue,
            };

            // Try to parse the angle from the name
            let angle = match parse_angle_from_trace_name(name) {
                Some(a) => a,
                None => continue, // Skip traces without valid angles
            };

            // Extract x and y data which are encoded as typed arrays
            if let (Some(x_data), Some(y_data)) = (
                trace.get("x").and_then(|x| x.as_object()),
                trace.get("y").and_then(|y| y.as_object()),
            ) {
                let mut freqs = Vec::new();
                let mut spls = Vec::new();

                // Decode x values (frequency)
                if let (Some(dtype), Some(bdata)) = (
                    x_data.get("dtype").and_then(|d| d.as_str()),
                    x_data.get("bdata").and_then(|b| b.as_str()),
                ) {
                    freqs = decode_typed_array(bdata, dtype)?;
                }

                // Decode y values (SPL)
                if let (Some(dtype), Some(bdata)) = (
                    y_data.get("dtype").and_then(|d| d.as_str()),
                    y_data.get("bdata").and_then(|b| b.as_str()),
                ) {
                    spls = decode_typed_array(bdata, dtype)?;
                }

                if !freqs.is_empty() && freqs.len() == spls.len() {
                    curves.push(DirectivityCurve {
                        angle,
                        freq: Array1::from(freqs),
                        spl: Array1::from(spls),
                    });
                }
            }
        }
    }

    // Sort by angle
    curves.sort_by(|a, b| {
        a.angle
            .partial_cmp(&b.angle)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    Ok(curves)
}

/// Extract contour data from Plotly JSON (heatmap format)
#[cfg(feature = "api")]
pub(super) fn extract_contour_data(plot_data: &Value) -> Result<ContourPlotData, Box<dyn Error>> {
    // Look for the first trace with a 'z' array (heatmap data)
    if let Some(data) = plot_data.get("data").and_then(|d| d.as_array()) {
        for trace in data {
            // Look for z data (2D grid), x (frequencies), and y (angles)
            if let (Some(x_data), Some(y_data), Some(z_data)) =
                (trace.get("x"), trace.get("y"), trace.get("z"))
            {
                let mut freq = Vec::new();
                let mut angles = Vec::new();
                let mut spl = Vec::new();

                // Decode x values (frequency) - could be typed array or regular array
                if let Some(x_obj) = x_data.as_object() {
                    if let (Some(dtype), Some(bdata)) = (
                        x_obj.get("dtype").and_then(|d| d.as_str()),
                        x_obj.get("bdata").and_then(|b| b.as_str()),
                    ) {
                        freq = decode_typed_array(bdata, dtype)?;
                    }
                } else if let Some(x_arr) = x_data.as_array() {
                    freq = x_arr.iter().filter_map(|v| v.as_f64()).collect();
                }

                // Decode y values (angles) - could be typed array or regular array
                if let Some(y_obj) = y_data.as_object() {
                    if let (Some(dtype), Some(bdata)) = (
                        y_obj.get("dtype").and_then(|d| d.as_str()),
                        y_obj.get("bdata").and_then(|b| b.as_str()),
                    ) {
                        angles = decode_typed_array(bdata, dtype)?;
                    }
                } else if let Some(y_arr) = y_data.as_array() {
                    angles = y_arr.iter().filter_map(|v| v.as_f64()).collect();
                }

                // Decode z values (SPL grid) - could be typed 2D array or nested regular arrays
                if let Some(z_obj) = z_data.as_object() {
                    // Typed array format with bdata
                    if let (Some(dtype), Some(bdata)) = (
                        z_obj.get("dtype").and_then(|d| d.as_str()),
                        z_obj.get("bdata").and_then(|b| b.as_str()),
                    ) {
                        spl = decode_typed_array(bdata, dtype)?;
                    }
                } else if let Some(z_arr) = z_data.as_array() {
                    // Nested array format [[row0], [row1], ...]
                    for row in z_arr {
                        if let Some(row_obj) = row.as_object() {
                            // Typed array row
                            if let (Some(dtype), Some(bdata)) = (
                                row_obj.get("dtype").and_then(|d| d.as_str()),
                                row_obj.get("bdata").and_then(|b| b.as_str()),
                            ) {
                                let row_data = decode_typed_array(bdata, dtype)?;
                                spl.extend(row_data);
                            }
                        } else if let Some(row_arr) = row.as_array() {
                            let row_data: Vec<f64> =
                                row_arr.iter().filter_map(|v| v.as_f64()).collect();
                            spl.extend(row_data);
                        }
                    }
                }

                if !freq.is_empty() && !angles.is_empty() && !spl.is_empty() {
                    let freq_count = freq.len();
                    let angle_count = angles.len();

                    // Verify data dimensions
                    let expected_size = freq_count * angle_count;
                    if spl.len() != expected_size {
                        log::debug!(
                            "Warning: SPL grid size {} doesn't match expected {} ({}×{})",
                            spl.len(),
                            expected_size,
                            angle_count,
                            freq_count
                        );
                    }

                    return Ok(ContourPlotData {
                        freq,
                        angles,
                        spl,
                        freq_count,
                        angle_count,
                    });
                }
            }
        }
    }

    Err("Failed to extract contour data from plot data".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use serde_json::json;

    fn f8_typed_array(values: &[f64]) -> Value {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        json!({"dtype": "f8", "bdata": base64::engine::general_purpose::STANDARD.encode(&bytes)})
    }

    fn plain_curve_trace(name: &str, freq: &[f64], spl: &[f64]) -> Value {
        json!({
            "name": name,
            "x": freq,
            "y": spl,
        })
    }

    fn typed_curve_trace(name: &str, freq: &[f64], spl: &[f64]) -> Value {
        json!({
            "name": name,
            "x": f8_typed_array(freq),
            "y": f8_typed_array(spl),
        })
    }

    #[test]
    fn extract_curve_by_name_plain_arrays() {
        let plot = json!({
            "data": [plain_curve_trace("On Axis", &[20.0, 100.0, 1000.0], &[80.0, 85.0, 82.0])]
        });
        let curve = extract_curve_by_name(&plot, "CEA2034", "On Axis").unwrap();
        assert_eq!(curve.freq.len(), 3);
        assert!((curve.spl[1] - 85.0).abs() < 1e-9);
    }

    #[test]
    fn extract_curve_by_name_typed_arrays() {
        let plot = json!({
            "data": [typed_curve_trace("On Axis", &[20.0, 100.0, 1000.0], &[80.0, 85.0, 82.0])]
        });
        let curve = extract_curve_by_name(&plot, "CEA2034", "On Axis").unwrap();
        assert_eq!(curve.freq.len(), 3);
        assert!((curve.freq[2] - 1000.0).abs() < 1e-9);
        assert!((curve.spl[0] - 80.0).abs() < 1e-9);
    }

    #[test]
    fn extract_curve_by_name_missing_curve_errors() {
        let plot = json!({"data": []});
        let err = extract_curve_by_name(&plot, "CEA2034", "On Axis").unwrap_err();
        assert!(
            err.to_string()
                .contains("Failed to extract frequency and SPL data")
        );
    }

    #[test]
    fn extract_curve_by_name_extracts_phase() {
        let plot = json!({
            "data": [
                plain_curve_trace("On Axis", &[20.0, 100.0], &[80.0, 85.0]),
                {"name": "On Axis Phase", "y": [0.0, 10.0]},
            ]
        });
        let curve = extract_curve_by_name(&plot, "CEA2034", "On Axis").unwrap();
        assert!(curve.phase.is_some());
        assert_eq!(curve.phase.as_ref().unwrap().len(), 2);
    }

    #[test]
    fn extract_cea2034_curves_original_computes_pir() {
        let names = [
            "On Axis",
            "Listening Window",
            "Early Reflections",
            "Sound Power",
            "Early Reflections DI",
            "Sound Power DI",
        ];
        let traces: Vec<Value> = names
            .iter()
            .map(|n| plain_curve_trace(n, &[100.0, 500.0, 1000.0], &[80.0, 82.0, 81.0]))
            .collect();
        let plot = json!({"data": traces});
        let curves = extract_cea2034_curves_original(&plot, "CEA2034").unwrap();
        assert!(curves.contains_key("Estimated In-Room Response"));
        assert_eq!(curves["Estimated In-Room Response"].freq.len(), 3);
    }

    #[test]
    fn extract_cea2034_curves_interpolates_to_grid() {
        let names = [
            "On Axis",
            "Listening Window",
            "Early Reflections",
            "Sound Power",
            "Early Reflections DI",
            "Sound Power DI",
        ];
        let traces: Vec<Value> = names
            .iter()
            .map(|n| plain_curve_trace(n, &[100.0, 500.0, 1000.0], &[80.0, 82.0, 81.0]))
            .collect();
        let plot = json!({"data": traces});
        let target = Array1::from_vec(vec![100.0, 1000.0]);
        let curves = extract_cea2034_curves(&plot, "CEA2034", &target).unwrap();
        assert_eq!(curves["On Axis"].freq.len(), 2);
        assert_eq!(curves["Estimated In-Room Response"].freq.len(), 2);
    }

    #[test]
    #[cfg(feature = "api")]
    fn extract_directivity_curves_parses_typed_arrays() {
        let plot = json!({
            "data": [
                typed_curve_trace("-10°", &[100.0, 1000.0], &[80.0, 81.0]),
                typed_curve_trace("10°", &[100.0, 1000.0], &[82.0, 83.0]),
            ]
        });
        let curves = extract_directivity_curves(&plot).unwrap();
        assert_eq!(curves.len(), 2);
        assert!(curves[0].angle < curves[1].angle);
    }

    #[test]
    #[cfg(feature = "api")]
    fn extract_contour_data_from_nested_arrays() {
        let plot = json!({
            "data": [{
                "x": [100.0, 1000.0],
                "y": [-10.0, 0.0, 10.0],
                "z": [[80.0, 81.0], [82.0, 83.0], [84.0, 85.0]],
            }]
        });
        let contour = extract_contour_data(&plot).unwrap();
        assert_eq!(contour.freq_count, 2);
        assert_eq!(contour.angle_count, 3);
        assert_eq!(contour.spl.len(), 6);
    }
}
