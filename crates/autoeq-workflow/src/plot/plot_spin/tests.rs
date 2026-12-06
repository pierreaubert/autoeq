use super::create::{
    create_cea2034_combined_series, create_cea2034_series, create_cea2034_with_eq_combined_series,
    create_cea2034_with_eq_series,
};
use super::helpers::shorten_curve_name;
use crate::plot::ref_lines::make_ref_series;
use ndarray::Array1;
use std::collections::HashMap;

fn four_panel_curves() -> HashMap<String, crate::plot::Curve> {
    let mut curves = HashMap::new();
    let freq = Array1::from(vec![20.0, 100.0, 1000.0, 10000.0, 20000.0]);
    let spl = Array1::from(vec![80.0, 85.0, 90.0, 85.0, 80.0]);
    for name in [
        "On Axis",
        "Listening Window",
        "Early Reflections",
        "Sound Power",
    ] {
        curves.insert(
            name.to_string(),
            crate::plot::Curve {
                freq: freq.clone(),
                spl: spl.clone(),
                phase: None,
                ..Default::default()
            },
        );
    }
    curves
}

fn di_curves() -> HashMap<String, crate::plot::Curve> {
    let mut curves = HashMap::new();
    let freq = Array1::from(vec![100.0, 1000.0, 10000.0]);
    let spl_primary = Array1::from(vec![80.0, 85.0, 82.0]);
    for name in [
        "On Axis",
        "Listening Window",
        "Early Reflections",
        "Sound Power",
    ] {
        curves.insert(
            name.to_string(),
            crate::plot::Curve {
                freq: freq.clone(),
                spl: spl_primary.clone(),
                phase: None,
                ..Default::default()
            },
        );
    }
    let spl_di = Array1::from(vec![5.0, 6.0, 7.0]);
    for name in ["Early Reflections DI", "Sound Power DI"] {
        curves.insert(
            name.to_string(),
            crate::plot::Curve {
                freq: freq.clone(),
                spl: spl_di.clone(),
                phase: None,
                ..Default::default()
            },
        );
    }
    curves
}

#[test]
fn test_create_cea2034_series() {
    let curves = four_panel_curves();
    let series = create_cea2034_series(&curves);
    assert_eq!(series.len(), 4);
    // Panels in order, short names.
    let panels: Vec<usize> = series.iter().map(|(p, _)| *p).collect();
    assert_eq!(panels, vec![0, 1, 2, 3]);
    let names: Vec<&str> = series.iter().map(|(_, s)| s.name.as_str()).collect();
    assert_eq!(names, vec!["ON", "LW", "ER", "SP"]);

    let eq_response = crate::plot::Curve {
        freq: Array1::from(vec![20.0, 100.0, 1000.0, 10000.0, 20000.0]),
        spl: Array1::from(vec![1.0, 1.0, 1.0, 1.0, 1.0]),
        phase: None,
        ..Default::default()
    };
    let eq_series = create_cea2034_with_eq_series(&curves, &eq_response);
    assert_eq!(eq_series.len(), 4);
    assert_eq!(eq_series[0].1.name, "ON w/EQ");
}

#[test]
fn test_make_ref_series_values() {
    let lines = make_ref_series();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0].x, vec![100.0, 10000.0]);
    assert_eq!(lines[1].x, vec![100.0, 10000.0]);
    assert_eq!(lines[0].y, vec![Some(1.0), Some(1.0)]);
    assert_eq!(lines[1].y, vec![Some(-1.0), Some(-1.0)]);
    assert_eq!(lines[0].name, "+1 dB ref");
    assert_eq!(lines[1].name, "-1 dB ref");
}

#[test]
fn test_create_cea2034_combined_series_counts_and_axes() {
    let curves = di_curves();
    let series = create_cea2034_combined_series(&curves);
    assert_eq!(series.len(), 6);

    let names: Vec<&str> = series.iter().map(|s| s.name.as_str()).collect();
    assert!(names.contains(&"ERDI"));
    assert!(names.contains(&"SPDI"));

    // DI series target the secondary axis; mains stay primary.
    for s in &series {
        if s.name == "ERDI" || s.name == "SPDI" {
            assert_eq!(s.y_axis, 1, "{}", s.name);
        } else {
            assert_eq!(s.y_axis, 0, "{}", s.name);
        }
    }
}

#[test]
fn test_create_cea2034_with_eq_combined_series_counts_and_names() {
    let curves = di_curves();
    let eq = crate::plot::Curve {
        freq: Array1::from(vec![100.0, 1000.0, 10000.0]),
        spl: Array1::from(vec![1.0, -1.0, 0.5]),
        phase: None,
        ..Default::default()
    };
    let series = create_cea2034_with_eq_combined_series(&curves, &eq);
    assert_eq!(series.len(), 6);
    let names: Vec<&str> = series.iter().map(|s| s.name.as_str()).collect();
    assert!(names.contains(&"ON w/EQ"));
    assert!(names.contains(&"LW w/EQ"));
    assert!(names.contains(&"ER w/EQ"));
    assert!(names.contains(&"SP w/EQ"));
    assert!(names.contains(&"ERDI"));
    assert!(names.contains(&"SPDI"));
    // EQ shifts the primary values but leaves DI untouched.
    let on = series.iter().find(|s| s.name == "ON w/EQ").unwrap();
    assert_eq!(on.y, vec![Some(81.0), Some(84.0), Some(82.5)]);
    let erdi = series.iter().find(|s| s.name == "ERDI").unwrap();
    assert_eq!(erdi.y, vec![Some(5.0), Some(6.0), Some(7.0)]);
    assert_eq!(erdi.y_axis, 1);
}

#[test]
fn eq_response_aligns_onto_each_panels_own_grid() {
    // Panel grid differs from the EQ response grid: values must be
    // evaluated at the panel frequencies, never zipped by index.
    let mut curves = four_panel_curves();
    curves.insert(
        "On Axis".to_string(),
        crate::plot::Curve {
            freq: Array1::from(vec![100.0, 400.0, 1600.0]),
            spl: Array1::from(vec![80.0, 80.0, 80.0]),
            phase: None,
            ..Default::default()
        },
    );
    // EQ response is log-linear in frequency on its own grid, so exact
    // values at panel frequencies are known analytically.
    let eq_freq = Array1::from(vec![100.0, 10000.0]);
    let eq_response = crate::plot::Curve {
        freq: eq_freq.clone(),
        spl: Array1::from(vec![0.0, 6.0]),
        phase: None,
        ..Default::default()
    };
    let series = create_cea2034_with_eq_series(&curves, &eq_response);
    let on = &series[0].1;
    assert_eq!(on.x, vec![100.0, 400.0, 1600.0]);
    // At 400/1600 Hz the log-linear response is 6*log10(f/100)/2.
    assert!((on.y[0].unwrap() - 80.0).abs() < 1e-9);
    assert!((on.y[1].unwrap() - (80.0 + 3.0 * (4.0f64).log10())).abs() < 1e-9);
    assert!((on.y[2].unwrap() - (80.0 + 3.0 * (16.0f64).log10())).abs() < 1e-9);
}

#[test]
fn test_shorten_curve_name() {
    // Test basic curve name abbreviations
    assert_eq!(shorten_curve_name("On Axis"), "ON");
    assert_eq!(shorten_curve_name("Listening Window"), "LW");
    assert_eq!(shorten_curve_name("Early Reflections"), "ER");
    assert_eq!(shorten_curve_name("Sound Power"), "SP");
    assert_eq!(shorten_curve_name("Estimated In-Room Response"), "PIR");

    // Test DI curve abbreviations
    assert_eq!(shorten_curve_name("Early Reflections DI"), "ERDI");
    assert_eq!(shorten_curve_name("Sound Power DI"), "SPDI");

    // Test unknown curve name (should return original)
    assert_eq!(shorten_curve_name("Unknown Curve"), "Unknown Curve");
    assert_eq!(shorten_curve_name(""), "");

    // Test case sensitivity (should return original since no exact match)
    assert_eq!(shorten_curve_name("on axis"), "on axis");
    assert_eq!(shorten_curve_name("ON AXIS"), "ON AXIS");
}

#[test]
fn test_shorten_curve_name_edge_cases() {
    // Long unknown name should be returned unchanged
    let long_name = "A".repeat(200);
    assert_eq!(shorten_curve_name(&long_name), long_name.as_str());

    // Whitespace-only unknown name
    assert_eq!(shorten_curve_name("   "), "   ");

    // Names containing special characters
    assert_eq!(shorten_curve_name("On Axis @ 0°"), "On Axis @ 0°");

    // Partial match should not abbreviate
    assert_eq!(shorten_curve_name("On Axis DI"), "On Axis DI");
    assert_eq!(shorten_curve_name("Sound Power X"), "Sound Power X");
}

#[test]
fn missing_samples_become_gaps_and_broadband_gain_stays_visible() {
    let mut curves = four_panel_curves();
    curves.get_mut("On Axis").unwrap().spl[2] = f64::NAN;
    let series = create_cea2034_series(&curves);
    let on_axis = &series.iter().find(|(panel, _)| *panel == 0).unwrap().1;
    assert_eq!(on_axis.y[2], None, "NaN sample must render as a gap");
    assert!(on_axis.y[1].is_some() && on_axis.y[3].is_some());

    // A broadband +6 dB shift must remain visible: fixed axes and no
    // per-curve recentering anywhere in series creation.
    let mut shifted = four_panel_curves();
    for curve in shifted.values_mut() {
        curve.spl.mapv_inplace(|v| v + 6.0);
    }
    let base = create_cea2034_series(&four_panel_curves());
    let moved = create_cea2034_series(&shifted);
    for ((_, a), (_, b)) in base.iter().zip(&moved) {
        for (y0, y1) in a.y.iter().zip(&b.y) {
            assert_eq!(y1.unwrap() - y0.unwrap(), 6.0);
        }
    }
    let figures = super::plot::plot_spin_details(Some(&shifted), None);
    assert_eq!(figures[0].y.min, Some(-10.0));
    assert_eq!(figures[0].y.max, Some(10.0));
}
