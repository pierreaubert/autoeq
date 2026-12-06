// Rust guideline compliant 2026-10-09

use autoeq_measurements::{
    load_driver_measurement, load_frequency_response, read_curve_from_csv,
    read_stereo_curves_from_csv,
};
use std::io::Write;
use tempfile::NamedTempFile;

#[test]
fn csv_curve_rejects_nonfinite_and_nonpositive_measurements() {
    for csv in [
        "frequency,spl\n100,NaN\n200,0\n",
        "frequency,spl\n0,0\n200,0\n",
        "frequency,spl\n100,0\n200,not-a-level\n300,0\n",
        "frequency,spl,phase\n100,0,0\n200,0,NaN\n",
        "frequency,spl,phase\n100,0,0\n200,0,missing\n",
        "frequency,spl,phase\n100,0,0\n200,0\n",
        "frequency,spl,coherence\n100,0,0.9\n200,0,missing\n",
    ] {
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(csv.as_bytes()).unwrap();
        assert!(
            read_curve_from_csv(&file.path().to_path_buf()).is_err(),
            "{csv}"
        );
    }
}

#[test]
fn driver_loader_rejects_invalid_values_before_optimization() {
    for csv in [
        "frequency,spl\n100,NaN\n200,0\n",
        "frequency,spl\n0,0\n200,0\n",
        "frequency,spl,phase\n100,0,0\n200,0,NaN\n",
    ] {
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(csv.as_bytes()).unwrap();
        assert!(
            load_driver_measurement(&file.path().to_path_buf()).is_err(),
            "{csv}"
        );
    }
}

#[test]
fn driver_loader_sorts_frequency_and_keeps_phase_attached() {
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(b"frequency,spl,phase\n200,2,20\n100,1,10\n400,4,40\n")
        .unwrap();
    let (frequencies, levels, phases, _, _) =
        load_driver_measurement(&file.path().to_path_buf()).unwrap();
    assert_eq!(frequencies.to_vec(), vec![100.0, 200.0, 400.0]);
    assert_eq!(levels.to_vec(), vec![1.0, 2.0, 4.0]);
    assert_eq!(phases.unwrap().to_vec(), vec![10.0, 20.0, 40.0]);
}

#[test]
fn legacy_frequency_response_loader_rejects_invalid_values() {
    for csv in [
        "frequency,spl\n100,NaN\n200,0\n",
        "frequency,spl\n0,0\n200,0\n",
    ] {
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(csv.as_bytes()).unwrap();
        assert!(
            load_frequency_response(&file.path().to_path_buf()).is_err(),
            "{csv}"
        );
    }
}

#[test]
fn stereo_loader_rejects_nonpositive_frequency_in_either_ear() {
    for csv in [
        "freq_left,spl_left,freq_right,spl_right\n0,0,100,0\n200,0,200,0\n",
        "freq_left,spl_left,freq_right,spl_right\n100,0,-1,0\n200,0,200,0\n",
    ] {
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(csv.as_bytes()).unwrap();
        assert!(read_stereo_curves_from_csv(file.path()).is_err(), "{csv}");
    }
}
