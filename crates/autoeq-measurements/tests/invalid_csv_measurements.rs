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

#[test]
fn driver_and_frequency_loaders_handle_tab_headers_3col_rew_and_reject_missing_spl_col() {
    // 1. Tab-delimited header with spaces before units must not misindex SPL onto Phase.
    let mut tab_file = NamedTempFile::new().unwrap();
    tab_file
        .write_all(b"* REW comment\nFreq (Hz)\tSPL (dB)\tPhase (deg)\n100.0\t82.5\t-120.0\n200.0\t84.0\t-140.0\n")
        .unwrap();
    let (freqs, spls, phases, _, _) =
        load_driver_measurement(&tab_file.path().to_path_buf()).unwrap();
    assert_eq!(freqs.to_vec(), vec![100.0, 200.0]);
    assert_eq!(spls.to_vec(), vec![82.5, 84.0]);
    assert_eq!(phases.unwrap().to_vec(), vec![-120.0, -140.0]);

    // 2. load_frequency_response handles 3-column REW exports with * and ; comments.
    let (f2, s2) = load_frequency_response(&tab_file.path().to_path_buf()).unwrap();
    assert_eq!(f2.to_vec(), vec![100.0, 200.0]);
    assert_eq!(s2.to_vec(), vec![82.5, 84.0]);

    // 3. Alternative SPL column names like level_db / dBFS work without loading frequency as SPL.
    let mut level_file = NamedTempFile::new().unwrap();
    level_file
        .write_all(b"bin,frequency_hz,level_db\n0,100.0,-32.5\n1,200.0,-30.0\n")
        .unwrap();
    let (f3, s3, _, _, _) = load_driver_measurement(&level_file.path().to_path_buf()).unwrap();
    assert_eq!(f3.to_vec(), vec![100.0, 200.0]);
    assert_eq!(s3.to_vec(), vec![-32.5, -30.0]);

    // 4. Header with frequency but no recognizable SPL column must fail rather than alias freq->SPL.
    let mut bad_header = NamedTempFile::new().unwrap();
    bad_header
        .write_all(b"bin,frequency_hz,mystery_col\n0,100.0,1.0\n1,200.0,2.0\n")
        .unwrap();
    assert!(load_driver_measurement(&bad_header.path().to_path_buf()).is_err());

    // 5. Whitespace mono header `Freq Hz SPL dB` is not misclassified as stereo.
    let mut ws_mono = NamedTempFile::new().unwrap();
    ws_mono
        .write_all(b"Freq Hz  SPL dB\n100.0 78.0\n200.0 79.0\n")
        .unwrap();
    let (f5, s5) = load_frequency_response(&ws_mono.path().to_path_buf()).unwrap();
    assert_eq!(f5.to_vec(), vec![100.0, 200.0]);
    assert_eq!(s5.to_vec(), vec![78.0, 79.0]);
}
