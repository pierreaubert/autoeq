
use super::consts::MAX_IR_DISPLAY_POINTS;
use super::consts::MEASUREMENTS_INDEX_FILENAME;
use super::helpers::sanitize_name;
use super::record::record_curve_files;
use super::record::record_file;
use super::types::ExtractedMeasurementFiles;
use super::write::write_curve_csv;
use super::write::write_curve_metadata_json;
use super::write::write_ir_csv;
use super::write::write_ir_f64;
use super::write::write_json_file;
use roomeq_model::{
    ChannelEarlyLateCurves, ChannelResonanceDecays, ChannelWaterfall, ChannelWavelet, CurveData,
    DspGraph, IrWaveform, MeasuredRoomAcoustics,
};
use std::io;
use std::path::Path;

pub(super) fn extract_curve(
    dir: &Path,
    extracted: &mut ExtractedMeasurementFiles,
    index: &mut serde_json::Map<String, serde_json::Value>,
    channel: &str,
    kind: &str,
    file_name: String,
    curve: Option<CurveData>,
) -> Option<CurveData> {
    let curve = curve?;
    let path = dir.join(&file_name);
    let metadata_file_name = format!("{file_name}.json");
    let metadata_path = dir.join(&metadata_file_name);
    if write_curve_csv(&path, &curve).is_ok()
        && write_curve_metadata_json(&metadata_path, &curve).is_ok()
    {
        record_curve_files(
            extracted,
            index,
            channel,
            kind,
            &file_name,
            &metadata_file_name,
        );
        None
    } else {
        Some(curve)
    }
}

pub(super) fn extract_ir(
    dir: &Path,
    extracted: &mut ExtractedMeasurementFiles,
    index: &mut serde_json::Map<String, serde_json::Value>,
    channel: &str,
    kind: &str,
    file_name: String,
    ir: Option<IrWaveform>,
) -> Option<IrWaveform> {
    let ir = ir?;
    if ir.time_ms.len() > MAX_IR_DISPLAY_POINTS {
        let source_file_name = file_name.replace(".csv", ".ir64");
        let display_file_name = file_name.replace(".csv", "_display.csv");
        if write_ir_f64(&dir.join(&source_file_name), &ir).is_ok()
            && write_ir_csv(&dir.join(&display_file_name), &ir).is_ok()
        {
            record_file(extracted, index, channel, kind, &source_file_name);
            record_file(
                extracted,
                index,
                channel,
                &format!("{kind}_display"),
                &display_file_name,
            );
            return None;
        }
        return Some(ir);
    }
    let path = dir.join(&file_name);
    match write_ir_csv(&path, &ir) {
        Ok(()) => {
            record_file(extracted, index, channel, kind, &file_name);
            None
        }
        Err(_) => Some(ir),
    }
}

pub(super) fn extract_json_blob<T: serde::Serialize>(
    dir: &Path,
    extracted: &mut ExtractedMeasurementFiles,
    index: &mut serde_json::Map<String, serde_json::Value>,
    channel: &str,
    kind: &str,
    file_name: String,
    value: Option<T>,
) -> Option<T> {
    let value = value?;
    let path = dir.join(&file_name);
    match write_json_file(&path, &value) {
        Ok(()) => {
            record_file(extracted, index, channel, kind, &file_name);
            None
        }
        Err(_) => Some(value),
    }
}

/// Strip heavy measurement blobs from `output`, writing them as CSV/JSON
/// files into `assets_dir`. DSP data (plugins, metadata, ledger) stays in
/// the JSON. On write failure the blob is kept inline so no data is lost.
pub fn extract_measurements_to_assets(
    output: &mut DspGraph,
    assets_dir: &Path,
) -> ExtractedMeasurementFiles {
    extract_measurements_to_assets_with_index_writer(output, assets_dir, &mut |path, value| {
        write_json_file(path, value)
    })
}

pub(super) fn extract_measurements_to_assets_with_index_writer(
    output: &mut DspGraph,
    assets_dir: &Path,
    write_index: &mut impl FnMut(&Path, &serde_json::Value) -> io::Result<()>,
) -> ExtractedMeasurementFiles {
    let symmetric_pairs = crate::symmetric_report::pairs(output);
    let mut extracted = ExtractedMeasurementFiles::default();
    let mut channel_index = serde_json::Map::new();
    let mut deployed_index = serde_json::Map::new();
    let mut channels: Vec<String> = output.channels.keys().cloned().collect();
    channels.sort();
    for name in channels {
        let Some(chain) = output.channels.get_mut(&name) else {
            continue;
        };
        let tag = sanitize_name(&name);
        chain.initial_curve = extract_curve(
            assets_dir,
            &mut extracted,
            &mut channel_index,
            &name,
            "initial_curve",
            format!("{tag}__initial.csv"),
            chain.initial_curve.take(),
        );
        chain.final_curve = extract_curve(
            assets_dir,
            &mut extracted,
            &mut channel_index,
            &name,
            "final_curve",
            format!("{tag}__final.csv"),
            chain.final_curve.take(),
        );
        chain.eq_response = extract_curve(
            assets_dir,
            &mut extracted,
            &mut channel_index,
            &name,
            "eq_response",
            format!("{tag}__eq.csv"),
            chain.eq_response.take(),
        );
        chain.target_curve = extract_curve(
            assets_dir,
            &mut extracted,
            &mut channel_index,
            &name,
            "target_curve",
            format!("{tag}__target.csv"),
            chain.target_curve.take(),
        );
        chain.pre_ir = extract_ir(
            assets_dir,
            &mut extracted,
            &mut channel_index,
            &name,
            "pre_ir",
            format!("{tag}__pre_ir.csv"),
            chain.pre_ir.take(),
        );
        chain.post_ir = extract_ir(
            assets_dir,
            &mut extracted,
            &mut channel_index,
            &name,
            "post_ir",
            format!("{tag}__post_ir.csv"),
            chain.post_ir.take(),
        );
        chain.early_late_curves = extract_json_blob::<ChannelEarlyLateCurves>(
            assets_dir,
            &mut extracted,
            &mut channel_index,
            &name,
            "early_late_curves",
            format!("{tag}__early_late_curves.json"),
            chain.early_late_curves.take(),
        );
        chain.waterfall = extract_json_blob::<ChannelWaterfall>(
            assets_dir,
            &mut extracted,
            &mut channel_index,
            &name,
            "waterfall",
            format!("{tag}__waterfall.json"),
            chain.waterfall.take(),
        );
        chain.resonance_decays = extract_json_blob::<ChannelResonanceDecays>(
            assets_dir,
            &mut extracted,
            &mut channel_index,
            &name,
            "resonance_decays",
            format!("{tag}__resonance_decays.json"),
            chain.resonance_decays.take(),
        );
        chain.wavelet = extract_json_blob::<ChannelWavelet>(
            assets_dir,
            &mut extracted,
            &mut channel_index,
            &name,
            "wavelet",
            format!("{tag}__wavelet.json"),
            chain.wavelet.take(),
        );
        if let Some(drivers) = chain.drivers.as_mut() {
            for (index, driver) in drivers.iter_mut().enumerate() {
                let driver_tag = sanitize_name(&driver.name);
                driver.measured_acoustics = extract_json_blob::<MeasuredRoomAcoustics>(
                    assets_dir,
                    &mut extracted,
                    &mut channel_index,
                    &name,
                    &format!("driver{index}_{driver_tag}_measured_acoustics"),
                    format!("{tag}__driver{index}_{driver_tag}__measured_acoustics.json"),
                    driver.measured_acoustics.take(),
                );
                let kind = format!("driver{index}_{driver_tag}_initial_curve");
                let before = driver.initial_curve.take();
                driver.initial_curve = extract_curve(
                    assets_dir,
                    &mut extracted,
                    &mut channel_index,
                    &name,
                    &kind,
                    format!("{tag}__driver{index}_{driver_tag}__initial.csv"),
                    before,
                );
            }
        }
    }
    let mut deployed: Vec<String> = output.deployed_source_curves.keys().cloned().collect();
    deployed.sort();
    let mut deployed_metadata_index = serde_json::Map::new();
    for name in deployed {
        if let Some(curve) = output.deployed_source_curves.remove(&name) {
            let tag = sanitize_name(&name);
            let file_name = format!("deployed__{tag}.csv");
            let metadata_file_name = format!("{file_name}.json");
            let path = assets_dir.join(&file_name);
            let metadata_path = assets_dir.join(&metadata_file_name);
            if write_curve_csv(&path, &curve).is_ok()
                && write_curve_metadata_json(&metadata_path, &curve).is_ok()
            {
                extracted.files.push(file_name.clone());
                deployed_index.insert(name.clone(), serde_json::Value::String(file_name));
                extracted.files.push(metadata_file_name.clone());
                deployed_metadata_index.insert(name, serde_json::Value::String(metadata_file_name));
            } else {
                output.deployed_source_curves.insert(name, curve);
            }
        }
    }
    extracted.files.sort();
    if !channel_index.is_empty() || !deployed_index.is_empty() {
        let mut root = serde_json::Map::new();
        root.insert("symmetric_pairs".to_owned(), symmetric_pairs);
        root.insert(
            "channels".to_string(),
            serde_json::Value::Object(channel_index),
        );
        root.insert(
            "deployed_source_curves".to_string(),
            serde_json::Value::Object(deployed_index),
        );
        root.insert(
            "deployed_source_curve_metadata".to_string(),
            serde_json::Value::Object(deployed_metadata_index),
        );
        let index_value = serde_json::Value::Object(root);
        let path = assets_dir.join(MEASUREMENTS_INDEX_FILENAME);
        if write_index(&path, &index_value).is_ok() {
            extracted
                .files
                .push(MEASUREMENTS_INDEX_FILENAME.to_string());
            extracted.files.sort();
        }
        extracted.index = index_value;
    }
    extracted
}
