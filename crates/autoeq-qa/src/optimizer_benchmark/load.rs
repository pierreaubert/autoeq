
use super::benchmark_manifest::BenchmarkManifest;
use super::benchmark_manifest::objective_for_curve;
use super::helpers::NORMALIZATION_REFERENCE_HZ;
use super::helpers::log_grid;
use super::helpers::normalized_resample;
use super::read::read_headphone_csv;
use super::read::read_room_csv;
use super::types::FixtureDeclaration;
use super::types::LoadedCase;
use super::validate::validate_sample_rate_support;
use crate::optimizer_benchmark_sources::{SourceSnapshot, resolve_room_input_paths};
use autoeq_optim::PeqModel;

pub(super) fn load_case(
    declaration: &FixtureDeclaration,
    manifest: &BenchmarkManifest,
    sources: &SourceSnapshot,
    sample_rate_hz: f64,
) -> Result<LoadedCase, String> {
    validate_sample_rate_support(declaration, sample_rate_hz)?;
    match declaration.kind.as_str() {
        "analytic_peq" => load_analytic_case(declaration, manifest, sample_rate_hz),
        "measured_headphone_csv" => {
            load_measured_headphone_case(declaration, manifest, sources, sample_rate_hz)
        }
        "measured_room_csv" => {
            load_measured_room_case(declaration, manifest, sources, sample_rate_hz)
        }
        unknown => Err(format!(
            "unknown fixture kind '{unknown}' for {}",
            declaration.id
        )),
    }
}

pub(super) fn load_analytic_case(
    declaration: &FixtureDeclaration,
    manifest: &BenchmarkManifest,
    sample_rate_hz: f64,
) -> Result<LoadedCase, String> {
    validate_sample_rate_support(declaration, sample_rate_hz)?;
    let count = declaration
        .frequency_points
        .filter(|count| *count >= 16)
        .ok_or_else(|| {
            format!(
                "{} needs at least 16 analytic frequency points",
                declaration.id
            )
        })?;
    let freqs = log_grid(
        declaration.frequency_min_hz,
        declaration.frequency_max_hz,
        count,
    );
    let plant_parameters = declaration
        .plant_filters_hz_q_gain_db
        .iter()
        .flat_map(|[frequency, q, gain]| [frequency.log10(), *q, *gain])
        .collect::<Vec<_>>();
    let plant_transfer =
        autoeq_optim::x2peq::x2spl(&freqs, &plant_parameters, sample_rate_hz, PeqModel::Pk);
    let make_channel = |id: &str, offset: f64| {
        let response = freqs
            .iter()
            .zip(plant_transfer.iter())
            .map(|(&frequency, &plant)| {
                let octaves = (frequency / 1_000.0).log2();
                let ripple = declaration.ripple_amplitude_db
                    * (std::f64::consts::TAU
                        * declaration.ripple_cycles_per_octave
                        * (frequency / 250.0).log2())
                    .sin();
                plant
                    + declaration.tilt_db_per_octave * octaves
                    + ripple
                    + offset * (frequency / 1_000.0).log2().tanh()
            })
            .collect::<Vec<_>>();
        objective_for_curve(
            id,
            freqs.clone(),
            response,
            declaration,
            manifest,
            sample_rate_hz,
        )
    };
    let training = vec![
        make_channel("left", 0.0)?,
        make_channel("right", declaration.right_channel_offset_db)?,
    ];
    Ok(LoadedCase {
        declaration: declaration.clone(),
        freqs,
        training,
        held_out: Vec::new(),
    })
}

pub(super) fn load_measured_headphone_case(
    declaration: &FixtureDeclaration,
    manifest: &BenchmarkManifest,
    sources: &SourceSnapshot,
    sample_rate_hz: f64,
) -> Result<LoadedCase, String> {
    let csv_path = declaration
        .source_paths
        .first()
        .ok_or_else(|| format!("{} is missing its measurement CSV", declaration.id))?;
    let (left, right) = read_headphone_csv(sources.bytes_for(csv_path)?, csv_path)?;
    let freqs = log_grid(
        declaration.frequency_min_hz,
        declaration.frequency_max_hz,
        257,
    );
    let left = normalized_resample(&left, &freqs, NORMALIZATION_REFERENCE_HZ)?;
    let right = normalized_resample(&right, &freqs, NORMALIZATION_REFERENCE_HZ)?;
    let training = vec![
        objective_for_curve(
            "left",
            freqs.clone(),
            left,
            declaration,
            manifest,
            sample_rate_hz,
        )?,
        objective_for_curve(
            "right",
            freqs.clone(),
            right,
            declaration,
            manifest,
            sample_rate_hz,
        )?,
    ];
    Ok(LoadedCase {
        declaration: declaration.clone(),
        freqs,
        training,
        held_out: Vec::new(),
    })
}

pub(super) fn load_measured_room_case(
    declaration: &FixtureDeclaration,
    manifest: &BenchmarkManifest,
    sources: &SourceSnapshot,
    sample_rate_hz: f64,
) -> Result<LoadedCase, String> {
    let room_inputs = resolve_room_input_paths(&declaration.source_paths)?;
    let training_paths = [
        ("left", room_inputs.training_left),
        ("right", room_inputs.training_right),
    ];
    let freqs = log_grid(
        declaration.frequency_min_hz,
        declaration.frequency_max_hz,
        192,
    );
    let mut training = Vec::new();
    for (id, relative) in training_paths {
        let points = read_room_csv(sources.bytes_for(relative)?, relative)?;
        let spl = normalized_resample(&points, &freqs, NORMALIZATION_REFERENCE_HZ)?;
        training.push(objective_for_curve(
            id,
            freqs.clone(),
            spl,
            declaration,
            manifest,
            sample_rate_hz,
        )?);
    }
    let held_out_paths = [
        ("heldout_left_1", room_inputs.held_out_left_1),
        ("heldout_left_2", room_inputs.held_out_left_2),
        ("heldout_right_1", room_inputs.held_out_right_1),
        ("heldout_right_2", room_inputs.held_out_right_2),
    ];
    let mut held_out = Vec::new();
    for (id, relative) in held_out_paths {
        let points = read_room_csv(sources.bytes_for(relative)?, relative)?;
        let spl = normalized_resample(&points, &freqs, NORMALIZATION_REFERENCE_HZ)?;
        held_out.push(objective_for_curve(
            id,
            freqs.clone(),
            spl,
            declaration,
            manifest,
            sample_rate_hz,
        )?);
    }
    Ok(LoadedCase {
        declaration: declaration.clone(),
        freqs,
        training,
        held_out,
    })
}
