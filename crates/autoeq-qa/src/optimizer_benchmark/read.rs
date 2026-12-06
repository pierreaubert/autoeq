
use super::helpers::parse_finite;
use super::types::CurvePoints;
use super::types::HeadphoneEarCurves;
use super::validate::validate_curve_points;

pub(super) fn read_headphone_csv(
    bytes: &[u8],
    source_label: &str,
) -> Result<HeadphoneEarCurves, String> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .from_reader(bytes);
    let mut left = Vec::new();
    let mut right = Vec::new();
    for record in reader.records() {
        let record = record.map_err(|error| format!("{source_label}: {error}"))?;
        let Some(frequency) = record.get(0).and_then(parse_finite) else {
            continue;
        };
        let Some(left_db) = record.get(1).and_then(parse_finite) else {
            continue;
        };
        let Some(right_frequency) = record.get(2).and_then(parse_finite) else {
            continue;
        };
        let Some(right_db) = record.get(3).and_then(parse_finite) else {
            continue;
        };
        left.push((frequency, left_db));
        right.push((right_frequency, right_db));
    }
    validate_curve_points(&left, source_label)?;
    validate_curve_points(&right, source_label)?;
    Ok((left, right))
}

pub(super) fn read_room_csv(bytes: &[u8], source_label: &str) -> Result<CurvePoints, String> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(bytes);
    let mut points = Vec::new();
    for record in reader.records() {
        let record = record.map_err(|error| format!("{source_label}: {error}"))?;
        let Some(frequency) = record.get(0).and_then(parse_finite) else {
            continue;
        };
        let Some(spl) = record.get(1).and_then(parse_finite) else {
            continue;
        };
        if (20.0..=500.0).contains(&frequency) {
            points.push((frequency, spl));
        }
    }
    validate_curve_points(&points, source_label)?;
    Ok(points)
}
