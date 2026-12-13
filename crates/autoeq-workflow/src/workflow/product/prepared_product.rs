
use super::load::load_product_source;
use super::load::load_product_target;
use super::helpers::ensure_curve_covers_band;
use super::target_profile::TargetProfile;
use super::types::ProductCurves;
use super::types::ProductMode;
use super::types::ProductRequest;
use super::types::ProductSource;
use super::types::ProductSourceAdapters;
use super::types::TargetCompatibility;
use super::types::TargetCompatibilityStatus;
use super::validate::validate_source_mode;
use crate::{Curve, OptimParams, read};
use autoeq_measurements::MeasurementRecord;
use std::collections::HashMap;
use std::error::Error;

/// Loaded records and curve collections ready for normalization and objective
/// construction. Source and target provenance remain independent.
#[derive(Debug, Clone)]
pub struct PreparedProduct {
    pub mode: ProductMode,
    pub source_record: MeasurementRecord,
    pub target_profile: TargetProfile,
    pub target_compatibility: TargetCompatibility,
    pub spin_curves: Option<HashMap<String, Curve>>,
}

impl PreparedProduct {
    /// Load a product request through caller-supplied source/cache adapters.
    pub async fn load(
        request: &ProductRequest,
        params: &OptimParams,
        adapters: &ProductSourceAdapters<'_>,
    ) -> Result<Self, Box<dyn Error>> {
        if request.mode == ProductMode::Room {
            return Err("Room correction is handled by the existing RoomEQ CLI/workflow".into());
        }
        request
            .device_profile
            .validate_for_optimizer(params)
            .map_err(std::io::Error::other)?;
        validate_source_mode(request.mode, &request.source)?;
        let mode_matches_loss = match request.mode {
            ProductMode::Speaker => matches!(
                params.loss,
                crate::LossType::SpeakerFlat
                    | crate::LossType::SpeakerFlatAsymmetric
                    | crate::LossType::SpeakerScore
                    | crate::LossType::Epa
            ),
            ProductMode::Headphone => matches!(
                params.loss,
                crate::LossType::HeadphoneFlat
                    | crate::LossType::HeadphoneScore
                    | crate::LossType::Epa
            ),
            ProductMode::Room => false,
        };
        if !mode_matches_loss {
            return Err(format!(
                "product mode {:?} does not match optimizer loss {:?}",
                request.mode, params.loss
            )
            .into());
        }

        let (mut source_record, spin_curves) =
            load_product_source(&request.source, adapters).await?;
        let declared_rig = match &request.source {
            ProductSource::Csv {
                measurement_rig, ..
            }
            | ProductSource::SpeakerApi {
                measurement_rig, ..
            }
            | ProductSource::HeadphoneApi {
                measurement_rig, ..
            } => measurement_rig,
        };
        if let Some(measurement_rig) = declared_rig {
            source_record.provenance.measurement_rig = Some(measurement_rig.clone());
        }
        if let Some(rig) = &source_record.provenance.measurement_rig {
            rig.validate()?;
        }
        let target_profile = load_product_target(&request.target, &source_record.curve)?;
        let target_compatibility = target_profile.assess_compatibility(&source_record);
        if request.reject_declared_target_mismatch
            && target_compatibility.status == TargetCompatibilityStatus::DeclaredMismatch
        {
            return Err(
                format!("target rig mismatch: {}", target_compatibility.explanation).into(),
            );
        }
        Ok(Self {
            mode: request.mode,
            source_record,
            target_profile,
            target_compatibility,
            spin_curves,
        })
    }

    /// Normalize source and target onto one validated grid for objective
    /// construction while keeping the raw source/target records available.
    pub fn curves_for_optimizer(
        &self,
        params: &OptimParams,
    ) -> Result<ProductCurves, Box<dyn Error>> {
        let points = if self.mode == ProductMode::Headphone {
            120
        } else {
            200
        };
        let grid = crate::workflow::VisualizationGridConfig {
            points,
            min_freq: Some(params.min_freq),
            max_freq: Some(params.max_freq),
        }
        .create_frequency_grid(params)?;
        // Product mode refuses extrapolation rather than treating a missing
        // end of a measurement or target as measured support.
        ensure_curve_covers_band(
            &self.source_record.curve,
            "measurement source",
            params.min_freq,
            params.max_freq,
        )?;
        ensure_curve_covers_band(
            &self.target_profile.record.curve,
            "target source",
            params.min_freq,
            params.max_freq,
        )?;
        if let Some(curves) = &self.spin_curves {
            for (name, curve) in curves {
                ensure_curve_covers_band(
                    curve,
                    &format!("speaker scoring curve '{name}'"),
                    params.min_freq,
                    params.max_freq,
                )?;
            }
        }
        let (input_curve, target_curve, deviation_curve) = normalize_product_curves(self, &grid);
        let spin_curves = self.spin_curves.as_ref().map(|curves| {
            curves
                .iter()
                .map(|(name, curve)| (name.clone(), read::interpolate_log_space(&grid, curve)))
                .collect()
        });
        Ok(ProductCurves {
            standard_freq: grid,
            input_curve,
            target_curve,
            deviation_curve,
            spin_curves,
        })
    }
}

/// Keep source and target records intact while constructing a grid-specific
/// target curve for an optimizer request.
pub fn normalize_product_curves(
    prepared: &PreparedProduct,
    grid: &ndarray::Array1<f64>,
) -> (Curve, Curve, Curve) {
    let input = read::normalize_and_interpolate_response(grid, &prepared.source_record.curve);
    let target =
        read::normalize_and_interpolate_response(grid, &prepared.target_profile.record.curve);
    let deviation = Curve {
        freq: grid.clone(),
        spl: &target.spl - &input.spl,
        phase: None,
        ..Default::default()
    };
    (input, target, deviation)
}
