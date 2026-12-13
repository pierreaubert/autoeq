use super::device_range::DeviceRange;
use super::helpers::is_supported_profiled_apo_filter_kind;
use super::product_renderer::ProductRenderer;
use super::profiled::profiled_apo_filter_kind;
use super::profiled::profiled_apo_filter_refusal;
use super::required::required_filter_types;
use super::required::required_profiled_apo_filter_types;
use super::validate::validate_declared_tokens;
use crate::OptimParams;
use serde::{Deserialize, Serialize};

/// Caller-provided device settings. These values vary by machine; there is no
/// inferred hardware profile or assumed playback chain.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DeviceProfile {
    pub id: String,
    /// Explicit playback endpoint identifier for the current machine.
    pub playback_device_id: String,
    pub renderer: ProductRenderer,
    pub sample_rate_hz: f64,
    pub maximum_filter_count: usize,
    /// PEQ model names use the stable `PeqModel::to_string()` spelling.
    pub supported_peq_models: Vec<String>,
    /// Renderer short names for filter types, e.g. `PK`, `LS`, or `HP`.
    pub supported_filter_types: Vec<String>,
    pub frequency_hz: DeviceRange,
    pub q: DeviceRange,
    pub gain_db: DeviceRange,
    /// Explicit APO preamp value. The checked writer serializes this at 0.1 dB.
    pub preamp_db: Option<f64>,
}

impl DeviceProfile {
    /// Reject invalid or unsupported device settings before an optimizer runs.
    pub fn validate_for_optimizer(&self, params: &OptimParams) -> Result<(), String> {
        if self.id.trim().is_empty() || self.id.trim() != self.id {
            return Err("device profile id must be non-empty and trimmed".into());
        }
        if self.playback_device_id.trim().is_empty()
            || self.playback_device_id.trim() != self.playback_device_id
        {
            return Err("device playback identifier must be non-empty and trimmed".into());
        }
        for (label, range) in [
            ("frequency", self.frequency_hz),
            ("Q", self.q),
            ("gain", self.gain_db),
        ] {
            range.validate(label)?;
        }
        if !self.sample_rate_hz.is_finite() || self.sample_rate_hz <= 0.0 {
            return Err("device sample rate must be finite and positive".into());
        }
        if self.maximum_filter_count == 0 {
            return Err("device profile must allow at least one filter".into());
        }
        if !params.sample_rate.is_finite() || params.sample_rate <= 0.0 {
            return Err("optimizer sample rate must be finite and positive".into());
        }
        if (self.sample_rate_hz - params.sample_rate).abs()
            > self.sample_rate_hz.abs().max(params.sample_rate.abs()) * 1e-12
        {
            return Err(format!(
                "device profile sample rate {} Hz does not match optimizer sample rate {} Hz",
                self.sample_rate_hz, params.sample_rate
            ));
        }
        if !params.min_freq.is_finite()
            || !params.max_freq.is_finite()
            || params.min_freq <= 0.0
            || params.max_freq < params.min_freq
            || params.max_freq >= self.sample_rate_hz / 2.0
        {
            return Err(
                "optimizer frequency bounds must be finite, ordered, positive, and below Nyquist"
                    .into(),
            );
        }
        if self.frequency_hz.minimum <= 0.0
            || self.frequency_hz.maximum >= self.sample_rate_hz / 2.0
            || self.q.minimum <= 0.0
        {
            return Err(
                "device frequency range must be positive and below Nyquist, and Q must be positive"
                    .into(),
            );
        }
        validate_declared_tokens(
            &self.supported_peq_models,
            "PEQ model",
            &[
                "pk",
                "hp-pk",
                "hp-pk-lp",
                "ls-pk",
                "ls-pk-hs",
                "pk-ls-hs",
                "free-pk-free",
                "free",
            ],
        )?;
        validate_declared_tokens(
            &self.supported_filter_types,
            "filter type",
            &[
                "PK", "LP", "LPQ", "HP", "HS", "HPQ", "LS", "BP", "NO", "AP", "LSO", "HSO", "PKM",
                "LSC", "HSC",
            ],
        )?;
        if params.num_filters > self.maximum_filter_count {
            return Err(format!(
                "optimizer requests {} filters but device profile '{}' allows at most {}",
                params.num_filters, self.id, self.maximum_filter_count
            ));
        }
        if !self
            .supported_peq_models
            .iter()
            .any(|model| model == &params.peq_model.to_string())
        {
            return Err(format!(
                "device profile '{}' does not declare PEQ model '{}'",
                self.id, params.peq_model
            ));
        }
        let required_types = if self.renderer == ProductRenderer::EqualizerApo {
            required_profiled_apo_filter_types(
                params.peq_model,
                params.num_filters,
                params.min_q,
                params.max_q,
            )
        } else {
            required_filter_types(params.peq_model)
        };
        if self.renderer == ProductRenderer::EqualizerApo
            && let Some(unsupported) = required_types
                .iter()
                .find(|filter_type| !is_supported_profiled_apo_filter_kind(filter_type))
        {
            return Err(profiled_apo_filter_refusal(unsupported));
        }
        if let Some(unsupported) = required_types.iter().find(|filter_type| {
            !self
                .supported_filter_types
                .iter()
                .any(|v| v == **filter_type)
        }) {
            return Err(format!(
                "device profile '{}' does not declare filter type '{}' required by PEQ model '{}'",
                self.id, unsupported, params.peq_model
            ));
        }
        if !self.frequency_hz.contains(DeviceRange {
            minimum: params.min_freq,
            maximum: params.max_freq,
        }) {
            return Err("optimizer frequency bounds exceed the device profile".into());
        }
        if !self.q.contains(DeviceRange {
            minimum: params.min_q,
            maximum: params.max_q,
        }) {
            return Err("optimizer Q bounds exceed the device profile".into());
        }
        if !self.gain_db.contains(DeviceRange {
            minimum: params.min_db,
            maximum: params.max_db,
        }) {
            return Err("optimizer gain bounds exceed the device profile".into());
        }
        if self.preamp_db.is_none_or(|value| !value.is_finite()) {
            return Err("device profile requires an explicit finite preamp value".into());
        }
        if self.renderer == ProductRenderer::EqualizerApo
            && self.preamp_db.is_some_and(|value| value > 0.0)
        {
            return Err(
                "profiled Equalizer APO export requires a non-positive preamp value".into(),
            );
        }
        if let Some(reason) = self.renderer.capability().refusal_code {
            return Err(format!("renderer {:?} {}", self.renderer, reason.message()));
        }
        Ok(())
    }

    /// Validate an actual designed filter list against declared device limits.
    pub fn validate_filters(
        &self,
        sample_rate_hz: f64,
        filters: &[crate::iir::Biquad],
    ) -> Result<(), String> {
        self.validate_filters_with_mode(sample_rate_hz, filters, false)
    }

    fn validate_filters_with_mode(
        &self,
        sample_rate_hz: f64,
        filters: &[crate::iir::Biquad],
        allow_apo_s1_shelf_q: bool,
    ) -> Result<(), String> {
        if !self.sample_rate_hz.is_finite()
            || self.sample_rate_hz <= 0.0
            || !sample_rate_hz.is_finite()
            || sample_rate_hz <= 0.0
        {
            return Err("filter and device sample rates must be finite and positive".into());
        }
        if (sample_rate_hz - self.sample_rate_hz).abs()
            > self.sample_rate_hz.abs().max(sample_rate_hz.abs()) * 1e-12
        {
            return Err("designed filters use a sample rate outside the device profile".into());
        }
        if filters.len() > self.maximum_filter_count {
            return Err(format!(
                "designed filter count {} exceeds device limit {}",
                filters.len(),
                self.maximum_filter_count
            ));
        }
        for (index, filter) in filters.iter().enumerate() {
            let q = filter.q;
            let gain = filter.db_gain;
            if !filter.srate.is_finite()
                || (filter.srate - sample_rate_hz).abs()
                    > sample_rate_hz.abs().max(filter.srate.abs()) * 1e-12
            {
                return Err(format!(
                    "designed filter {} uses a sample rate outside the device profile",
                    index + 1
                ));
            }
            if !filter.freq.is_finite()
                || filter.freq <= 0.0
                || filter.freq >= sample_rate_hz / 2.0
                || !q.is_finite()
                || q <= 0.0
                || !gain.is_finite()
                || !self.frequency_hz.contains(DeviceRange {
                    minimum: filter.freq,
                    maximum: filter.freq,
                })
                || !(self.q.contains(DeviceRange {
                    minimum: q,
                    maximum: q,
                }) || (allow_apo_s1_shelf_q
                    && self.renderer == ProductRenderer::EqualizerApo
                    && matches!(
                        filter.filter_type,
                        crate::iir::BiquadFilterType::Lowshelf
                            | crate::iir::BiquadFilterType::Highshelf
                    )
                    && (q - crate::iir::DEFAULT_Q_HIGH_LOW_PASS).abs() <= f64::EPSILON))
                || !self.gain_db.contains(DeviceRange {
                    minimum: gain,
                    maximum: gain,
                })
            {
                return Err(format!(
                    "designed filter {} falls outside device limits before serialization",
                    index + 1
                ));
            }
            let filter_type = if self.renderer == ProductRenderer::EqualizerApo {
                profiled_apo_filter_kind(filter)?
            } else {
                filter.filter_type.short_name()
            };
            if !self
                .supported_filter_types
                .iter()
                .any(|supported| supported == filter_type)
            {
                return Err(format!(
                    "device profile '{}' does not declare filter type '{}', used by filter {}",
                    self.id,
                    filter_type,
                    index + 1
                ));
            }
        }
        Ok(())
    }

    /// Return the actual numeric parameters represented by the current APO
    /// text writer and reject any filter that leaves the profile after its
    /// frequency, Q, or gain is serialized.
    pub fn apo_serialized_filters(
        &self,
        sample_rate_hz: f64,
        filters: &[crate::iir::Biquad],
    ) -> Result<Vec<crate::iir::Biquad>, String> {
        if self.renderer != ProductRenderer::EqualizerApo {
            return Err(
                "serialized filter validation is only implemented for Equalizer APO".into(),
            );
        }
        // Accept either pre-serialization optimizer shelves (whose Q lies in
        // `self.q`) or already-serialized APO S=1 shelves (`Q = 1/sqrt(2)`).
        self.validate_filters_with_mode(sample_rate_hz, filters, true)?;
        let mut serialized = Vec::with_capacity(filters.len());
        for filter in filters {
            if !filter.freq.is_finite()
                || filter.freq < 0.0
                || filter.freq.round() > i32::MAX as f64
            {
                return Err(
                    "APO center frequency cannot be represented as an integer Hz value".into(),
                );
            }
            // APO rounds center frequency to integer Hz and formats Q/gain
            // with two decimals. Profiled Equalizer APO emits `LSC 12 dB` and
            // `HSC 12 dB` without a Q token, realizing S = 1 (`Q = 1/sqrt(2)`).
            // Rebuild coefficients from those realized values so callers never
            // evaluate stale coefficients.
            let freq = filter.freq.round();
            let q: f64 = if matches!(
                filter.filter_type,
                crate::iir::BiquadFilterType::Lowshelf | crate::iir::BiquadFilterType::Highshelf
            ) {
                crate::iir::DEFAULT_Q_HIGH_LOW_PASS
            } else {
                format!("{:.2}", filter.q)
                    .parse()
                    .map_err(|_| "APO Q serialization was not numeric")?
            };
            let gain: f64 = format!("{:+.2}", filter.db_gain)
                .parse()
                .map_err(|_| "APO gain serialization was not numeric")?;
            serialized.push(crate::iir::Biquad::new(
                filter.filter_type,
                freq,
                sample_rate_hz,
                q,
                gain,
            ));
        }
        self.validate_filters_with_mode(sample_rate_hz, &serialized, true)?;
        Ok(serialized)
    }

    /// The APO file has one decimal place of preamp precision. Returning the
    /// rounded value makes the emitted profile auditable against what is saved.
    pub fn apo_serialized_preamp_db(&self) -> Result<f64, String> {
        if self.renderer != ProductRenderer::EqualizerApo {
            return Err("preamp serialization is only implemented for Equalizer APO".into());
        }
        let preamp = self
            .preamp_db
            .filter(|value| value.is_finite())
            .ok_or_else(|| "device profile requires an explicit finite preamp value".to_string())?;
        if preamp > 0.0 {
            return Err(
                "profiled Equalizer APO export requires a non-positive preamp value".into(),
            );
        }
        let serialized = format!("{preamp:.1}")
            .parse()
            .map_err(|_| "APO preamp serialization was not numeric".to_string())?;
        if serialized > 0.0 {
            return Err("serialized Equalizer APO preamp must be non-positive".into());
        }
        Ok(serialized)
    }
}
