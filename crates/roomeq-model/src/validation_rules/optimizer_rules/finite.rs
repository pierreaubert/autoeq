//! Declarative numeric finiteness and range validation helpers for optimizer config rules.

use super::super::validation_result::ValidationContext;

pub(super) fn finite(ctx: &mut ValidationContext<'_>, path: &str, value: f64) {
    if !value.is_finite() {
        ctx.add_error(format!("{path} must be finite, got {value}"));
    }
}

pub(super) fn finite_nonneg(ctx: &mut ValidationContext<'_>, path: &str, value: f64) {
    if !value.is_finite() || value < 0.0 {
        ctx.add_error(format!(
            "{path} must be finite and non-negative, got {value}"
        ));
    }
}

pub(super) fn finite_positive(ctx: &mut ValidationContext<'_>, path: &str, value: f64) {
    if !value.is_finite() || value <= 0.0 {
        ctx.add_error(format!("{path} must be finite and positive, got {value}"));
    }
}

pub(super) fn finite_in(ctx: &mut ValidationContext<'_>, path: &str, value: f64, lo: f64, hi: f64) {
    if !value.is_finite() || value < lo || value > hi {
        ctx.add_error(format!(
            "{path} must be finite and in [{lo}, {hi}], got {value}"
        ));
    }
}

pub(super) fn finite_opt(ctx: &mut ValidationContext<'_>, path: &str, value: Option<f64>) {
    if let Some(value) = value {
        finite(ctx, path, value);
    }
}

pub(super) fn finite_opt_nonneg(ctx: &mut ValidationContext<'_>, path: &str, value: Option<f64>) {
    if let Some(value) = value {
        finite_nonneg(ctx, path, value);
    }
}

pub(super) fn finite_opt_positive(ctx: &mut ValidationContext<'_>, path: &str, value: Option<f64>) {
    if let Some(value) = value {
        finite_positive(ctx, path, value);
    }
}

pub(super) fn all_finite_prefixed(
    ctx: &mut ValidationContext<'_>,
    prefix: &str,
    fields: &[(&str, f64)],
) {
    for &(field, value) in fields {
        if !value.is_finite() {
            ctx.add_error(format!("{prefix}.{field} must be finite, got {value}"));
        }
    }
}

pub(super) fn all_finite_nonneg(ctx: &mut ValidationContext<'_>, fields: &[(&str, f64)]) {
    for &(path, value) in fields {
        finite_nonneg(ctx, path, value);
    }
}

pub(super) fn all_finite_nonneg_prefixed(
    ctx: &mut ValidationContext<'_>,
    prefix: &str,
    fields: &[(&str, f64)],
) {
    for &(field, value) in fields {
        if !value.is_finite() || value < 0.0 {
            ctx.add_error(format!(
                "{prefix}.{field} must be finite and non-negative, got {value}"
            ));
        }
    }
}

pub(super) fn all_finite_positive_prefixed(
    ctx: &mut ValidationContext<'_>,
    prefix: &str,
    fields: &[(&str, f64)],
) {
    for &(field, value) in fields {
        if !value.is_finite() || value <= 0.0 {
            ctx.add_error(format!(
                "{prefix}.{field} must be finite and positive, got {value}"
            ));
        }
    }
}

pub(super) fn all_positive_prefixed(
    ctx: &mut ValidationContext<'_>,
    prefix: &str,
    fields: &[(&str, f64)],
) {
    for &(field, value) in fields {
        if value <= 0.0 {
            ctx.add_error(format!("{prefix}.{field} ({value}) must be positive"));
        }
    }
}

pub(super) fn all_nonneg_prefixed(
    ctx: &mut ValidationContext<'_>,
    prefix: &str,
    fields: &[(&str, f64)],
) {
    for &(field, value) in fields {
        if value < 0.0 {
            ctx.add_error(format!("{prefix}.{field} ({value}) must be non-negative"));
        }
    }
}
