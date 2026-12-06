
use super::helpers::domain;

/// Pad logarithmic domains in log space, keeping automatic bounds positive.
pub(super) fn log_domain(
    auto: Option<(f64, f64)>,
    explicit_min: Option<f64>,
    explicit_max: Option<f64>,
) -> (f64, f64) {
    let valid = |v: &f64| v.is_finite() && *v > 0.0;
    let auto = auto
        .filter(|(lo, hi)| valid(lo) && valid(hi))
        .map(|(lo, hi)| (lo.ln(), hi.ln()));
    let (lo, hi) = domain(
        auto,
        explicit_min.filter(valid).map(f64::ln),
        explicit_max.filter(valid).map(f64::ln),
    );
    (lo.exp(), hi.exp())
}

/// Return conventional audio grid positions within a logarithmic viewport.
pub(crate) fn log_grid_ticks(lo: f64, hi: f64) -> Vec<f64> {
    // Decade subdivisions requested for audio reports; omit 7 to limit clutter.
    let mut ticks = Vec::new();
    for exponent in (lo.log10().floor() as i32).max(-307)..=(hi.log10().ceil() as i32).min(308) {
        let decade = 10.0_f64.powi(exponent);
        for multiple in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0] {
            let value = decade * multiple;
            if value >= lo * (1.0 - 1e-12) && value < hi * (1.0 - 1e-12) {
                ticks.push(value);
            }
        }
    }
    ticks
}
