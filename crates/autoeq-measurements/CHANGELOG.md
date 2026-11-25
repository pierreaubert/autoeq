# Changelog

## Unreleased

- Read REW response exports with starred metadata and named frequency, SPL, and
  phase columns without interpreting metadata punctuation as data columns.

## 0.5.6

- CSV loading dispatches by recognized schema: `read_stereo_curves_from_csv`
  preserves both ears on their own grids, `StereoCurves::averaged` aligns the
  right ear onto the left grid over the frequency overlap instead of averaging
  by row, and ambiguous headerless files with four or more columns are refused
  (column 3 is driver phase or the right-ear frequency) instead of fabricating
  phase. `load_frequency_response` keeps the headerless stereo layout as its
  explicit disambiguation.
- `interpolate` and `interpolate_log_space` delegate to `autoeq-core`, so the
  retained source resolution survives denser grids and one implementation owns
  metadata handling.

## 0.5.5

- CEA2034 smoothness (`sm`) now matches spinorama's
  `compute_smoothness_regression`: the response is normalized to the
  reference slope of -ln(10) dB per decade before the R² computation
  (clamped to [0, 1]), instead of plain Pearson R² of the raw
  response. The frequency band is now inclusive [100, 16000] Hz.
  Preference scores that include SM_PIR will change accordingly.

- Sort target CSV rows while preserving phase, coherence, and noise-floor alignment; reject duplicate frequencies.
- Added explicit cache-root APIs for isolated measurement acquisition and
  inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `autoeq-measurements` as the canonical measurement-loading and preprocessing boundary.
