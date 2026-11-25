# Changelog

## Unreleased

- Evidence envelopes can be combined across repeated sweeps: declared common calibration bias is preserved whole while the independent RMS remainder shrinks with repeat count; phase survives only under a shared stated timing reference. Envelopes record `calibration_id`, and bands record `common_bias`.

- Exposed the typed JSON payload digest for saved graphs and reports in the portable core. The model retains its existing import path.

## 0.5.14

- Add `erb_rate_weighted_percentile`, the ERB-rate weighted quantile
  sharing the cumulative-cell-weight convention of RoomEQ acceptance
  reporting.

## 0.5.13

- Linear-frequency interpolation now carries coherence and the noise floor
  alongside SPL and phase, so resampling (even onto the identical grid) no
  longer erases measurement evidence; derived phase caches are invalidated.
  In both linear and log-frequency interpolation, coherence outside the
  measured support is 0 instead of an extrapolated value, so a wider grid
  can never upgrade unmeasured bins.

- Invalidate cached minimum/excess-phase decomposition after applying a complex response.
- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `autoeq-core` as the canonical owner of I/O-free curve, filter, and response primitives.
