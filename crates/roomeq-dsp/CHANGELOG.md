# 0.5.1

- Bounded FIR delay realization: total output size is checked
  against `GD_DELAY_MAX_OUTPUT_SAMPLES` before allocation (checked
  arithmetic on both integer and fractional paths), extreme finite
  delays refuse explicitly, and the infallible convenience wrapper
  documents its panic contract.

# 0.5.0

- Initial extraction from `roomeq-engine` (refactor-20261025
  Phase 3d): FIR delay realization, physical routing resolution,
  and plugin-config builders, moved verbatim. `roomeq-engine`
  re-exports every moved item.
