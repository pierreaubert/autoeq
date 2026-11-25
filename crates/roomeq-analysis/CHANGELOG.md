# Changelog

## Unreleased

- Classify spatial support using the measured convex hull and identify missing resampling evidence for singleton measurements.

## 0.5.11

- `observe_combined_sources` classifies phase-backed coherent sums by
  documented relative level: constructive (>= +3 dB vs one source),
  cancellation (<= -6 dB), or partial; missing/non-finite level
  evidence is `InsufficientSupport`, never a silent 0 dB. A +6.02 dB
  constructive sum can no longer be labelled cancellation.

- Expose the impulse-analysis inventory module.

- Preserve the configured steady-state correction ceiling in the FDW diffuse-field branch.
- Centralize the canonical hybrid RoomEQ optimizer grid and measured-span clipping contract.
- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `roomeq-analysis` as the canonical owner of deterministic RoomEQ measurement analysis.
