# Changelog

## Unreleased

## 0.5.6

- CEA-2034 EQ overlays carry the EQ response with its frequency grid
  and align it onto each panel's own grid (log-frequency,
  edge-held), so shifted or unequal panel grids can no longer be
  zipped by index. `plot_spin*` now take `Option<&Curve>`.

- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `autoeq-plot` as the rendering boundary for prepared AutoEQ visualization data.
