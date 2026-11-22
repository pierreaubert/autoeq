# Changelog

## Unreleased

## 0.5.6

- Ordinary benchmark matrix gains evaluation-budget and filter-count
  sweep axes (manifest fields or `--evaluation-budgets` /
  `--filter-counts`); checked-in inventory (841 cells) is unchanged
  with its pin refreshed for the optimizer version.

## 0.5.5

- Controlled benchmark cells record `delivered_decision`; new
  `summarize_controlled_results` groups by case/backend/purpose/
  budget/filter-count with refusals counted outside loss quantiles.
  Ordinary distributions also group by declared budget and filter
  count. The manifest accepts an optional explicit search-budget
  policy (checked-in fixture unchanged).

## 0.5.4

- Correct the M01 Wolfram oracle (`m01_pir_prefscore.wls`) to spinorama's
  slope-normalized smoothness regression over the inclusive [100, 16000] Hz
  band; it still implemented plain Pearson R^2 over an exclusive band, stale
  since the Rust definition changed. Regenerate its golden with
  `just qa-wolfram-goldens` on an activated Wolfram Engine.

## 0.5.3

- Optimizer benchmark cells record `delivered_decision` (accepted improvement,
  accepted without improvement, timed out with incumbent, refused, infeasible,
  cancelled) alongside the existing elapsed time and search/finalization
  evaluation counts. Distributions add per-decision counters and median
  finalization (validation) evaluations, so delivery, useful correction, and
  timeouts are counted separately.

- Added manifest-driven ownership and count checks for the 118 Rust and six
  Python numerical validation cases.
- Added pinned Python numerical dependencies and a machine-readable runner
  result contract for the six Python cases.
