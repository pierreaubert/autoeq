# 0.5.1

- Add the versioned `SearchBudgetPolicy`/`ResolvedSearchBudget` types
  (scope, search + separate validation allowances, physical plateau,
  seed, latency, precision, backend stop units) and legacy resolution
  from `OptimizationConfig` with no value changes.

# 0.5.0

- Initial extraction from `roomeq-model` (refactor-20261025 Phase 3c):
  Pareto/input-normalization evidence and the approved-reference
  registry, with serialized forms unchanged. `roomeq-model`
  re-exports every moved name, so existing `roomeq_model::` paths
  keep resolving.
