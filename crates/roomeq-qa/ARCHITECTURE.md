# roomeq-qa — Architecture

Reusable RoomEQ QA scenario matrices, runners, and reports.
Where regression policy lives: if behavior matters, there is a matrix entry
for it here.

## Layer

QA orchestration over engine + workflow + quality + synthetic. Thin binaries
in this crate’s `src/bin/roomeq-qa-*.rs` launch these runners;
`src/bin/roomeq-fuzzer.rs` owns the fuzzing executable.

## Key modules

| Module | Owns |
|---|---|
| `acoustic` | Repository acoustic-corpus runner (`AcousticCorpusManifest` evaluation, baseline comparison, candidate promotion, recalibration) |
| `quality` | Score/gate regression scenarios |
| `synthetic` | Ground-truth synthetic-decision matrices |
| `features` | Feature-flag behavior matrices (incl. measured-fixture recovery) |
| `coverage` | Coverage-map QA (supports the 90% library line-coverage gate) |
| `fuzzer` | Fuzz entry points (backing `roomeq-fuzzer`) |
| `parameter_matrix` | Optimizer-parameter sweep matrices |
| `registry` (+ `registry.json`) | FEM scenario matrix: solver × tier × mode with improvement/ceiling expectations |
| `release_gates` | Simulates release policy against caller-supplied assessments; does not authorize releases |
| `stage_contracts` | Pipeline-stage contract assertions |

## Core abstractions

- **One runner per binary.** `acoustic::run()` parses its own clap `Args`
  (`--manifest`, `--tier`, `--scenario <id>`, `--enforce`,
  `--graph-dir`, `--recalibrate-baseline`, `--output/--markdown-output/--history`) and
  evaluates `manifest.scenarios_for(tier)` one scenario at a time. The other
  runners (`quality`, `synthetic`, `features`, `coverage`, `fuzzer`) follow
  the same shape with their own matrices.
- **Preset comparison.** Scenarios with a `candidate_override_config` run a
  matched challenger alongside the current configuration. Each variant has
  its own correction score. The candidate's `fixed_level_comparison` also
  scores a switch between the two delivered graphs at one source level.
  The report identifies both presets, hashes the physical captures, and names
  each replayed source and position. Training uses its own peak-boost allowance.
  Recommendation requires the existing numerical preference, eligible evidence
  and passing correction, training-switch and combined-switch checks. A
  measurement mismatch, an unreplayed global plugin, or a physical branch with
  unresolved magnitude inside the evaluated band makes the comparison unavailable.
  An evidence-limited case keeps its original recommendation status.
- **Independent replay.** Seed selection and finalization use the fitting
  captures. The runner publishes the native preset and freezes its graph and
  convolution bytes before reading reserved curves for scoring. Supplying
  `--graph-dir` retains the package. Receipts include its executable DSP digest
  and the digest of the exact native JSON.
- **Explicit recalibration.** `--recalibrate-baseline` updates only the selected
  scenarios after their absolute acoustic checks pass. Each new entry identifies
  the executable, manifest, role-qualified input contents, selected seed,
  scoring protocol, retained bundle and partition results. Older reference
  files remain readable. Keep the retained native bundles with their reports.
- **Five QA seeds.** `QA_SEED_OFFSETS = [0, 17, 41, 73, 109]` drive the
  robustness rescoring so seed sensitivity is measured, not assumed.

## API / CLI

```bash
# One scenario, nightly tier, machine-readable report:
cargo run -p roomeq-qa --bin roomeq-qa-acoustic -- \
  --tier nightly --scenario measured_stereo_ascilab1 \
  --output /tmp/qa.json --graph-dir /tmp/room-presets

# Full PR gate (fast subset); nightly runs everything:
cargo run -p roomeq-qa --bin roomeq-qa-acoustic -- --tier pr
```

## Test data

`data_tests/roomeq/` (acoustic corpus manifest + baselines, measured
captures, generated FEM fixtures) is exercised by these runners; see
`data_tests/roomeq/acoustic_corpus/PROVENANCE.md` for corpus intake rules.
