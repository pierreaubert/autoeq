
<!-- markdownlint-disable-file MD013 -->

# AutoEQ: Automatic Equalization for Speakers, Headphones, and Rooms

## Introduction

AutoEQ and RoomEQ are CLIs for computing corrections that make the speakers or headphones sound better (aka more neutral).

- AutoEQ does parametric EQ corrections for headphones and anechoic measurements
  of speakers made popular by [ASR](https://www.audiosciencereviews.com).
- RoomEQ is the room-correction engine for stereo, multi-channels, multi-drivers,
  and multi-subwoofers systems. It combines magnitude, phase, timing,
  psychoacoustic, routing, and export optimization in one reproducible JSON
  workflow. It can export a DSP configuration to the [SotF engine](https://github.com/pierreaubert/sotf/tree/master/crates/sotf-engine)
  but also to other DSP systems like [CamillaDSP](https://github.com/HEnquist/camilladsp), [EQ APO](https://sourceforge.net/projects/equalizerapo/), or [Roon](https://roon.app/en/).

**Note:** A graphical desktop application is available in a separate repository: [SotF](https://github.com/pierreaubert/sotf) that allows to record and then process easily your room.

## RoomEQ Highlights

| Area | Capabilities |
|------|--------------|
| Systems | Stereo 2.0/2.1, home cinema, multi-way speakers, parallel drivers, multi-sub arrays, DBA, supporting-source room compensation (beta), and 20–150 Hz coherent MIMO active room damping |
| Listening area | Single or multiple measurements, weighted/minimax/variance strategies, continuous listening-area priors, modal-basis optimization, distance/directivity-weighted RIR prototypes, wave-physics bass interpolation across your sofa (Helmholtz GP), honest measured-area boundary checks (Delaunay/convex hull), next-mic placement guidance, and subwoofer placement diagnostics (SVD) |
| Correction | Parametric IIR, FIR, mixed/hybrid phase, warped IIR, decomposed correction, frequency-dependent windowing, TV² smoothness control, Spinorama-informed Bayesian speaker/room separation, THD & compression boost ceilings, and temperature-margin robust Q caps + quadrature |
| Time and phase | Driver alignment, sub/main phase alignment, polarity and delay search, all-pass optimization, group-delay correction, phase-confidence safety gates, and low-rank $c(T)$ sound-speed drift tracking |
| Perceptual diagnostics | Spectral EPA objective, experimental loudness/sharpness/roughness estimates, virtual binaural evaluation (SOFA HRTF + early $\text{IACC}_{E3}$ + directional reflection coaching), audibility deadbands, role-aware targets, inter-channel timbre matching, and height-channel alignment. [Metric definitions](docs/PERCEPTUAL_METRIC_STATUS.md) |
| Home cinema | Role-aware bass management, crossover optimization, physical sub routing, headroom simulation, and topology-aware reporting |
| Safety | Measurement-grid validation, bounded filters, null/THD/compression/headroom protection, do-no-harm acceptance gates, closed-loop field recapture verification (`FieldVerificationDiff`), and structured applied/skipped/degraded/failed outcomes |
| Export | SotF DSP graphs, CamillaDSP, Equalizer APO, PipeWire, Roon, REW Generic EQ, normalized biquad coefficients, Wavelet, EasyEffects, convolution WAV sidecars, and explicit rejection when a target format cannot preserve the routing graph |

RoomEQ keeps the full DSP chain and its evidence together: corrected responses,
filter stages, routing graphs, perceptual scores, timing diagnostics, advisories,
and export artifacts are represented in the output rather than hidden behind a
single aggregate score.

## User Documentation

### AutoEQ

- [AutoEQ Manual](docs/AUTOEQ_MANUAL.md) — user guide for anechoic measurements of speakers and headphones EQ

### RoomEQ

- [RoomEQ 101](docs/ROOMEQ_101.md) — architecture, signal flow, topology
  workflows, and the acoustic rationale behind each correction stage
- [RoomEQ manual](docs/ROOMEQ_MANUAL.md) — installation, configuration,
  algorithms, correction modes, API usage, and complete examples
- [RoomEQ input configuration guide](docs/ROOMEQ_INPUT_FORMAT.md) — detailed
  field-by-field reference and complete system examples
- [RoomEQ output DSP-chain guide](docs/ROOMEQ_OUTPUT_FORMAT.md) — filters,
  per-driver chains, routing, curves, metadata, and export examples
- [Stereo and 2.1 quick start](examples/roomeq/README.md) with generated inputs and a portable download
- [RoomEQ input schema](crates/roomeq-cli/schemas/input_schema.json) — complete
  machine-readable configuration contract
- [RoomEQ output schema](crates/roomeq-cli/schemas/output_schema.json) — generated filters,
  routing, reports, and metadata contract
- [RIR prototype configuration](crates/roomeq-model/src/rir_prototype_config.rs) for distance and directivity weighting

## Research and references

- [References](docs/REFERENCES.md) — standards, papers, algorithms, and
  measurement resources used by AutoEQ and RoomEQ
- [ASR 2026 research notes](docs/asr-202604.md) — annotated research survey
  and implementation ideas

## Workspace crates

The repository is a 14-crate virtual Cargo workspace. The root `autoeq` package
and its Rust facade have been removed; consumers import their owning crates.
Executable names, flags, algorithms, JSON schemas, and export formats retain
their contracts.

- `autoeq-core`: curves, biquad/FIR filters, response math, phase/resolution helpers, and `PeqLayout` / `LossType` contracts.
- `autoeq-measurements`: measurement loading/conditioning, CEA-2034/Spinorama priors (`bayesian`), direct-sound & capture provenance (`api` feature enables HTTP adapters).
- `autoeq-optim`: objective evaluation, losses (`flat`, `asymmetric`, `score`, `drivers`, `multi-sub`, `epa`), MIMO ADMM, constraints, and all optimizer backends + registry.
- `autoeq-workflow`: speaker and headphone end-to-end AutoEQ workflows, artifact storage, FIR design, and report generation.
- `autoeq-cli`: `autoeq`, `benchmark-autoeq-speaker`, and `autoeq-download-speakers` CLI adapters.
- `roomeq-model`: configuration schemas, validation rules, DSP graph contracts, quality scorecards, and output types.
- `roomeq-engine`: room acoustic analysis (Helmholtz GP, SVD sub controllability, virtual binaural, SSIR), DSP kernels, MIMO active damping, drift tracker, and optimization passes.
- `roomeq-workflow`: multi-channel topology orchestration, seat replay, finalization/safety gates, commissioning, and external DSP exporters.
- `roomeq-cli`: `roomeq` and `convert-recording` CLI surface and JSON schemas.
- `autoeq-qa`: numerical Wolfram oracles, negative controls, `roomeq-fuzzer`, `roomeq-qa-*` runners (`quality`, `acoustic`, `field`, `synthetic`, `features`, `coverage`), and optimizer benchmarks.
- `autoeq-report-native`: offline report loader, frozen-graph verification, and closed-loop commissioning comparison (`FieldVerificationDiff`).
- `autoeq-report-wasm`: shared HTML/WASM report payload schema, directional reflection coaching, and drawing geometry.
- `autoeq-report-wasm-shell`: terminal WASM/Canvas export shell.
- `autoeq-report-gpui`: host explorer model and optional GPUI report viewer.

For example, replace `autoeq::Curve` with `autoeq_core::Curve`, measurement
loading with `autoeq_measurements::read`, and RoomEQ configuration/execution
with `roomeq_model::RoomConfig` and `roomeq_workflow::optimize_room`.

## Capabilities

### Supported Use Cases

- **Speaker EQ:** Optimize parametric EQ for loudspeakers using CEA2034/Spinorama measurements from [spinorama.org](https://spinorama.org)
- **Headphone EQ:** Generate EQ corrections for headphones targeting Harman curves or custom targets
- **Multi-Channel Systems:** Optimize stereo, 2.1, home-cinema, and
  multi-driver configurations with crossover and role-aware channel management
- **Room Correction:** Optimize single-seat or listening-area responses,
  multi-subwoofer alignment, and Double Bass Array (DBA) behavior

### Optimization Algorithms

Pick an optimizer based on whether you want **maximum reliability**, **lowest evaluation budget**, **speed**, or **multi-objective tradeoffs** (`autoeq --algo-list` prints the full live registry):

| Algorithm | Family | Constraint Support | Why pick it for your hi-fi system |
|---|---|---|---|
| `autoeq:cmaes` (`cmaes`, `cma-es`) | Pure-Rust CMA-ES | Nonlinear/bound | **Best all-around RoomEQ default.** Adapts its search covariance to coupled room modes, giving consistent, low-variance results across rooms and filter counts. |
| `autoeq:de` (`de`) | Pure-Rust Adaptive DE (JADE/L-SHADE) | Nonlinear/bound | **Best for thorough global exploration.** Handles complex multi-peak/null rooms and strict nonlinear constraints without getting trapped in a local minimum. |
| `autoeq:lm` (`lm`), `autoeq:hybrid-lm` (`hybrid-lm`) | Pure-Rust Levenberg-Marquardt | Bound/projected | **Fastest local solver / polisher.** Uses analytical Jacobians for rapid convergence; `hybrid-lm` pairs global search with LM polishing. Great for quick iteration or refining a warm start. |
| `autoeq:cobra` (`cobra`) | Pure-Rust Surrogate RBF | Native inequalities | **Best for tiny evaluation budgets.** Uses radial-basis-function surrogates from a Halton design to find clean filters in very few objective evaluations. |
| `autoeq:bo` (`bo`, `bayesian`), `autoeq:scbo` (`scbo`) | Pure-Rust Bayesian Optimization | Surrogate/trust-region | **Sample-efficient exploration.** Builds a probabilistic surrogate (`scbo` adds sparse/trust-region scaling) when objective evaluations are expensive. |
| `autoeq:isres` (`isres`) | Pure-Rust Stochastic Ranking | Native nonlinear | **Constraint-heavy rooms.** Excels when tight filter spacing, gain ceilings, or crossover rules dominate the search space. |
| `autoeq:nsga2` (`nsga2`), `autoeq:nsga3` (`nsga3`) | Pure-Rust Pareto MOEA | Nonlinear/bound | **Explicit multi-goal tradeoffs.** Explores the Pareto front between competing goals (e.g. seat flatness vs. peak boost) rather than collapsing them to one weight upfront. |
| `autoeq:cobyla` (`cobyla`) | Pure-Rust Local Constrained | Native nonlinear | **Derivative-free local polish.** Refines an existing filter set while respecting nonlinear gain/spacing constraints. |
| `mh:de`, `mh:pso`, `mh:rga`, `mh:tlbo`, `mh:firefly` | Metaheuristics (`backend-metaheuristics`) | Penalty-based | **Alternative global heuristics.** Particle swarm, genetic algorithm, teaching-learning, and firefly solvers for benchmarking or difficult non-convex landscapes. |

> **Compatibility note:** The legacy C-FFI `nlopt:*` backend has been removed; `nlopt:*` names in older presets automatically resolve to the closest pure-Rust `autoeq:*` equivalent with a deprecation warning.

### Loss Functions

Choosing the right loss function determines what the optimizer treats as an audible problem vs. an unfixable room artifact:

- `speaker-flat`: Minimizes ERB- and band-weighted deviation from the target curve. Best for **near-field studio monitors** or **anechoic speaker flattening** where direct sound dominates.
- `speaker-flat-asymmetric`: Penalizes peaks significantly more than dips and suppresses narrow acoustic cancellations with a pre-EQ dip-floor guard. Essential for **in-room speaker EQ**: cutting a room resonance improves every seat, whereas boosting a deep cancellation null wastes amplifier headroom and worsens ringing without fixing the dip.
- `speaker-score`: Maximizes the Harman/Olive loudspeaker preference score. Best for **far-field living-room speakers** when you want smooth in-room tonal balance (gentle downward tilt + clean bass).
- `headphone-flat`: Flattens headphone response to a Harman or custom target curve with uncertainty-aware high-frequency weighting so narrow pinna notches aren't over-boosted.
- `headphone-score`: Maximizes the Harman/Olive headphone preference score for natural tonal balance between bass warmth and upper-midrange ear gain.
- `drivers-flat`: Jointly optimizes individual woofer/mid/tweeter EQ, gains, delays, and crossover frequencies to flatten the summed response of a **multi-way active speaker**.
- `multi-sub-flat`: Jointly optimizes multiple subwoofers (delays, gains, polarity, all-pass, EQ) to smooth bass across **all listening seats** rather than just one sweet spot.
- `epa`: **Experimental.** Optimizes ERB-rate spectral flatness paired with 24-Bark Zwicker loudness, sharpness, roughness, and modal temporal diagnostics.

### PEQ Filter Models

- `pk`: All peaking/bell filters (default) — surgical control over room modes and tonal bumps without altering subsonic rolloff or overall tilt.
- `hp-pk`: High-pass + peaking filters — protects compact speakers/woofers from subsonic over-excursion while correcting modes above $F_3$.
- `hp-pk-lp`: High-pass + peaking + low-pass filters — ideal for band-limited drivers or subwoofers that need both subsonic protection and an upper rolloff.
- `ls-pk`: Low-shelf + peaking filters — shapes broad bass warmth or baffle-step tilt cleanly with a single shelf instead of spending multiple peaking bands.
- `ls-pk-hs`: Low-shelf + peaking + high-shelf filters — handles overall bass and treble room tilt with shelves while saving peaking bands for room resonances.
- `pk-ls-hs`: Peaking filters + trailing low-shelf and high-shelf — keeps modal peaking bands first and reserves the final two slots for broad bass/treble balance.
- `free-pk-free`: Outer filters can choose any biquad type (`PK`/`LS`/`HS`/`HP`/`LP`) while inner filters stay peaking — combines automatic rolloff/tilt shaping with stable mid-band correction.
- `free`: Every filter can choose any biquad type — maximum flexibility when the optimizer should decide between shelves, passes, and peaks.

---

## AutoEQ CLI

The `autoeq` binary optimizes EQ for individual speakers (anechoic) or headphones.

Run `autoeq --product-renderer-capabilities` by itself for a versioned JSON
report before supplying measurements or a device profile. Equalizer APO has
checked profile export; RME and Apple AU report their current legacy serializer
limits and refusal reasons for profiled export. Device limits remain explicit
per-machine parameters. This query opens no audio device.

See the [AutoEQ Manual](docs/AUTOEQ_MANUAL.md) for usage, parameters, algorithm selection, and examples.

---

## RoomEQ CLI

Use your REW measurements to set up your mains and sub, then check the result with another sweep.
Try the [downloadable stereo and 2.1 examples](examples/roomeq.zip) first. Unzip the session and
open `results.html` in a browser to see what the 2.1 preset did at the modelled position. The
same page shows a separate measured-room example where keeping the starting subwoofer pair
protected the worst position. With CamillaDSP and Python installed, run `python3 check_playback.py`
in the extracted directory to see which outputs the preset feeds. From a source checkout, run the stereo example directly.

```bash
cargo run -p roomeq-cli --release --bin roomeq -- \
  --config examples/roomeq/stereo.json \
  --output target/stereo-dsp.json
```

Use `--export-format rew` for a single-channel reference sheet. Enter its filters
manually in Room EQ Wizard’s Generic equaliser and save them from REW as a
`.req` file. Use `--export-format coefficients` for normalized biquad coefficients.
Both exports report incompatible stages or routing before writing the preset.

Follow the [quick start](examples/roomeq/README.md) to inspect the result and reopen the exported graph.
For your own measurements, use the [input configuration guide](docs/ROOMEQ_INPUT_FORMAT.md),
the [input schema](crates/roomeq-cli/schemas/input_schema.json) and
[output schema](crates/roomeq-cli/schemas/output_schema.json) as the complete contracts.

For a native configuration and result-review client, install the local
[`autoeq-roomeq-gui`](ui/roomeq-gui/README.md) package. It deliberately
uses the `roomeq` binary as the sole validation and optimization authority.

---

## Installation

If you do not have cargo already, install it with [rustup](https://rustup.rs/). Cargo is a Rust package manager.
From a source checkout, install the shipping commands with the locked dependencies:

```bash
just report-dist
just report-dist-gpui
cargo install --locked --path crates/autoeq-cli --bin autoeq --bin autoeq-download-speakers
cargo install --locked --path crates/roomeq-cli --bin roomeq --bin convert-recording
```

Terminal and report-shell packages use `publish = false`; install the commands
from their source paths. Ordinary Cargo commands select the library
`default-members`. Select CLI, QA, and report packages explicitly.

## Development

### Use of AI

AI changes are welcome in general. Be aware that fundamentally models
do not understand acoustics or psycho-acoustics and make many
mistakes. So far Sol and Fable did not help much, introduced subtle
bugs and have been globally unhelpfull while giving you false
confidence that QA improved for ex. Challenge every change and review
them.

### Prerequisites

Install [rustup](https://rustup.rs/) and [just](https://github.com/casey/just):

```bash
cargo install just
```

### Build Commands

```bash
just                  # List available commands
just prod             # Build CLI commands and RoomEQ QA commands
just prod-autoeq      # Build speaker/headphone CLI commands
just prod-roomeq      # Build roomeq, conversion and RoomEQ QA commands
just dev              # Build debug binaries
```

Reports embed the generated HTML/WASM assets from
`crates/autoeq-report-wasm/dist/`. Build these assets before generating reports from a fresh checkout;
`just report-dist` rebuilds the 2D bundle with the WASM target and
`wasm-bindgen` version specified in the Justfile. The GPUI report bundle has
its own `just report-dist-gpui` recipe and nightly toolchain requirement. Both
recipes use Cargo’s resolved target directory, including `CARGO_TARGET_DIR`
and `.cargo/config.toml`, and require Python 3 to read Cargo metadata.

### Executable ownership

| Package | Executables |
| --- | --- |
| `autoeq-cli` | `autoeq`, `benchmark-autoeq-speaker`, `autoeq-download-speakers` |
| `roomeq-cli` | `roomeq`, `convert-recording` |
| `autoeq-qa` | `roomeq-fuzzer`, `roomeq-qa-quality`, `roomeq-qa-coverage`, `roomeq-qa-features`, `roomeq-qa-synthetic`, `roomeq-qa-acoustic`, `roomeq-qa-field`, `optimizer-benchmark` |
| `autoeq-measurements` | `migrate_provenance` |

QA recording/generated fixtures require a workspace checkout. RoomEQ schemas
and their input manual live under `crates/roomeq-cli/schemas/`.

### Testing

```bash
# Check all targets
cargo check --workspace --all-targets --all-features

# Fast library feedback
just test

# Complete native inventory
just ntest

# Run specific test
cargo test --lib test_name

# Run an owning library
cargo test -p autoeq-core --lib
```

### Fuzzing

Fuzz targets are in `fuzz/fuzz_targets/` (if present):

- `autoeq_config.rs`: Fuzzes configuration/CSV parsing
- `autoeq_csv.rs`: Fuzzes CSV input handling

To run fuzzing (requires nightly Rust and cargo-fuzz):

```bash
cargo install cargo-fuzz
cargo +nightly fuzz run autoeq_csv
```

### Quality Assurance

The QA suite runs optimization scenarios with regression thresholds:

```bash
just qa-autoeq
just qa-roomeq
just qa-roomeq-field
just qa-roomeq-acoustic-pr
just qa-roomeq-acoustic-report
just qa-roomeq-subsystem-coverage
```

This executes predefined scenarios testing:

- Speaker optimization (flat and score loss)
- Headphone optimization (multiple algorithms)
- Various PEQ models and algorithm combinations
- Repository-backed real-room and held-out FEM acoustic quality
- Stereo-with-sub, MSO/multi-sub, and 5.1 home-cinema topology coverage
- Multi-seed noise/coherence robustness, Markdown reports, and CI trends

Each scenario has a `--qa <threshold>` flag that fails if the final loss exceeds the threshold.

Individual QA targets:

```bash
just qa-ascilab-6b           # Speaker with score loss
just qa-jbl-m2-flat          # Speaker with flat loss
just qa-jbl-m2-score         # Speaker with score loss
just qa-beyerdynamic-dt1990pro  # Headphone tests
just qa-edifierw830nb        # Multiple algorithm comparison
```

#### Exact continuation across CLI process interruption

On a POSIX host, build the CLI and run the device-free process contracts with a
new evidence directory:

```bash
cargo build -p autoeq-cli --bin autoeq
python3 scripts/run_autoeq_exact_resume_process_contracts.py \
  --binary target/debug/autoeq --output target/qa/exact-process-new
```

Set `--binary` to the resolved Cargo target directory when using a custom
`CARGO_TARGET_DIR`. The runner requires SIGINT and SIGKILL interruption after a
saved generation, full final-state equality with an uninterrupted seeded run,
and refusal of changed seed/budget or malformed state. It records source, binary
and input hashes and fails if they change. Logs and `results.json` remain in the
new directory, including on a contract failure. These checks cover the same
executable and numeric environment; they do not establish cross-build resume or
every filesystem crash window.

### Benchmarking

```bash
# Download speaker data from spinorama.org
just download-speakers

# Run algorithm benchmarks
just bench-autoeq-speaker
```

### Code Quality

```bash
just fmt              # Format code
just lint             # Run clippy with warnings as errors
cargo check --workspace --all-targets --all-features
cargo clippy --all -- -D warnings
```

---

## Contributing

- Open an issue on [GitHub](https://github.com/pierreaubert/autoeq)
- Send a PR

For a built-in-only optimizer library build, use
`cargo check -p autoeq-optim --lib --no-default-features`.
The default `backend-metaheuristics` feature preserves all `mh:*` algorithms;
shipping CLI packages keep that default registry.

Library and desktop clients construct
`autoeq_optim_types::OptimizationConfig::speaker_defaults()` (or the headphone
and room variants), then convert with `autoeq_optim::OptimParams::from(&config)`.
The shared `Args` parser and its enum adapters now belong to
`autoeq_cli::cli`; lower libraries do not expose a CLI module.

Network loading is owned by `autoeq-measurements` with its `api` feature.
The legacy `read` aliases in objective/backend/plot packages have an explicit
`api` forwarding feature; use the measurement owner directly for new callers.
