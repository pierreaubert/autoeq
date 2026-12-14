# Software Architecture

High-level view of the `autoeq` workspace: automatic equalization for
speakers, headphones, and rooms. Per-crate details live in each crate's
`ARCHITECTURE.md` (linked below). The virtual workspace and executable
ownership are described in §5.

Design rules that hold everywhere:

- `autoeq_core::iir::Biquad` is the core filter type.
- Filters stay inside trustworthy measurement-data frequency bounds, and no
  finer than the measurement/smoothing resolution warrants.
- Mismatched response grids are aligned or resampled explicitly, never zipped
  by index.
- Relative-to-peak thresholds drive passband detection.
- Minimum-phase/magnitude correction is kept separate from excess-phase,
  time-domain, and spatial-control claims.
- Exported DSP must round-trip: convolution, CamillaDSP, report, and sidecar
  contracts are conformance-tested.

## 1. Crate map

```mermaid
flowchart LR
    subgraph autoeq["AutoEQ stack (speakers / headphones)"]
        direction LR
        core[autoeq-core]
        meas[autoeq-measurements]
        opt[autoeq-optim]
        wf[autoeq-workflow]
        cli[autoeq-cli]
        oracle[autoeq-qa]
        renderer[autoeq-report-wasm]
        native_report[autoeq-report-native]
        shell[autoeq-report-wasm-shell]
        viewer[autoeq-report-gpui]
        native_report --> renderer
        meas --> core
        opt --> core
        opt --> meas
        wf --> opt
        wf --> meas
        cli --> wf
        shell --> renderer
        viewer --> renderer
        oracle --> opt
        oracle --> cli
    end
    subgraph roomeq["RoomEQ stack (rooms)"]
        direction LR
        model[roomeq-model]
        engine[roomeq-engine]
        rworkflow[roomeq-workflow]
        rcli[roomeq-cli]
        model --> core
        engine --> model
        engine --> opt
        rworkflow --> engine
        rcli --> rworkflow
        oracle --> rworkflow
    end
    engine -.- core
    rworkflow -.- meas
```

The map includes all 14 workspace packages and selected dependency edges.
Local GPUI demos are excluded from this workspace (see below).

Legend: solid arrows point from a crate to its dependencies (opposite to
runtime data flow); dotted lines indicate shared primitives.

| Crate | Role | Doc |
|---|---|---|
| `autoeq-core` | Domain + DSP primitives (`Curve`, `Biquad`, `PeqLayout`, `x2peq`, `LossType`) | [link](../crates/autoeq-core/ARCHITECTURE.md) |
| `autoeq-measurements` | Loaders, conditioning, CEA-2034 / Bayesian priors, provenance | [link](../crates/autoeq-measurements/ARCHITECTURE.md) |
| `autoeq-optim` | Losses, MIMO ADMM, constraints, optimizer backends + registry | [link](../crates/autoeq-optim/ARCHITECTURE.md) |
| `autoeq-workflow` | Speaker/headphone end-to-end runs, artifacts, FIR, reporting | [link](../crates/autoeq-workflow/ARCHITECTURE.md) |
| `autoeq-cli` | `autoeq`, `benchmark-autoeq-speaker`, and `autoeq-download-speakers` CLI adapters | [link](../crates/autoeq-cli/ARCHITECTURE.md) |
| `roomeq-model` | Config, validation, DSP-chain contracts, quality scorecards | [link](../crates/roomeq-model/ARCHITECTURE.md) |
| `roomeq-engine` | Acoustic analysis (Helmholtz GP, SVD sub advisor, virtual binaural), DSP kernels, MIMO damping, drift tracker | [link](../crates/roomeq-engine/ARCHITECTURE.md) |
| `roomeq-workflow` | `optimize_room`, topology routing, finalization, exporters | [link](../crates/roomeq-workflow/ARCHITECTURE.md) |
| `roomeq-cli` | `roomeq` and `convert-recording` CLI surface | [link](../crates/roomeq-cli/ARCHITECTURE.md) |
| `autoeq-qa` | Numerical oracles, negative controls, `roomeq-qa-*` runners (`quality`, `acoustic`, `field`, `synthetic`, `features`, `coverage`), and optimizer benchmarks | [link](../crates/autoeq-qa/ARCHITECTURE.md) |
| `autoeq-report-wasm` | Shared payload schema, report assembly, directional reflection coaching, and drawing geometry | [link](../crates/autoeq-report-wasm/ARCHITECTURE.md) |
| `autoeq-report-native` | Load a frozen graph, its sidecars, and a saved commissioning comparison (`FieldVerificationDiff`) | [link](../crates/autoeq-report-native/README.md) |
| `autoeq-report-wasm-shell` | Terminal WASM/Canvas export shell | [link](../crates/autoeq-report-wasm-shell/ARCHITECTURE.md) |
| `autoeq-report-gpui` | Host explorer model and optional wasm32 GPUI viewer | [link](../crates/autoeq-report-gpui/ARCHITECTURE.md) |

The separately excluded [GPUI demos](../crates/autoeq-gpui-examples/ARCHITECTURE.md)
use their own manifest and lockfile. Root workspace commands do not select them.

## 2. RoomEQ data flow, step by step

Entry: `roomeq --config <recordings.json> --override-config <optimizer.json>`
(input contract: `crates/roomeq-cli/schemas/INPUT_FORMAT.md` + `input_schema.json`).

```mermaid
flowchart TD
    A["1. Intake\nrecordings.json + optimizer JSON\nvalidated against roomeq-model contracts"] --> B["2. Load + condition\nreaders → Curve on shared grid\nsmooth, clamp, normalize"]
    B --> C["3. Targets\nper-channel target from measurement\naverage + tilt, Schroeder-aware band"]
    C --> D["4. Route selection\ngeneric / home-cinema /\nbass-managed / multi-sub"]
    D --> E["5. Per-channel optimization\nbackend from registry over 20..max_freq\nPEQ solution vectors via x2peq"]
    E --> F["6. Post-optimization stages\ntime + spectral alignment\ntimbre matching, phase / group-delay,\nFIR + mixed-phase generation"]
    F --> G["7. Safety + acceptance\nseat replay at held-out positions\nelectrical headroom: unit-peak inputs,\n0 dBFS ceiling, attenuation as safety gain\ncorrection-acceptance policy"]
    G --> H["8. Final level alignment\ninter-channel trims\nupper-band target reference"]
    H --> I["9. Realize + verify\nRealizedDsp applies the exact deployed chain\nwhat is scored is what ships"]
    I --> J["10. Score\nroomeq-quality scorecard + robustness\nbaseline comparison, gate verdict"]
    J --> K["11. Emit\nresult JSON + DSP exports\n+ sidecars + probe WAVs"]
```

Notes on the flow:

- Steps 5–8 iterate per channel inside `roomeq-workflow::optimize_room`;
  the canonical step order is `PipelineStepId::ALL` in
  `roomeq-engine/src/pipeline.rs`.
- The `final_curve` in the result JSON already includes deployment gains
  (balance trims, `final_electrical_headroom` attenuation), so "After EQ"
  plots sit below the raw measurement by exactly those flat stages — the
  PEQs themselves contribute ~0 dB outside the optimization band.
- Held-out seats are never training inputs; enforced corpus scenarios need
  ≥ 2 of them covering every scored channel.

## 3. AutoEQ (speaker/headphone) data flow

```mermaid
flowchart TD
    A["Measurements\nCSV / Spinorama API / recording"] --> B["autoeq-measurements\ncondition + CEA-2034"]
    B --> C["autoeq-optim\nloss: flat / score / epa / drivers / multi-sub\nbackend: de / cmaes / cobyla / ..."]
    C --> D["x2peq + response\nsolution vectors → Biquad sets"]
    D --> E["autoeq-workflow\nreport + resume"]
```

## 4. QA flow

```mermaid
flowchart TD
    M["data_tests/roomeq/\nacoustic_corpus manifest + baselines\nmeasured captures, FEM fixtures"] --> R["roomeq-qa runners\nacoustic / quality / synthetic /\nfeatures / coverage / fuzzer"]
    R --> Q["roomeq-quality scoring\nscorecards, robustness, gates"]
    Q --> V{"gate verdict"}
    V -->|pass| P["candidate promotion"]
    V -->|fail| F["report-only advisory\nor hard failure by tier"]
```

- PR tier runs the fast subset; nightly/weekly run the full corpus.
- Baselines are platform-scoped (OS + arch); numeric drift across platforms
  is expected and handled by recalibration, not by loosening gates.
- Corpus intake rules (opaque IDs, no personal data, rights classification)
  are documented in `data_tests/roomeq/acoustic_corpus/PROVENANCE.md`.

## 5. Virtual workspace and executable ownership

The root has no package or facade sources. Libraries are the default members;
CLI, QA, and report packages are selected explicitly. Dependency policy rejects
root-package resurrection, production-to-terminal edges, and normal/dev/build
cycles. Terminal/tool/report-shell packages set `publish = false`.

| Package | Executables |
|---|---|
| `autoeq-cli` | `autoeq`, `benchmark-autoeq-speaker`, `autoeq-download-speakers` |
| `roomeq-cli` | `roomeq`, `convert-recording` |
| `roomeq-qa` | Fuzzer and the five `roomeq-qa-*` runners |
| `autoeq-measurements` | `migrate_provenance` |

RoomEQ schemas and their input manual belong to `roomeq-cli/schemas/`.
Integration tests import production owners and live with their subject or a
terminal QA owner. Native report assets remain with `autoeq-report-wasm`.

Use `just test-crate <package>` for focused feedback, `just test-cli` for
executable contracts, and `just ntest` for the complete native inventory.

## 6. Further reading

- `docs/ROOMEQ_MANUAL.md` — user manual; `docs/ROOMEQ_101.md` — concepts.
- `crates/roomeq-cli/schemas/INPUT_FORMAT.md` — input contract.
- `data_tests/roomeq/acoustic_corpus/PROVENANCE.md` — corpus intake rules.
- `CHANGELOG.md` — behavioral history.
