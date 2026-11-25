# RoomEQ acoustic corpus provenance

The corpus is stored in the repository so every quality decision can be
reproduced offline. A scenario must use an opaque identifier and must not add a
person's name, postal address, room photograph, device serial number, or
embedded location metadata.

## Evidence scope

Every `held_out` manifest row carries an `evidence_class`. Older rows that omit
the field remain readable but are reported as `unknown`; scenario names, file
names, and scenario-wide provenance never establish an independent seat. The
held-out files for `measured_stereo_8361a`, `measured_stereo_d3v`, and
`measured_stereo_t7v` are tagged `deterministic_perturbation`. The generator
`scripts/generate_roomeq_held_out.py` copies each training response and applies
fixed frequency-dependent magnitude and phase offsets. With
`o = log2(max(frequency_hz, 20) / 20)`, held-out position `p`, and channel phase
`c` (`0.7` for R, otherwise `0`), the magnitude delta is
`0.32 sin(o (1.1 + 0.13 p) + c) + 0.11 cos(2.3 o + p)` and the phase delta is
`2.5 sin(0.9 o + p + c)` degrees. These rows remain useful for numerical
robustness comparisons, but they are not separately captured positions and
cannot authorize measured-seat generalization. Current QA runs select the seed,
finalize the correction on its fitting inputs, publish the native preset, and
freeze its identity before scoring the reserved responses. The input inventory
rejects a reserved file whose bytes also appear among the fitting inputs.
Earlier runs through commit `2a18442e` also sent reserved curves to selection
and finalization. Treat their results as validation on consulted positions.

Each current and candidate report has a `frozen_graph` receipt. Its numeric
`dsp_identity_version` identifies the algorithm used for `dsp_sha256`. A
missing version means 1. Both versions bind the ordered processing, routing and
convolution content at the specified sample rate. Version 2 omits advisories,
search candidates and the selection explanation in the generated bass matrix.
Archived version 1 digests include those fields. To compare runs produced by
different versions, run `roomeq-qa-acoustic verify-identities REPORT.json` on
each retained report. It reopens the native bundles, verifies each recorded
digest under its original version and prints the current-version digest for
each preset. An unknown version or a mismatched receipt fails verification.
[Archived comparison and receiver control](../../../qa/pilot/acoustic-baseline-diagnosis.md#when-a-routing-advisory-changes-the-dsp-hash)

The receipt's `bundle_json_sha256` identifies the exact
published JSON bytes, including run metadata. Pass `--graph-dir DIRECTORY`
to retain independently reopenable native bundles and their sidecars. Each
variant gets its own directory, including across reruns. A bundle stored under
the JSON report’s directory uses a path relative to that directory. Move or
download the report and its graph directory together. Reports printed to
standard output use the working directory. Graphs stored outside that tree
keep their absolute location. The acoustic PR, nightly and report recipes
retain these bundles. Explicit recalibration records the executable hash, seed,
role and hash of every input, scoring conventions and per-partition replay
digests. A relative graph path in a recalibrated baseline is resolved from
that baseline’s own directory.

FEM held-out rows are tagged `fem_generated`. Their responses use the generator's
two normalized convex interpolation patterns over simulated training positions,
then receive deterministic magnitude and phase perturbations. Their scores are
model-space regression evidence only. The separate report-only MeshRIR S32 case
fits one source using three measured microphone positions and evaluates its
frozen graph on two other physically acquired positions. The five input
transforms share the same relative magnitude reference. The original responses
predate the RoomEQ preset, so commissioning still requires bypass and candidate
sweeps after deployment. [Preregistration](meshrir_s32/PREREGISTRATION.txt) ·
[Measured-position result](meshrir_s32/RESULTS.txt)

The small 2.2 MSO and large 2.1 inputs come from Sonium's fast-hybrid room
simulator. All 20 small-room and nine large-room fitting CSVs matched the
bytes imported in AutoEQ commit `b576ca34`. The Sonium implementation at
`fb198630288d4909cfe6e0bea240d524a4e41992` defines one ordered receiver list
for every source in each scenario in `sonium-sim-room/src/scenarios.rs`.
Its `csv_export.rs` writes every source against that same listening-position
index. The fixtures declare that shared order in
`optimizer.multi_seat.seat_identity.ids`, five positions in the small room
and three in the large room. The two derived evaluation positions per room
stay outside those lists. [Small-room inputs](../generate/fem/small_stereo_2_2_mso/config.json) · [Large-room inputs](../generate/fem/large_multi_seat_2_1/config.json)

The acoustic report keeps numeric
candidate preference separate from promotion: measured scenarios with unknown
or derived held-outs are not promoted as measured generalization, while any
FEM or synthetic-control promotion is explicitly limited to that domain.
For independent physical rows, the checker requires distinct seat IDs and
distinct response-file contents per channel. Acquisition procedure, level
calibration and timing require their own evidence.

The related FEM `small_stereo_2_2_group` declaration now uses explicit main/sub
driver IDs in low-to-high crossover order. Its original five-seat captures,
crossover frequency/type, optimizer controls, and acceptance limits are retained.
The minimax, weighted-sum, and variance-penalized invocations pass after this
declaration repair; it introduces no new measured or listening evidence.

The related FEM `small_stereo_2_2_cardioid` declaration was repaired on
2026-09-20 to name both physical outputs and all existing `sub_top_lp0..4.csv`
and `sub_bottom_lp0..4.csv` captures. No measurement samples, phase values,
acceptance limits, corpus membership, or rights classification changed.
Cardioid processing now combines synchronous driver pairs per seat before
spatial aggregation. This is software/fixture evidence, not listening evidence.

This is a measurement/engineering QA corpus, not a calibrated programme-audio
listening study. Its rights and held-out-seat records do not establish listener
population, playback SPL calibration, perceptual thresholds, or pruning
equivalence. Programme selection, playback-level range, and listening validation
remain explicit deferrals in the
[Stage 0 audibility acceptance contract](../../../docs/ROOMEQ_MANUAL.md#audibility-acceptance-contract-2026-09-20).
No fixture, corpus membership, rights classification, baseline, or enforcement
limit changes as part of that documentation update.

## Independent perceptual reference vectors

No independent perceptual reference vectors are registered in this corpus.
Before a G7 submission can be considered, record each vector's source,
set identity, model edition, license identifier, local artifact path, and
SHA-256 digest.
The QA intake verifies the artifact bytes against that digest and rejects
missing edition/license metadata or a vector identical to a generated
control. Passing intake only establishes traceability; model agreement still
needs approved numeric reference evidence, and real listening trials remain
a separate gate.

## Sources and redistribution

The 2026-09-20 pruning implementation adds synthetic software regression rows
for declared spectra/levels, correlated playback, native export, and exact
rollback. The synthetic QA builder now emits schema-v3 physical-output and
crossover declarations. These changes do not add measured corpus material,
recalibrate acceptance limits, or establish listening-study evidence.

| Scenario family | Source | Rights classification | Privacy review |
|---|---|---|---|
| fem_* | Deterministic room simulations under `../generate/fem/`, including the Sonium fast-hybrid inputs described above | Generated project test data; covered by the repository license | Contains numeric curves/configuration only; no personal data |
| measured_stereo_8361a | Contributor-supplied stereo room capture under ../measured/2.0_8361a/ | LicenseRef-SOTF-Project-Test-Data | Opaque room ID; CSV/WAV and channel names only |
| measured_stereo_d3v | Contributor-supplied stereo room capture under ../measured/2.0_d3v/ | LicenseRef-SOTF-Project-Test-Data | Opaque device-family ID; CSV/WAV and channel names only |
| measured_stereo_t7v | Contributor-supplied stereo room capture under ../measured/2.0_t7v_2024/ | LicenseRef-SOTF-Project-Test-Data | Opaque device-family ID; CSV/WAV and channel names only |
| measured_stereo_fidelia | Public third-party stereo room capture under ../measured/2.0_fidelia/ (see README.md) | LicenseRef-SOTF-Project-Test-Data | Opaque scenario ID; CSV and channel names only |
| measured_stereo_ascilab1 | Contributor-supplied stereo room capture under ../measured/2.0_ascilab1/ | LicenseRef-SOTF-Project-Test-Data | Opaque device-family ID; REW TXT and channel names only |
| measured_stereo_ascilab2 | Contributor-supplied stereo room capture under ../measured/2.0_ascilab2/ | LicenseRef-SOTF-Project-Test-Data | Opaque device-family ID; REW TXT and channel names only |
| measured_stereo_ascilab3 | Contributor-supplied stereo room capture under ../measured/2.0_ascilab3/ | LicenseRef-SOTF-Project-Test-Data | Opaque device-family ID; REW TXT and channel names only |
| meshrir_s32_source2_reserved_positions | Five different positions for source 2 of MeshRIR S32-M441 v1.2. Magnitude-only derivatives cover 250–1000 Hz. | CC BY 4.0. [Authors, source, license and changes](meshrir_s32/ATTRIBUTION.txt) | Relative robot coordinates and source indices only. No operator identities, serial numbers, photos or raw audio. |

FEM held-out entries use `synthetic-heldout-1` and
`synthetic-heldout-2` seat IDs. The generator applies the same indexed
interpolation pattern to each channel at a given synthetic position, so
coherent replay can join channels by an explicit generated identity. These IDs
are virtual positions, not surveyed physical seats or real playback captures.
The same generator now emits held-out curves for every declared FEM physical
sub output; coherent replay requires the sub response at each synthetic seat
and never broadcasts a single sub curve across seats.

LicenseRef-SOTF-Project-Test-Data means the files are retained and exercised
as part of this repository's test suite. It is not a grant to extract and
redistribute the recordings as a separate dataset. A maintainer must confirm
the contributor's rights before adding another real capture.

## Intake checklist

Before committing a real measurement:

1. Confirm the contributor created the recording or has permission to share it.
2. Strip names, addresses, geolocation, free-form notes, and device serials.
3. Use opaque scenario and directory identifiers.
4. Record the source family, rights classification, and privacy result here.
5. For measured-generalization evidence, add two or more separately acquired
   held-out positions per scored channel and assign each a unique seat
   identity. Set `evidence_class` to `independent_real_measurement`.
   Report-only cases can document real positions and an adverse result.
   Set `gate_mode` to `enforce` for a qualified release gate with a reference
   baseline. A single-position capture can remain report-only.
   Deterministic perturbations and generated positions must use their
   corresponding evidence classes and cannot stand in for measured seats.
   `measured_stereo_fidelia` currently has no held-out rows and remains
   report-only.
6. Run the selected case twice. Check the executable DSP digest, per-position
   replay curves and scorecard for agreement. Verify each run's native JSON
   against its own digest. Run metadata can differ between repetitions.

The unused ../measured/5_1_kef/*.mdat capture is not in the acoustic corpus.
The privacy-safe converter can recover its seven channel labels and numeric
SPL/phase curves without exporting embedded note bodies, but contributor rights
remain unverified and the file contains only one listening position. It cannot
serve as held-out or multi-seat evidence until a maintainer completes the
rights review and obtains additional positions.
