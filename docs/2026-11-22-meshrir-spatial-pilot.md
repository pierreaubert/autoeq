# MeshRIR spatial interpolation pilot

22 November 2026 · Offline methodological check

We compared microphone-placement and interpolation choices using measured impulse
responses from one room. The results characterize these two measured source
cases. Cross-room performance, RoomEQ's production estimator, and listening
outcomes require separate validation.

## Data and reproducibility

MeshRIR S32-M441 contains measurements at 441 microphone positions on a
1 m × 1 m planar grid from 32 small loudspeaker positions. The sampling rate is
48 kHz. The authors distribute the dataset under CC BY 4.0. [MeshRIR project](https://www.sh01.org/MeshRIR/) · [Zenodo dataset](https://doi.org/10.5281/zenodo.5002817) · [License](https://creativecommons.org/licenses/by/4.0/)

Cite Koyama et al., "MeshRIR: A Dataset of Room Impulse Responses on Meshed
Grid Points for Evaluating Sound Field Analysis and Synthesis Methods,"
WASPAA 2021. [Paper](https://arxiv.org/abs/2106.10801)

The download used 33 microphone members of version 10852693's NumPy ZIP,
selected from coordinates before inspecting their response values. The
candidate set is the 25 points on the 0.2 m grid from −0.4 to 0.4 m on each
axis. Two withheld 2×2 patches use 0.05 m spacing around (−0.125, 0.125) and
(0.125, −0.125) m. Both patches lie outside the candidate pool. We selected
sources 0 and 8 by index before examining the responses. The fetcher checked
the authors' ZIP CRC for every member. The local fetch manifest SHA-256 was
`54aedef14210d24c8264bfbe4d7d303fd2e2b4c2d7b56b6702c56c4f699ee29c`.
The complete archive's published MD5 is `9818fc66b36513590e7abd071243d8e9`.
The partial download cannot verify that full-archive digest. The ignored
`target/research/meshrir/s32/` directory holds the raw measurements and the
member manifest. This change distributes neither.

With Python and NumPy installed, rerun from the repository root:

```sh
python scripts/meshrir_range_fetch.py --output target/research/meshrir/s32 --indices 20,42,64,86,108,18,40,62,84,106,16,38,60,82,104,14,36,58,80,102,12,34,56,78,100,394,184,70,291,258,50,154,377
python scripts/meshrir_measured_study.py target/research/meshrir/s32 > target/research/meshrir/results.json
python -m unittest scripts.test_meshrir_measured_study
```

The run used NumPy 2.3.5. Each file contains 32 measured source responses at
one microphone, each 32,768 samples. We used the unwindowed 0.683 s RIR FFT,
without smoothing, absolute SPL calibration, or a measured noise-floor gate.
The pilot uses the supplied microphone coordinates and metadata. Interpolation
uses microphone-to-microphone distances. The measured
frequency bins and both four-position patches remain in the JSON output.
The supplied source-coordinate representations disagree in their y sign for
the checked sources: source 0 is `(-0.7, -1.0, 0.1)` in `pos_src.npy` but
`(-0.7, 1.0, 0.1)` in `data.json`. Source 8 has y = −0.7 and +0.7 in the
respective files. The pilot's interpolation distances use microphone geometry.
Resolve the authors' source-coordinate
convention before using source positions to plan an independent-source study.

## Placement and estimator comparison

Both choices use nine measured points: four shared corners and five additional
points. The fixed layout uses the center and four inner corners. The
distance-adaptive layout uses the center and four edge midpoints, selected by a
deterministic farthest-from-existing rule on the candidate grid. It is a
geometry heuristic. Observation-driven uncertainty policies require a separate
comparison. A common
nearest-next route starting at the same corner measures 2.962 m for fixed and
3.200 m for adaptive. The routes exclude a return trip and setup time. The
travel distances differ. The held-out patches remained outside point selection
and model tuning.

For each layout, magnitude IDW uses inverse-distance squared weights in dB.
The second estimator interpolates the complex transfer with a 3D isotropic
Helmholtz sinc kernel and a fixed 0.01 diagonal ridge. Sound speed is 341.66 m/s
from the reported 17.1 °C average. The kernel assumes a homogeneous field
and stable, shared phase reference across positions. Timing stability was not
independently established, so its results are exploratory. The table gives
the maximum absolute dB error across both held-out patches and all unsmoothed
FFT bins in each band. Large errors can occur at deep nulls.

| Source | Layout | Estimator | 40–80 Hz | 80–160 Hz | 160–320 Hz |
| --- | --- | --- | ---: | ---: | ---: |
| 0 | Fixed | Magnitude IDW | 20.18 | 19.52 | 17.62 |
| 0 | Adaptive | Magnitude IDW | 20.81 | 21.13 | 22.23 |
| 0 | Fixed | Complex Helmholtz | 25.70 | 25.87 | 5.93 |
| 0 | Adaptive | Complex Helmholtz | 52.11 | 22.81 | 9.36 |
| 8 | Fixed | Magnitude IDW | 21.64 | 19.56 | 18.74 |
| 8 | Adaptive | Magnitude IDW | 22.72 | 20.44 | 23.55 |
| 8 | Fixed | Complex Helmholtz | 26.71 | 34.39 | 13.06 |
| 8 | Adaptive | Complex Helmholtz | 20.31 | 21.89 | 19.42 |

In these two source cases the fixed layout had lower worst IDW error in every
band, with shorter measured route length. Kernel error depended on source,
layout, and band. A broader study is needed to establish whether either layout
or estimator is generally preferable.

As a descriptive check, the code computes the 95th percentile of leave-one-out
absolute residuals from the nine selected positions for each band, then counts
held-out position/bin errors within that width. Across the source/layout/band/
patch cells, IDW coverage ranged from 0.889 to 0.986 and kernel coverage from
0.880 to 1.000. These widths are often large, bins and neighboring positions are
correlated, and no independent repeated takes were available. They are not
calibrated confidence intervals or evidence of 95% field coverage.

## Independent-source limitation

The 32-source archive supplies separately measured responses from small Yamaha
VXS1MLB loudspeakers. Inter-source timing stability, inter-position timing
stability, and a usable calibrated bass band remain unverified. A sub-placement
comparison therefore needs different evidence. The next useful step is a
calibrated multi-sub capture with a common timing reference and genuinely held-out
positions. Evaluate both useful output and worst-seat performance.
