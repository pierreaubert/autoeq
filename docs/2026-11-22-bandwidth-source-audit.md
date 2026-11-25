# RoomEQ bandwidth and capture evidence

22 November 2026 · Measured single-room control and capture inventory

The local Ascilab-labelled capture supports a bounded numerical bandwidth
control. The available files support relative response-shape comparisons in one
room. A separate same-unit anechoic or angular reference, an independently
reserved seat, and a second room remain necessary for a bandwidth decision.
The combined quasi-anechoic and in-room method offers a research reference for
that future comparison. [AES paper](https://aes.org/publications/elibrary/elibrary-page/?id=16727)

## Four-filter bandwidth control

`scripts/measured_bandwidth_control.py` loads the left and right 48 kHz impulse
responses in `data_tests/roomeq/measured/2.0_ascilab1/measured_ir/`. Both have
131,072 samples. The left file has SHA-256
`60f9e97f46d3c2fb67bc616ee429aa8a958a1449b29378565f2c03596f43d03d`.
The right file has SHA-256
`d69bec7e52e8a63c081be3ac1d6dd87a33883cd9f8d7e87d5392248b1f9390ca`.
The source REW exports state an acoustic timing reference. Their target-level
setting alone does not establish absolute SPL calibration.

The script fits the left full impulse-response magnitude on 180 logarithmic
points between 40 and 2,000 Hz. It compares two fixed four-slot budgets with
peaking filter centers capped at 200 Hz and 2,000 Hz. Both use a deterministic
greedy grid, Q = 1, and candidate gains −6, −3, 0, 3, or 6 dB per slot. A zero
gain leaves a slot unused. Both searches share the same candidate centers below
200 Hz, and the wider search adds higher centers. Filter tails extend above the
center-frequency cap.
This is a controlled research optimizer. The production Schroeder split has
its own fitting and allocation rules and was not run in this control.

The script applies each fitted response to both source captures. For an early
response proxy it uses a 5 ms Hann window around the strongest sample, beginning
1 ms before the peak. The 500–2,000 Hz early metric lies above the approximate
200 Hz reciprocal-window limit. Reflections can enter the window, and the
proxy does not establish a direct-sound or anechoic response. Each room curve
is normalized over 200–1,000 Hz and each early curve over 500–2,000 Hz. The
normalization supports shape comparisons and removes inter-channel level
differences. Each score is an RMS dB residual against that fixed flat reference.

| Four-slot center cap | Left room before → after | Right room before → after | Left early before → after | Right early before → after | Upper-band filter RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200 Hz | 7.57 → 5.69 dB | 7.11 → 5.27 dB | 7.36 → 7.36 dB | 5.81 → 5.81 dB | 0.056 dB |
| 2,000 Hz | 7.57 → 5.69 dB | 7.11 → 5.27 dB | 7.36 → 7.36 dB | 5.81 → 5.81 dB | 0.056 dB |

Both searches chose three low-frequency cuts and one zero-gain slot. The
wide candidate set therefore produced the same correction as the low
candidate set. This is an inconclusive test of bandwidth choice, not evidence
that upper-band correction is beneficial or harmless. The right capture is a
different source at a different location, so its result combines speaker and
position changes. The comparison also has no post-EQ physical playback.
Both filter cascades reach −13.97 dB on the tested
grid. Individual filter limits do not constrain cumulative attenuation, so
these research filters need output-level and safety checks before use.

Run the control and its numerical checks with NumPy:

```sh
mkdir -p target/research/meshrir
python scripts/measured_bandwidth_control.py > target/research/meshrir/bandwidth-control.json
python -m unittest scripts.test_measured_bandwidth_control
```

The two AsciLab source labels contain `C8C-BX8C`. A public C8C NFS dataset
exists, but the local labels alone do not establish that it measures the same
physical unit, configuration, or direct axis. Match those identities before
using the public angular data as a reference. [C8C measurement](https://www.spinorama.org/speakers/AsciLab%20C8C/ASR/index_asr-v1-20260308.html) · [Spinorama data license](https://www.spinorama.org/docs/05_faq.html)

## Subwoofer evidence

The local `2.2_sigberg1/recordings.json` declares two physical subwoofer
outputs and gives both sub IRs the timing reference `sigberg1-mlp-session-1`.
The configuration identifies one main listening position. It does not supply
independent held-out seats, a separate capture certificate for the declared
timing reference, or a validated low-frequency noise floor. The exported IRs
are sampled at 3 kHz. They can support inspection of that declared setup after
the timing and capture provenance are verified. They cannot yet establish
held-out multi-seat performance.

The authors of SUBRIR describe 96 subwoofer room impulse responses across
four source positions and six microphones. Their download page says the data
are password protected. Access terms, timing across independently placed
sources, and suitability for a paired multi-sub comparison need confirmation
before use. [SUBRIR project](https://www.dreams-itn.eu/index.php/dissemination/downloads/subrir) · [Authors' report](https://ftp.esat.kuleuven.be/pub/SISTA/gvairett/16-139.pdf)

A separate open dataset from Cadavid and colleagues supplies eight subs, two rooms and distinct design and evaluation microphone arrays. On those measured paths, a placement selected under one filter and drive budget improved the worst reserved microphone in the multichannel room and made it worse in the listening room. The retained records expose both outcomes to the exporter playback tests. [Two-room comparison](../qa/pilot/sub-placement-results.md) · [Author archive](https://zenodo.org/records/11098543)

For a same-cabinet field comparison, capture each physical sub at the same training
and reserved seats with a verified common timing reference. Record output maps,
levels, calibration, noise floors, position coordinates, and source identities.
Compare fixed common controls with independently adjustable gains and delays
under the same output and filter limits. Evaluate both useful output and the
worst reserved seat after the candidate is frozen.

## Output-level evidence

The local `5.0.4_genelec` handoff contains two repeats for nine sources and four
microphones at one declared 40 dB recording gain. The recorder counted zero
clipped samples across the 72 takes. Every take missed the capture policy’s
30 dB broadband signal-to-noise threshold. The observed range was 3.15–27.08 dB,
with a median of 16.30 dB. Residual timing uncertainty was 198.45–225.17 µs
against the capture’s 50 µs limit. The recorder marked all takes magnitude-only.
Every take had a null analysis common reference. [Capture findings](../data_tests/roomeq/measured/5.0.4_genelec/capture-clock.json) · [Take identities and gain](../data_tests/roomeq/measured/5.0.4_genelec/capture-handoff.json)

Of 720 per-take frequency-band SNR findings, 16 passed, 695 fell below the threshold,
and nine had unknown SNR. Pairing the two repeats by source and microphone left
two of 360 pair-band comparisons where **both** takes passed the band threshold.
For those two, the table compares the archived magnitude bins at the original
levels. Each band contains 201 matching frequencies. A positive mean means the
second repeat was louder on the recorded scale.

| Source and microphone | Band | RMS difference | Mean difference | Largest absolute difference |
|---|---|---:|---:|---:|
| L, room-secondary | 40–80 Hz | 1.186 dB | +0.010 dB | 6.201 dB |
| C, room-secondary | 5,120–10,240 Hz | 1.126 dB | −0.088 dB | 4.330 dB |

These are single-pair diagnostics in one room. Set the pilot’s repeatability
bound from fresh broadband-qualified repeats with the microphone fixed, followed
by a separately labelled repositioned repeat. For timing or crossover decisions,
verify the common reference on those takes. The single recorded input gain also
leaves loudspeaker compression unmeasured.

To reproduce the two rows from the repository root, run the following with Python 3.

```python
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

root = Path("data_tests/roomeq/measured/5.0.4_genelec")
takes = json.loads((root / "capture-clock.json").read_text())["takes"]
pairs = defaultdict(dict)
for take in takes:
    raw = take["raw"]
    key = raw["source_id"], raw["microphone_id"]
    assert raw["repeat_index"] not in pairs[key]
    pairs[key][raw["repeat_index"]] = take["analysis"]

def passing_bands(analysis):
    return {(f["band"]["low_hz"], f["band"]["high_hz"])
            for f in analysis["quality_findings"]
            if f["policy"] == "coherent_capture" and f["metric"] == "band_snr" and f["status"] == "pass"}

def curve(analysis, lo, hi):
    with (root / analysis["magnitude_file"]).open() as stream:
        return {float(row["frequency_hz"]): float(row["spl_db"]) for row in csv.DictReader(stream)
                if lo <= float(row["frequency_hz"]) < hi}

for key, repeats in sorted(pairs.items()):
    assert set(repeats) == {0, 1}
    first, second = repeats[0], repeats[1]
    for lo, hi in sorted(passing_bands(first) & passing_bands(second)):
        a, b = curve(first, lo, hi), curve(second, lo, hi)
        assert a and a.keys() == b.keys()
        delta = [b[f] - a[f] for f in a]
        print(key, lo, hi, len(a), round(math.sqrt(mean(d * d for d in delta)), 3),
              round(mean(delta), 3), round(max(map(abs, delta)), 3))
```

The script also prints a synthetic scalar saturation control. At input levels
0.25 and 0.75, its declared model gives gains −0.53 and −3.88 dB. These are
model values, not measured compression or a hardware limit. A physical study
needs matched sweeps at several known input levels, calibrated microphone and
gain references, limiter state, distortion separation, thermal history, and a
repeat of the starting level.
