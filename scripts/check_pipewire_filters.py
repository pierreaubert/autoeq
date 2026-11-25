"""Play exported filters on a real PipeWire clock and compare the captured PCM."""

import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import subprocess

from check_routed_playback import pipewire
from src.biquad_reference import native_impulse, transfer


LENGTH = 8192
SPACING = 83
SIGNED_IMPULSES = ((0, 1 << 26), (LENGTH + 128, -(1 << 25)))
POSITIONS = [f"AUX{i}" for i in range(8)]
RATES = (44100, 48000, 96000)
# Numerical acceptance, relative to the injected impulse. -80 dB sample error
# and 0.2% unity transfer error also cover single-precision filtering near DC.
SAMPLE_LIMIT = 1e-4
TRANSFER_LIMIT = 0.002


def probe(rate):
    data = array.array("i", [0]) * ((rate // 4 + 2 * LENGTH + 4096) * len(POSITIONS))
    for index in range(len(POSITIONS)):
        for offset, amplitude in SIGNED_IMPULSES:
            start = rate // 4 + SPACING * index + offset
            data[start * len(POSITIONS) + index] = amplitude
    return data.tobytes()


def response_error(observed, reference, frequencies, rate):
    error, worst = max((abs(a - b), i) for i, (a, b) in
                       enumerate(zip(reference, observed, strict=True)))
    differences = [abs(transfer(observed, f, rate) - transfer(reference, f, rate))
                   for f in frequencies]
    difference = max(differences)
    return {"max_sample_error": error, "worst_sample": worst, "max_complex_transfer_error": difference,
            "passed": error <= SAMPLE_LIMIT and math.isfinite(difference) and difference <= TRANSFER_LIMIT}


def compare(native, data):
    rate = native["sample_rate_hz"]
    channels = native["channels"]
    if [c["channel"] for c in channels] != POSITIONS or channels[0]["sections"]:
        raise ValueError("expected an independent dry clock marker on AUX0 and seven filtered channels")
    pcm = array.array("i", data)
    if not pcm or len(pcm) % len(channels):
        raise ValueError("invalid captured PCM frame count")
    marker = pcm[::len(channels)]
    origin = next((i for i, value in enumerate(marker) if abs(value) > 8), None)
    if origin is None or len(marker) < origin + 2 * LENGTH + 128 + SPACING * (len(channels) - 1):
        raise ValueError("missing timing reference or truncated impulse response")
    markers = dict(SIGNED_IMPULSES)
    for i, value in enumerate(marker):
        expected = markers.get(i - origin, 0)
        if abs(value - expected) > 8:
            raise ValueError(f"dry timing reference changed at frame {i - origin}: {value} vs {expected}")
    rows = []
    for index, channel in enumerate(channels[1:], 1):
        (section,) = channel["sections"]
        reference = native_impulse([section], LENGTH)
        output = pcm[index::len(channels)]
        first = origin + SPACING * index
        last = first + SIGNED_IMPULSES[-1][0] + LENGTH
        quiet = max(map(abs, (*output[:first], *output[first + LENGTH:first + SIGNED_IMPULSES[-1][0]],
                              *output[last:])), default=0)
        for offset, amplitude in SIGNED_IMPULSES:
            start = first + offset
            observed = [v / amplitude for v in output[start:start + LENGTH]]
            frequencies = [section["frequency_hz"] * ratio for ratio in (0.5, 0.75, 1, 1.5, 2)]
            result = response_error(observed, reference, frequencies, rate)
            result["passed"] &= quiet <= 8
            rows.append({"channel": channel["channel"], "filter": section["filter_type"],
                         "frequency_hz": section["frequency_hz"], "q": section["q"],
                         "amplitude_s32": amplitude, "stray_s32": quiet, **result})
    return rows


def routed(fixtures, case):
    native = json.loads((fixtures / f"{case}.json").read_text())
    rate = 48000
    if native["sample_rate_hz"] != rate:
        raise ValueError("wrong routed reference clock")
    refs = {c["channel"]: native_impulse(c["sections"], LENGTH) for c in native["channels"]}
    if set(refs) != {"left_main", "left_sub", "right_sub"}:
        raise ValueError("expected all three filtered signal paths")
    dry = [1.0] + [0.0] * (LENGTH - 1)
    # Play R alone, L alone, then both together with opposite polarities.
    probes = [(0.0, 1.0), (-1.0, 0.0), (0.75, -0.5)]
    spacing, amplitude = LENGTH + 128, 1 << 26
    samples = array.array("i", [0]) * (2 * (rate // 4 + len(probes) * spacing + 4096))
    for i, (left, right) in enumerate(probes):
        start = 2 * (rate // 4 + i * spacing)
        samples[start] = round(amplitude * left)
        samples[start + 1] = round(amplitude * right)
    data = pipewire(fixtures / f"{case}.conf", ["FL", "FR"], ["FL", "FR", "LFE"], samples.tobytes())
    pcm = array.array("i", data)
    marker = pcm[1::3]
    origin = next((i for i, x in enumerate(marker) if abs(x) > 8), None)
    if len(pcm) % 3 or origin is None or len(marker) < origin + len(probes) * spacing:
        raise ValueError(f"{case}: missing timing reference or truncated playback")
    rows = []
    for index, position in enumerate(["FL", "FR", "LFE"]):
        output = pcm[index::3]
        quiet = max(map(abs, output[:origin]), default=0)
        for i, (left, right) in enumerate(probes):
            start = origin + i * spacing
            if position == "LFE":
                expected = [0.5 * left * a + 0.25 * right * b
                            for a, b in zip(refs["left_sub"], refs["right_sub"], strict=True)]
            elif position == "FL":
                expected = [left * x for x in refs["left_main"]]
            else:
                expected = [right * x for x in dry]
            observed = [x / amplitude for x in output[start:start + LENGTH]]
            result = response_error(observed, expected, [40, 80.375, 120.875, 160, 240, 1000], rate)
            end = start + spacing if i + 1 < len(probes) else len(output)
            gap = max(map(abs, output[start + LENGTH:end]), default=0)
            result["passed"] &= max(quiet, gap) <= 8
            rows.append({"channel": position, "inputs_relative_to_impulse": [left, right],
                         "stray_s32": max(quiet, gap), **result})
    return data, rows


def serial(fixtures, group, design_rate, clock_rate):
    """Compare the same preset with native coefficients evaluated at the actual clock."""
    config = fixtures / f"{group}-{design_rate}.conf"
    native = json.loads((fixtures / f"{group}-{clock_rate}.json").read_text())
    if native["sample_rate_hz"] != clock_rate:
        raise ValueError(f"wrong native coefficient rate for {group} at {clock_rate} Hz")
    data = pipewire(config, POSITIONS, POSITIONS, probe(clock_rate), rate=clock_rate)
    return data, compare(native, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    versions = {cmd: subprocess.check_output([cmd, "--version"], text=True).strip()
                for cmd in ("pipewire", "wireplumber")}
    files = [p for config in sorted(args.fixtures.glob("*.conf")) for p in (config, config.with_suffix(".json"))]
    receipt = {"status": "incomplete", "versions": versions,
               "fixture_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
               "sample_limit": SAMPLE_LIMIT, "complex_transfer_limit": TRANSFER_LIMIT,
               "samples_per_impulse": LENGTH, "results": []}

    def save():
        (args.evidence / "filters.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")

    def record(case, clock, playback, design):
        data, rows = playback
        passed = sum(row["passed"] for row in rows)
        if passed != len(rows):
            (args.evidence / f"{case}.s32le").write_bytes(data)
        receipt["results"].append({"case": case, "sample_rate_hz": clock, "preset_rate_hz": design, "channels": rows})
        save()
        print(f"{case}: {passed}/{len(rows)} playback responses passed", flush=True)

    save()
    for group in ("shelves", "passes"):
        for rate in RATES:
            record(f"{group}-{rate}", rate, serial(args.fixtures, group, rate, rate), rate)
    for case in ("routed-LR24", "routed-LR48"):
        record(case, 48000, routed(args.fixtures, case), 48000)
    for design, clock in [(48000, 96000), (96000, 44100)]:
        record(f"passes-{design}-on-{clock}", clock, serial(args.fixtures, "passes", design, clock), design)
    failed = any(not r["passed"] for case in receipt["results"] for r in case["channels"])
    receipt["status"] = "failed" if failed else "passed"
    save()
    if failed:
        raise SystemExit("PipeWire filter transfer differs from the native graph")


if __name__ == "__main__":
    main()
