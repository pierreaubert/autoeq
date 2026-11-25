#!/usr/bin/env python3
"""Check delivered Wavelet files against frozen data, then quantify interpolation loss."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import wave


FIXTURES = Path(__file__).resolve().parents[1] / "crates/roomeq-export/tests/harness_fixtures"
SOURCE = "https://github.com/Pittvandewitt/Wavelet/blob/08a5a8c92046ee54bad0eda8a2dbc8e709833aa7/docs/Import.md"


def reference_db(frequency, rate, trim, filters):
    """Evaluate the Audio EQ Cookbook peaking transfer directly in dB."""
    w = math.tau * frequency / rate
    value = trim
    for band in filters:
        if band["filter_type"] != "peak":
            raise ValueError("the independent reference implements peaking filters only")
        w0 = math.tau * band["freq"] / rate
        amplitude = 10 ** (band["db_gain"] / 40)
        slope = math.sin(w0) * math.sin(w) / (2 * band["q"])
        difference = (math.cos(w) - math.cos(w0)) ** 2
        value += 10 * math.log10(
            (difference + (slope * amplitude) ** 2) / (difference + (slope / amplitude) ** 2)
        )
    return value


def check_profile(path, rate, reference, trim, filters):
    data = path.read_bytes()
    rows = data.decode("ascii").splitlines()
    if len(rows) != 1 or not rows[0].startswith("GraphicEQ: "):
        raise ValueError(f"{path}: expected one GraphicEQ row")
    pairs = [pair.split() for pair in rows[0].removeprefix("GraphicEQ: ").split("; ")]
    if len(pairs) != len(reference):
        raise ValueError(f"{path}: expected {len(reference)} published bands, got {len(pairs)}")
    bands, errors = [], []
    for (hz, gain), expected in zip(pairs, reference, strict=True):
        if hz != expected["frequency_hz"]:
            raise ValueError(f"{path}: expected {expected['frequency_hz']} Hz, got {hz}")
        gain_db = float(gain)
        error = abs(gain_db - float(expected[f"db_{rate}"]))
        if not error <= 0.050001:
            raise ValueError(f"{path}: {error:g} dB serialization error at {hz} Hz")
        bands.append((int(hz), gain_db))
        errors.append(error)

    probes = []
    for (low, low_db), (high, high_db) in zip(bands, bands[1:]):
        frequencies = [low * (high / low) ** (i / 32) for i in range(33)]
        frequencies.extend(b["freq"] for b in filters if low < b["freq"] < high)
        for frequency in frequencies:
            weight = math.log(frequency / low) / math.log(high / low)
            estimate = low_db + (high_db - low_db) * weight
            probes.append((abs(estimate - reference_db(frequency, rate, trim, filters)), frequency))
    worst_db, worst_hz = max(probes)
    return {
        "profile": path.name, "profile_sha256": hashlib.sha256(data).hexdigest(),
        "sample_rate_hz": rate, "published_bands": len(bands),
        "max_serialized_error_db": max(errors),
        "max_log_interpolation_error_db": worst_db, "worst_probe_hz": worst_hz,
    }


def write_android_controls(directory, reference, trim, filters):
    neutral = directory / "RoomEQ-neutral.txt"
    neutral.write_text("GraphicEQ: " + "; ".join(row["frequency_hz"] + " 0" for row in reference) + "\n")
    rate = 48000
    tone_frames, gap_frames, fade_frames = rate // 2, rate // 4, rate // 100
    stimulus = directory / "RoomEQ-tone-sequence-48000.wav"
    anchor = 506
    sequence = []
    with wave.open(str(stimulus), "wb") as wav:
        wav.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        for hz in (anchor, 1216, 1250, 1284, anchor, 12137, 12345, 12821, anchor):
            wav.writeframes(bytes(4 * gap_frames))
            start = wav.tell()
            frames = bytearray()
            for i in range(tone_frames):
                envelope = min(1.0, i / fade_frames, (tone_frames - 1 - i) / fade_frames)
                sample = round(1024 * envelope * math.sin(math.tau * hz * i / rate))
                frames.extend(struct.pack("<hh", sample, sample))
            wav.writeframes(frames)
            sequence.append({
                "hz": hz, "start_frame": start, "frames": tone_frames,
                "native_relative_to_anchor_db": reference_db(hz, rate, trim, filters)
                - reference_db(anchor, rate, trim, filters),
            })
    return {
        "neutral_profile": neutral.name, "stimulus": stimulus.name, "sample_rate_hz": rate,
        "stimulus_sha256": hashlib.sha256(stimulus.read_bytes()).hexdigest(),
        "anchor_hz": anchor, "sequence": sequence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path, help="directory of CLI exports named profile-RATE.txt")
    args = parser.parse_args()
    graph = (FIXTURES / "wavelet_reference_graph.json").read_bytes()
    gain, eq = json.loads(graph)["channels"]["left"]["plugins"]
    with (FIXTURES / "wavelet_reference.csv").open() as source:
        reference = list(csv.DictReader(line for line in source if not line.startswith("#")))
    if len(reference) != 127:
        raise ValueError("the Wavelet import reference requires 127 bands")
    results = [
        check_profile(args.profiles / f"profile-{rate}.txt", rate, reference,
                      gain["parameters"]["gain_db"], eq["parameters"]["filters"])
        for rate in (44100, 48000, 96000)
    ]
    report = {
        "grid_reference": SOURCE, "native_graph_sha256": hashlib.sha256(graph).hexdigest(),
        "interpolation_model": "linear dB against log frequency, 32 intervals per band plus filter centers",
        "android_playback_measured": False, "results": results,
        "android_controls": write_android_controls(
            args.profiles, reference, gain["parameters"]["gain_db"], eq["parameters"]["filters"]
        ),
    }
    destination = args.profiles / "results.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for result in results:
        print(f"{result['sample_rate_hz']} Hz: {result['max_serialized_error_db']:.5f} dB at the "
              f"published bands, {result['max_log_interpolation_error_db']:.3f} dB with log "
              f"interpolation at {result['worst_probe_hz']:.1f} Hz")
    print(destination)


if __name__ == "__main__":
    main()
