#!/usr/bin/env python3
"""Bounded single-capture bandwidth control with fixed four-biquad budget."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_tests/roomeq/measured/2.0_ascilab1/measured_ir"
FREQ = np.geomspace(40, 2000, 180)
FS = 48000.0


def magnitude_db(value):
    return 20 * np.log10(np.maximum(np.abs(value), 1e-15))


def measured(channel):
    path = DATA / f"{channel}_C8C-BX8C-P1__ir.csv"
    ir = np.loadtxt(path, delimiter=",", skiprows=1)
    if not np.allclose(np.diff(ir[:, 0]), 1000 / FS, atol=1e-8):
        raise ValueError("unexpected impulse-response sampling grid")
    samples = ir[:, 1]
    peak = int(np.argmax(np.abs(samples)))
    start, end = peak - 48, peak + 192
    if start < 0 or end > len(samples):
        raise ValueError("peak too close to impulse-response boundary")
    gated = np.zeros_like(samples)
    gated[start:end] = samples[start:end] * np.hanning(end - start)
    fft_frequency = np.fft.rfftfreq(len(samples), 1 / FS)
    room = np.interp(FREQ, fft_frequency, magnitude_db(np.fft.rfft(samples)))
    early = np.interp(FREQ, fft_frequency, magnitude_db(np.fft.rfft(gated)))
    room -= np.mean(room[(FREQ >= 200) & (FREQ <= 1000)])
    early -= np.mean(early[(FREQ >= 500) & (FREQ <= 2000)])
    return room, early, hashlib.sha256(path.read_bytes()).hexdigest(), float(ir[peak, 0])


def peak_eq(center, gain):
    """RBJ digital peaking EQ magnitude, Q = 1."""
    omega = 2 * np.pi * center / FS
    alpha = np.sin(omega) / 2
    a = 10 ** (gain / 40)
    b = np.array([1 + alpha * a, -2 * np.cos(omega), 1 - alpha * a])
    d = np.array([1 + alpha / a, -2 * np.cos(omega), 1 - alpha / a])
    z = np.exp(-2j * np.pi * FREQ / FS)
    return magnitude_db((b[0] + b[1] * z + b[2] * z**2) /
                        (d[0] + d[1] * z + d[2] * z**2))


def fit(room, maximum_center):
    centers = [f for f in np.geomspace(40, 2000, 30) if f <= maximum_center]
    if maximum_center >= 200:
        centers.append(200.0)
    candidates = [(float(f), float(g), peak_eq(f, g)) for f in centers for g in (-6, -3, 0, 3, 6)]
    response = np.zeros_like(room)
    filters = []
    for _ in range(4):
        f, gain, change = min(candidates, key=lambda item: np.mean((room + response + item[2]) ** 2))
        response += change
        filters.append({"frequency_hz": f, "gain_db": gain, "q": 1.0})
    return response, filters


def rms(values):
    return float(np.sqrt(np.mean(values**2)))


def main():
    left, early_left, left_hash, left_peak = measured("L")
    right, early_right, right_hash, right_peak = measured("R")
    upper = FREQ >= 500
    result = []
    for label, cap in (("low_center_200_hz", 200), ("wide_center_2000_hz", 2000)):
        response, filters = fit(left, cap)
        result.append({"mode": label, "filter_slots": 4, "filters": filters,
                       "left_room_shape_rms_before_db": rms(left),
                       "left_room_shape_rms_after_db": rms(left + response),
                       "right_room_shape_rms_before_db": rms(right),
                       "right_room_shape_rms_after_db": rms(right + response),
                       "left_early_shape_rms_before_db": rms(early_left[upper]),
                       "left_early_shape_rms_after_db": rms((early_left + response)[upper]),
                       "right_early_shape_rms_before_db": rms(early_right[upper]),
                       "right_early_shape_rms_after_db": rms((early_right + response)[upper]),
                       "minimum_cascade_gain_db": float(response.min()),
                       "upper_filter_rms_db": rms(response[upper])})
    # A synthetic two-level saturation demonstration, not a loudspeaker measurement.
    gain = [1 / (1 + level**2) for level in (.25, .75)]
    print(json.dumps({"evidence_class": "measured_same_room_partial_control",
        "method": "greedy grid, RBJ Q=1, four slots, equal log-frequency samples, 48 kHz",
        "input_sha256": {"left": left_hash, "right": right_hash},
        "peak_time_ms": {"left": left_peak, "right": right_peak},
        "early_window": "5 ms Hann, 1 ms before and 4 ms after strongest IR sample",
        "limits": ["center cap allows filter tails above the cap", "fixed Q and greedy search, not production optimizer",
                   "early gate can include reflections and is not an anechoic measurement",
                   "left and right are distinct sources; no independent room or same-speaker seat holdout",
                   "relative shape normalization removes cross-channel level differences",
                   "individual filter gain limits do not bound cumulative attenuation",
                   "no calibrated SPL, output limits, or prediction of preference"],
        "bandwidth": result,
        "synthetic_compression": {"input_relative": [.25, .75], "gain_db": [20 * np.log10(g) for g in gain],
                                  "model": "output = input / (1 + input^2), per-level gain control"}},
        indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
