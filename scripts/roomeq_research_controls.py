#!/usr/bin/env python3
"""Synthetic offline controls for placement studies; these are not field evidence."""

import cmath
import itertools
import json
import math


FREQUENCIES = (45.0, 70.0, 105.0)
PATCHES = (
    tuple((x / 10, y / 10) for x in (2, 3) for y in (6, 7)),
    tuple((x / 10, y / 10) for x in (7, 8) for y in (2, 3)),
)
RESERVED = set(itertools.chain.from_iterable(PATCHES))
POOL = tuple((x / 10, y / 10) for x in range(1, 10) for y in range(1, 10)
             if (x / 10, y / 10) not in RESERVED)
SUB_TRAINING = ((0.2, 0.2), (0.2, 0.8), (0.5, 0.5), (0.9, 0.1), (0.8, 0.8))


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def field(room, point, frequency):
    """Known synthetic modal magnitude in dB, not measured room data."""
    x, y = point
    return (4 * math.sin(math.pi * (room + 1) * x) * math.cos(math.pi * y)
            + 2 * math.cos(frequency / 30 + 2 * math.pi * y))


def predict(points, values, query):
    distances = [distance(point, query) for point in points]
    if min(distances) < 1e-12:
        return values[distances.index(min(distances))]
    weights = [1 / d**2 for d in distances]
    return sum(w * v for w, v in zip(weights, values)) / sum(weights)


def positions():
    initial = [(0.1, 0.1), (0.1, 0.9), (0.9, 0.1), (0.9, 0.9)]
    fixed = initial + [(0.4, 0.4), (0.4, 0.1), (0.4, 0.9), (0.1, 0.4), (0.9, 0.4)]
    adaptive = initial.copy()
    while len(adaptive) < len(fixed):
        adaptive.append(max((p for p in POOL if p not in adaptive),
                            key=lambda p: min(distance(p, q) for q in adaptive)))
    return fixed, adaptive


def mic_comparison():
    fixed, adaptive = positions()
    cases = []
    for room in range(3):
        for (label, chosen), perturbation in itertools.product(
                (("fixed", fixed), ("distance_adaptive", adaptive)),
                ("clean", "position_and_calibration_bias")):
            errors, covered, bands = [], [], []
            for frequency in FREQUENCIES:
                values = [field(room, (p[0] + 0.01, p[1] - 0.01), frequency) + 0.3
                          if perturbation != "clean" else field(room, p, frequency)
                          for p in chosen]
                # Leave-one-out maximum is a diagnostic interval, not a calibrated CI.
                width = max(abs(values[i] - predict(chosen[:i] + chosen[i+1:],
                                                   values[:i] + values[i+1:], p))
                            for i, p in enumerate(chosen))
                for patch_index, patch in enumerate(PATCHES):
                    patch_errors = [abs(predict(chosen, values, point) - field(room, point, frequency))
                                    for point in patch]
                    errors.extend(patch_errors)
                    covered.extend(error <= width for error in patch_errors)
                    nearest = [min(distance(point, p) for p in chosen) for point in patch]
                    bands.append({"frequency_hz": frequency, "patch": patch_index,
                                  "worst_error_db": max(patch_errors),
                                  "nearest_distance_min": min(nearest),
                                  "nearest_distance_max": max(nearest),
                                  "diagnostic_interval_width_db": width,
                                  "coverage": sum(error <= width for error in patch_errors) / len(patch)})
            travel = sum(distance(a, b) for a, b in zip(chosen, chosen[1:]))
            cases.append({"room": room, "method": label, "condition": perturbation,
                          "sweeps": len(chosen),
                          "travel_normalized": travel, "worst_error_db": max(errors),
                          "diagnostic_interval_coverage": sum(covered) / len(covered),
                          "frequency_patch_details": bands})
    return cases


def transfer(source, seat, frequency):
    """Free-field monopole plus a fixed image source; all coordinates synthetic."""
    r = max(distance(source, seat), 0.15)
    image = (source[0], -source[1] - 0.5)
    ri = max(distance(image, seat), 0.15)
    k = 2 * math.pi * frequency / 343.0
    return cmath.exp(-1j * k * r) / r + 0.45 * cmath.exp(-1j * k * ri) / ri


def sub_score(sources, seats, gains, delay_ms):
    errors = []
    for seat in seats:
        for frequency in FREQUENCIES:
            signal = (gains[0] * transfer(sources[0], seat, frequency)
                      + gains[1] * transfer(sources[1], seat, frequency)
                      * cmath.exp(-2j * math.pi * frequency * delay_ms / 1000))
            errors.append(abs(20 * math.log10(max(abs(signal), 1e-9))))
    return max(errors)


def spatial_independence(first, second):
    """Squared sine of the two sources' spatial angle at a single frequency."""
    if len(first) != len(second):
        raise ValueError("source columns must use the same microphones")
    if not all(cmath.isfinite(x) for column in (first, second) for x in column):
        raise ValueError("non-finite microphone transfer")
    if len(first) < 2:
        return None
    columns = []
    for column in (first, second):
        scale = max(max(abs(x.real), abs(x.imag)) for x in column)
        if scale == 0:
            return None
        scaled = [complex(x.real / scale, x.imag / scale) for x in column]
        norm = math.hypot(*(abs(x) for x in scaled))
        columns.append([x / norm for x in scaled])
    products = [a.conjugate() * b for a, b in zip(*columns)]
    cross = complex(math.fsum(x.real for x in products), math.fsum(x.imag for x in products))
    return {"complex": max(0.0, 1.0 - abs(cross)**2),
            "magnitude_lower_bound": max(0.0, 1.0 - math.fsum(abs(x) for x in products)**2)}


def independence_by_frequency(sources, seats):
    return [spatial_independence(*[[transfer(source, seat, frequency) for seat in seats]
                                   for source in sources]) for frequency in FREQUENCIES]


def source_nonproportionality(sources, seats):
    values = independence_by_frequency(sources, seats)
    if any(value is None for value in values):
        return None
    return math.fsum(value["complex"] for value in values) / len(values)


def sub_comparison():
    training = SUB_TRAINING
    held = tuple(itertools.chain.from_iterable(PATCHES))
    gains = (0.25, 0.5, 0.75, 1.0)
    outcomes = []
    for placement, second in (("near", (0.12, -0.4)), ("apart", (0.8, -0.4))):
        sources = ((0.1, -0.4), second)
        independence = independence_by_frequency(sources, training)
        for mode in ("common_gain", "independent_gain_delay"):
            candidates = [((g, g), 0.0) for g in gains] if mode == "common_gain" else [
                ((a, b), delay) for a in gains for b in gains for delay in (-2.0, 0.0, 2.0)]
            selected = min(candidates, key=lambda c: sub_score(sources, training, *c))
            shifted = (sources[0], (second[0] + 0.03, second[1]))
            outcomes.append({"placement": placement, "control": mode,
                             "training_source_nonproportionality": source_nonproportionality(sources, training),
                             "training_source_independence_by_hz": dict(zip(FREQUENCIES, independence)),
                             "training_worst_db": sub_score(sources, training, *selected),
                             "held_out_worst_db": sub_score(sources, held, *selected),
                             "shifted_held_out_worst_db": sub_score(shifted, held, *selected),
                             "gains": selected[0], "delay_ms": selected[1],
                             "max_output_gain": max(selected[0]), "candidates": len(candidates)})
    return outcomes


def main():
    print(json.dumps({"evidence_class": "synthetic_analytic_control",
                      "limitations": ["not measured rooms", "no measured noise or timing drift",
                                      "no EQ or MSO comparator", "distance heuristic is not calibrated uncertainty",
                                      "travel normalized to unit square", "no physical playback or recapture"],
                      "microphone_placement": mic_comparison(),
                      "sub_placement": sub_comparison()}, indent=2))


if __name__ == "__main__":
    main()
