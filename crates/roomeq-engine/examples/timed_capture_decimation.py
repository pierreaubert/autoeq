#!/usr/bin/env python3
"""Compare sparse and dense complex sums of the three timed REW capture pairs.

Run from the workspace root. This is a decimation sensitivity control, not a
validation of the optimizer or evidence of shared absolute timing by itself.
"""

import bisect
import cmath
import csv
import math
import re
from pathlib import Path


def read(path):
    points = []
    with path.open() as stream:
        for row in csv.reader(stream):
            try:
                frequency, spl, phase = map(float, row[:3])
            except ValueError:
                continue
            if 30 <= frequency <= 200:
                points.append((frequency, spl, phase))
    return points


def interpolate(points, frequency, delay_ms=0):
    frequencies = [point[0] for point in points]
    upper = max(1, min(bisect.bisect_right(frequencies, frequency), len(points) - 1))
    f0, spl0, phase0 = points[upper - 1]
    f1, spl1, phase1 = points[upper]
    t = math.log(frequency / f0) / math.log(f1 / f0)
    magnitude = 10 ** ((spl0 + t * (spl1 - spl0)) / 20)
    phase0 += 0.36 * f0 * delay_ms
    phase1 += 0.36 * f1 * delay_ms
    delta = (phase1 - phase0 + 180) % 360 - 180
    phase = phase0 + t * delta - 0.36 * frequency * delay_ms
    return cmath.rect(magnitude, math.radians(phase))


def main():
    root = Path("data_tests/roomeq/measured")
    for seat in range(1, 4):
        paths = sorted((root / f"2.0_ascilab{seat}").glob("*.txt"))
        if len(paths) != 2:
            raise ValueError(f"seat {seat}: expected two captures, got {len(paths)}")
        dense = [read(path) for path in paths]
        sparse = [points[::48] + [points[-1]] for points in dense]
        lo = max(points[0][0] for points in sparse)
        hi = min(points[-1][0] for points in sparse)
        grid = [p[0] for p in dense[0] if lo <= p[0] <= hi]
        # The REW headers state estimated IR delays relative to the acoustic
        # reference. These values do not prove the clock was stable across takes.
        delays = []
        for path in paths:
            match = re.search(r"Delay ([+-]?[0-9.]+) ms", path.read_text())
            if match is None:
                raise ValueError(f"no declared delay in {path}")
            delays.append(float(match.group(1)))
        errors = [[], []]
        for frequency in grid:
            reference = sum(interpolate(points, frequency) for points in dense)
            for values, offsets in zip(errors, ([0, 0], delays)):
                actual = sum(interpolate(points, frequency, delay) for points, delay in zip(sparse, offsets))
                values.append(abs(20 * math.log10(max(abs(actual), 1e-12) / max(abs(reference), 1e-12))))
        for label, values in zip(("log-phase", "declared-delay removed"), errors):
            print(f"seat {seat}, {label}: {len(grid)} bins, mean {sum(values)/len(values):.4f} dB, max {max(values):.4f} dB")


if __name__ == "__main__":
    main()
