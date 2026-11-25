#!/usr/bin/env python3
"""Predeclared two-area placement check using measured Aalto SRIR data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from meshrir_measured_study import as_db, idw

FIXED = [0, 5, 12, 16, 20, 24, 27, 34, 39]
BLIND = list(range(8, 12)) + list(range(28, 32))
BANDS = ((40, 80), (80, 160), (160, 320))


def adaptive_selection():
    pool = [i for i in range(40) if i not in BLIND]
    selected = [0, 39]
    while len(selected) < 9:
        selected.append(max((i for i in pool if i not in selected),
                            key=lambda i: (min(abs(i - j) for j in selected), -i)))
    return selected


def evaluate(data_path, metadata_path):
    meta = json.loads(metadata_path.read_text())
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if meta.get("selection", {}).get("output_sha256") != digest:
        raise ValueError("subset checksum differs from retrieval manifest")
    data = np.load(data_path)
    indices, positions, response = data["indices"], data["positions"], data["response"]
    rate = float(data["sample_rate_hz"])
    if response.ndim != 2 or response.shape[1] < 32768 or len(indices) != len(response):
        raise ValueError("unexpected impulse response shape")
    expected = np.column_stack((indices * .05, np.zeros(len(indices)), np.full(len(indices), 1.55)))
    if not np.allclose(positions, expected, atol=1e-6):
        raise ValueError("subset geometry differs from preregistration")
    lookup = {int(value): i for i, value in enumerate(indices)}
    freq = np.fft.rfftfreq(32768, 1 / rate)
    mask = (freq >= 40) & (freq <= 320)
    frequency = freq[mask]
    values = as_db(np.fft.rfft(response[:, :32768], axis=1)[:, mask])
    result = []
    for area, offset in (("office_side", 0), ("kitchen_side", 61)):
        for label, selected in (("fixed", FIXED), ("geometry_adaptive", adaptive_selection())):
            train = [lookup[offset + i] for i in selected]
            held = [lookup[offset + i] for i in BLIND]
            points = positions[train, :2]
            expected_db = values[held]
            estimate = idw(points, values[train], positions[held, :2])
            loo = []
            for i in range(9):
                keep = np.arange(9) != i
                loo.append(np.abs(idw(points[keep], values[train][keep], points[i:i+1])[0] - values[train][i]))
            loo = np.asarray(loo)
            errors = np.abs(estimate - expected_db)
            for low, high in BANDS:
                mask = (frequency >= low) & (frequency < high)
                threshold = float(np.quantile(loo[:, mask], .95))
                for patch in (0, 1):
                    e = errors[patch*4:(patch+1)*4, :][:, mask]
                    result.append({"area": area, "placement": label, "band_hz": [low, high], "patch": patch,
                                   "worst_error_db": float(e.max()), "median_error_db": float(np.median(e)),
                                   "loo_95_width_db": threshold, "empirical_coverage": float(np.mean(e <= threshold)),
                                   "bins_per_position": int(mask.sum())})
    return {"dataset": "McKenzie, Schlecht, Pulkki, Zenodo 7848561, CC BY 4.0",
            "source_file": "officeToKitchen_srcOffice_LOS.sofa", "subset_sha256": digest,
            "sample_rate_hz": rate, "fft_samples": 32768, "channel": "ACN 0, SN3D omnidirectional",
            "fixed_local_indices": FIXED, "adaptive_local_indices": adaptive_selection(), "blind_local_indices": BLIND,
            "sweeps_each": 9, "travel_m_each": 1.95, "method": "magnitude inverse-distance squared",
            "results": result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("subset", type=Path)
    p.add_argument("metadata", type=Path)
    args = p.parse_args()
    print(json.dumps(evaluate(args.subset, args.metadata), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
