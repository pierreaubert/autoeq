#!/usr/bin/env python3
"""Predeclared MeshRIR S32 spatial interpolation check; not a field trial."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

POOL_XY = [(x, y) for x in (-.4, -.2, 0, .2, .4) for y in (-.4, -.2, 0, .2, .4)]
PATCHES = [[(x, y) for x in xs for y in ys] for xs, ys in [
    ((-.15, -.1), (.1, .15)), ((.1, .15), (-.15, -.1))]]
SOURCES = (0, 8)
BANDS = ((40, 80), (80, 160), (160, 320))
SPEED_M_S = 331.3 + .606 * 17.1
RIDGE = .01


def indices(positions, coords):
    answer = []
    for point in coords:
        found = np.flatnonzero(np.all(np.isclose(positions[:, :2], point, atol=1e-7), axis=1))
        if len(found) != 1:
            raise ValueError(f"expected one microphone at {point}, found {len(found)}")
        answer.append(int(found[0]))
    return answer


def selection():
    fixed = [(-.4, -.4), (-.4, .4), (.4, -.4), (.4, .4),
             (0, 0), (-.2, -.2), (-.2, .2), (.2, -.2), (.2, .2)]
    adaptive = [(-.4, -.4), (-.4, .4), (.4, -.4), (.4, .4)]
    while len(adaptive) < len(fixed):
        candidates = [p for p in POOL_XY if p not in adaptive]
        adaptive.append(max(candidates, key=lambda p: min(np.linalg.norm(np.subtract(p, q)) for q in adaptive)))
    return fixed, adaptive


def route(points):
    """Identical deterministic nearest-next routing; no return trip or setup time."""
    remaining = list(points)
    current = remaining.pop(0)
    order = [current]
    while remaining:
        i = min(range(len(remaining)), key=lambda j: np.linalg.norm(np.subtract(remaining[j], current)))
        current = remaining.pop(i)
        order.append(current)
    length = sum(np.linalg.norm(np.subtract(a, b)) for a, b in zip(order, order[1:]))
    return float(length), order


def idw(points, values, query):
    distance = np.linalg.norm(points[:, None, :] - query[None, :, :], axis=2)
    weights = 1 / np.maximum(distance, 1e-12) ** 2
    weighted_sum = np.einsum("pq,pf->qf", weights, values)
    return weighted_sum / weights.sum(axis=0)[:, None]


def helmholtz(points, values, query, frequencies):
    """Free-space isotropic 3D Helmholtz sinc kernel, ridge fixed a priori."""
    train_dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    query_dist = np.linalg.norm(query[:, None, :] - points[None, :, :], axis=2)
    output = np.empty((len(query), len(frequencies)), dtype=complex)
    for i, freq in enumerate(frequencies):
        k = 2 * freq / SPEED_M_S
        gram = np.sinc(k * train_dist) + RIDGE * np.eye(len(points))
        output[:, i] = np.sinc(k * query_dist) @ np.linalg.solve(gram, values[:, i])
    return output


def as_db(value):
    return 20 * np.log10(np.maximum(np.abs(value), 1e-15))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    positions = np.load(args.data / "pos_mic.npy")
    pool_ids = indices(positions, POOL_XY)
    patch_ids = [indices(positions, patch) for patch in PATCHES]
    fixed, adaptive = selection()
    fixed_ids, adaptive_ids = indices(positions, fixed), indices(positions, adaptive)
    all_ids = sorted(set(pool_ids + sum(patch_ids, [])))
    files = {i: np.load(args.data / f"ir_{i}.npy", mmap_mode="r") for i in all_ids}
    fs = json.loads((args.data / "data.json").read_text())["samplerate"]
    frequency = np.fft.rfftfreq(32768, 1 / fs)
    mask = (frequency >= BANDS[0][0]) & (frequency <= BANDS[-1][1])
    frequencies = frequency[mask]
    spectra = {source: {i: np.fft.rfft(files[i][source])[mask] for i in all_ids} for source in SOURCES}
    results = []
    for source in SOURCES:
        for name, chosen in (("fixed", fixed_ids), ("distance_adaptive", adaptive_ids)):
            points = positions[chosen, :2]
            values = np.stack([spectra[source][i] for i in chosen])
            values_db = as_db(values)
            held = np.stack([spectra[source][i] for i in sum(patch_ids, [])])
            query = positions[sum(patch_ids, []), :2]
            methods = {
                "magnitude_idw": (idw(points, values_db, query), values_db),
                "complex_helmholtz": (as_db(helmholtz(points, values, query, frequencies)), values),
            }
            for method, (predicted, train) in methods.items():
                loo = []
                for j in range(len(chosen)):
                    keep = np.arange(len(chosen)) != j
                    if method == "magnitude_idw":
                        pred = idw(points[keep], train[keep], points[j:j+1])[0]
                    else:
                        pred = as_db(helmholtz(points[keep], train[keep], points[j:j+1], frequencies))[0]
                    loo.append(np.abs(pred - values_db[j]))
                loo = np.stack(loo)
                errors = np.abs(predicted - as_db(held))
                for low, high in BANDS:
                    band = (frequencies >= low) & (frequencies < high)
                    width = float(np.quantile(loo[:, band], .95))
                    for patch in range(2):
                        err = errors[patch * 4:(patch + 1) * 4, :][:, band]
                        results.append({"source": source, "placement": name, "method": method,
                                        "band_hz": [low, high], "patch": patch,
                                        "worst_error_db": float(err.max()),
                                        "median_error_db": float(np.median(err)),
                                        "loo_95_width_db": width,
                                        "empirical_coverage": float(np.mean(err <= width)),
                                        "bins_per_position": int(band.sum())})
    paths = {name: {"length_m": route(points)[0], "order_m": route(points)[1]}
             for name, points in (("fixed", fixed), ("distance_adaptive", adaptive))}
    report = {"evidence_class": "measured_single_room_offline",
              "dataset": "MeshRIR S32-M441, Koyama et al., Zenodo 10852693, CC BY 4.0",
              "archive": "https://doi.org/10.5281/zenodo.5002817",
              "source_indices": SOURCES, "candidate_ids": pool_ids, "patch_ids": patch_ids,
              "fixed_ids": fixed_ids, "adaptive_ids": adaptive_ids, "sweeps_each": 9,
              "travel": paths, "sample_rate_hz": fs, "fft_samples": 32768,
              "speed_m_s": SPEED_M_S, "kernel_ridge": RIDGE,
              "limitations": ["one measured room; no independent rooms or repeated takes",
                  "raw 0.683 s transfer, no smoothing or calibrated level",
                  "geometry-only farthest-point placement; no posterior adaptation",
                  "LOO residual quantile is descriptive, not calibrated uncertainty",
                  "complex kernel assumes common stable timing and a 3D isotropic homogeneous field; neither is established",
                  "32 small full-range sources are not subwoofers; no independent-sub performance claim"],
              "files_sha256": {name: hashlib.sha256((args.data / name).read_bytes()).hexdigest() for name in ("pos_mic.npy", "pos_src.npy", "data.json")},
              "fetch_manifest_sha256": hashlib.sha256((args.data / "fetch-manifest.json").read_bytes()).hexdigest(),
              "results": results}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
