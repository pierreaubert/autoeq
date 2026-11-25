#!/usr/bin/env python3
"""Fit and blind-score two-sub layouts using Cadavid et al.'s released room responses."""

import argparse
import hashlib
import io
import itertools
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.signal import freqz
from scipy.stats import spearmanr

from roomeq_research_controls import spatial_independence


ARCHIVE_MD5 = "d15d7bd15695126c6cff32eef7e111fc"
PROTOCOL = "cadavid-two-sub-v1"
ROOMS = ("MC", "LS")
FREQ = np.geomspace(30, 120, 25)
RIR_RATE = 1200
PLAYBACK_RATE = 48000
FILTERS = (None, *itertools.product((45, 63, 90), (-3, -6)))
MODES = ("equal", "shared_eq", "gain_delay", "independent_eq")


@dataclass(frozen=True)
class Setting:
    first_gain: float
    relative_delay_ms: int
    first_eq: int
    second_eq: int

    def tie_order(self):
        return (int(self.first_eq != 0) + int(self.second_eq != 0),
                abs(self.relative_delay_ms), abs(self.first_gain - 0.5))


def member(room, area, position, height):
    # P5 at both heights resides under Design. Only the 100 cm take is used to fit.
    folder, kind = ("Design", "Des") if position == 5 else ("Evaluation", "Eval")
    return (f"RIR_LF_SFC_Light/RIRs/{room} Room - {folder}/"
            f"{room}_{kind}_15s-1s_A{area}_P{position}_{height}.mat")


@lru_cache(maxsize=2)
def fourier_basis(samples):
    times = np.arange(samples) / RIR_RATE
    return np.exp(-2j * np.pi * times[:, None] * FREQ)


def transfers(impulses):
    """Map microphone × time × source impulses to microphone × source × frequency."""
    if impulses.ndim != 3 or impulses.shape[1] < 1 or not np.isfinite(impulses).all():
        raise ValueError("expected finite microphone × time × source responses")
    response = np.einsum("mts,tf->msf", impulses, fourier_basis(impulses.shape[1]))
    if not np.isfinite(response).all():
        raise ValueError("unrepresentable frequency response")
    return response


def read_block(archive, name):
    raw = archive.read(name)
    arrays = loadmat(io.BytesIO(raw), variable_names=["RIRs_1200Hz"])
    impulses = arrays["RIRs_1200Hz"]
    if (impulses.ndim != 3 or impulses.shape[0] != 15 or impulses.shape[2] != 8
            or not np.isrealobj(impulses)):
        raise ValueError(f"{name} must contain 15 microphones and eight real source impulses")
    return transfers(impulses), {
        "file": name, "sha256": hashlib.sha256(raw).hexdigest(),
        "samples_per_impulse": impulses.shape[1],
    }


@lru_cache(maxsize=None)
def filter_response(index):
    if index == 0:
        return np.ones(len(FREQ), dtype=complex)
    center, gain = FILTERS[index]
    angle = 2 * np.pi * center / PLAYBACK_RATE
    alpha = np.sin(angle) / 2  # Q = 1
    a = 10 ** (gain / 40)
    b = [1 + alpha * a, -2 * np.cos(angle), 1 - alpha * a]
    d = [1 + alpha / a, -2 * np.cos(angle), 1 - alpha / a]
    return freqz(b, d, worN=FREQ, fs=PLAYBACK_RATE)[1]


def output_weights(setting):
    weights = []
    for gain, delay, eq in ((setting.first_gain, max(-setting.relative_delay_ms, 0), setting.first_eq),
                            (1 - setting.first_gain, max(setting.relative_delay_ms, 0), setting.second_eq)):
        weights.append(gain * np.exp(-2j * np.pi * FREQ * delay / 1000) * filter_response(eq))
    return np.array(weights)


@lru_cache(maxsize=None)
def candidates(mode):
    filters = range(len(FILTERS))
    if mode == "equal":
        settings = [Setting(0.5, 0, 0, 0)]
    elif mode == "shared_eq":
        settings = [Setting(0.5, 0, eq, eq) for eq in filters]
    elif mode in ("gain_delay", "independent_eq"):
        stages = filters if mode == "independent_eq" else (0,)
        settings = [Setting(*args) for args in itertools.product(
            (0.25, 0.5, 0.75), (-4, -2, 0, 2, 4), stages, stages)]
    else:
        raise ValueError(f"unknown controller {mode}")
    settings.sort(key=Setting.tie_order)
    weights = np.stack([output_weights(s) for s in settings])
    if np.max(np.sum(np.abs(weights), axis=1)) > 1 + 1e-10:
        raise ValueError("candidate exceeds the electrical drive budget")
    return settings, weights


def error_db(response, target_db):
    relative = np.abs(response) / (10 ** (target_db / 20))
    return 20 * np.log10(np.maximum(relative, 1e-15))


def fit_pair(first, second, target_db, mode):
    settings, weights = candidates(mode)
    responses = first * weights[:, 0, None, :] + second * weights[:, 1, None, :]
    errors = error_db(responses, target_db)
    worst = np.max(np.sqrt(np.mean(errors ** 2, axis=-1)), axis=-1)
    best = int(np.argmin(worst))
    return {"setting": asdict(settings[best]), "training_worst_rms_db": float(worst[best])}


def independence(first, second):
    values = [spatial_independence(a, b) for a, b in zip(first.T, second.T, strict=True)]
    summary = {"by_frequency": values}
    for key in ("complex", "magnitude_lower_bound"):
        summary["median_" + key] = (None if any(v is None for v in values)
                                    else float(np.median([v[key] for v in values])))
    return summary


def fit(archive):
    frozen = {
        "protocol": PROTOCOL, "archive_md5": ARCHIVE_MD5, "frequencies_hz": FREQ.tolist(),
        "filters": [None if eq is None else {"frequency_hz": eq[0], "gain_db": eq[1], "q": 1}
                    for eq in FILTERS],
        "rooms": {},
    }
    for room in ROOMS:
        design = [read_block(archive, member(room, a, 5, 100)) for a in (1, 2)]
        response = np.concatenate([array for array, _ in design])
        first = response[:, 0]
        target_db = float(np.median(20 * np.log10(np.maximum(np.abs(first), np.finfo(float).tiny))))
        pairs = {}
        for second in range(2, 9):
            other = response[:, second - 1]
            pairs[str(second)] = {
                "spatial_independence": independence(first, other),
                "controllers": {mode: fit_pair(first, other, target_db, mode) for mode in MODES},
            }
        selected = {mode: int(min(pairs, key=lambda k: (
            pairs[k]["controllers"][mode]["training_worst_rms_db"], int(k)))) for mode in MODES}
        frozen["rooms"][room] = {"design_files": [info for _, info in design],
                                 "target_db": target_db, "pairs": pairs, "selected_partner": selected}
    return frozen


def score(errors):
    rms = np.sqrt(np.mean(errors ** 2, axis=1))
    loc, frequency = np.unravel_index(np.abs(errors).argmax(), errors.shape)
    return {"worst_rms_db": float(np.max(rms)), "worst_rms_trace": int(np.argmax(rms)) + 1,
            "worst_bin_db": float(abs(errors[loc, frequency])),
            "worst_bin_hz": float(FREQ[frequency]), "worst_bin_trace": int(loc) + 1,
            "max_target_shortfall_db": float(max(0, -np.min(errors))),
            "median_output_relative_to_target_db": float(np.median(errors)),
            "floored_values": int(np.count_nonzero(errors <= -300))}


def evaluate_response(response, target_db):
    # Rows are A1 P1..P5, then A2 P1..P5, then 15 microphones in original order.
    errors = error_db(response, target_db).reshape(2, 5, 15, len(FREQ))
    return {"overall": score(errors.reshape(-1, len(FREQ))),
            "zones": {str(a + 1): score(errors[a].reshape(-1, len(FREQ))) for a in range(2)},
            "blocks": {f"A{a+1}_P{p+1}": score(errors[a, p])
                       for a in range(2) for p in range(5)}}


def compare_position(replays, mode, selected):
    fixed = replays["2"][mode]
    alternative = replays[str(selected)][mode]
    overall = fixed["overall"]["worst_rms_db"] - alternative["overall"]["worst_rms_db"]
    zones = {z: base["worst_rms_db"] - alternative["zones"][z]["worst_rms_db"]
             for z, base in fixed["zones"].items()}
    return {"selected_partner": selected, "overall_improvement_db": overall,
            "zone_improvement_db": zones,
            "advance_to_physical_comparison": overall > 0 and min(zones.values()) > 0}


def evaluate(archive, frozen):
    results = {}
    for room, design in frozen["rooms"].items():
        blocks = [read_block(archive, member(room, a, p, 105))
                  for a in (1, 2) for p in range(1, 6)]
        response = np.concatenate([array for array, _ in blocks])
        first = response[:, 0]
        target = design["target_db"]
        pairs = {}
        angles, benefits = [], []
        for partner, data in design["pairs"].items():
            second = response[:, int(partner) - 1]
            replay = {}
            for mode, controller in data["controllers"].items():
                w1, w2 = output_weights(Setting(**controller["setting"]))
                replay[mode] = evaluate_response(w1 * first + w2 * second, target)
            pairs[partner] = replay
            angles.append(data["spatial_independence"]["median_complex"])
            benefits.append(replay["shared_eq"]["overall"]["worst_rms_db"]
                            - replay["independent_eq"]["overall"]["worst_rms_db"])
        rho = None
        if None not in angles and len(set(angles)) > 1 and len(set(benefits)) > 1:
            rho = float(spearmanr(angles, benefits).statistic)
        results[room] = {"evaluation_files": [info for _, info in blocks],
                         "source_one_alone": evaluate_response(first, target), "pairs": pairs,
                         "placement": {m: compare_position(pairs, m, p)
                                       for m, p in design["selected_partner"].items()},
                         "independence_vs_held_control_benefit_spearman": rho}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("fit", "evaluate"):
        sub = stages.add_parser(name)
        sub.add_argument("archive", type=Path)
        sub.add_argument("--output", required=True, type=Path)
        if name == "evaluate":
            sub.add_argument("--frozen", required=True, type=Path)
    args = parser.parse_args()
    inputs = [args.archive] if args.stage == "fit" else [args.archive, args.frozen]
    if any(args.output.resolve() == source.resolve() for source in inputs):
        parser.error("use a separate output file to preserve the archive and frozen fit")
    with args.archive.open("rb") as handle:
        if hashlib.file_digest(handle, "md5").hexdigest() != ARCHIVE_MD5:
            parser.error("archive differs from the published Zenodo checksum")
    with ZipFile(args.archive) as archive:
        design = fit(archive)
        if args.stage == "fit":
            output = design
        else:
            raw = args.frozen.read_bytes()
            frozen = json.loads(raw)
            if frozen != design:
                parser.error("frozen fit differs from training-only replay using this installation")
            output = {"protocol": PROTOCOL, "frozen_sha256": hashlib.sha256(raw).hexdigest(),
                      "rooms": evaluate(archive, frozen)}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
