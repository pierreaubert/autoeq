#!/usr/bin/env python3
"""Score saved QA replay using one training-derived dB reference for all positions."""
import json
import math
import statistics
import sys


def weights(freq):
    raw = [math.log(freq[min(i + 1, len(freq)-1)] / freq[max(i-1, 0)]) for i in range(len(freq))]
    total = sum(raw)
    return [x / total for x in raw]


def samples(row, band):
    before, after = row["baseline"], row["delivered"]
    freq = before["freq"]["data"]
    if freq != after["freq"]["data"]:
        raise ValueError("training and delivered grids differ")
    indices = [i for i, value in enumerate(freq) if band[0] <= value <= band[1]]
    if len(indices) < 2:
        raise ValueError("insufficient response bins")
    return ([freq[i] for i in indices], [before["spl"]["data"][i] for i in indices],
            [after["spl"]["data"][i] for i in indices])


def score(report):
    s = next(s for s in report["scenarios"] if s["id"] == "meshrir_s32_source2_reserved_positions")
    band = s["scorecard"]["evaluated_band_hz"]
    rows = s["playback_evidence"]
    training = [samples(r, band) for r in rows if r["partition"] == "training"]
    if len(training) != 3:
        raise ValueError("expected three training responses")
    reference = sum(sum(w*v for w, v in zip(weights(f), pre)) for f, pre, _ in training) / 3
    scores = []
    for row in rows:
        f, pre, post = samples(row, band)
        w = weights(f)
        rms = lambda values: math.sqrt(sum(wi * (value-reference)**2 for wi, value in zip(w, values)))
        scores.append({"partition": row["partition"], "position": row.get("seat_label"),
                       "seat_index": row["seat_index"], "baseline_rms_db": rms(pre),
                       "candidate_rms_db": rms(post), "improvement_db": rms(pre) - rms(post)})
    return {"reference_db": reference, "reference_definition": "equal mean of the three training positions, each log-frequency-weighted over the evaluation band",
            "evaluation_band_hz": band, "graph": s.get("frozen_graph"), "positions": scores,
            "held_out_median_improvement_db": statistics.median(r["improvement_db"] for r in scores if r["partition"] == "held_out")}


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        print(json.dumps(score(json.load(f)), indent=2, allow_nan=False))
