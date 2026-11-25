#!/usr/bin/env python3
"""Extract an attributed, offline PCM regression from a completed sub placement study."""

import argparse
import hashlib
import io
import json
import math
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.signal import freqz

import sub_placement_study as study


def cartesian(values):
    return [[float(f"{v.real:.12g}"), float(f"{v.imag:.12g}")] for v in values]


def native_graph(setting):
    channels = {}
    for channel, gain, delay, eq in (
        ("L", setting.first_gain, max(-setting.relative_delay_ms, 0), setting.first_eq),
        ("R", 1 - setting.first_gain, max(setting.relative_delay_ms, 0), setting.second_eq),
    ):
        plugins = [{"plugin_type": "gain", "parameters": {"gain_db": 20 * math.log10(gain)}}]
        if delay:
            plugins.append({"plugin_type": "delay", "parameters": {"delay_ms": delay}})
        if eq:
            center, db = study.FILTERS[eq]
            plugins.append({"plugin_type": "eq", "parameters": {"filters": [
                {"filter_type": "peak", "freq": center, "q": 1, "db_gain": db}]}})
        channels[channel] = {"channel": channel, "plugins": plugins}
    return {"channels": channels}


def extract(archive, design, evaluation):
    rooms = []
    for name in study.ROOMS:
        fit = design["rooms"][name]
        result = evaluation["rooms"][name]
        partners = [2, fit["selected_partner"]["independent_eq"]]
        cases = [result["pairs"][str(p)]["independent_eq"]["overall"] for p in partners]
        microphones = []
        for trace in sorted({c["worst_rms_trace"] for c in cases}):
            zone_index, in_zone = divmod(trace - 1, 75)
            position_index, mic_index = divmod(in_zone, 15)
            zone, position = zone_index + 1, position_index + 1
            member = study.member(name, zone, position, 105)
            raw = archive.read(member)
            sha = hashlib.sha256(raw).hexdigest()
            if not any(f["file"] == member and f["sha256"] == sha for f in result["evaluation_files"]):
                raise ValueError(f"{member} is unbound to the frozen evaluation")
            impulses = loadmat(io.BytesIO(raw), variable_names=["RIRs_1200Hz"])["RIRs_1200Hz"]
            transfers = {}
            for source in {1, *partners}:
                # Independently evaluate the original time samples at the declared frequencies.
                _, response = freqz(impulses[mic_index, :, source - 1], worN=study.FREQ, fs=1200)
                transfers[str(source)] = cartesian(response)
            microphones.append({"location": f"A{zone}_P{position}_M{mic_index+1}", "member": member,
                                "member_sha256": sha, "transfers": transfers})
        layouts = []
        for partner, case in zip(partners, cases, strict=True):
            setting = study.Setting(**fit["pairs"][str(partner)]["controllers"]["independent_eq"]["setting"])
            weights = study.output_weights(setting)
            scores = []
            for mic in microphones:
                paths = [np.array([complex(*v) for v in mic["transfers"][s]]) for s in ("1", str(partner))]
                response = weights[0] * paths[0] + weights[1] * paths[1]
                errors = 20 * np.log10(np.abs(response)) - fit["target_db"]
                scores.append(float(np.sqrt(np.mean(errors ** 2))))
            if abs(max(scores) - case["worst_rms_db"]) > 1e-8:
                raise ValueError(f"{name} pair 1/{partner} fails independent raw-IR replay")
            layouts.append({"partner": str(partner), "graph": native_graph(setting),
                            "expected_electrical": [cartesian(branch) for branch in weights],
                            "expected_rms_db": scores})
        rooms.append({"name": name, "target_db": fit["target_db"],
                      "microphones": microphones, "layouts": layouts})
    return {
        "source": "Cadavid, Møller, van Waterschoot, Bech and Østergaard (2024)",
        "dataset": "https://doi.org/10.5281/zenodo.11098543",
        "measurement_license": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
        "derivation": "25 complex transfer samples from each credited RIR. Protected microphones are the union of both frozen layouts' worst evaluation traces per room.",
        "archive_md5": study.ARCHIVE_MD5, "sample_rate_hz": study.PLAYBACK_RATE,
        "frequencies_hz": study.FREQ.tolist(), "rooms": rooms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "frozen", "evaluation", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if any(args.output.resolve() == path.resolve() for path in (args.archive, args.frozen, args.evaluation)):
        parser.error("use a separate destination for the playback fixture")
    with args.archive.open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != study.ARCHIVE_MD5:
            parser.error("wrong measurement archive")
    raw = args.frozen.read_bytes()
    frozen = json.loads(raw)
    evaluation = json.loads(args.evaluation.read_bytes())
    if (hashlib.sha256(raw).hexdigest() != evaluation["frozen_sha256"]
            or frozen["protocol"] != study.PROTOCOL or evaluation["protocol"] != study.PROTOCOL):
        parser.error("evaluation belongs to a different fit or protocol")
    with ZipFile(args.archive) as archive:
        fixture = extract(archive, frozen, evaluation)
    rendered = json.dumps(fixture, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
    # Keep each complex Cartesian value together for review.
    rendered = re.sub(r"\[\n\s+([-+\d.eE]+),\n\s+([-+\d.eE]+)\n\s+\]", r"[\1, \2]", rendered)
    args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
