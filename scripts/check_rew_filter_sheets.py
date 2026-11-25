#!/usr/bin/env python3
"""Enter rendered RoomEQ filter sheets in an isolated REW Generic equaliser."""

import argparse
import base64
import cmath
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import struct
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from src.biquad_reference import native_impulse, transfer


LENGTH = 8192
RATES = (44100, 48000, 96000)
CASES = {
    "peak", "low-shelf", "high-shelf", "low-shelf-other-q", "high-shelf-other-q",
    "low-shelf-cut", "high-shelf-boost", "low-pass", "high-pass",
    "variable-high-pass", "notch", "all-pass", "three-filters-and-preamp",
}
ROW = re.compile(r"Filter\s+(\d+): ON (.+?) Fc (\S+) Hz(?: Gain (\S+) dB)?(?: Q (\S+))?")


class Rew:
    def __init__(self, endpoint):
        url = urlsplit(endpoint)
        if url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Use the loopback URL of a dedicated REW QA instance")
        if url.username or url.password or url.path.strip("/") or url.query or url.fragment:
            raise ValueError("The REW URL must contain only the loopback host and port")
        self.endpoint = endpoint.rstrip("/")

    def request(self, path, value=None, method=None):
        body = None if value is None else json.dumps(value, allow_nan=False).encode()
        req = Request(self.endpoint + path, data=body, method=method,
                      headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=15) as response:
                data = response.read()
        except HTTPError as exc:
            raise RuntimeError(f"REW {req.get_method()} {path}: "
                               f"HTTP {exc.code}: {exc.read().decode(errors='replace')}") from exc
        return json.loads(data) if data else None

    @contextmanager
    def measurement(self, rate):
        if self.request("/measurements"):
            raise ValueError("Use an empty, dedicated REW instance for this playback check")
        self.request("/measurements/command", {
            "command": "Dirac", "parameters": [str(rate), "32768", "4096"],
        })
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            measurements = self.request("/measurements")
            if measurements:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"REW did not create its Dirac measurement at {rate} Hz")
        (summary,) = measurements.values()
        if summary["title"] != f"Dirac {rate}" or summary["sampleRate"] != rate:
            raise RuntimeError(f"REW created an unexpected measurement: {summary['title']}")
        path = "/measurements/" + summary["uuid"]
        try:
            if self.request(path + "/equaliser") != {"manufacturer": "Generic", "model": "Generic"}:
                raise ValueError("Select Generic as the default equaliser in the QA instance")
            yield path
        finally:
            self.request(path, method="DELETE")

    def filter_impulse(self, path, rate, slots, rows):
        if len(rows) > len(slots):
            raise ValueError(f"Sheet requests {len(rows)} of {len(slots)} available REW filters")
        self.request(path + "/filters", {"filters": rows + slots[len(rows):]})
        current = self.request(path + "/filters")
        if len(current) != len(slots) or current[len(rows):] != slots[len(rows):]:
            raise RuntimeError("An unused REW filter changed")
        for wanted, actual in zip(rows, current[:len(rows)], strict=True):
            for field, value in wanted.items():
                observed = actual.get(field)
                if isinstance(value, float) and isinstance(observed, (float, int)):
                    if math.isclose(value, observed, rel_tol=0, abs_tol=1e-7):
                        continue
                if value != observed:
                    raise ValueError(f"REW filter {wanted['index']} {field}: {value} became {observed}")
        result = self.request(path + f"/filters-impulse-response?samplerate={rate}&length={LENGTH}")
        if result["sampleRate"] != rate or result["startTime"] != 0:
            raise ValueError("REW returned an impulse on a different rate or time origin")
        data = base64.b64decode(result["data"], validate=True)
        return current[:len(rows)], struct.unpack(f">{LENGTH}f", data)


def parse_sheet(case):
    lines = case["sheet"].splitlines()
    native = case["coefficients"]
    (channel,) = native["channels"]
    if (f"Channel: {channel['channel']}" not in lines or "Equaliser: Generic" not in lines
            or f"Sample rate: {case['rate']} Hz" not in lines or native["sample_rate_hz"] != case["rate"]):
        raise ValueError("Filter sheet, sample rate, equaliser and native channel must agree")
    (preamp,) = [float(line.removeprefix("Preamp: ").removesuffix(" dB"))
                 for line in lines if line.startswith("Preamp: ")]
    if not math.isclose(preamp, channel["preamp_gain_db"], rel_tol=0, abs_tol=5.1e-10):
        raise ValueError("The separate preamp differs from the native graph")
    rows = []
    for line in lines:
        if not line.startswith("Filter ") or line == "Filter Settings file":
            continue
        match = ROW.fullmatch(line)
        if not match:
            raise ValueError(f"Unrecognised filter row: {line}")
        index, kind, freq, gain, q = match.groups()
        row = {"index": int(index), "type": kind, "enabled": True, "isAuto": False,
               "frequency": float(freq)}
        if row["index"] != len(rows) + 1:
            raise ValueError(f"Out-of-order filter row: {line}")
        if gain is not None:
            row["gaindB"] = float(gain)
        if q is not None:
            row["q"] = float(q)
        rows.append(row)
    if len(rows) != len(channel["sections"]):
        raise ValueError("Filter count differs from the native graph")
    return rows, channel


def comparison(reference, observed):
    if any(not math.isfinite(v) for v in (*reference, *observed)):
        raise ValueError("Non-finite impulse response")
    error, sample = max((abs(a - b), i) for i, (a, b) in enumerate(zip(reference, observed, strict=True)))
    # REW returns float32 samples. Allow four float32 epsilons at peak amplitude.
    limit = 4 * 2**-23 * max(1.0, max(map(abs, reference)))
    return {"max_abs_sample_error": error, "worst_sample": sample, "limit": limit}


def shelf_landmarks(reference, observed, fc, rate):
    points = []
    for ratio in (0.5, 0.75, 1.0, 1.5, 2.0):
        hz = fc * ratio
        delta = transfer(observed, hz, rate) / transfer(reference, hz, rate)
        points.append({"hz": hz, "error_db": 20 * math.log10(abs(delta)),
                       "error_deg": math.degrees(cmath.phase(delta))})
    return points


def run(cases, rew, evidence):
    expected = {(case, rate) for case in CASES for rate in RATES}
    actual = [(c["id"], c["rate"]) for c in cases]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Incomplete or duplicated REW consumer fixture inventory")
    evidence["version"] = rew.request("/version")["message"]
    for rate in RATES:
        with rew.measurement(rate) as path:
            slots = rew.request(path + "/filters")
            if any(s["type"] != "None" for s in slots):
                raise ValueError("The fresh REW measurement already contains filters")
            for case in (c for c in cases if c["rate"] == rate):
                rows, channel = parse_sheet(case)
                reference = native_impulse(channel["sections"], LENGTH)
                readback, observed = rew.filter_impulse(path, rate, slots, rows)
                result = {"id": case["id"], "rate": rate, "preamp_db": channel["preamp_gain_db"],
                          "readback": readback, **comparison(reference, observed)}
                evidence["cases"].append(result)
                if result["max_abs_sample_error"] > result["limit"]:
                    raise ValueError(f"REW filter impulse mismatch: {result}")
                if rate == 48000 and case["id"] in {"low-shelf", "high-shelf"}:
                    for name, q in (("three-decimal-q", 0.707), ("reopened-adjustable-q", 0.71),
                                    ("wrong-stored-q", channel["sections"][0]["q"])):
                        adjustable = {**rows[0], "type": rows[0]["type"] + " Q", "q": q}
                        _, changed = rew.filter_impulse(path, rate, slots, [adjustable])
                        points = shelf_landmarks(reference, changed, rows[0]["frequency"], rate)
                        difference = max(abs(point["error_db"]) for point in points)
                        evidence["controls"].append({"id": case["id"], "control": name, "points": points})
                        # Measure adjustable-shelf rounding separately from the fixed shelf.
                        if ((name == "three-decimal-q" and difference > 0.001) or
                                (name == "wrong-stored-q" and difference < 1)):
                            raise ValueError(f"Unexpected {name} response on {case['id']}: {points}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--url", required=True, help="Loopback URL of a dedicated, empty REW instance")
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    evidence = {"cases": [], "controls": []}
    try:
        run(json.loads(args.fixtures.read_text()), Rew(args.url), evidence)
    except Exception as exc:
        evidence["error"] = str(exc)
        raise
    finally:
        args.evidence.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(f"{evidence['version']}: {len(evidence['cases'])} filter impulses and "
          f"{len(evidence['controls'])} shelf controls passed. Evidence: {args.evidence}")


if __name__ == "__main__":
    main()
