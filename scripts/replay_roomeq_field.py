#!/usr/bin/env python3
"""Reproduce a saved RoomEQ field decision from its original mono WAVs and commissioning session."""

import argparse
import json
from pathlib import Path

from roomeq_pilot_inventory import measured_outcome
from src.field_report import _bound_payload, _read
from src.field_wav_replay import review_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="registered field report")
    parser.add_argument("--session", type=Path, required=True, help="commissioning session in the same directory")
    parser.add_argument("--reviewer-id", help="second operator's pseudonym for a pilot review")
    args = parser.parse_args()
    try:
        _, report = _read(args.report)
        data = _bound_payload(report)
        if data is None:
            raise ValueError("field report binding or version differs")
        held = [s["seat_id"] for s in data["protocol"]["seats"] if s["held_out"]]
        row, _ = measured_outcome(args.report, data["rig_id"], data["provenance"].get("endpoint"),
                                  data["source_id"], held, args.session)
        if not row.get("evidence"):
            raise ValueError(f"{row['outcome']}: {row['reason']}")
        receipt = review_receipt(row, args.reviewer_id)
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
