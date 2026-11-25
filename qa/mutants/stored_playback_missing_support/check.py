#!/usr/bin/env python3
"""Replay conversion's former bare-JSON behavior on an incomplete managed preset."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from escaped_defect_mutation import run_source_replacement

if __name__ == "__main__":
    run_source_replacement(json.loads(Path(__file__).with_name("manifest.json").read_text()))
