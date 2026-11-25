#!/usr/bin/env python3
"""Restore stored Q on CamillaDSP shelves and compare with the native response."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from escaped_defect_mutation import run_source_replacement

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcm", action="store_true", help="exercise both builds through CamillaDSP")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    run_source_replacement(manifest, camilladsp=args.pcm)
