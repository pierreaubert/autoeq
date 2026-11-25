#!/usr/bin/env python3
"""Restore two-decimal channel trims and check the exported gain."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from escaped_defect_mutation import run_source_replacement

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcm", action="store_true", help="play both builds through CamillaDSP")
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    run_source_replacement(manifest, camilladsp=parser.parse_args().pcm)
