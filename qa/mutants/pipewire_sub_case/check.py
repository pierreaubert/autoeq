#!/usr/bin/env python3
"""Restore case-sensitive PipeWire position resolution in an isolated copy."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from escaped_defect_mutation import run_source_replacement

if __name__ == "__main__":
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    run_source_replacement(manifest)
