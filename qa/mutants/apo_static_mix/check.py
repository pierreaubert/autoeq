#!/usr/bin/env python3
"""Restore the whitespace that made APO discard a second physical sub feed."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from escaped_defect_mutation import run

if __name__ == "__main__":
    run(Path(__file__).with_name("manifest.json"))
