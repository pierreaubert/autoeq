#!/usr/bin/env python3
"""Generate the preregistered magnitude-only MeshRIR S32 source-2 CSVs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SOURCE = 2
INDICES = (20, 108, 12, 394, 258)
DIGESTS = {
    "ir_20.npy": "37a7ba4db2582f1be8d64337a1eb68035927538d9447e4198aec08de3910b306",
    "ir_108.npy": "249473efcf9dd5470c3b1a6bb72e6985b53755cb890c94594a1540f8cf62a018",
    "ir_12.npy": "88dd8d5c9b7a1f5a6c5fea1681d38a35d08836baaba786598712bbe46f24643c",
    "ir_394.npy": "16aa6737738ec419edb3fdcf2bd8b2805354a05848e5f13ca49aa32f03bb31d3",
    "ir_258.npy": "0a84dc7ab55dbbc42e50675ac26fa8d4142d63fd50a4d709abd0c5ba5aa2e2b5",
    "pos_mic.npy": "ac01cfb59d4595ff9d65451b2f732e6147d29a2667b09a8ffb8933a1010754bc",
    "pos_src.npy": "ccdd967027eae1057374b9ab66dfc5ef12880db0eee9f92634c758faae245c49",
    "data.json": "95a0de51232b20b064f082ccf4df7ab40954a412364c3aa0633fcbd90c7220fc",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for name, sha in DIGESTS.items():
        if digest(args.source / name) != sha:
            raise ValueError(f"unexpected archive member hash: {name}")
    metadata = json.loads((args.source / "data.json").read_text())
    if metadata["samplerate"] != 48000:
        raise ValueError("unexpected sample rate")
    microphones = np.load(args.source / "pos_mic.npy")
    sources = np.load(args.source / "pos_src.npy")
    freq = np.fft.rfftfreq(32768, 1 / 48000)
    band = (freq >= 250) & (freq <= 1000)
    args.output.mkdir(parents=True, exist_ok=True)
    files = {}
    for index in INDICES:
        signal = np.load(args.source / f"ir_{index}.npy", mmap_mode="r")
        if signal.shape != (32, 32768):
            raise ValueError(f"unexpected impulse shape at {index}")
        spectrum = np.fft.rfft(signal[SOURCE])
        magnitude = 20 * np.log10(np.maximum(np.abs(spectrum[band]), 1e-15))
        path = args.output / f"mic_{index}.csv"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            f.write("frequency_hz,spl_db\n")
            for hz, db in zip(freq[band], magnitude):
                f.write(f"{hz:.9f},{db:.12f}\n")
        files[str(index)] = {"coordinate_m": microphones[index].tolist(), "csv_sha256": digest(path),
                             "source_member_sha256": DIGESTS[f"ir_{index}.npy"]}
    result = {"dataset": "MeshRIR S32-M441 version 1.2", "source_doi": "https://doi.org/10.5281/zenodo.10852693",
              "license": "CC BY 4.0", "source_index": SOURCE, "source_coordinate_m": sources[SOURCE].tolist(),
              "sample_rate_hz": 48000, "fft_samples": 32768, "band_hz": [250, 1000],
              "transform": "20*log10(max(abs(rfft(ir)), 1e-15)); common reference 1; no per-position normalization or phase",
              "training_microphones": [20, 108, 12], "held_out_microphones": [394, 258],
              "source_member_sha256": DIGESTS, "derivatives": files}
    (args.output / "derivatives.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
