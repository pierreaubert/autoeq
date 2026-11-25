#!/usr/bin/env python3
"""Fetch selected official MeshRIR ZIP members by HTTP range, verifying ZIP CRC."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import urllib.request
import zlib

URL = "https://zenodo.org/api/records/10852693/files/S32-M441_npy.zip/content"
SIZE = 3531528616


def fetch(start, end):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as response:
        data = response.read()
        if response.status != 206 or len(data) != end - start + 1:
            raise ValueError("archive server did not honor the requested byte range")
        return data


def directory():
    tail = fetch(SIZE - 65536, SIZE - 1)
    entries = {}
    cursor = 0
    while (cursor := tail.find(b"PK\x01\x02", cursor)) >= 0:
        h = struct.unpack_from("<4s6H3I5H2I", tail, cursor)
        name_len, extra_len, comment_len = h[10:13]
        name = tail[cursor + 46:cursor + 46 + name_len].decode()
        entries[name] = {"compression": h[4], "crc32": h[7], "size": h[8], "offset": h[-1]}
        cursor += 46 + name_len + extra_len + comment_len
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", default="", help="comma-separated microphone indices")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    entries = directory()
    names = ["pos_mic.npy", "pos_src.npy", "data.json"]
    names += [f"ir_{int(index)}.npy" for index in args.indices.split(",") if index]
    manifest = {}
    for name in names:
        entry = entries["S32-M441_npy/" + name]
        first = fetch(entry["offset"], entry["offset"] + 1023)
        h = struct.unpack_from("<4s5H3I2H", first)
        if h[0] != b"PK\x03\x04":
            raise ValueError(f"invalid local ZIP header: {name}")
        start = entry["offset"] + 30 + h[-2] + h[-1]
        compressed = fetch(start, start + entry["size"] - 1)
        if entry["compression"] != 8:
            raise ValueError(f"unexpected ZIP compression for {name}")
        content = zlib.decompress(compressed, -15)
        if zlib.crc32(content) != entry["crc32"]:
            raise ValueError(f"ZIP CRC mismatch: {name}")
        (args.output / name).write_bytes(content)
        manifest[name] = {"sha256": hashlib.sha256(content).hexdigest(), **entry}
        print(name, len(content), flush=True)
    (args.output / "fetch-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
