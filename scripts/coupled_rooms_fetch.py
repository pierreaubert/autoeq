#!/usr/bin/env python3
"""Read selected public SOFA data with bounded HTTP byte ranges."""
import argparse
import io
import json
import time
import hashlib
import numpy as np
import urllib.request
from pathlib import Path

import h5py

URL = "https://zenodo.org/records/7848561/files/officeToKitchen_srcOffice_LOS.sofa?download=1"
SIZE = 1139872494
BLOCK = 4 * 1024 * 1024
MAX_BYTES = 384 * 1024 * 1024


class RangeFile(io.RawIOBase):
    def __init__(self):
        self.pos = 0
        self.cache = {}
        self.requests = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else SIZE + offset
        return self.pos

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def read(self, size=-1):
        if size < 0:
            size = SIZE - self.pos
        end = min(SIZE, self.pos + size)
        result = bytearray()
        while self.pos < end:
            block = self.pos // BLOCK
            if block not in self.cache:
                if sum(len(chunk) for chunk in self.cache.values()) + BLOCK > MAX_BYTES:
                    raise ValueError("bounded download limit reached")
                start, stop = block * BLOCK, min(SIZE, (block + 1) * BLOCK) - 1
                request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{stop}"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop}/{SIZE}":
                        raise ValueError("server did not honor the exact requested byte range")
                    content = response.read()
                if len(content) != stop - start + 1:
                    raise ValueError("short range response")
                self.cache[block] = content
                self.requests += 1
                time.sleep(0.5)
            offset = self.pos % BLOCK
            piece = self.cache[block][offset:offset + end - self.pos]
            result.extend(piece)
            self.pos += len(piece)
        return bytes(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    remote = RangeFile()
    with h5py.File(remote, "r") as f:
        meta = {"datasets": {name: {"shape": list(value.shape), "dtype": str(value.dtype), "chunks": value.chunks}
                              for name, value in f.items() if isinstance(value, h5py.Dataset)},
                "attributes": {name: str(value) for name, value in f.attrs.items()},
                "source_position": f["SourcePosition"][...].tolist() if "SourcePosition" in f else None,
                "receiver_position": f["ReceiverPosition"][...].tolist() if "ReceiverPosition" in f else None,
                "listener_position": f["ListenerPosition"][...].tolist() if "ListenerPosition" in f else None}
        if args.extract:
            position = np.asarray(meta["listener_position"])
            expected = np.column_stack((np.arange(101) * .05, np.zeros(101), np.full(101, 1.55)))
            if position.shape != (101, 3) or not np.allclose(position, expected, atol=1e-6):
                raise ValueError("geometry differs from preregistered line")
            fixed = [0, 5, 12, 16, 20, 24, 27, 34, 39]
            blind = list(range(8, 12)) + list(range(28, 32))
            pool = [i for i in range(40) if i not in blind]
            adaptive = [0, 39]
            while len(adaptive) < 9:
                adaptive.append(max((i for i in pool if i not in adaptive),
                                    key=lambda i: (min(abs(i - j) for j in adaptive), -i)))
            local = sorted(set(fixed + adaptive + blind))
            indices = np.array(local + [i + 61 for i in local])
            response = np.asarray(f["Data.IR"][indices, 0, :])
            fs = float(f["Data.SamplingRate"][0])
            np.savez_compressed(args.extract, positions=position[indices], indices=indices,
                                response=response, sample_rate_hz=fs)
            meta["selection"] = {"fixed": fixed, "adaptive": adaptive, "blind": blind,
                                 "global_indices": indices.tolist(), "channel": 0,
                                 "output_sha256": hashlib.sha256(args.extract.read_bytes()).hexdigest()}
    meta["range_sha256"] = {str(block): hashlib.sha256(content).hexdigest()
                            for block, content in sorted(remote.cache.items())}
    meta["range_block_size"] = BLOCK
    meta["range_requests"] = remote.requests
    meta["transferred_bytes"] = sum(len(block) for block in remote.cache.values())
    args.metadata.write_text(json.dumps(meta, indent=2))
    print(json.dumps({"datasets": meta["datasets"], "range_requests": meta["range_requests"], "transferred_bytes": meta["transferred_bytes"]}))


if __name__ == "__main__":
    main()
