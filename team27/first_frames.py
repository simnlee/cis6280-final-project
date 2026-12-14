"""Grab just the first two RGB views per training record using compressed NPZ prefixes."""

import io
import json
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import fetch_pilot as f


def first(job):
    rec, start = job
    fn = Path("rgb", str(rec["scene_seed"]) + ".npy")
    if fn.exists():
        return
    offset = start + f.block(rec["bytes"]["metadata"]) + 1536
    prefix = f.get(
        f.raw + "episodes-00000-of-00040.tar",
        fn.with_suffix(".part"),
        48 * 1024,
        offset,
    )
    b = prefix.read_bytes()
    assert b[:4] == b"PK\x03\x04" and b[30:37] == b"rgb.npy"
    x, y = struct.unpack_from("<HH", b, 26)
    stream = io.BytesIO(zlib.decompressobj(-15).decompress(b[30 + x + y :], 128 * 1024))
    assert np.lib.format.read_magic(stream) == (1, 0)
    shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
    assert not order and dtype == np.uint8 and tuple(shape[1:]) == (2, 128, 128, 3)
    frame = np.frombuffer(stream.read(2 * 128 * 128 * 3), dtype=dtype).reshape(
        shape[1:]
    )
    np.save(fn, frame)
    prefix.unlink()


if __name__ == "__main__":
    f.idx = json.loads(Path("index.json").read_text())
    Path("rgb").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(first, list(f.metadata_jobs()))):
            if i % 50 == 0:
                print(i + 1, flush=True)
