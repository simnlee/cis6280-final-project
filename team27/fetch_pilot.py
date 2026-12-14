"""Fetch a small prefix of the public CIS 6280 data, including train metadata only.
Run from a fresh cache folder. No model execution. No Google credentials required.
"""

import concurrent.futures as cf
import hashlib
import json
import subprocess
from pathlib import Path

N = 240
ds = "https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2/resolve/main/"
raw = ds + "bc-noise-4cube-20k/"


def get(url, out, limit=None, offset=0):
    path = Path(out)
    if path.exists() and (limit is None or path.stat().st_size == limit):
        return path
    cmd = ["curl", "-fsSL", "--max-time", "180", "--retry", "4", "--retry-all-errors"]
    if limit is not None:
        cmd += [
            "--range",
            f"{offset}-{offset + limit - 1}",
            "--max-filesize",
            str(limit),
        ]
    tmp = path.with_suffix(path.suffix + ".tmp")
    subprocess.run(cmd + [url, "-o", str(tmp)], check=True)
    if limit is not None and tmp.stat().st_size != limit:
        raise ValueError(f"Range mismatch at {offset} for {url}")
    tmp.replace(path)
    return path


def block(n):
    return ((n + 511) // 512) * 512


def metadata_jobs():
    # Each tar entry in this release has a 1,024-byte PAX prefix and 512-byte header.
    # The manifest also holds the record written as indented JSON plus a newline.
    # Validate metadata by its official SHA-256 to detect any layout changes.
    buf = get(raw + "manifest.json", "m.part", 2_000_001).read_text()
    buf = buf.split('"episodes": [', 1)[1].strip()
    off = 0
    for e in idx["episodes"][:N]:
        rec, end = json.JSONDecoder().raw_decode(buf)
        buf = buf[end:].lstrip(" \n,")
        assert rec["episode_id"] == e["episode_id"]
        if rec["split"] == "train":
            yield rec, off + 3072
        sizes = list(rec["bytes"].values()) + [
            len((json.dumps(rec, indent=2) + "\n").encode())
        ]
        off += 1536 * (1 + len(sizes)) + sum(map(block, sizes))


def read_meta(job):
    rec, offset = job
    path = get(
        raw + "episodes-00000-of-00040.tar",
        "meta/" + str(rec["scene_seed"]) + ".json",
        rec["bytes"]["metadata"],
        offset,
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha256"]["metadata"]:
        raise ValueError(f"Bad metadata digest for {path}")
    d = json.loads(path.read_text())
    assert d["episode_id"] == rec["episode_id"] and d["split"] == "train"
    return d["scene_seed"]


if __name__ == "__main__":
    idx = json.loads(
        get(ds + "derived/jepa-cache-4cube-20k/index.json", "index.json").read_text()
    )
    Path("meta").mkdir(exist_ok=True)
    jobs = list(metadata_jobs())
    print("Training trajectories", len(jobs), flush=True)
    with cf.ThreadPoolExecutor(max_workers=5) as pool:
        for i, item in enumerate(pool.map(read_meta, jobs)):
            if i % 25 == 0:
                print(i + 1, item, flush=True)
    assert len(jobs) == 193
    print("All selected metadata checked.")
