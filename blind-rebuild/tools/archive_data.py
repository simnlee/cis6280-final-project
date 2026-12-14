"""Preserve the exact inputs compactly, with no course source, labels or test data."""

from pathlib import Path
import hashlib
import json
import zipfile
import os

root = Path(__file__).resolve().parents[1]
index = json.loads((root / "records/development.json").read_text())
assert len(index) == 200
out = root / "demonstrations.zip"
temp = out.with_suffix(".partial")
assert not out.exists()
with zipfile.ZipFile(
    temp, "x", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
) as z:
    for i, row in enumerate(index):
        assert row["id"] == i
        name = f"demonstrations/demo_{i:03}.npz"
        z.write(root / "room" / name, name)
        if (i + 1) % 50 == 0:
            print(i + 1, "of 200 archived", flush=True)
with zipfile.ZipFile(temp) as z:
    assert len(z.namelist()) == len(index)
    for i, row in enumerate(index):
        h = hashlib.sha256()
        with z.open(f"demonstrations/demo_{i:03}.npz") as f:
            while block := f.read(1024**2):
                h.update(block)
        assert h.hexdigest() == row["sha256"]
os.replace(temp, out)
print(
    "200 compressed inputs verified against original hashes.",
    out.stat().st_size,
    "bytes",
)
