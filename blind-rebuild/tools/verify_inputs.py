"""Check the archived demonstration set and the files frozen before blind scoring."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(2**20):
            h.update(block)
    return h.hexdigest()


def check(test_archive):
    split = ROOT / "records/split.json"
    manifest = json.loads(split.read_text())
    dev = manifest["dev"]
    reserved = manifest["reserved"]
    assert len(set(dev)) == 200 and len(set(reserved)) == 100
    assert set(dev).isdisjoint(reserved)
    assert (
        sha(split) == "a026d5298f790d53ce73fe116ec0148235ec00711119ad8204a22273d8a6c054"
    )
    data = ROOT / "records/development.json"
    d = json.loads(data.read_text())
    assert [r["scene"] for r in d] == dev
    assert [r["id"] for r in d] == list(range(200))
    print("Disjoint partitions and 200 demonstration receipts verified.")
    if test_archive:
        with zipfile.ZipFile(ROOT / "demonstrations.zip") as z:
            assert len(z.namelist()) == len(d)
            for i, row in enumerate(d):
                h = hashlib.sha256()
                with z.open(f"demonstrations/demo_{i:03}.npz") as f:
                    while block := f.read(2**20):
                        h.update(block)
                assert h.hexdigest() == row["sha256"]
        print("All 200 demonstration hashes verified.")
    for p in sorted((ROOT / "development").glob("*/test.json")):
        report = json.loads(p.read_text())
        assert report["demonstrations"] == [r["demo"] for r in report["outcomes"]]
        assert set(report["demonstrations"]).issubset(range(200))
        for f, s in report["files"].items():
            assert s == sha(p.parent / f)
        print("Development batch verified", p.parent.name, len(report["outcomes"]))
    f = ROOT / "records/freeze.json"
    if f.is_file():
        freeze = json.loads(f.read_text())
        assert freeze["split_sha256"] == sha(split)
        assert freeze["demonstrations_sha256"] == sha(data)
        assert freeze["adapter_sha256"] == sha(ROOT / "tools/score.py")
        for name, value in freeze["files"].items():
            assert sha(ROOT / "frozen" / name) == value
        print("Runtime and evaluator adapter match pre-run hashes.")
        if (ROOT / "results/summary.json").is_file():
            launch = json.loads((ROOT / "results/launch.json").read_text())
            assert launch["freeze"] == freeze and launch["utc"] > freeze["utc"]
            summary = json.loads((ROOT / "results/summary.json").read_text())
            seeds = []
            for name, value in summary["sha256"].items():
                source = ROOT / "results" / name
                assert sha(source) == value
                r = json.loads(source.read_text())
                assert [e["scene_seed"] for e in r["episodes"]] == reserved
                seeds.append(r["sample_seed"])
            assert sorted(seeds) == [0, 2, 3]
            print("All three reports match the reserved scene IDs and pre-run freeze.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O for assertions.")
    check(a.archive)
