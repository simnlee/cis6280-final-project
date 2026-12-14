"""Check the split and freeze an independent builder output before simulation."""

import argparse
import datetime as dt
import json
import shutil
import subprocess

from record import RECORD, ROOT, STORE, digest, split


def now():
    return dt.datetime.now(dt.UTC).isoformat()


def dump(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def files(root):
    return {
        str(p.relative_to(root)): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def course_check(m):
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        == m["course"]
    )
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--quiet"], check=True)


def check_demos():
    m = json.loads((RECORD / "split.json").read_text())
    assert m == split(m["split"])
    course_check(m)
    items = []
    assert len(list(STORE.glob("*.npz"))) == 200
    for i, seed in enumerate(m["dev"]):
        p = STORE / f"demo_{i:03}.npz"
        row = json.loads((RECORD / f"demo_{i:03}.json").read_text())
        assert seed == row["scene"] and i == row["id"] and digest(p) == row["sha256"]
        import numpy as np

        with np.load(p, allow_pickle=False) as d:
            assert set(d.files) == {"rgb", "action", "robot", "low", "high", "scale"}
            n = row["steps"]
            assert d["action"].shape == (n, 25) and d["robot"].shape == (n, 75)
            assert d["rgb"].shape == ((n + 4) // 5, 128, 256, 3)
            assert np.max(np.abs(d["action"])) <= 1 + 1e-6
        items.append(row)
    assert not set(m["reserved"]).intersection(x["scene"] for x in items)
    print(
        "Verified 200 demonstration archives, 0 reserved scenes,",
        sum(x["success"] for x in items),
        "four-box demonstrations",
    )
    return items


def freeze(names):
    assert "policy.py" in names
    assert not (RECORD / "freeze.json").exists()
    m = json.loads((RECORD / "split.json").read_text())
    assert m == split(m["split"])
    course_check(m)
    w = (ROOT / "room/work").resolve()
    target = ROOT / "frozen"
    assert not target.exists()
    sources = []
    for name in names:
        p = w / name
        assert p.is_file() and p.resolve().is_relative_to(w) and p.name == name
        sources.append(p)
    target.mkdir()
    for p in sources:
        shutil.copyfile(p, target / p.name)
        (target / p.name).chmod(0o444)
    evidence = json.loads((RECORD / "development.json").read_text())
    assert [x["scene"] for x in evidence] == m["dev"]
    seal = dict(
        utc=now(),
        files=files(target),
        course=m["course"],
        split_sha256=digest(RECORD / "split.json"),
        demonstrations_sha256=digest(RECORD / "development.json"),
        adapter_sha256=digest(ROOT / "tools/score.py"),
    )
    dump(RECORD / "freeze.json", seal)
    print(json.dumps(seal, indent=2))


def verify():
    m = json.loads((RECORD / "split.json").read_text())
    assert m == split(m["split"])
    course_check(m)
    seal = json.loads((RECORD / "freeze.json").read_text())
    assert seal["files"] == files(ROOT / "frozen")
    assert seal["course"] == m["course"]
    assert seal["split_sha256"] == digest(RECORD / "split.json")
    assert seal["demonstrations_sha256"] == digest(RECORD / "development.json")
    assert seal["adapter_sha256"] == digest(ROOT / "tools/score.py")
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--collect-evidence", action="store_true")
    p.add_argument("--freeze", nargs="+")
    a = p.parse_args()
    if a.collect_evidence:
        dump(RECORD / "development.json", check_demos())
    elif a.freeze:
        freeze(a.freeze)
    else:
        verify()
        print("Freeze verified")
