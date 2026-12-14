"""Verify the submitted evidence from a clean checkout. Never run a simulation."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from assignment.training.data.signals import scene_split
from run_validation import TEAM, agent_signature, read_completed
from analyze import aggregate, staff
from controller import VisualScript

OUT = TEAM / "outputs"
A = TEAM / "experiment_a"


def read(path):
    return json.loads((TEAM / path).read_text())


def check_validation():
    assert agent_signature() == read("outputs/validation-signature.json")
    for rel, row in read("outputs/evaluator_filenames.json").items():
        assert hashlib.sha256((TEAM / rel).read_bytes()).hexdigest() == row["sha256"]
    ours = read_completed(OUT / "validation")
    assert set(ours) == {0, 2, 3}
    checkpoints = staff() | {"script": ours}
    report = read("outputs/validation_summary.json")
    keys, scores = {}, {}
    for name, paths in checkpoints.items():
        keys[name], scores[name], stats = aggregate(paths)
        assert np.array_equal(keys[name], keys["single"])
        for k, v in stats.items():
            assert report[name][k] == v, (name, k)
        assert report[name]["sha256"] == {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()
        }
    for name in ("planner", "single"):
        delta = scores["script"] - scores[name]
        x = report["versus_" + name]
        assert abs(x["peak_diff"] - delta.mean()) < 1e-10
        assert [x[k] for k in ("wins", "ties", "losses")] == [
            sum(delta > 0),
            sum(delta == 0),
            sum(delta < 0),
        ]
        idx = np.random.default_rng(27).integers(0, 300, size=(10000, 300))
        np.testing.assert_allclose(
            x["paired_ci"], np.percentile(delta[idx].mean(1), [2.5, 97.5])
        )
    for out, source in [
        ("matched", "timing/mps-script"),
        ("validation_bound", "outputs/validation"),
    ]:
        cmd = [
            sys.executable,
            str(TEAM / "timing/ratio.py"),
            str(TEAM / "timing/mps-planner"),
            str(TEAM / source),
        ]
        assert json.loads(subprocess.check_output(cmd)) == read(
            "timing/" + out + ".json"
        )
    zero = read(ours[0])["episodes"]
    for name in (101945, 102626):
        rerun = read(f"demo/replays/replay-{name}.json")["episodes"][0]
        (original,) = [r for r in zero if r["scene_seed"] == name]
        assert all(
            rerun[k] == v
            for k, v in original.items()
            if k not in ("seconds", "agent_s")
        )
    print(
        "Verified all 2,700 evaluation records, timing bounds and both diagnostic video runs."
    )


def check_training():
    train = read("outputs/train_records.json")
    metrics = read("outputs/train_summary.json")
    seen = set()
    for group, entry in train.items():
        scenes = {r["scene"] for r in entry["rows"]}
        assert not seen.intersection(scenes)
        assert all(scene_split(s) == "train" for s in scenes)
        seen.update(scenes)
        for label in entry["options"]:
            rows = [r for r in entry["rows"] if r["name"] == label]
            stat = metrics[group][label]
            assert len(rows) == stat["n"] == len(scenes)
            assert {r["scene"] for r in rows} == scenes
            assert sum(r["success"] for r in rows) == stat["held"]
            assert sum(r["peak"] == 4 for r in rows) == stat["reached"]
            for k, field in [("peak", "peak"), ("end", "last")]:
                assert abs(sum(r[field] for r in rows) / len(scenes) - stat[k]) < 1e-12
    assert train["ablate"]["options"]["full"] == read("final.json")
    assert len(seen) == 212
    sag = read("outputs/sag.json")
    assert len(sag["episodes"]) == 32 and all(
        scene_split(r["scene"]) == "train" for r in sag["episodes"]
    )
    assert sum(r["clean"] for r in sag["sizes"].values()) == 112
    grasp = read("outputs/grasp.json")
    assert all(scene_split(r["scene"]) == "train" for r in grasp)
    for n, m in [("default", 11.445), ("firm", 14.785), ("small", 2.735)]:
        group = [r for r in grasp if r["name"] == n]
        assert len(group) == 32 and sum(r["after"] for r in group) == 32
        assert abs(np.median([r["radius"] for r in group]) - m) < 1e-6
    demo = read("demo/record.json")
    assert (
        demo["settings"] == read("final.json")
        and demo["frames"]["05-complete"]["tower"] == 4
    )
    sample = read("demo/failure.json")
    assert (
        sample["before"]["initial_rgb_sha256"] == sample["after"]["initial_rgb_sha256"]
    )
    assert [
        sample[k]["frame"]["target_distance_xy_mm"] for k in ("before", "after")
    ] == [147.26, 3.38]
    print(
        "Verified",
        sum(len(v["rows"]) for v in train.values()),
        "training rollouts and supporting examples.",
    )


def check_rankings():
    subprocess.run([sys.executable, str(A / "confirm/check.py")], check=True)
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "early.json"
        subprocess.run(
            [sys.executable, str(A / "early.py"), "score", "--results", str(output)],
            check=True,
            stdout=subprocess.PIPE,
        )
        assert read(output) == read("experiment_a/early_summary.json")
    with np.load(A / "early.npz", allow_pickle=False) as x:
        labels = x["labels"].tolist()
        frames, acts = x["frames"], x["actions"]
        assert acts.shape == (64, 3, 16, 125)
        assert not set(x["scenes"].tolist()).intersection(
            r["train_scene"] for r in read("experiment_a/confirm/pairs.json")
        )
    for j, label in enumerate(labels):
        kw = read("ablate.json")[label].copy()
        policy = VisualScript(
            "assets/sharpa-size-grasps.json", TEAM / kw.pop("calibration"), **kw
        )
        for f, a in zip(frames[:, 0], acts[:, j], strict=True):
            np.testing.assert_allclose(
                policy.plan(f)[:16].reshape(16, 125), a, atol=1e-6
            )
    print(
        "Reproduced 192 initial script prefixes from RGB and verified ranking outcomes."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    check_validation()
    check_training()
    check_rankings()
