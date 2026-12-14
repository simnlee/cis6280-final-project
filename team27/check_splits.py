"""Offline review only. Audit scene separation and optionally refit the camera."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from calibrate import fit
from run_validation import SEEDS, TEAM, configuration, read_completed

from assignment.training.data.signals import scene_split


def read(p):
    return json.loads(p.read_text())


def check_splits(csv_path):
    outputs = TEAM / "outputs"
    reports = read_completed(outputs / "validation")
    assert set(reports) == set(SEEDS)
    ids, runs = [], []
    for seed in SEEDS:
        rows = read(reports[seed])["episodes"]
        scenes = {row["scene_seed"] for row in rows}
        assert len(rows) == len(scenes) == 300
        assert all(scene_split(s) == "val" for s in scenes)
        ids.append(scenes)
        runs.append(rows)
    val = ids[0]
    assert all(s == val for s in ids)
    print(f"Validation: {len(val)} distinct layouts x sample seeds {SEEDS} = 900 runs")

    if csv_path:
        fields = ("max_placed", "final_count", "success")
        with csv_path.open("x", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(
                ["scene_seed"] + [f"{k}_seed{s}" for s in SEEDS for k in fields]
            )
            for triple in zip(*runs, strict=True):
                assert len({r["scene_seed"] for r in triple}) == 1
                writer.writerow(
                    [triple[0]["scene_seed"]] + [r[k] for r in triple for k in fields]
                )

    bounds = read(outputs / "camera.json")["split"]
    candidates = range(bounds["start"], bounds["end"] + 1)
    train = [s for s in candidates if scene_split(s) == "train"]
    fitting, check = train[:1024], train[1024:]
    assert len(fitting) == 1024 and len(check) == 256
    assert fitting[-1] == bounds["train_end"] and check[0] == bounds["test_start"]
    groups = {"camera fit": fitting, "camera check": check}
    records = read(outputs / "train_records.json")
    assert sum(len(v["rows"]) for v in records.values()) == 1356
    for name, group in records.items():
        groups[name] = {row["scene"] for row in group["rows"]}
    seen = set()
    for name, scenes in groups.items():
        assert all(scene_split(s) == "train" for s in scenes)
        assert seen.isdisjoint(scenes) and val.isdisjoint(scenes)
        seen.update(scenes)
        print(
            f"{name}: {len(scenes)} train IDs, {min(scenes)}..{max(scenes)}, 0 overlap with validation"
        )
    assert len(seen) == 1024 + 256 + 212 and len(groups["ablate"]) == 64
    return fitting, check


def verify_cache(cache, fitting, check):
    expected = {f"{s}.npz" for s in fitting + check}
    actual = {p.name for p in cache.glob("*.npz") if p.stem.isdigit()}
    if expected != actual:
        raise ValueError(
            f"Expected exactly the 1,280 B1 files. Missing {len(expected - actual)}, extra {len(actual - expected)}."
        )
    x, y, limits = [], [], []
    for s in fitting:
        with np.load(cache / f"{s}.npz", allow_pickle=False) as d:
            x.append(d["x"])
            y.append(d["y"])
            limits.append(d["limits"])
    coef, bias = fit(np.stack(x), np.stack(y), views=2, alpha=1.0)
    path, _ = configuration()
    with np.load(path, allow_pickle=False) as frozen:
        for key, value in (("coef", coef), ("bias", bias), ("limits", limits[0])):
            np.testing.assert_allclose(value, frozen[key], rtol=1e-8, atol=1e-9)
            print(
                f"{key} max absolute difference: {np.max(np.abs(value - frozen[key])):.3g}"
            )
        np.testing.assert_allclose(
            np.stack(limits), np.broadcast_to(frozen["limits"], np.shape(limits))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Optional isolated B1 feature cache")
    parser.add_argument(
        "--csv", type=Path, help="Write a new CSV with one row per validation layout"
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so all assertions execute.")
    fitting, check = check_splits(args.csv)
    if args.cache:
        verify_cache(args.cache, fitting, check)
