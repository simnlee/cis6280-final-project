"""Evaluate results only after completion. Bootstrap the scene, not the sampler seed."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from seal import RECORD, ROOT, digest, verify

KEYS = ("max_placed", "final_count", "success")


def data(path, manifest, reference=False):
    seeds = manifest["sample_seeds"]
    ids = manifest["reserved"]
    reports = {}
    hashes = {}
    for file in sorted(path.glob("*.json")):
        if file.name in ["launch.json", "summary.json"]:
            continue
        row = json.loads(file.read_text())
        assert row["code"] == manifest["course"] and row["split"] == manifest["split"]
        assert row["task"] == dict(
            target_count=4, horizon=1795, terminate_on_ground=False
        )
        s = row["sample_seed"]
        assert s in seeds and s not in reports
        episodes = row["episodes"]
        keys = [r["scene_seed"] for r in episodes]
        assert keys == (manifest["dev"] + ids if reference else ids)
        assert all(
            0 <= r["max_placed"] <= 4 and 0 < r["steps"] <= 1795 and r["agent_s"] >= 0
            for r in episodes
        )
        assert row["summary"]["episodes"] == len(episodes)
        assert (
            sum(r["max_placed"] for r in episodes) / len(episodes)
            == row["summary"]["mean_max_placed"]
        )
        assert (
            sum(r["success"] for r in episodes) / len(episodes)
            == row["summary"]["success"]
        )
        reports[s] = row
        hashes[file.name] = digest(file)
    assert set(reports) == set(seeds)
    groups = [
        [r for r in reports[s]["episodes"] if r["scene_seed"] in ids] for s in seeds
    ]
    stats = {
        k: np.array([[r[k] for r in g] for g in groups])
        for k in KEYS + ("steps", "agent_s")
    }
    per_seed = []
    for i, s in enumerate(seeds):
        info = dict(
            sample_seed=s,
            n=len(groups[i]),
            peak=stats["max_placed"][i].mean(),
            end=stats["final_count"][i].mean(),
            holds=int(np.sum(stats["success"][i])),
        )
        if not reference:
            info["wall_s"] = reports[s]["wall_s"]
        per_seed.append(info)
    return stats, per_seed, hashes


def interval(x):
    assert x.shape == (100,)
    rng = np.random.default_rng(20261214)
    b = rng.choice(x, (10000, len(x)), replace=True)
    return np.quantile(b.mean(1), [0.025, 0.975]).tolist()


def summary(values):
    peak = values["max_placed"]
    return dict(
        episodes=int(peak.size),
        unique_layouts=int(peak.shape[1]),
        mean_boxes=float(peak.mean()),
        mean_boxes_ci95=interval(peak.mean(0)),
        mean_final=float(values["final_count"].mean()),
        held=int(np.sum(values["success"])),
        hold_rate=float(np.mean(values["success"])),
        hold_rate_ci95=interval(values["success"].mean(0)),
        reached_four=int((peak == 4).sum()),
        lower_final_than_peak=int((values["final_count"] < peak).sum()),
        peak_counts={k: int((peak == k).sum()) for k in range(5)},
        final_counts={k: int((values["final_count"] == k).sum()) for k in range(5)},
        outcomes_identical_across_seeds=all(
            np.all(values[k] == values[k][0]) for k in KEYS
        ),
        mean_rounded_agent_s=float(values["agent_s"].mean()),
    )


def analyze(path, original):
    m = verify()
    assert json.loads((path / "launch.json").read_text())["freeze"] == json.loads(
        (RECORD / "freeze.json").read_text()
    )
    v, seeds, hashes = data(path, m)
    result = dict(
        rebuilt=summary(v),
        seeds=seeds,
        sha256=hashes,
        bootstrap_unit="layout",
        bootstrap_seed=20261214,
    )
    if original:
        other, _, ref_hashes = data(original, m, True)
        result["original_on_same_layouts"] = summary(other)
        result["original_hashes"] = ref_hashes
        delta = (v["max_placed"] - other["max_placed"]).mean(0)
        result["paired_new_minus_original"] = dict(
            mean=float(delta.mean()),
            ci95=interval(delta),
            wins=int((delta > 0).sum()),
            ties=int((delta == 0).sum()),
            losses=int((delta < 0).sum()),
        )
    with (path / "scenes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["scene_seed"]
            + [f"{key}_s{s}" for s in m["sample_seeds"] for key in KEYS]
            + (["original_mean_peak"] if original else [])
        )
        for i, scene in enumerate(m["reserved"]):
            row = [scene] + [v[k][j, i] for j in range(3) for k in KEYS]
            if original:
                row.append(other["max_placed"][:, i].mean())
            w.writerow(row)
    output = json.dumps(result, indent=2) + "\n"
    (path / "summary.json").write_text(output)
    print(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--original", type=Path)
    args = p.parse_args()
    analyze(args.results, args.original)
