"""Check all 900 episodes and compare to official published baselines by scene."""

import argparse
import json
import subprocess
from hashlib import sha256

import numpy as np

from run_validation import SEEDS, TASK, TEAM, agent_signature, read_completed

ROOT = TEAM / "outputs"
URL = "https://huggingface.co/YongYong/cis6280-stack-world-models-v2/resolve/main/eval/planning-val300/"


def staff():
    folder = ROOT / "published"
    folder.mkdir(exist_ok=True)
    sets = {}
    for kind, tag in [
        ("single", "one-sample"),
        ("planner", "goal-candidates16-tau0.25"),
    ]:
        paths = {}
        for seed in SEEDS:
            path = folder / f"{tag}.sample{seed}.json"
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                subprocess.run(
                    ["curl", "-fsSL", "--retry", "4", URL + path.name, "-o", str(tmp)],
                    check=True,
                )
                tmp.replace(path)
            paths[seed] = path
        sets[kind] = paths
    return sets


def aggregate(paths):
    all_rows = []
    for s in SEEDS:
        report = json.loads(paths[s].read_text())
        assert (
            report["sample_seed"] == s
            and report["split"] == "val"
            and report["task"] == TASK
        )
        rows = report["episodes"]
        assert len(rows) == 300 and len({r["scene_seed"] for r in rows}) == 300
        assert (
            abs(
                np.mean([r["max_placed"] for r in rows])
                - report["summary"]["mean_max_placed"]
            )
            < 1e-10
        )
        assert sum(r["success"] for r in rows) / 300 == report["summary"]["success"]
        assert report["code"] == "9540172640099ac764e3eeca52d09265dbb018fb"
        all_rows.append(rows)

    def field(k):
        return np.asarray([[r[k] for r in rows] for rows in all_rows])

    peak = field("max_placed")
    success = field("success")
    final = field("final_count")
    scores = peak.mean(0)
    idx = np.random.default_rng(27).integers(0, len(scores), size=(10000, len(scores)))
    ci = np.percentile(scores[idx].mean(1), [2.5, 97.5]).tolist()
    stat = dict(
        n=peak.size,
        peak=peak.mean(),
        scene_ci=ci,
        end=final.mean(),
        held=success.mean(),
        steps=field("steps").mean(),
        peak_by_seed=peak.mean(1).tolist(),
        peak_sum=int(peak.sum()),
        peak_histogram=np.bincount(peak.flatten(), minlength=5).tolist(),
        end_histogram=np.bincount(final.flatten(), minlength=5).tolist(),
        held_count=int(success.sum()),
        reached_not_held=int(((peak == 4) & ~success).sum()),
        fallen_by_end=int((final < peak).sum()),
        mean_rounded_agent_s=field("agent_s").mean(),
        seconds=sum(json.loads(paths[s].read_text())["wall_s"] for s in SEEDS),
        disagreements=int((np.ptp(peak, axis=0) > 0).sum()),
        different_end=int((np.ptp(final, axis=0) > 0).sum()),
        by_seed=[
            dict(
                seed=s,
                held=int(success[j].sum()),
                end=final[j].mean(),
                peak=peak[j].mean(),
                reached=int((peak[j] == 4).sum()),
                wall_s=json.loads(paths[s].read_text())["wall_s"],
            )
            for j, s in enumerate(SEEDS)
        ],
    )
    return field("scene_seed"), scores, stat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baselines-only", action="store_true")
    a = p.parse_args()
    groups = staff()
    if not a.baselines_only:
        groups["script"] = read_completed(ROOT / "validation")
        assert len(groups["script"]) == 3
        assert (
            json.loads((ROOT / "validation-signature.json").read_text())
            == agent_signature()
        )
    report = {}
    scores = {}
    reference = None
    for k, paths in groups.items():
        ids, scores[k], s = aggregate(paths)
        if reference is None:
            reference = ids
        assert np.array_equal(ids, reference)
        assert np.array_equal(ids, np.tile(ids[0], (3, 1)))
        report[k] = s
        s["sha256"] = {
            p.name: sha256(p.read_bytes()).hexdigest() for p in paths.values()
        }
        print(k, s["peak"], s["end"], s["held"], s["peak_histogram"], flush=True)
    if not a.baselines_only:
        idx = np.random.default_rng(27).integers(0, 300, size=(10000, 300))
        for k in ["single", "planner"]:
            diff = scores["script"] - scores[k]
            report["versus_" + k] = dict(
                peak_diff=diff.mean(),
                paired_ci=np.percentile(diff[idx].mean(1), [2.5, 97.5]).tolist(),
                wins=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                ties=int((diff == 0).sum()),
            )
        print("Paired difference vs planner", report["versus_planner"])
    path = ROOT / ("baselines.json" if a.baselines_only else "validation_summary.json")
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
