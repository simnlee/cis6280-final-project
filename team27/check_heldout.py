"""Read-only check of future staff reports, separate from both agent and evaluator.

Run after using the released held-out command. This checker assumes the Stage 5
JSON schema and goals.npz ordering. It creates no submissions or score files.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from run_validation import SEEDS, TASK, TEAM, configuration


def verify(directory, goals):
    checkpoint, settings = configuration()
    signature = json.loads((TEAM / "outputs/validation-signature.json").read_text())
    for name, digest in signature.items():
        if name != "sharpa-size-grasps.json":
            assert sha256((TEAM / name).read_bytes()).hexdigest() == digest, name
    files = sorted(directory.glob("*.json"))
    assert len(files) == 3, "Expected three original JSON reports in a dedicated folder"
    with np.load(goals, allow_pickle=False) as data:
        ids = data["seeds"].tolist()
    assert len(ids) == len(set(ids)) == 100, "Use the released held-out goals"
    samples = set()
    rows = []
    for path in files:
        d = json.loads(path.read_text())
        assert d["config"] == settings and d["task"] == TASK
        assert d["kind"] == "df" and Path(d["policy"]).name == checkpoint.name
        assert d["sample_seed"] in SEEDS and d["sample_seed"] not in samples
        samples.add(d["sample_seed"])
        episodes = d["episodes"]
        assert len(episodes) == 100 and {r["scene_seed"] for r in episodes} == set(ids)
        assert all(
            0 < r["steps"] <= TASK["horizon"]
            and 0 <= r["final_count"] <= r["max_placed"] <= TASK["target_count"]
            and math.isfinite(r["agent_s"])
            and r["agent_s"] >= 0
            and (not r["success"] or r["final_count"] == TASK["target_count"])
            for r in episodes
        )
        assert (
            abs(
                mean(r["max_placed"] for r in episodes)
                - d["summary"]["mean_max_placed"]
            )
            < 1e-10
        )
        assert (
            abs(mean(int(r["success"]) for r in episodes) - d["summary"]["success"])
            < 1e-10
        )
        print(
            "Sample", d["sample_seed"], "SHA-256", sha256(path.read_bytes()).hexdigest()
        )
        rows += episodes
    assert samples == set(SEEDS)
    return dict(
        episodes=len(rows),
        mean_boxes=mean(r["max_placed"] for r in rows),
        held=sum(r["success"] for r in rows),
        mean_agent_s=mean(r["agent_s"] for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("goals", type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.directory, a.goals), indent=2))
