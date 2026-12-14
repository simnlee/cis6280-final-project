"""Launch the course's validation protocol. Run from an official checkout.

Resume only missing full seeds after interruption. Never short-circuit an episode.
The checker does not estimate results or copy a run between sample seeds.
"""

import argparse
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

TEAM = Path(__file__).resolve().parent
SEEDS = (0, 2, 3)
TASK = dict(target_count=4, horizon=1795, terminate_on_ground=False)


def configuration():
    options = json.loads((TEAM / "final.json").read_text())
    path = TEAM / options.pop("calibration")
    return path, options


def agent_signature():
    ckpt, _ = configuration()
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in [
            TEAM / "controller.py",
            TEAM / "geometry.py",
            TEAM / "evaluate_script.py",
            TEAM / "final.json",
            ckpt,
            Path("assets/sharpa-size-grasps.json"),
        ]
    }


def read_completed(dest):
    from assignment.training.data.signals import scene_split

    scenes = []
    s = 100000
    while len(scenes) < 300:
        if scene_split(s) == "val":
            scenes.append(s)
        s += 1
    ckpt, config = configuration()
    seen = {}
    if not dest.exists():
        return seen
    for p in dest.glob("*.json"):
        report = json.loads(p.read_text())
        seed = report["sample_seed"]
        assert seed in SEEDS and seed not in seen
        assert (
            report["split"] == "val"
            and report["task"] == TASK
            and report["config"] == config
        )
        assert report["kind"] == "df" and Path(report["policy"]).name == ckpt.name
        rows = report["episodes"]
        assert [r["scene_seed"] for r in rows] == scenes
        assert all(
            0 <= r["max_placed"] <= 4 and r["agent_s"] >= 0 and 0 < r["steps"] <= 1795
            for r in rows
        )
        mean = sum(r["max_placed"] for r in rows) / 300
        assert abs(report["summary"]["mean_max_placed"] - mean) < 1e-10
        seen[seed] = p
    return seen


def launch():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gpus", default="0")
    p.add_argument("--out-dir", type=Path, default=TEAM / "outputs" / "validation")
    a = p.parse_args()
    ckpt, opts = configuration()
    dest = a.out_dir
    dest.mkdir(parents=True, exist_ok=True)
    sigpath = dest.parent / (dest.name + "-signature.json")
    sig = agent_signature()
    if sigpath.exists():
        if sig != json.loads(sigpath.read_text()):
            raise RuntimeError(
                "A controller input changed. Choose a separate output directory."
            )
    elif list(dest.glob("*.json")):
        raise RuntimeError("Existing results require their original signature.")
    else:
        sigpath.write_text(json.dumps(sig, indent=2) + "\n")
    before = read_completed(dest)
    remaining = [str(i) for i in SEEDS if i not in before]
    if remaining:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([os.getcwd(), str(TEAM)])
        for name in [
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
        ]:
            env[name] = "1"
        if sys.platform == "darwin":
            env["MUJOCO_GL"] = "cgl"
        else:
            env["MUJOCO_GL"] = "egl"
        args = [
            sys.executable,
            "-u",
            str(TEAM / "evaluate_script.py"),
            os.path.relpath(ckpt),
            "--kind",
            "df",
            "--scenes",
            "300",
            "--target-count",
            "4",
            "--horizon",
            "1795",
            "--sample-seeds",
            *remaining,
            "--configs",
            json.dumps(opts, separators=(",", ":")),
            "--workers",
            str(a.workers),
            "--gpus",
            a.gpus,
            "--out-dir",
            str(dest),
        ]
        print("Command", args, flush=True)
        subprocess.run(args, env=env, check=True)
    seen = read_completed(dest)
    assert len(seen) == 3 and sig == agent_signature()
    print("Verified 300 scenes per sample seed", sorted(seen), flush=True)


if __name__ == "__main__":
    launch()
