"""Measure the default script's held-box alignment offline, on train scenes only.

Run from the course repo with both directories on PYTHONPATH:
    python /path/to/team27/diagnose.py --start 411000 --n 32 --workers 2
The script uses privileged measurements only after generating the entire plan
from the two initial RGB views. These measurements never enter the controller.
"""

import json
import subprocess
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import count, islice
from pathlib import Path

import mujoco
import numpy as np
from assignment.training.data.signals import scene_split, tower
from assignment.training.data.task import StackTaskEnv, TaskConfig

from controller import VisualScript

HOME = Path(__file__).resolve().parent
LEAD = 45


def release_starts(plan):
    """Index the first opening command after each long, slow lowering ramp."""
    dz = -15.0 * plan[:, 2]  # mm of downward wrist motion per control
    lowering = (dz > 1.5) & (dz <= 2.01)
    edges = np.diff(np.r_[0, lowering, 0])
    ends = [
        int(b)
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
        if b - a >= LEAD and np.any(plan[b, 3:])
    ]
    if len(ends) != 4:
        raise ValueError(f"Expected four releases, found {ends}")
    return ends


def measure(env, plan, boxes, order, k, start):
    i = order[k]
    box = env.env.config.objects[i]
    frame = env.env.history[-1]
    placed, _ = tower(frame, env.goal, env.half)
    bounds = frame["object_bounds"] * 1000
    support = float(bounds[order[k - 1], 1, 2]) if k else 0.0
    bottom = float(bounds[i, 0, 2])
    dx, dy = frame["object_pose"][i, :2] * 1000 - np.array(env.goal) * 1000
    travel = -15 * float(plan[start - LEAD : start, 2].sum(dtype=np.float64))
    gap = bottom - support
    size = f"{round(box.size[0] * 1000)}x{round(box.size[2] * 1000)}"
    profile = f"{int(boxes[i, 0])}x{int(boxes[i, 1])}"
    issues = []
    if profile != size:
        issues.append("size")
    if not frame["object_hand_contacts"][i]:
        issues.append("unheld")
    if (
        frame["object_table_contacts"][i]
        or frame["object_ground_contacts"][i]
        or frame["object_contacts"][i].any()
        or gap <= 0
    ):
        issues.append("not_clear")
    if set(np.flatnonzero(placed)) != set(order[:k]):
        issues.append("support")
    return dict(
        layer=k + 1,
        slot=i,
        size=size,
        profile=profile,
        material=box.material,
        release=start,
        placed=int(placed.sum()),
        trouble=issues,
        bottom_mm=round(bottom, 3),
        support_mm=round(support, 3),
        gap_mm=round(gap, 3),
        descent_mm=round(travel, 3),
        excess_mm=round(travel - gap, 3),
        dx_mm=round(float(dx), 3),
        dy_mm=round(float(dy), 3),
    )


def run(seed):
    if scene_split(seed) != "train":
        raise ValueError("Training scenes only")
    agent = VisualScript("assets/sharpa-size-grasps.json", HOME / "calibration.npz")
    env = StackTaskEnv(
        TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed
    )
    try:
        env.reset(("init", seed))
        env.env.resolution = 128
        initial = np.concatenate(list(env.env.render()), axis=1)
        plan = agent.plan(initial).reshape(-1, 25)
        boxes = agent.estimate(initial)
        order = sorted(range(4), key=lambda i: (boxes[i, 1], -boxes[i, 0]))
        samples = {t - LEAD: (k, t) for k, t in enumerate(release_starts(plan))}
        records, peak = [], 0
        for t in range(1795):
            if t in samples:
                records.append(measure(env, plan, boxes, order, *samples[t]))
            a = plan[t] if t < len(plan) else np.zeros(25, np.float32)
            _, _, done, truncated, info = env.step(a)
            peak = max(peak, info["placed"])
            if done or truncated:
                break
        if len(records) != 4:
            raise RuntimeError(f"Incomplete measurements on train scene {seed}")
        return dict(
            scene=seed,
            peak=int(peak),
            held_four=bool(info["success"]),
            releases=records,
        )
    finally:
        env.close()


def summarize(episodes):
    records = [r for e in episodes for r in e["releases"]]
    result = {}
    for size in sorted({r["size"] for r in records}):
        group = [r for r in records if r["size"] == size]
        clean = [r for r in group if not r["trouble"]]
        row = dict(total=len(group), clean=len(clean))
        for metric in ("excess_mm", "dx_mm", "dy_mm"):
            row[metric] = (
                np.percentile([r[metric] for r in clean], [25, 50, 75])
                .round(3)
                .tolist()
                if clean
                else None
            )
        result[size] = row
    return result


def main():
    parser = ArgumentParser()
    parser.add_argument("--start", type=int, default=411000)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    seeds = list(
        islice((s for s in count(args.start) if scene_split(s) == "train"), args.n)
    )
    with ProcessPoolExecutor(args.workers) as pool:
        episodes = list(pool.map(run, seeds))
    methods = dict(
        split="train",
        **vars(args),
        policy="VisualScript defaults, initial RGB only",
        upstream=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        mujoco=mujoco.__version__,
        lead_controls=LEAD,
        sample="State before control release - lead_controls. Release indexes the first opening command from zero.",
        measurement="Privileged train-only diagnostics. Gap is the box bottom minus the prior intended support top (table for layer 1). XY is box center minus target center.",
        excess="Remaining commanded descent minus gap in mm. Positive predicts overshoot assuming unchanged grasp and support, including box tilt. This is not measured penetration.",
        trouble="Size mismatch, no hand contact, already touching/nonpositive clearance, or largest tower membership differs from intended supports. Placed counts that tower.",
        summary="By true width x height in mm. Quartiles [25,50,75] over releases without trouble. Episodes retain every release.",
    )
    output = dict(methods=methods, sizes=summarize(episodes), episodes=episodes)
    (HOME / "outputs" / "sag.json").write_text(
        json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(json.dumps(output["sizes"], indent=2))


if __name__ == "__main__":
    main()
