"""Isolate the first grasp on training scenes with at least one 60x55 mm box.

The labels are used to stratify the training experiment and measure the result.
The policy itself sees only RGB. No scores from this diagnostic are official.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from assignment.training.data.signals import scene_split
from assignment.training.data.task import StackTaskEnv, TaskConfig
from cube_pick.varied_boxes import varied_box_scene

from controller import VisualScript

HOME = Path(__file__).resolve().parent
CHOICES = {
    "default": {},
    "mild": {"grip": {"60x55": 0.16}},
    "firm": {"grip": {"60x55": 0.4}},
    "deeper": {"lower_mm": 6},
    "deepest": {"lower_mm": 12},
    "small": {"short_profile": 55, "grip": {"60x55": 0.17}},
    "adjacent": {"short_profile": 65, "grip": {"60x55": 0.17}},
}


def assess(s, name):
    policy = VisualScript(
        "assets/sharpa-size-grasps.json",
        HOME / "camera.npz",
        joint=True,
        delta=[0, 0, 12],
        **CHOICES[name],
    )
    env = StackTaskEnv(
        TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), s
    )
    try:
        env.reset(("init", s))
        env.env.resolution = 128
        img = np.concatenate(list(env.env.render()), axis=1)
        boxes = policy.estimate(img)
        i = sorted(range(4), key=lambda i: (boxes[i, 1], -boxes[i, 0]))[0]
        plan = policy.plan(img).reshape(-1, 25)
        j = int(
            np.flatnonzero(
                (plan[:-1, 2] < -0.01) & (plan[:-1, 2] > -0.15) & (plan[1:, 2] == 0)
            )[0]
            + 1
        )
        for a in plan[: j + 39]:
            _, _, _, _, info = env.step(a)
        xy = env.env.history[-1]["object_pose"][i, :2] * 1000
        offset = xy - [160, 0]
        return dict(
            scene=s,
            name=name,
            actual=env.env.config.objects[i].material,
            profile=boxes[i, :2].tolist(),
            after=int(info["count"]),
            error=offset.round(2).tolist(),
            radius=round(float(np.linalg.norm(offset)), 2),
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    seeds = [
        s
        for s in range(412300, 412600)
        if scene_split(s) == "train"
        and any(
            o.size[0] == 0.060 and o.size[2] == 0.055
            for o in varied_box_scene(s).objects
        )
    ][:32]
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(assess, s, name) for s in seeds for name in CHOICES]
        for job in as_completed(jobs):
            results.append(job.result())
            if len(results) % 28 == 0:
                print(len(results), flush=True)
    out = sorted(results, key=lambda r: (r["scene"], r["name"]))
    (HOME / "outputs" / "grasp.json").write_text(json.dumps(out, indent=2) + "\n")
    for name in CHOICES:
        rows = [r for r in out if r["name"] == name]
        print(
            name,
            sum(r["after"] for r in rows),
            np.median([r["error"] for r in rows], 0),
            np.percentile([r["radius"] for r in rows], [50, 90]),
            sum(r["radius"] < 15 for r in rows),
        )
