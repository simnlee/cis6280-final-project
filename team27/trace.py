"""Post-hoc TRAIN failure analysis. No inferred actions are altered."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from assignment.training.data.signals import scene_split
from assignment.training.data.task import StackTaskEnv, TaskConfig

from controller import VisualScript

HOME = Path(__file__).resolve().parent


def trace(args):
    s, config = args
    assert scene_split(s) == "train"
    opts = config.copy()
    policy = VisualScript(
        "assets/sharpa-size-grasps.json", HOME / opts.pop("calibration"), **opts
    )
    env = StackTaskEnv(
        TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), s
    )
    try:
        env.reset(("init", s))
        env.env.resolution = 128
        img = np.concatenate(list(env.env.render()), axis=1)
        est = policy.estimate(img)
        plan = policy.plan(img).reshape(-1, 25)
        order = sorted(range(4), key=lambda i: (est[i, 1], -est[i, 0]))
        steps = (
            np.flatnonzero(
                (plan[:-1, 2] < -0.01) & (plan[1:, 2] == 0) & (plan[:-1, 2] > -0.15)
            )
            + 1
        )
        assert len(steps) == 4
        rows = []
        peak = 0
        info = {"count": 0}
        for t in range(1795):
            if t in steps:
                i = order[len(rows)]
                o = env.env.config.objects[i]
                rec = dict(
                    slot=i,
                    size=[int(o.size[0] * 1000), int(o.size[2] * 1000)],
                    color=o.material,
                    estimate=est[i, :2].tolist(),
                )
                rec["pre"] = int(info["count"])
                rec["coords"] = np.round(
                    env.env.history[-1]["object_pose"][:, :3] * 1000, 2
                ).tolist()
                rows.append(rec)
            if t in steps + 32:
                rows[-1]["after"] = int(info["count"])
            _, _, done, trunc, info = env.step(
                plan[t] if t < len(plan) else np.zeros(25)
            )
            peak = max(peak, int(info["placed"]))
            if done or trunc:
                break
        return dict(scene=s, peak=peak, last=int(info["count"]), releases=rows)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seeds", type=int, nargs="+")
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(trace, [(s, cfg) for s in a.seeds]))
    a.out.write_text(json.dumps(dict(config=cfg, episodes=rows), indent=2) + "\n")
