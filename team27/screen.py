"""Paired controller development on train only. No scoring shortcuts at evaluation."""

import json
import os
import time
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from assignment.training.data.signals import scene_split
from assignment.training.data.task import StackTaskEnv, TaskConfig

from controller import VisualScript

HOME = Path(__file__).resolve().parent


def run_one(name, options, seed):
    kwargs = options.copy()
    calibration = kwargs.pop("calibration", "calibration.npz")
    controller = VisualScript(
        "assets/sharpa-size-grasps.json", HOME / calibration, **kwargs
    )
    env = StackTaskEnv(
        TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed
    )
    try:
        env.reset(("init", seed))
        env.env.resolution = 128
        first = np.concatenate(list(env.env.render()), axis=1)
        peak, t_peak = 0, None
        for t in range(1795):
            if t % 5 == 0:
                block = controller.step(first if t == 0 else None)
            _, _, done, truncated, info = env.step(block[t % 5])
            if info["placed"] > peak:
                peak, t_peak = int(info["placed"]), t + 1
            if done or truncated:
                break
        return dict(
            name=name,
            options=options,
            scene=seed,
            peak=peak,
            peak_step=t_peak,
            last=int(info["count"]),
            success=bool(info["success"]),
            steps=t + 1,
        )
    finally:
        env.close()


def main():
    p = ArgumentParser()
    p.add_argument("sweep", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    assert a.start >= 400500 and a.n > 0
    spec = json.loads(a.sweep.read_text())
    cases, seed = [], a.start
    while len(cases) < a.n:
        if scene_split(seed) == "train":
            cases.append(seed)
        seed += 1
    a.out.mkdir(exist_ok=True, parents=True)
    tasks = []
    for seed in cases:
        for name, config in spec.items():
            dest = a.out / f"{name}-{seed}.json"
            if dest.exists():
                row = json.loads(dest.read_text())
                assert row["options"] == config and row["scene"] == seed
            else:
                tasks.append((name, config, seed, dest))
    start = time.monotonic()
    print("new rollouts", len(tasks), flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(run_one, n, c, s): d for n, c, s, d in tasks}
        for i, job in enumerate(as_completed(jobs), 1):
            path = jobs[job]
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(job.result()) + "\n")
            os.replace(tmp, path)
            if i % 10 == 0:
                print(
                    i,
                    "/",
                    len(tasks),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    for name in spec:
        rows = [json.loads((a.out / f"{name}-{s}.json").read_text()) for s in cases]
        print(
            name,
            {
                k: float(np.mean([r[k] for r in rows]))
                for k in ["peak", "last", "success"]
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
