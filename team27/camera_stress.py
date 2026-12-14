"""Offline input sensitivity on the same 256 training resets as calibration.

Shift both image crop centers by one pixel. Control, evaluator and released
images remain untouched. No validation scenes, seeds or privileged data ever
enter the deployed controller. This is a measurement of perception only.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from assignment.training.data.signals import scene_split
from assignment.training.data.task import StackTaskEnv, TaskConfig
from controller import VisualScript
from geometry import centers

TEAM = Path(__file__).resolve().parent
SHIFTS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]


def trial(s):
    assert scene_split(s) == "train"
    c = json.loads((TEAM / "final.json").read_text())
    policy = VisualScript(
        "assets/sharpa-size-grasps.json", TEAM / c.pop("calibration"), **c
    )
    env = StackTaskEnv(
        TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), s
    )
    try:
        env.reset(("init", s))
        env.env.resolution = 128
        pair = np.stack(env.env.render())
        # No 17 by 17 crop touches a wrapped pixel. Negative shifts in
        # the array are exactly positive shifts in the sampled centers.
        for xy in centers():
            assert xy.min() > 9 and xy.max() < 118
        estimates = []
        for x, y in SHIFTS:
            frames = np.roll(pair, (-y, -x), axis=(1, 2))
            estimates.append(policy.estimate(np.concatenate(list(frames), axis=1)))
        truth = (
            np.asarray([[o.size[0], o.size[2], *o.xy] for o in env.env.config.objects])
            * 1000
        )
        return np.stack(estimates), truth
    finally:
        env.close()


def summarize(scenes, pred, truth):
    assert pred.shape == (256, 5, 4, 4)
    assert truth.shape == (256, 4, 4)
    assert all(scene_split(int(s)) == "train" for s in scenes)
    assert len(set(scenes)) == 256
    out = {}
    for name, idx in [
        ("aligned", [0]),
        ("horizontal", [1, 2]),
        ("vertical", [3, 4]),
        ("all_shifts", [1, 2, 3, 4]),
    ]:
        err = pred[:, idx] - truth[:, None]
        dist = np.linalg.norm(err[..., 2:], axis=-1)
        out[name] = dict(
            boxes=dist.size,
            correct_width=int((err[..., 0] == 0).sum()),
            correct_height=int((err[..., 1] == 0).sum()),
            all_sizes=int((err[..., :2] == 0).all(axis=(2, 3)).sum()),
            xy_mm_p50_p90=np.percentile(dist, [50, 90]).tolist(),
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--data", type=Path, default=TEAM / "outputs/crop_errors.npz")
    p.add_argument("--out", type=Path, default=TEAM / "outputs/crop_errors.json")
    a = p.parse_args()
    split = json.loads((TEAM / "outputs/camera.json").read_text())["split"]
    seeds = [
        s
        for s in range(split["test_start"], split["end"] + 1)
        if scene_split(s) == "train"
    ]
    if a.collect:
        with ProcessPoolExecutor(a.workers) as pool:
            pred, truth = map(np.stack, zip(*pool.map(trial, seeds)))
        np.savez_compressed(a.data, scenes=seeds, pred=pred, truth=truth, shifts=SHIFTS)
    with np.load(a.data, allow_pickle=False) as f:
        assert f["scenes"].tolist() == seeds and np.array_equal(f["shifts"], SHIFTS)
        result = summarize(f["scenes"], f["pred"], f["truth"])
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
