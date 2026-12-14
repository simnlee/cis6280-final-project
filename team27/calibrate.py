"""Fit and evaluate static camera calibration on disjoint TRAIN-only splits."""

import json
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from geometry import features

ROOT = Path(__file__).resolve().parent


def capture(seed):
    from assignment.training.data.signals import scene_split
    from assignment.training.data.task import StackTaskEnv, TaskConfig

    assert scene_split(seed) == "train"
    env = StackTaskEnv(
        TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed
    )
    try:
        env.reset(("init", seed))
        env.env.resolution = 128
        img = np.stack(env.env.render())
        labels = (
            np.array([[o.size[0], o.size[2], *o.xy] for o in env.env.config.objects])
            * 1000
        )
        limits = np.stack([env.env.low, env.env.high], axis=1)
        return features(img), labels, limits
    finally:
        env.close()


def fit(x, y, views, alpha):
    # Center features/targets, hence an unpenalized intercept.
    coef, bias = [], []
    for i in range(4):
        X = x[:, i, :views].reshape(len(x), -1)
        Y = y[:, i]
        xc = X - X.mean(0)
        yc = Y - Y.mean(0)
        w = np.linalg.solve(xc.T @ xc + alpha * np.eye(xc.shape[1]), xc.T @ yc)
        coef.append(w.T)
        bias.append(Y.mean(0) - X.mean(0) @ w)
    return np.asarray(coef), np.asarray(bias)


def metrics(x, y, coef, bias, views):
    pred = (
        np.einsum("sij,nsj->nsi", coef, x[:, :, :views].reshape(len(x), 4, -1)) + bias
    )
    width = np.clip(np.rint(pred[:, :, 0] / 5) * 5, 50, 60) == y[:, :, 0]
    height = (pred[:, :, 1] > 70) == (y[:, :, 1] > 70)
    dist = np.linalg.norm(pred[:, :, 2:] - y[:, :, 2:], axis=-1)
    return dict(
        scenes=len(y),
        width_correct=int(width.sum()),
        height_correct=int(height.sum()),
        all_sizes_correct=int((width & height).all(1).sum()),
        width_by_slot=width.mean(0).tolist(),
        xy_mm_p50_p90=np.percentile(dist, [50, 90]).tolist(),
    )


def main():
    from assignment.training.data.signals import scene_split

    p = ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fit", type=int, default=1024)
    p.add_argument("--test", type=int, default=256)
    p.add_argument("--start", type=int, default=420000)
    p.add_argument("--out", type=Path, default=ROOT / "camera.npz")
    args = p.parse_args()
    assert args.start >= 420000 and args.fit >= 193
    args.cache.mkdir(parents=True, exist_ok=True)
    seeds = []
    seed = args.start
    while len(seeds) < args.fit + args.test:
        if scene_split(seed) == "train":
            seeds.append(seed)
        seed += 1

    def saved(s):
        return args.cache / f"{s}.npz"

    todo = [s for s in seeds if not saved(s).exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (s, (x, y, limits)) in enumerate(zip(todo, pool.map(capture, todo))):
            tmp = saved(s).with_suffix(".part.npz")
            np.savez_compressed(tmp, x=x, y=y, limits=limits)
            tmp.replace(saved(s))
            if i % 64 == 0:
                print("rendered", i + 1, "of", len(todo), flush=True)
    data = []
    for s in seeds:
        with np.load(saved(s), allow_pickle=False) as r:
            data.append((r["x"], r["y"], r["limits"]))
    x, y, limits = map(np.stack, zip(*data))
    assert np.allclose(limits, limits[0])
    n = args.fit
    stats = {}
    with np.load(ROOT / "calibration.npz", allow_pickle=False) as f:
        assert np.allclose(limits[0], f["limits"])
        stats["original"] = metrics(x[n:], y[n:], f["coef"], f["bias"], 2)
    for k in [193, n]:
        for views in [1, 2]:
            c, b = fit(x[:k], y[:k], views, 1.0)
            stats[f"n{k}_v{views}"] = metrics(x[n:], y[n:], c, b, views)
            if k == n and views == 2:
                np.savez(args.out, coef=c, bias=b, limits=limits[0])
    stats["split"] = {
        "start": args.start,
        "train_end": seeds[n - 1],
        "test_start": seeds[n],
        "end": seeds[-1],
    }
    print(json.dumps(stats))
    (ROOT / "outputs" / "camera.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
