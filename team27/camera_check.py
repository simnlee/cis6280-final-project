"""Evaluate the width constraint using the same TRAIN hold-back as calibrate.py."""

import argparse
import json
from pathlib import Path

import numpy as np

from controller import WIDTH_SETS

ROOT = Path(__file__).resolve().parent


def assess(data, model):
    with np.load(model, allow_pickle=False) as f:
        coef, bias = f["coef"], f["bias"]
    rows = []
    for item in data:
        with np.load(item, allow_pickle=False) as f:
            x, y = f["x"].reshape(4, -1), f["y"]
        w = (np.einsum("sij,sj->si", coef, x) + bias)[:, 0]
        nearest = np.clip(np.rint(w / 5) * 5, 50, 60)
        constrained = WIDTH_SETS[np.square(WIDTH_SETS - w).sum(1).argmin()]
        rows.append([int((q == y[:, 0]).sum()) for q in [nearest, constrained]])
    result = np.array(rows)
    return dict(
        n=len(rows),
        correct=result.sum(0).tolist(),
        perfect=(result == 4).sum(0).tolist(),
        helped=int((result[:, 1] > result[:, 0]).sum()),
        hurt=int((result[:, 1] < result[:, 0]).sum()),
    )


if __name__ == "__main__":
    from assignment.training.data.signals import scene_split

    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    a = p.parse_args()
    d = json.loads((ROOT / "outputs/camera.json").read_text())["split"]
    files = [
        a.cache / f"{s}.npz"
        for s in range(d["test_start"], d["end"] + 1)
        if scene_split(s) == "train"
    ]
    results = {
        name: assess(files, ROOT / name) for name in ["calibration.npz", "camera.npz"]
    }
    print(results)
    (ROOT / "outputs/camera_joint.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
