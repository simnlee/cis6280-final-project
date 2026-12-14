"""Input/shape, deterministic reset, isolation and action-bound tests."""

import ast
import json
from pathlib import Path

import numpy as np

from controller import VisualScript

TEAM = Path(__file__).resolve().parent


def verify():
    for name in ["geometry.py", "controller.py"]:
        tree = ast.parse((TEAM / name).read_text())
        packages = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                packages.extend(alias.name for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                packages.append(node.module)
        assert set(packages) <= {"json", "pathlib", "itertools", "numpy", "geometry"}
    opts = json.loads((TEAM / "final.json").read_text())
    a = VisualScript(
        "assets/sharpa-size-grasps.json", TEAM / opts.pop("calibration"), **opts
    )
    with np.load(TEAM / "experiment_a" / "branches.npz", allow_pickle=False) as data:
        images = data["frames"][:, 0]
    steps = []
    for frame in images:
        before = frame.copy()
        plan = a.plan(frame)
        assert (
            plan.shape[1:] == (5, 25) and len(plan) <= 359 and plan.dtype == np.float32
        )
        assert np.isfinite(plan).all() and np.max(np.abs(plan)) <= 1
        for sentinel in [None, 123456789]:
            a.reset(sentinel)
            result = np.stack(
                [a.step(frame if k == 0 else None) for k in range(len(plan))]
            )
            assert np.array_equal(plan, result)
            assert not a.step(None).any()
        assert np.array_equal(frame, before)
        steps.append(len(plan) * 5)
    print(
        f"Passed {len(steps)} input stress tests, two resets each, plan lengths {min(steps)} to {max(steps)}."
    )


if __name__ == "__main__":
    verify()
