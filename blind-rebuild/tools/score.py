"""Independent 100-layout diagnostic. Only the agent factory is replaced."""

import argparse
import json
import os
import sys
from pathlib import Path

if sys.platform == "darwin":
    os.environ["MUJOCO_GL"] = "cgl"
    import mujoco  # noqa: F401  # Initialize CGL before the course worker selects EGL.
import numpy as np
from assignment.training.planning import evaluate
from seal import RECORD, ROOT, dump, now, verify


# Never expose the scene or sampling seed to the builder's program.
class Agent:
    def __init__(self):
        if str(ROOT / "frozen") not in sys.path:
            sys.path.insert(0, str(ROOT / "frozen"))
        from policy import Policy

        self.policy = Policy()

    def reset(self, *ignored):
        self.policy.reset()

    def step(self, frame):
        actions = self.policy.step(frame)
        assert actions.shape == (5, 25) and np.isfinite(actions).all()
        assert np.max(np.abs(actions)) <= 1.000001
        return actions


def make_agent(kind, checkpoint, world_model, config):
    assert kind == "df" and not config and world_model is None
    assert Path(checkpoint).resolve() == (ROOT / "frozen/policy.py").resolve()
    return Agent()


# Reapplied when multiprocessing spawns each worker.
evaluate.make_agent = make_agent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--destination", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    m = verify()
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    cmd = [
        "evaluate.py",
        os.path.relpath(ROOT / "frozen/policy.py"),
        "--kind",
        "df",
        "--split",
        m["split"],
        "--start-seed",
        str(m["reserved"][0]),
        "--scenes",
        "100",
        "--target-count",
        "4",
        "--horizon",
        "1795",
        "--sample-seeds",
        "0",
        "2",
        "3",
        "--resolution",
        "128",
        "--workers",
        str(args.workers),
        "--out-dir",
        str(dest),
    ]
    dump(
        dest / "launch.json",
        dict(
            utc=now(),
            command=cmd,
            freeze=json.loads((RECORD / "freeze.json").read_text()),
        ),
    )
    print("Experiment only. Running", cmd, flush=True)
    sys.argv = cmd
    evaluate.main()
    assert m == verify()
    print("Confirmed frozen files unchanged after evaluation.", flush=True)
