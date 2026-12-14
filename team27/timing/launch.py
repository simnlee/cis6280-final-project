"""Run the unchanged course evaluation loop with a selected agent and device."""

import os
import sys
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

# MuJoCo selects its graphics backend at import time. The upstream worker
# initializer sets EGL for Linux, whereas macOS requires CGL.
if sys.platform == "darwin":
    os.environ["MUJOCO_GL"] = "cgl"
    import mujoco  # noqa: F401  (select CGL before the worker initializer)

from assignment.training.planning import evaluate

DEVICE = os.environ.get("TEAM27_DEVICE", "mps" if sys.platform == "darwin" else "cuda")
PROFILES = (
    Path(evaluate.__file__).resolve().parents[3] / "assets/sharpa-size-grasps.json"
)


def make_agent(kind, checkpoint, world_model, config):
    if kind == "goal":
        from assignment.training.planning.agent import GoalPlanningAgent

        if not world_model:
            raise ValueError("Pass --world-model with the published Stage 4 checkpoint")
        return GoalPlanningAgent(checkpoint, DEVICE, world_model=world_model, **config)
    if kind == "df":
        from controller import VisualScript

        return VisualScript(PROFILES, checkpoint, **config)
    raise ValueError(kind)


# Spawned worker processes re-import this file before running the evaluator.
# Cache one instance, as in the upstream factory. run_episode resets it each time.
_cached = {}


def cached_agent(kind, checkpoint, world_model, config):
    key = (kind, checkpoint, world_model, evaluate.tag(config))
    if key not in _cached:
        _cached.clear()
        _cached[key] = make_agent(kind, checkpoint, world_model, config)
    return _cached[key]


if __name__ in ("__main__", "__mp_main__"):
    evaluate.make_agent = cached_agent
if __name__ == "__main__":
    print(
        f"Team 27 timing. Planner device {DEVICE}. VisualScript uses CPU.", flush=True
    )
    evaluate.main()
