"""Course Stage 5 entry point for the Team 27 image-only policy.

Run from an unmodified course checkout with the checkout on PYTHONPATH.
Only the agent factory is replaced. The course owns every evaluation step.
"""

import sys
from pathlib import Path

# Load the platform renderer before the course worker selects Linux EGL.
# On macOS MuJoCo's native CGL renderer is the available backend.
if sys.platform == "darwin":
    import mujoco  # noqa: F401  (select native CGL before the worker starts)

from assignment.training.planning import evaluate

from controller import VisualScript


def make_agent(kind, checkpoint, world_model, config):
    if kind != "df" or world_model is not None:
        raise ValueError("Use the df interface and the calibration.npz checkpoint.")
    profiles = (
        Path(evaluate.__file__).resolve().parents[3]
        / "assets"
        / "sharpa-size-grasps.json"
    )
    return VisualScript(profiles, checkpoint, **config)


# Also executed in the evaluator's spawned workers. The original episode loop,
# scoring, job enumeration, seeding, renderer calls and JSON writer are retained.
evaluate.make_agent = make_agent

if __name__ == "__main__":
    evaluate.main()
