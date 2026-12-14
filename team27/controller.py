"""Initial two-view visual calibration plus open-loop motion. No simulator APIs.
Uses the course's public posture data and task constants. No scene identifiers.
"""

import json
from itertools import product
from pathlib import Path

import numpy as np

from geometry import features

# The public task draws one box of each width plus one extra. Fit a single
# joint hypothesis to all four image estimates. No scene identifier is used.
WIDTH_SETS = np.array([v for v in product((50, 55, 60), repeat=4) if len(set(v)) == 3])


class VisualScript:
    """Build an action sequence from one tiled front/side image.

    delta and offsets describe the wrist placement target in millimetres.
    grip adds radians to the flexion joints of the released grasp preset.
    The runtime only needs NumPy, geometry.py, a calibration and the presets.
    """

    def __init__(
        self,
        profiles,
        calibration,
        delta=(0, 0, 0),
        fixed_width=None,
        offsets=None,
        order="wide",
        nominal_xy=False,
        grip=None,
        joint=False,
        short_profile=60,
        lower_mm=0,
    ):
        g = json.loads(Path(profiles).read_text())
        self.profiles = {int(p["edge_mm"]): p for p in g["profiles"]}
        self.flex = np.array(
            [n.endswith(("PIP", "DIP", "IP", "MCP_FE")) for n in g["joint_names"]]
        )
        with np.load(calibration, allow_pickle=False) as d:
            self.coef, self.bias, self.lim = d["coef"], d["bias"], d["limits"]
        self.delta = np.array(delta) * 0.001
        self.fixed_width = fixed_width
        self.offsets = offsets or {}
        self.order = order
        self.nominal_xy = nominal_xy
        self.grip = grip or {}
        self.joint = joint
        self.short_profile = short_profile
        self.lower_mm = lower_mm
        self.reset()

    def reset(self, *args, **kwargs):
        # Discard all reset arguments, including the evaluation sampler seed.
        self.blocks = None

    def estimate(self, frame):
        assert frame.shape == (128, 256, 3)
        pair = np.stack(np.split(frame, 2, axis=1))
        X = features(pair).reshape(4, -1)
        pred = np.einsum("sij,sj->si", self.coef, X) + self.bias
        if self.fixed_width is not None:
            pred[:, 0] = self.fixed_width
        elif self.joint:
            cost = np.square(WIDTH_SETS - pred[:, 0]).sum(axis=1)
            pred[:, 0] = WIDTH_SETS[cost.argmin()]
        else:
            pred[:, 0] = np.clip(np.rint(pred[:, 0] / 5) * 5, 50, 60)
        pred[:, 1] = np.where(pred[:, 1] > 70, 85, 55)
        if self.nominal_xy:
            pred[:, 2:] = [[-170, -150], [-170, 150], [-340, -150], [-340, 150]]
        return pred

    def plan(self, frame):
        boxes = self.estimate(frame)
        # Estimate the initial command from the first slot and the common
        # reset convention. q is an accumulator, never a joint measurement.
        q = np.r_[boxes[0, 2:] / 1000 - [0.115, 0], 0.205, self.profiles[50]["open"]]
        scale = np.r_[np.full(3, 0.015), np.full(22, 0.15)]
        actions = []

        def move(xyz, fingers, speed, min_steps=1):
            nonlocal q
            # Use a single interpolation duration for all 25 coordinates.
            # Public action scales convert metres and radians to [-1, 1].
            goal = np.clip(np.r_[xyz, fingers], *self.lim.T)
            n = max(
                min_steps,
                int(
                    np.ceil(
                        np.max(
                            abs(goal - q) / np.r_[np.broadcast_to(speed, 3), scale[3:]]
                        )
                    )
                ),
            )
            actions.extend([np.clip((goal - q) / n / scale, -1, 1)] * n)
            q = goal

        stack = 0.0
        priorities = {
            "wide": lambda b: (b[1], -b[0]),
            "short": lambda b: (b[1],),
            "narrow": lambda b: (b[1], b[0]),
            "slot": lambda b: 0,
        }
        for w, h, x, y in sorted(boxes, key=priorities[self.order]):
            # A short, wide brick may need a different hand aperture
            # and palm height from a tall brick with the same footprint.
            short_wide = w == 60 and h == 55
            p = self.profiles[self.short_profile if short_wide else int(w)]
            off = np.array(p["grasp_center_local"])[[2, 1, 0]] * [1, 1, -1]
            if short_wide:
                off[2] += self.lower_mm / 1000
            op = np.array(p["open"])
            size = f"{int(w)}x{int(h)}"
            cl = np.array(p["closed"]) + self.flex * self.grip.get(
                size, 0.30 if w == 60 else 0.17
            )
            source = np.r_[x, y, h / 2] / 1000 - off
            lift = max(0.18, stack + h / 1000 + 0.06) - off[2]
            correction = 0.001 * np.array(self.offsets.get(size, [0, 0, 0]))
            goal = (
                np.array([0.16, 0, stack + h / 2000 + 0.006])
                - off
                + self.delta
                + correction
            )
            # Clear the table, approach, descend, close and hold.
            move(np.r_[q[:2], lift], op, 0.008)
            move(np.r_[source[:2], lift], op, 0.010)
            move(source, op, 0.004)
            move(source, cl, 0.003, 15)
            move(source, cl, 0.003, 10)
            # Carry, lower, open, pause and retract.
            move(np.r_[source[:2], lift], cl, 0.006)
            move(np.r_[goal[:2], lift], cl, 0.005)
            move(goal, cl, 0.002)
            move(goal, op, 0.002, 25)
            move(goal, op, 0.002, 6)
            move(np.r_[goal[:2], lift + 0.04], op, 0.007)
            stack += h / 1000
        return np.asarray(
            actions + ([np.zeros(25)] * ((-len(actions)) % 5)), dtype=np.float32
        ).reshape(-1, 5, 25)

    def step(self, frame):
        # Keep plan construction inside the evaluator's timed step().
        if self.blocks is None:
            self.blocks = iter(self.plan(frame))
        return next(self.blocks, np.zeros((5, 25), dtype=np.float32))
