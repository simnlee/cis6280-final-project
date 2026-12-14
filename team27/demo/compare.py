"""Matched training-only comparison of two hand configurations on scene 412003."""
from hashlib import sha256
import json

import mujoco
import numpy as np
from PIL import Image

from assignment.training.data.signals import scene_split
from assignment.training.data.task import StackTaskEnv, STATE_SPEC
from controller import VisualScript
from record import cameras, OUT, TEAM, TASK, RAW, DT

SCENE = 412003
DELAY = 35


def first_motion(actions):
    """Return counts of completed controls at the start of each phase."""
    dz = actions[:, 2]
    ends = np.flatnonzero((dz[:-1] < -0.01) & (dz[:-1] > -0.15) & (dz[1:] == 0)) + 1
    assert len(ends) == 4 and np.any(actions[ends[0], 3:])
    opening = int(ends[0])
    lowering = int(np.flatnonzero(dz[:opening] >= 0)[-1] + 1)
    carry = int(np.flatnonzero(dz[:lowering] > 0)[-1] + 1)
    return carry, lowering, opening


def compare(name, options):
    if scene_split(SCENE) != "train":
        raise ValueError("Training scenes only")
    settings = options.copy()
    agent = VisualScript(
        "assets/sharpa-size-grasps.json", TEAM / settings.pop("calibration"), **settings
    )
    env = StackTaskEnv(TASK, SCENE)
    try:
        env.reset(("init", SCENE))
        sim = env.env
        sim.resolution = 128
        initial = np.concatenate(list(sim.render()), axis=1)
        actions = agent.plan(initial).reshape(-1, 25)
        boxes = agent.estimate(initial)
        first = min(range(4), key=lambda i: (boxes[i, 1], -boxes[i, 0]))
        carry, lower, opening = first_motion(actions)
        shot = opening + DELAY

        # Privileged signals are recorded only after the action plan is fixed.
        box = sim.config.objects[first]
        data = dict(
            options=options,
            initial_rgb_sha256=sha256(initial.tobytes()).hexdigest(),
            slot=first,
            material=box.material,
            estimated_wh_mm=boxes[first, :2].tolist(),
            true_wh_mm=[round(box.size[j] * 1000) for j in (0, 2)],
            target_xy_mm=[round(t * 1000, 2) for t in env.goal],
        )
        state = np.empty(mujoco.mj_stateSize(sim.model, STATE_SPEC))
        stats = {}
        peak = 0

        def sample(step, count):
            row = sim.history[-1]
            xyz = row["object_pose"][first, :3] * 1000.0
            error = np.linalg.norm(xyz[:2] - np.asarray(env.goal) * 1000)
            return dict(
                step=step,
                count=int(count),
                center_mm=xyz.round(2).tolist(),
                target_distance_xy_mm=round(float(error), 2),
                in_hand_contact=bool(row["object_hand_contacts"][first]),
                on_table=bool(row["object_table_contacts"][first]),
            )

        stats["initial"] = sample(0, 0)
        for step in range(1, TASK.horizon + 1):
            a = actions[step - 1] if step <= len(actions) else np.zeros(25, np.float32)
            _, _, done, timeout, info = env.step(a)
            peak = max(peak, int(info["placed"]))
            if step <= shot:
                row = sim.history[-1]
                if row["object_hand_contacts"][first]:
                    stats["last_hand_contact"] = sample(step, info["count"])
                if row["object_bounds"][first, 0, 2] > 0.005:
                    stats.setdefault("first_lift", sample(step, info["count"]))
                if "first_lift" in stats and row["object_table_contacts"][first]:
                    stats.setdefault("return_to_table", sample(step, info["count"]))
                if step in (carry, lower, opening, shot):
                    phase = {
                        carry: "carry",
                        lower: "lower",
                        opening: "first_release",
                        shot: "frame",
                    }[step]
                    stats[phase] = sample(step, info["count"])
                if step == shot:
                    mujoco.mj_getState(sim.model, sim.data, state, STATE_SPEC)
            if done or timeout:
                break
        assert "frame" in stats
        data.update(
            stats,
            peak=peak,
            final=sample(step, info["count"]),
            held_four=bool(info["success"]),
            hold_controls=int(env.hold),
        )
    finally:
        env.close()

    sim.model.vis.global_.offwidth = sim.model.vis.global_.offheight = RAW
    with mujoco.Renderer(sim.model, height=RAW, width=RAW) as renderer:
        pair = Image.new("RGB", (2 * RAW, RAW))
        for k, image in enumerate(
            cameras(
                renderer, sim.model, mujoco.MjData(sim.model), sim.visual_options, state
            )
        ):
            pair.paste(image, (k * RAW, 0))
        pair.save(OUT / f"{name}.png")
    print(name, json.dumps(data), flush=True)
    return data


def main():
    base = json.loads((TEAM / "dev18.json").read_text())
    before = compare("before", base)
    after = compare("after", dict(base, short_profile=55, grip={"60x55": 0.17}))
    for k in ("slot", "initial_rgb_sha256", "estimated_wh_mm", "true_wh_mm", "initial"):
        assert before[k] == after[k]
    result = dict(
        scene=SCENE,
        split="train",
        mujoco=mujoco.__version__,
        seconds_per_control=DT,
        frame_delay_controls=DELAY,
        methods="Each step counts controls already executed. First release is just before the first opening command. First lift requires >5 mm clearance. Contact events are tracked through the captured frame. Center coordinates refer to the first selected box. Count means the largest connected tower at this instant.",
        before=before,
        after=after,
    )
    (OUT / "failure.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
