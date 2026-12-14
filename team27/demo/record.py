"""Record the first successful training example from 415000, using final.json.

Run from the upstream checkout with it and team27 on PYTHONPATH. VisualScript
receives two 128px RGB images. The replay and labels are generated afterwards.
"""
from itertools import count, islice
from pathlib import Path
import json
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from assignment.training.data.signals import scene_split
from assignment.training.data.task import StackTaskEnv, TaskConfig, STATE_SPEC
from cube_pick.env import CAMERAS, DT
from controller import VisualScript

OUT = Path(__file__).resolve().parent
TEAM = OUT.parent
START = 415000
TASK = TaskConfig(horizon=1795, target_count=4, terminate_on_ground=False)
FPS, STRIDE = 30, 2
VIDEO_W, VIDEO_H, TILE = 1920, 1080, 900
RAW = 1600


def episode(scene, settings):
    """Build the entire plan before collecting any states for the replay."""
    if scene_split(scene) != "train":
        raise ValueError("This demonstration uses training scenes only.")
    settings = settings.copy()
    agent = VisualScript(
        "assets/sharpa-size-grasps.json", TEAM / settings.pop("calibration"), **settings
    )
    task = StackTaskEnv(TASK, scene)
    try:
        task.reset(("init", scene))
        sim = task.env
        sim.resolution = 128
        initial = np.concatenate(list(sim.render()), axis=1)
        actions = agent.plan(initial).reshape(-1, 25)

        # Everything below here belongs to the recorder. No path back to agent.
        states = np.empty(
            (TASK.horizon + 1, mujoco.mj_stateSize(sim.model, STATE_SPEC))
        )
        counts, holds, carries = [0], [0], []
        mujoco.mj_getState(sim.model, sim.data, states[0], STATE_SPEC)
        for step in range(1, TASK.horizon + 1):
            action = (
                actions[step - 1] if step <= len(actions) else np.zeros(25, np.float32)
            )
            _, _, done, timeout, info = task.step(action)
            mujoco.mj_getState(sim.model, sim.data, states[step], STATE_SPEC)
            counts.append(int(info["count"]))
            holds.append(int(task.hold))
            row = sim.history[-1]
            clear = (
                (row["object_hand_contacts"] > 0)
                & ~row["object_contacts"].any(axis=1)
                & (row["object_bounds"][:, 0, 2] > 0.04)
            )
            for slot in np.flatnonzero(clear):
                x, y = row["object_pose"][slot, :2]
                carries.append((step, counts[-1], float(x), float(y)))
            if done or timeout:
                break
        if not info["success"]:
            return None
        return sim.model, sim.visual_options, states[: step + 1], counts, holds, carries
    finally:
        task.close()


def stills(counts, carries):
    """Pick two in-flight views and a two-box view from the recorded states."""
    first = min((r for r in carries if r[1] == 0), key=lambda r: abs(r[2] + 0.015))
    last = min((r for r in carries if r[1] == 3), key=lambda r: abs(r[2] - 0.075))
    pair = next(i for i in range(counts.index(2) + 36, last[0]) if counts[i] == 2)
    return {
        "01-start": 0,
        "02-carry": first[0],
        "03-pair": pair,
        "04-approach": last[0],
        "05-complete": len(counts) - 1,
    }


def cameras(renderer, model, data, options, state):
    mujoco.mj_setState(model, data, state, STATE_SPEC)
    mujoco.mj_forward(model, data)
    for camera in CAMERAS:
        renderer.update_scene(data, camera=camera, scene_option=options)
        yield Image.fromarray(renderer.render())


def font(px, bold=False, mono=False):
    mac = Path("/System/Library/Fonts")
    if mono:
        path, index = mac / "Menlo.ttc", 0
        fallback = "DejaVuSansMono.ttf"
    else:
        path, index = mac / "Avenir Next.ttc", 2 if bold else 5
        fallback = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    if path.is_file():
        return ImageFont.truetype(str(path), px, index=index)
    return ImageFont.truetype(fallback, px)


WHITE, MUTED, MINT = "#F2F7FC", "#ABBCCC", "#68E4C0"


def header(scene):
    image = Image.new("RGB", (VIDEO_W, VIDEO_H), "#0C131E")
    draw = ImageDraw.Draw(image)
    for i in range(3):
        x, y = 48 + i * 4, 58 - i * 13
        draw.rounded_rectangle((x, y, x + 42 - i * 8, y + 9), 2, fill=MINT)
    draw.text((110, 48), "Four-box stacking", WHITE, font(42, True), anchor="lm")
    x = max(515, 148 + font(42, True).getlength("Four-box stacking"))
    draw.text(
        (x, 49), "One RGB pair   /   Open-loop control", MUTED, font(28), anchor="lm"
    )
    draw.text(
        (1872, 49),
        f"CIS 6280   /   TEAM 27   /   TRAIN {scene}",
        MUTED,
        font(23, mono=True),
        anchor="rm",
    )
    return image


def movie(scene, model, data, options, states, counts, holds):
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-filter_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{VIDEO_W}x{VIDEO_H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "stacking.mp4"),
    ]
    base = header(scene)
    label, number, msg = font(23, True), font(32, mono=True), font(29, True)
    steps = list(range(0, len(states) - 1, STRIDE)) + [len(states) - 1]
    with mujoco.Renderer(model, height=TILE, width=TILE) as renderer, subprocess.Popen(
        cmd, stdin=subprocess.PIPE
    ) as encoder:
        for step in steps:
            image = base.copy()
            draw = ImageDraw.Draw(image)
            views = cameras(renderer, model, data, options, states[step])
            for x, name, view in zip((48, 972), CAMERAS, views):
                image.paste(view, (x, 96))
                draw.text((x + 24, 130), name.upper(), WHITE, label, anchor="lm")
            draw.text((48, 1035), "SIM TIME", MUTED, label, anchor="lm")
            draw.text((195, 1035), f"{step*DT:5.1f} s", WHITE, number, anchor="lm")
            speed = FPS * DT * STRIDE
            status = (
                "FINAL FRAME"
                if step == steps[-1]
                else ("START FRAME" if not step else f"{speed:g}× PLAYBACK")
            )
            draw.text((390, 1035), status, MUTED, label, anchor="lm")
            if step == steps[-1]:
                draw.text(
                    (960, 1035),
                    f"Held for {holds[step]*DT:.1f} s  /  Success",
                    MINT,
                    msg,
                    anchor="mm",
                )
            draw.text((1420, 1035), "IN TOWER", MUTED, label, anchor="lm")
            draw.text((1575, 1035), f"{counts[step]}/4", WHITE, number, anchor="lm")
            for k in range(TASK.target_count):
                x = 1672 + k * 52
                draw.rounded_rectangle(
                    (x, 1023, x + 43, 1046),
                    radius=4,
                    fill=MINT if k < counts[step] else "#314257",
                )
            draw.rectangle((48, 1069, 1872, 1073), fill="#314257")
            if step:
                draw.rectangle(
                    (48, 1069, 48 + round(1824 * step / steps[-1]), 1073), fill=MINT
                )
            repeat = 2 * FPS if step == steps[-1] else (FPS // 2 if not step else 1)
            pixels = image.tobytes()
            for _ in range(repeat):
                encoder.stdin.write(pixels)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")


def main():
    settings = json.loads((TEAM / "final.json").read_text())
    trials = []
    for scene in islice((s for s in count(START) if scene_split(s) == "train"), 8):
        print(f"Training scene {scene}", flush=True)
        trials.append(scene)
        replay = episode(scene, settings)
        if replay:
            break
    else:
        raise RuntimeError(
            "No successful training demonstration in the first eight scenes"
        )
    model, options, states, counts, holds, carries = replay
    chosen = stills(counts, carries)
    assert holds[-1] == TASK.success_hold_steps and counts[-1] == 4
    print(chosen, flush=True)

    # The controller has finished and its 128px renderer has closed. Resize
    # only the offscreen buffer and use separate replay data and renderers.
    data = mujoco.MjData(model)
    model.vis.global_.offwidth = model.vis.global_.offheight = RAW
    with mujoco.Renderer(model, height=RAW, width=RAW) as renderer:
        for name, step in chosen.items():
            pair = Image.new("RGB", (2 * RAW, RAW))
            for k, image in enumerate(
                cameras(renderer, model, data, options, states[step])
            ):
                pair.paste(image, (k * RAW, 0))
            pair.save(OUT / f"{name}.png")
    details = dict(
        scene=scene,
        split="train",
        tried=trials,
        settings=settings,
        mujoco=mujoco.__version__,
        cameras=CAMERAS,
        input_px=128,
        seconds_per_control=DT,
        hold_controls=holds[-1],
        frames={k: dict(step=v, tower=counts[v]) for k, v in chosen.items()},
    )
    (OUT / "record.json").write_text(json.dumps(details, indent=2) + "\n")
    print("Encoding the video", flush=True)
    movie(scene, model, data, options, states, counts, holds)
    print("Done", flush=True)


if __name__ == "__main__":
    main()
