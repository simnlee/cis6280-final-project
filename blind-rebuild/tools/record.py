"""Collect new demonstrations for the development partition only."""

import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from assignment.training.data.scripted import ScriptedStackPolicy
from assignment.training.data.signals import scene_split
from assignment.training.data.task import StackTaskEnv, TaskConfig

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "room" / "demonstrations"
RECORD = ROOT / "records"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def split(which):
    start = {"val": 100000, "train": 900000}[which]
    pool = [s for s in range(start, start + 20000) if scene_split(s) == which][:300]
    assert len(set(pool)) == 300
    return dict(
        split=which,
        start=start,
        course="9540172640099ac764e3eeca52d09265dbb018fb",
        dev=pool[:200],
        reserved=pool[200:],
        sample_seeds=[0, 2, 3],
        horizon=1795,
        target_count=4,
        metric="mean of max_placed per episode",
        policy_selection="one frozen policy, no reserved evaluation feedback",
    )


def collect(job):
    i, s = job
    assert s == json.loads((RECORD / "split.json").read_text())["dev"][i]
    p = STORE / f"demo_{i:03}.npz"
    receipt = RECORD / f"demo_{i:03}.json"
    if p.exists() and receipt.exists():
        d = json.loads(receipt.read_text())
        assert digest(p) == d["sha256"] and s == d["scene"]
        return d
    start = time.monotonic()
    env = StackTaskEnv(
        TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), s
    )
    try:
        env.reset(("init", s))
        robot = env.env
        robot.resolution = 128
        teacher = ScriptedStackPolicy(robot, mode="nominal", seed=s, recovery=True)
        frames, actions, qs = [], [], []
        for t in range(1795):
            act, _ = teacher.action(robot, t)
            if act is None:
                break
            if t % 5 == 0:
                frames.append(np.concatenate(robot.render(), axis=1))
            qs.append(robot.proprio().copy())
            actions.append(act.copy())
            _, _, done, trunc, info = env.step(act)
            if done or trunc:
                break
        n = len(actions)
        assert len(frames) == (n + 4) // 5 and n > 0
        temp = p.with_suffix(".part")
        with temp.open("wb") as file:
            np.savez(
                file,
                rgb=np.asarray(frames, dtype=np.uint8),
                action=np.array(actions, np.float32),
                robot=np.array(qs, np.float32),
                low=robot.low,
                high=robot.high,
                scale=robot.action_scale,
            )
        temp.replace(p)
        d = dict(
            id=i,
            scene=s,
            steps=n,
            success=bool(info["success"]),
            end=int(info["count"]),
            seconds=round(time.monotonic() - start, 2),
            sha256=digest(p),
        )
        receipt.write_text(json.dumps(d, indent=2) + "\n")
        return d
    finally:
        env.close()


if __name__ == "__main__":
    manifest = split(sys.argv[1])
    p = RECORD / "split.json"
    if not p.exists():
        p.write_text(json.dumps(manifest, indent=2) + "\n")
    assert json.loads(p.read_text()) == manifest
    print("Manifest SHA256", digest(p), flush=True)
    jobs = list(enumerate(manifest["dev"]))
    t = time.monotonic()
    with cf.ProcessPoolExecutor(
        max_workers=int(sys.argv[2]), mp_context=mp.get_context("spawn")
    ) as pool:
        completed = []
        for fut in cf.as_completed([pool.submit(collect, x) for x in jobs]):
            r = fut.result()
            completed.append(r)
            if len(completed) % 10 == 0 or len(completed) <= 3:
                print(
                    len(completed),
                    "recordings",
                    sum(x["success"] for x in completed),
                    "complete holds",
                    round(time.monotonic() - t, 1),
                    "s",
                    flush=True,
                )
    assert sorted(x["scene"] for x in completed) == manifest["dev"]
    print("Development set complete.", flush=True)
