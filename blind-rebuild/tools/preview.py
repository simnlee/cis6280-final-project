"""Broker for optional requests for aggregate or per-demo development feedback."""

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from seal import RECORD, ROOT, dump, files, split

from assignment.training.data.task import StackTaskEnv, TaskConfig


def trial(args):
    model_dir, i, watch = args
    sys.path.insert(0, str(model_dir))
    from policy import Policy

    m = json.loads((RECORD / "split.json").read_text())
    assert m == split(m["split"]) and 0 <= i < 200
    s = m["dev"][i]
    assert s not in m["reserved"]
    env = StackTaskEnv(
        TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), s
    )
    try:
        env.reset(("init", s))
        env.env.resolution = 128
        a = Policy()
        a.reset()
        peak = 0
        milestones = []
        frame = None
        for t in range(1795):
            if t % 5 == 0:
                if watch or t == 0:
                    frame = np.concatenate(env.env.render(), axis=1)
                block = a.step(frame)
                assert block.shape == (5, 25)
                assert np.isfinite(block).all() and np.abs(block).max() <= 1.000001
            _, _, done, trunc, info = env.step(block[t % 5])
            if info["placed"] > peak:
                peak = int(info["placed"])
                milestones.append([t + 1, peak])
            if done or trunc:
                break
        return dict(
            demo=i,
            peak=peak,
            final=int(info["count"]),
            hold=bool(info["success"]),
            steps=t + 1,
            milestones=milestones,
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--demos", nargs="+", type=int, required=True)
    p.add_argument(
        "--initial-only",
        action="store_true",
        help="Only for agent-confirmed open-loop policies",
    )
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    assert not (RECORD / "freeze.json").exists()
    assert len(set(a.demos)) == len(a.demos) and set(a.demos).issubset(range(200))
    assert "policy.py" in a.files
    w = (ROOT / "room/work").resolve()
    folder = ROOT / "development" / str(time.time_ns())
    folder.mkdir(parents=True)
    for name in a.files:
        src = w / name
        assert src.resolve().is_relative_to(w) and src.is_file() and src.name == name
        shutil.copyfile(src, folder / name)
    d = dict(initial_only=a.initial_only, files=files(folder), demonstrations=a.demos)
    t0 = time.monotonic()
    jobs = [(folder, i, not a.initial_only) for i in a.demos]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
        results = []
        for row in pool.map(trial, jobs):
            results.append(row)
            print(json.dumps(row), flush=True)
    d["outcomes"] = results
    d["seconds"] = time.monotonic() - t0
    dump(folder / "test.json", d)
    print(
        len(results),
        "demos",
        np.mean([r["peak"] for r in results]),
        "mean peak",
        sum(r["hold"] for r in results),
        "holds",
    )
