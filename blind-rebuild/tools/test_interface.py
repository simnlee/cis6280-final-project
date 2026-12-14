"""Check the one submitted policy on recorded development inputs, without simulation."""

import numpy as np
from score import Agent
from seal import ROOT, verify


def check():
    verify()
    a = Agent()
    steps = 0
    for i in (0, 1, 2, 10, 45, 98, 125, 181, 199):
        with np.load(
            ROOT / "room" / "demonstrations" / f"demo_{i:03}.npz", allow_pickle=False
        ) as d:
            frames = d["rgb"]
        a.reset()
        for j in range(359):
            img = frames[min(j, len(frames) - 1)].copy()
            action = a.step(img)
            assert action.dtype == np.float32
            assert (img == frames[min(j, len(frames) - 1)]).all()
            steps += 1
    print(
        steps,
        "blocks checked on development demonstrations. No simulator or reserved observations.",
    )
    verify()


if __name__ == "__main__":
    check()
