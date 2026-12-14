"""Fixed dual-view calibration features shared by training and inference."""

import numpy as np


# Project the four nominal work areas using the public camera extrinsics and 58° fovy.
# These boxes of interest apply across all scenes. They are static image crops.
def centers():
    slots = np.array(
        [
            [-0.17, -0.15, 0.035],
            [-0.17, 0.15, 0.035],
            [-0.34, -0.15, 0.035],
            [-0.34, 0.15, 0.035],
        ]
    )
    for o, i, j in [
        ([0.48, -0.65, 0.58], [0.804, 0.594, 0], [-0.330, 0.447, 0.831]),
        ([-0.50, -0.55, 0.52], [0.740, -0.673, 0], [0.363, 0.399, 0.842]),
    ]:
        p = slots - o
        uv = (
            63.5
            + (p @ np.stack([i, np.negative(j)]).T)
            * (64 / np.tan(np.deg2rad(29)))
            / (-p @ np.cross(i, j))[:, None]
        )
        yield np.rint(uv).astype(int)


def features(image):
    # A simple saturation mask discards the mostly grey hand and brown table.
    x = image.astype(float)
    mx = x.max(-1)
    mask = np.clip(((mx - x.min(-1)) / (mx + 1) - 0.38) * 5, 0, 1) * np.clip(
        (mx - 45) / 50, 0, 1
    )
    sizes = []
    for v, ps in enumerate(centers()):
        sizes.append([mask[v, y - 8 : y + 9, x - 8 : x + 9].ravel() for x, y in ps])
    return np.array(sizes).transpose(1, 0, 2)
