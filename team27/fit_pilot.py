"""Original 193-scene calibration from published TRAIN metadata and RGB."""

import json
from pathlib import Path

import numpy as np

from geometry import features

if __name__ == "__main__":
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    from fetch_pilot import N

    names = [
        str(e["scene_seed"])
        for e in json.loads(Path("index.json").read_text())["episodes"][:N]
        if e["split"] == "train"
    ]
    X = np.stack(
        [features(np.load("rgb/" + k + ".npy", allow_pickle=False)) for k in names]
    )
    Y = (
        np.array(
            [
                [
                    [o["size"][0], o["size"][2], *o["xy"]]
                    for o in json.loads(Path("meta/" + k + ".json").read_text())[
                        "scene"
                    ]["objects"]
                ]
                for k in names
            ]
        )
        * 1000
    )
    out = {}
    for views in (1, 2):
        est = np.zeros_like(Y)
        for train, test in GroupKFold(5).split(X, groups=np.array(names, int)):
            for slot in range(4):
                f = X[:, slot, :views].reshape(len(X), -1)
                est[test, slot] = (
                    Ridge(alpha=1.0).fit(f[train], Y[train, slot]).predict(f[test])
                )
        width = np.clip(np.rint(est[:, :, 0] / 5) * 5, 50, 60)
        tall = est[:, :, 1] > 70
        wtrue = Y[:, :, 0]
        ttrue = Y[:, :, 1] > 70
        xyerr = np.linalg.norm(est[:, :, 2:] - Y[:, :, 2:], axis=-1)
        out[str(views)] = dict(
            scenes=len(X),
            boxes=int(wtrue.size),
            width_accuracy=(width == wtrue).mean(),
            height_accuracy=(tall == ttrue).mean(),
            recall_60mm=(width[wtrue == 60] == 60).mean(),
            scene_all_width_height=((width == wtrue) & (tall == ttrue)).all(1).mean(),
            by_slot_width=(width == wtrue).mean(0).tolist(),
            xy_med_p90_mm=np.percentile(xyerr, [50, 90]).tolist(),
            nominal_xy_med_p90_mm=np.percentile(
                np.linalg.norm(
                    Y[:, :, 2:]
                    - [[-170, -150], [-170, 150], [-340, -150], [-340, 150]],
                    axis=-1,
                ),
                [50, 90],
            ).tolist(),
        )
    print(json.dumps(out, indent=2))
    Path("geometry.json").write_text(json.dumps(out, indent=2) + "\n")
    # Final calibration uses only the training subset. Static joint limits are common to all scenes.
    limits = np.array(
        [
            json.loads(Path("meta/" + k + ".json").read_text())["actuator_limits"]
            for k in names
        ]
    )
    assert np.allclose(limits, limits[0])
    models = [
        Ridge(alpha=1.0).fit(X[:, s].reshape(len(X), -1), Y[:, s]) for s in range(4)
    ]
    np.savez(
        "calibration.npz",
        coef=[m.coef_ for m in models],
        bias=[m.intercept_ for m in models],
        limits=limits[0],
    )
