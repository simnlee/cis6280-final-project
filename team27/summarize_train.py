"""Validate runs, save compact per-scene rows, and report paired train results."""

import json
from pathlib import Path

import numpy as np

TEAM = Path(__file__).resolve().parent
EXPERIMENTS = [
    ("train_heights", "heights", 410000, 36),
    ("tall", "tall", 410200, 26),
    ("selection", "selection", 412000, 42),
    ("refine", "refine", 413000, 44),
    ("ablate", "ablate", 416000, 64),
]


def pack():
    from assignment.training.data.signals import scene_split

    root = TEAM / "outputs"
    path = root / "train_records.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    for name, file, start, n in EXPERIMENTS:
        spec = json.loads((TEAM / (file + ".json")).read_text())
        seeds = []
        i = start
        while len(seeds) < n:
            if scene_split(i) == "train":
                seeds.append(i)
            i += 1
        if (root / name).is_dir():
            rows = []
            for s in seeds:
                for label, kwargs in spec.items():
                    item = json.loads((root / name / f"{label}-{s}.json").read_text())
                    assert (
                        item["name"] == label
                        and item["scene"] == s
                        and item["options"] == kwargs
                    )
                    del item["options"]
                    rows.append(item)
            result[name] = dict(options=spec, rows=rows)
        assert result[name]["options"] == spec
        rows = result[name]["rows"]
        assert [(r["scene"], r["name"]) for r in rows] == [
            (s, k) for s in seeds for k in spec
        ]
        assert all(
            0 <= r["last"] <= r["peak"] <= 4
            and r["steps"] <= 1795
            and (not r["success"] or r["last"] == 4)
            for r in rows
        )
    path.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    return result


def summarize(records):
    output = {}
    for name, exp in records.items():
        table = {}
        for key in exp["options"]:
            rows = [r for r in exp["rows"] if r["name"] == key]
            table[key] = np.array(
                [[r["peak"], r["last"], int(r["success"])] for r in rows]
            )
        ref = next(iter(table))
        output[name] = {}
        for key, v in table.items():
            diff = v - table[ref]
            idx = np.random.default_rng(27).integers(0, len(v), size=(5000, len(v)))
            output[name][key] = dict(
                n=len(v),
                peak=v[:, 0].mean(),
                end=v[:, 1].mean(),
                held=int(v[:, 2].sum()),
                reached=int((v[:, 0] == 4).sum()),
                reference=ref,
                peak_delta_ci=np.percentile(diff[idx, 0].mean(1), [2.5, 97.5]).tolist(),
                hold_delta_ci=np.percentile(diff[idx, 2].mean(1), [2.5, 97.5]).tolist(),
                held_wins=int((diff[:, 2] > 0).sum()),
                held_losses=int((diff[:, 2] < 0).sum()),
            )
            print(name, key, len(v), v.mean(0).round(4), flush=True)
    (TEAM / "outputs/train_summary.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )


if __name__ == "__main__":
    summarize(pack())
