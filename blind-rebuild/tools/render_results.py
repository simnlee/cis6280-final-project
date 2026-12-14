"""Generate a self-contained local results explorer from the checked records."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
base = ROOT / "results"
data = json.loads((base / "summary.json").read_text())
with (base / "scenes.csv").open() as f:
    records = list(csv.DictReader(f))
assert len(records) == 100
assert len(set(x["scene_seed"] for x in records)) == 100
rows = []
for x in records:
    outcomes = [
        [
            int(x[f"max_placed_s{seed}"]),
            int(x[f"final_count_s{seed}"]),
            x[f"success_s{seed}"] == "True",
        ]
        for seed in (0, 2, 3)
    ]
    rows.append([int(x["scene_seed"]), outcomes, float(x["original_mean_peak"])])
assert (
    sum(t[0] for _, outcomes, _ in rows for t in outcomes) / 300
    == data["rebuilt"]["mean_boxes"]
)
template = (ROOT / "tools/results.html.in").read_text()
doc = template.replace("@@DATA@@", json.dumps(data, separators=(",", ":"))).replace(
    "@@ROWS@@", json.dumps(rows, separators=(",", ":"))
)
(ROOT / "Results.html").write_text(doc)
