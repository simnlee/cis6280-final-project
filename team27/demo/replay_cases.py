"""Extract selected RGB frames from evaluator videos for a qualitative illustration.

Run only after validation. Scene IDs select two cases to illustrate after
scoring. The controller and its inputs are identical to the validation run.
"""

from pathlib import Path
import argparse
import json
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
SAMPLES = {101945: [800, 900, 1400], 102626: [1310, 1320, 1350]}


def read(path):
    return json.loads(path.read_text())


def extract(source, out):
    official = [read(f) for f in (HERE.parent / "outputs/validation").glob("*.json")]
    (zero,) = [d for d in official if d["sample_seed"] == 0]
    index = {r["scene_seed"]: r for r in zero["episodes"]}
    assert len(index) == 300
    out.mkdir(exist_ok=True, parents=True)
    for s, steps in SAMPLES.items():
        (raw,) = source.glob(f"*.seed{s}-n1-*.json")
        (video,) = (source / "videos").glob(f"*.s{s}.mp4")
        d = read(raw)
        for k in ["kind", "sample_seed", "config", "task", "split", "code"]:
            assert d[k] == zero[k]
        (row,) = d["episodes"]
        assert row["scene_seed"] == s
        assert all(
            row[k] == index[s][k] for k in row if k not in ("seconds", "agent_s")
        )
        shutil.copyfile(raw, out / f"replay-{s}.json")
        for t in steps:
            assert t % 5 == 0
            path = out / f"{s}-{t}.png"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(video),
                    "-vf",
                    f"select=eq(n\\,{t // 5})",
                    "-frames:v",
                    "1",
                    "-y",
                    str(path),
                ],
                check=True,
            )
            assert path.stat().st_size > 0
        print(
            "Matched official episode",
            s,
            "with peak",
            row["max_placed"],
            "end",
            row["final_count"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "replays")
    args = p.parse_args()
    extract(args.source, args.out)
