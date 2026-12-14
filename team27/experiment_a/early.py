"""Post hoc training analysis. Rank three entire scripts using their first 80 controls.

The 64 sets of end outcomes are reused from Experiment B. Predicted rankings
see only the initial pair and the proposed controls. The separately reported
observed-image diagnostic cannot run in the deployed controller.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from assignment.training.data.signals import scene_split

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
sys.path.insert(0, str(TEAM))
LABELS = ["full", "original_pose", "no_width_order"]
SCENES = [s for s in range(416000, 416200) if scene_split(s) == "train"][:64]
SPEC = json.loads((TEAM / "ablate.json").read_text())
assert SPEC["full"] == json.loads((TEAM / "final.json").read_text())
N_BLOCKS = 16


def record(scene):
    from release_screen import view
    from controller import VisualScript
    from assignment.training.data.task import StackTaskEnv, TaskConfig

    frames, actions = [], []
    task = TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False)
    for key in LABELS:
        env = StackTaskEnv(task, scene)
        try:
            env.reset(("init", scene))
            env.env.resolution = 128
            first = view(env)
            if not frames:
                frames.append(first)
            np.testing.assert_array_equal(first, frames[0])
            c = SPEC[key].copy()
            policy = VisualScript(
                "assets/sharpa-size-grasps.json", TEAM / c.pop("calibration"), **c
            )
            seq = policy.plan(first)[:N_BLOCKS]
            actions.append(seq.reshape(N_BLOCKS, 125))
            for a in seq.reshape(-1, 25):
                _, _, done, stop, _ = env.step(a)
                assert not done and not stop
            frames.append(view(env))
        finally:
            env.close()
    return np.stack(frames), np.stack(actions)


def prepare_goal(cache):
    from prepare_goal import fetch

    index_file = fetch(
        cache / "index.json",
        "derived/jepa-cache-4cube-20k/index.json",
        "d46a8e9fdbf5c46c8ee6ec7acb4849bf115e91aa1d5d61e1869a87b31d45abf6",
        5592495,
    )
    data = fetch(
        cache / "latents.f16",
        "derived/latents-smwm-c3/latents.f16",
        "20063de887f4fdbf0eaaee91d5ed95fc3cba6f624f42953806af936c2af20a39",
        38000001,
    )
    src = json.loads(index_file.read_text())["episodes"]
    with np.load(HERE / "goal.npz") as d:
        goals = d["source_scene"].tolist()
    assert len(set(goals)) == 45 and set(goals).isdisjoint(SCENES)
    records = [row for row in src[:240] if row["scene_seed"] in goals]
    assert [r["scene_seed"] for r in records] == goals
    assert all(r["split"] == "train" and r["length"] > N_BLOCKS for r in records)
    latents = np.memmap(
        data, mode="r", dtype=np.float16, shape=(src[240]["start"], 192)
    )
    return latents[[r["start"] + N_BLOCKS for r in records]].astype(np.float32).mean(0)


def collect(args):
    goal = prepare_goal(args.cache)
    with ProcessPoolExecutor(args.workers) as pool:
        results = []
        for pair in pool.map(record, SCENES):
            results.append(pair)
            if len(results) % 8 == 0:
                print(len(results), "of", len(SCENES), flush=True)
    frames, actions = map(np.stack, zip(*results))
    np.savez_compressed(
        args.inputs,
        scenes=SCENES,
        labels=LABELS,
        goal=goal,
        frames=frames,
        actions=actions,
    )


def choose(args):
    import torch
    from rank_release import load_model

    torch.set_num_threads(2)
    with np.load(HERE / "goal.npz", allow_pickle=False) as d:
        model, mean, std = load_model(args.model, d)
    with np.load(args.inputs, allow_pickle=False) as d:
        assert d["scenes"].tolist() == SCENES and d["labels"].tolist() == LABELS
        acts, images, target = d["actions"], d["frames"], torch.from_numpy(d["goal"])
    assert (
        acts.shape == (64, 3, 16, 125)
        and abs(acts).max() <= 1
        and images.shape == (64, 4, 128, 256, 3)
    )
    rows = []
    with torch.inference_mode():
        for s, a, f in zip(SCENES, acts, images, strict=True):
            ctx = model.encode(torch.from_numpy(f[:1])[None]).expand(3, -1, -1)
            act = model.action_encoder(torch.from_numpy((a - mean) / std))
            pred = model.rollout(ctx, act, N_BLOCKS)[:, -1]
            dist = (pred - target).square().sum(-1)
            # Privileged counterfactual diagnostic, kept separate from selection.
            truth = model.encode(torch.from_numpy(f[1:])[:, None])[:, 0]
            true_dist = (truth - target).square().sum(-1)
            for j in range(1, 3):
                if np.array_equal(a[0], a[j]):
                    np.testing.assert_array_equal(f[1], f[j + 1])
                    assert abs(float(dist[0] - dist[j])) < 0.001
                    dist[j] = dist[0]
                    true_dist[j] = true_dist[0]
            rows.append(
                dict(
                    scene=s,
                    variable=bool(np.any(a != a[:1])),
                    predicted_distance=dist.tolist(),
                    image_distance=true_dist.tolist(),
                    predicted=int(dist.argmin()),
                    image=int(true_dist.argmin()),
                )
            )
    args.choices.write_text(json.dumps(rows, indent=1) + "\n")


def score(args):
    rows = json.loads(args.choices.read_text())
    assert [r["scene"] for r in rows] == SCENES
    for row in rows:
        for key in ("predicted", "image"):
            x = np.asarray(row[key + "_distance"])
            assert (
                x.shape == (3,) and np.isfinite(x).all() and row[key] == int(x.argmin())
            )
    picks = np.array([r["predicted"] for r in rows])
    images = np.array([r["image"] for r in rows])
    variable = np.array([r["variable"] for r in rows], dtype=bool)
    summary = dict(
        n=len(rows),
        variable=int(variable.sum()),
        agreement_on_variable=int(((images == picks) & variable).sum()),
        choices=np.bincount(picks, minlength=3).tolist(),
        image_choices=np.bincount(images, minlength=3).tolist(),
    )
    if args.predictions_only:
        print(summary)
        return
    data = json.loads((TEAM / "outputs/train_records.json").read_text())["ablate"]
    assert data["options"] == SPEC
    outcomes = {(r["scene"], r["name"]): r for r in data["rows"]}
    for key in ("peak", "success", "last"):
        y = np.array(
            [[outcomes[(s, n)][key] for n in LABELS] for s in SCENES], dtype=float
        )
        ranked = y[np.arange(len(rows)), picks]
        actual = y[np.arange(len(rows)), images]
        diff = ranked - y[:, 0]
        boot = np.random.default_rng(8).choice(diff, (5000, len(rows))).mean(1)
        summary[key] = dict(zip(LABELS, y.mean(0).tolist()))
        summary[key].update(
            predicted=ranked.mean(),
            image=actual.mean(),
            best=y.max(1).mean(),
            uniform=y.mean(),
            different=int(np.ptp(y, axis=1).astype(bool).sum()),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            ci=np.percentile(boot, [2.5, 97.5]).tolist(),
        )
    print(json.dumps(summary, indent=2))
    args.results.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["collect", "choose", "score"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--inputs", type=Path, default=HERE / "early.npz")
    p.add_argument(
        "--model", type=Path, default=Path("checkpoints/jepa/smwm-c3/model.pt")
    )
    p.add_argument("--choices", type=Path, default=HERE / "early_choices.json")
    p.add_argument("--results", type=Path, default=HERE / "early_summary.json")
    p.add_argument("--predictions-only", action="store_true")
    args = p.parse_args()
    {"collect": collect, "choose": choose, "score": score}[args.mode](args)
