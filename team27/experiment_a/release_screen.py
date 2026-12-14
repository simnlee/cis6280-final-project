"""Offline training split only. Simulate both final releases from identical starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from assignment.training.data.signals import scene_split
from assignment.training.data.task import StackTaskEnv, TaskConfig

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM))
from controller import VisualScript


def variants(frame):
    controller = VisualScript('assets/sharpa-size-grasps.json', TEAM / 'calibration.npz')
    default = controller.plan(frame)
    # The last five downward controls can straddle a 5-control block boundary.
    end = np.flatnonzero(default.reshape(-1, 25)[:, 2] < -1e-6)[-1].item() + 1
    block = (end - 5) // 5
    lower = default.copy()
    lower.reshape(-1, 25)[end-5:end, 2] -= 0.004 / (5 * 0.015)
    assert 2 <= block <= len(default) - 5 and np.abs(lower).max() <= 1
    assert np.array_equal(default[:block], lower[:block])
    return np.stack([default, lower]), block


def view(env):
    return np.concatenate(list(env.env.render()), axis=1)


def simulate(seed):
    outcomes, frames = [], []
    task = TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False)
    for option in (0, 1):
        env = StackTaskEnv(task, seed)
        try:
            env.reset(('init', seed))
            env.env.resolution = 128
            if option == 0:
                actions, b = variants(view(env))
            plan = actions[option].reshape(-1, 25)
            peak = 0
            for t in range(task.horizon):
                if option == 0 and t in (5*b-10, 5*b-5, 5*b):
                    frames.append(view(env))
                command = plan[t] if t < len(plan) else np.zeros(25, np.float32)
                _, _, done, truncated, info = env.step(command)
                peak = max(peak, info['placed'])
                if done or truncated:
                    break
            outcomes.append(dict(peak=int(peak), last=int(info['count']), held=bool(info['success'])))
        finally:
            env.close()
    assert len(frames) == 3
    row = dict(train_scene=seed, decision_step=5*b, options=outcomes)
    return row, np.stack(frames), actions[:, b-2:b+5].reshape(2, 7, 125)


def save_pairs(out, results):
    rows, frames, actions = zip(*results)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'branches.npz', frames=np.stack(frames), actions=np.stack(actions),
                        train_scene=[r['train_scene'] for r in rows],
                        decision_step=[r['decision_step'] for r in rows])
    (out / 'pairs.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    seeds = [s for s in range(400400, 400600) if scene_split(s) == 'train'][:32]
    with ProcessPoolExecutor(args.workers) as pool:
        results = []
        for result in pool.map(simulate, seeds):
            print(result[0], flush=True)
            results.append(result)
        save_pairs(args.out, results)
