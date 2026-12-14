"""Three final release heights on a disjoint training sample, for offline scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path
import sys
import numpy as np
from assignment.training.data.task import StackTaskEnv, TaskConfig
from common import HERE, OFFSETS, SCENES, TEAM, check_actions, digest, provenance

sys.path.insert(0, str(HERE.parent))
from release_screen import VisualScript, save_pairs, view


def variants(frame, cfg):
    kwargs = cfg.copy()
    calibration = TEAM / kwargs.pop('calibration')
    controller = VisualScript('assets/sharpa-size-grasps.json', calibration, **kwargs)
    base = controller.plan(frame)
    z = base.reshape(-1, 25)[:, 2]
    end = np.flatnonzero(z < -1e-6)[-1].item() + 1
    assert np.all(z[end-5:end] < 0)
    b = (end - 5) // 5
    assert 2 <= b <= len(base)-5
    actions = np.stack([base.copy() for _ in OFFSETS])
    for plan, mm in zip(actions[1:], OFFSETS[1:]):
        plan.reshape(-1, 25)[end-5:end, 2] += mm / (5 * 15.)
    assert np.all(actions[:, :b] == base[:b]) and np.abs(actions).max() <= 1
    check_actions(actions[:, b-2:b+5].reshape(3, 7, 125))
    return actions, b


def simulate(seed, cfg):
    frames, outcomes = [], []
    task = TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False)
    for j in range(3):
        env = StackTaskEnv(task, seed)
        try:
            env.reset(('init', seed))
            env.env.resolution = 128
            if j == 0:
                plans, b = variants(view(env), cfg)
            commands = plans[j].reshape(-1, 25)
            peak = 0
            for t in range(task.horizon):
                if j == 0 and t in (5*b-10, 5*b-5, 5*b):
                    frames.append(view(env))
                action = commands[t] if t < len(commands) else np.zeros(25, np.float32)
                _, _, done, truncated, info = env.step(action)
                peak = max(peak, info['placed'])
                if done or truncated:
                    break
            assert t >= 5*b
            outcomes.append(dict(peak=int(peak), held=bool(info['success']),
                                 last=int(info['count']), steps=t+1))
        finally:
            env.close()
    row = dict(train_scene=seed, decision_step=5*b, options=outcomes)
    return row, np.stack(frames), plans[:, b-2:b+5].reshape(3, 7, 125)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    manifest = provenance()
    print('Configuration', manifest['config'], flush=True)
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(simulate, SCENES, repeat(manifest['config'])):
            results.append(result)
            print(f'{len(results)}/{len(SCENES)}', json.dumps(result[0]), flush=True)
    assert provenance() == manifest
    save_pairs(args.out, results)
    manifest['inputs_sha256'] = digest(args.out / 'branches.npz')
    (args.out / 'artifacts.json').write_text(json.dumps(manifest, indent=2) + '\n')
