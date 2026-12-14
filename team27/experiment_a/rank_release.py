"""Offline ranking of the same two proposals. Only evaluation uses physics labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.signals import scene_split
from assignment.training.training.jepa import JEPAConfig, StackJEPA

HERE = Path(__file__).resolve().parent
MODEL_SHA256 = '26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa'


def load_model(path, goal_data):
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError('Expected the released Stage 4 jepa/smwm-c3/model.pt checkpoint.')
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = StackJEPA(JEPAConfig(**state['config']))
    model.load_state_dict(state['state_dict'])
    stats = []
    for key in ('action_mean', 'action_std'):
        values = np.asarray(state['info'][key], np.float32).reshape(25)
        np.testing.assert_array_equal(values, goal_data[key])
        stats.append(np.tile(values, 5))
    return model.eval(), *stats


@torch.inference_mode()
def rank(model, mean, std, goal, frames, actions):
    """Compare terminal squared distances. The first proposal wins a tie."""
    assert frames.shape == (3, 128, 256, 3) and actions.shape == (2, 7, 125)
    assert np.array_equal(actions[0, :2], actions[1, :2])
    z = model.encode(torch.from_numpy(frames)[None]).expand(2, -1, -1)
    normalized = torch.from_numpy((actions - mean) / std)
    pred = model.rollout(z, model.action_encoder(normalized), 5)
    return (pred[:, -1] - goal).square().sum(-1).numpy()


def summarize(rows, n_goal):
    choices = np.array([r['chosen'] for r in rows])
    report = dict(n=len(rows), goal_examples=n_goal, choose_lower=int(choices.sum()))
    for key in ('peak', 'held', 'last'):
        y = np.array([[o[key] for o in r['options']] for r in rows], dtype=float)
        ranked = y[np.arange(len(rows)), choices]
        diff = ranked - y[:, 0]
        samples = np.random.default_rng(8).choice(diff, (5000, len(rows))).mean(axis=1)
        report[key] = dict(
            default=y[:, 0].mean(), lower=y[:, 1].mean(), uniform_expected=y.mean(),
            ranked=ranked.mean(), oracle_bound=y.max(axis=1).mean(),
            different=int((y[:, 0] != y[:, 1]).sum()),
            wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
            delta_ci95=np.percentile(samples, [2.5, 97.5]).tolist(),
        )
    return report


def evaluate(args):
    torch.set_num_threads(4)
    with np.load(args.goal, allow_pickle=False) as data:
        model, mean, std = load_model(args.model, data)
        goal = torch.from_numpy(data['goal'])
        examples = data['source_scene']
    with np.load(args.inputs / 'branches.npz', allow_pickle=False) as data:
        frames, actions = data['frames'], data['actions']
        scenes, steps = data['train_scene'], data['decision_step']
    expected = [s for s in range(400400, 400600) if scene_split(s) == 'train'][:32]
    assert scenes.tolist() == expected and not set(scenes).intersection(examples)
    assert len(examples) == 45 and all(scene_split(int(s)) == 'train' for s in examples)
    distances = np.stack([rank(model, mean, std, goal, f, a)
                          for f, a in zip(frames, actions, strict=True)])
    assert distances.shape == (32, 2) and np.isfinite(distances).all()
    choices = distances.argmin(axis=1)

    # The choices are final before reading either branch's outcome.
    rows = json.loads((args.inputs / 'pairs.json').read_text())
    for i, (row, choice) in enumerate(zip(rows, choices, strict=True)):
        assert row['train_scene'] == scenes[i] and row['decision_step'] == steps[i]
        row.update(distances=distances[i].tolist(), chosen=int(choice))
    report = summarize(rows, len(examples))
    print(json.dumps(report, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(report=report, episodes=rows), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('checkpoints/jepa/smwm-c3/model.pt'))
    parser.add_argument('--goal', type=Path, default=HERE / 'goal.npz')
    parser.add_argument('--inputs', type=Path, default=HERE)
    parser.add_argument('--out', type=Path, required=True)
    evaluate(parser.parse_args())
