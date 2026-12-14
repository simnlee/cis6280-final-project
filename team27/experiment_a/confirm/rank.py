"""Replay the supplied five-block world model on the stored three-way branches."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

from common import HERE, GOAL, SCENES, inputs, join_results

sys.path.insert(0, str(HERE.parent))
from rank_release import load_model


@torch.inference_mode()
def rank(model, mean, std, goal, frames, actions):
    context = model.encode(torch.from_numpy(frames)[None]).expand(3, -1, -1)
    normalized = torch.from_numpy((actions - mean) / std)
    pred = model.rollout(context, model.action_encoder(normalized), 5)
    return (pred[:, -1] - goal).square().sum(-1).numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('checkpoints/jepa/smwm-c3/model.pt'))
    parser.add_argument('--inputs', type=Path, default=HERE)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    frames, actions, steps = inputs(args.inputs)
    with np.load(GOAL, allow_pickle=False) as data:
        assert len(data['source_scene']) == 45 and not set(SCENES).intersection(data['source_scene'])
        model, mean, std = load_model(args.model, data)
        goal = torch.from_numpy(data['goal'])
    scores = np.stack([rank(model, mean, std, goal, f, a)
                       for f, a in zip(frames, actions, strict=True)])
    result = join_results(args.inputs, steps, scores)
    path = args.out or args.inputs / 'ranking.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    print(json.dumps(result['report'], indent=2))
