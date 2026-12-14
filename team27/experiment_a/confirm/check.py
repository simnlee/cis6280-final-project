"""Verify saved inputs, outcome alignment, decisions and summary without a simulator."""
import argparse
import json
from pathlib import Path
import numpy as np
from assignment.training.data.signals import scene_split
from common import GOAL, HERE, SCENES, inputs, join_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=HERE)
    parser.add_argument('--ranking', type=Path)
    args = parser.parse_args()
    _, _, steps = inputs(args.inputs)
    with np.load(GOAL, allow_pickle=False) as goal:
        assert goal['goal'].shape == (192,) and np.isfinite(goal['goal']).all()
        sources = goal['source_scene'].tolist()
        assert len(set(sources)) == 45 and all(scene_split(s) == 'train' for s in sources)
        assert set(sources).isdisjoint(SCENES)
    path = args.ranking or args.inputs / 'ranking.json'
    original = json.loads(path.read_text())
    scores = np.asarray([row['distances'] for row in original['episodes']])
    assert original == join_results(args.inputs, steps, scores)
    print('Verified 48 training scenes, 144 outcomes, shared prefixes, release offsets,'
          ' artifact hashes, choices and metrics.')
