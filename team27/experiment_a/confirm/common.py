"""Shared checks for the 48-scene, three-way experiment."""
from pathlib import Path
import hashlib
import json
import numpy as np
from assignment.training.data.signals import scene_split

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[1]
GOAL = HERE.parent / 'goal.npz'
OFFSETS = [0, -7, 7]
SCENES = [s for s in range(414000, 414200) if scene_split(s) == 'train'][:48]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config():
    cfg = json.loads((TEAM / 'final.json').read_text())
    if len(cfg) == 1 and isinstance(next(iter(cfg.values())), dict) and 'calibration' in next(iter(cfg.values())):
        cfg = next(iter(cfg.values()))
    name = cfg.get('calibration', 'calibration.npz')
    if Path(name).name != name:
        raise ValueError('Use a calibration basename in final.json')
    return dict(calibration=name) | cfg


def provenance():
    cfg = config()
    return dict(config=cfg, calibration_sha256=digest(TEAM / cfg['calibration']),
                goal_sha256=digest(GOAL), offsets_mm=OFFSETS)


def check_actions(actions):
    """The only differences must be five wrist Z increments in the future."""
    assert actions.shape == (3, 7, 125) and np.max(np.abs(actions)) <= 1.
    raw = actions.reshape(3, 35, 25)
    delta = raw[1:] - raw[0]
    changed = np.flatnonzero(delta[0, :, 2])
    assert len(changed) == 5 and 10 <= changed[0] < 15 and np.all(np.diff(changed) == 1)
    assert np.count_nonzero(delta) == 10
    np.testing.assert_allclose(delta[:, changed, 2] * 15, [[-1.4]*5, [1.4]*5], atol=1e-6)


def inputs(folder):
    manifest = json.loads((folder / 'artifacts.json').read_text())
    assert manifest == dict(**provenance(), inputs_sha256=digest(folder / 'branches.npz'))
    with np.load(folder / 'branches.npz', allow_pickle=False) as data:
        frames, actions = data['frames'], data['actions']
        ids, steps = data['train_scene'], data['decision_step']
    assert ids.tolist() == SCENES and steps.shape == (48,) and np.all(steps % 5 == 0)
    assert frames.shape == (48, 3, 128, 256, 3) and frames.dtype == np.uint8
    assert actions.shape == (48, 3, 7, 125) and actions.dtype == np.float32
    for options in actions:
        check_actions(options)
    return frames, actions, steps


def join_results(folder, steps, distances):
    """Compute all decisions before reading outcomes, then score matched rows."""
    assert distances.shape == (48, 3) and np.isfinite(distances).all() and distances.min() >= 0
    chosen = distances.argmin(axis=1)
    rows = json.loads((folder / 'pairs.json').read_text())
    assert [row['train_scene'] for row in rows] == SCENES
    for i, row in enumerate(rows):
        assert row['decision_step'] == steps[i] and len(row['options']) == 3
        for option in row['options']:
            assert 0 <= option['last'] <= option['peak'] <= 4
            assert steps[i] < option['steps'] <= 1795
            if option['held']:
                assert option['last'] == 4
        row.update(distances=distances[i].tolist(), chosen=int(chosen[i]))
    report = dict(n=len(rows), goal_examples=45, offsets_mm=OFFSETS,
                  choices=np.bincount(chosen, minlength=3).tolist())
    for key in ('peak', 'held', 'last'):
        y = np.asarray([[o[key] for o in row['options']] for row in rows], dtype=float)
        ranked = y[np.arange(len(rows)), chosen]
        delta = ranked - y[:, 0]
        samples = np.random.default_rng(8).choice(delta, (5000, len(rows))).mean(axis=1)
        report[key] = dict(
            default=y[:, 0].mean(), lower=y[:, 1].mean(), higher=y[:, 2].mean(),
            ranked=ranked.mean(), uniform_expected=y.mean(), oracle_bound=y.max(axis=1).mean(),
            different=int((y.max(axis=1) != y.min(axis=1)).sum()),
            wins=int((delta > 0).sum()), losses=int((delta < 0).sum()), delta=delta.mean(),
            delta_ci95=np.percentile(samples, [2.5, 97.5]).tolist(),
        )
    return dict(report=report, episodes=rows)
