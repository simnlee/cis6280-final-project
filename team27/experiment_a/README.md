# Experiment A · Does the supplied world model improve the final release?

This is an offline Training-track comparison on 32 training scenes. The deployed controller
does not load this directory, run a world model or simulate alternatives.

| Selection | Mean peak boxes | Four held for 10 controls | Mean end count |
|---|---:|---:|---:|
| Default script, no ranking | 3.78125 | 18/32 | 3.0625 |
| Always lower | 3.75000 | 13/32 | 2.4375 |
| Stage 4 world model | 3.78125 | 18/32 | 3.0625 |
| Best outcome per pair, separately for each metric | 3.78125 | 19/32 | 3.09375 |

The model chose the default in 31 scenes. Its single switch left every metric unchanged.
Only one pair differed in peak count and the default won it. Even perfect selection
could not improve the observed mean peak over the default. The sample provides little
evidence about ranking when there are more useful alternatives.

## Method

1. Take the first 32 training seeds in [400400, 400600). Generate the unmodified
   `VisualScript` plan from the initial two RGB images. Keep the 6 mm nominal gap
   or lower only the last release by 4 mm. Subtract `0.004 / (5 × 0.015)` from the
   normalized wrist Z command on each of the final five descent controls. Timing
   and subsequent increments stay unchanged, so the retreat also ends 4 mm lower.
2. At the start of the first affected block, use three tiled frames, two shared
   historical action blocks and five proposed blocks per option. Each block is
   five 25-D controls. Normalize each control with the checkpoint's action mean
   and standard deviation. Roll the frozen model forward five blocks (2.5 s),
   and minimize squared distance from the last predicted embedding to one common
   goal. Ties favor the default.
3. For the goal, filter the first 240 entries of the course latent index to the
   193 training trajectories. Use training metadata to locate the fourth
   `placement` event after excluding events marked `unsettled`. Select the first
   cached frame at or after that event when available. Average the 45 resulting
   192-D embeddings in float32. No paired scene contributed to this prototype.
4. Measure outcomes independently by running each option from a fresh reset of
   the same scene, with the course four-box target and 1,795 controls or earlier
   termination. Rank before reading the paired labels. `peak` is maximum
   `info['placed']`, `held` is the simulator's success flag, and `last` is final
   `info['count']`. The JSON also records the uniform-choice expectation and the
   percentile interval from 5,000 paired resamples of ranked minus default (seed 8).

## Replay without simulation

Run from the upstream course checkout at `9540172640099ac764e3eeca52d09265dbb018fb`.
Set `TEAM` to the directory containing `controller.py`. The cached replay uses
Python 3.10+, NumPy and CPU PyTorch. The original scoring used 3.10, 1.26.4
and 2.2.2 respectively. The only download needed is the
[staff Stage 4 model](https://huggingface.co/YongYong/cis6280-stack-world-models-v2/tree/main/jepa/smwm-c3)
(73 MB). Skip the download if already present.

```bash
export TEAM=/absolute/path/to/team27
export PYTHONPATH="$PWD"
A="$TEAM/experiment_a"
RUN=$(mktemp -d)
WM=checkpoints/jepa/smwm-c3/model.pt
mkdir -p "$(dirname "$WM")"
test -f "$WM" || curl -fLsS --retry 3 -o "$WM" \
  https://huggingface.co/YongYong/cis6280-stack-world-models-v2/resolve/main/jepa/smwm-c3/model.pt
python "$A/rank_release.py" --model "$WM" --out "$RUN/ranking.json"
python - "$A/ranking.json" "$RUN/ranking.json" <<'PY'
import json, sys
a, b = [json.load(open(f)) for f in sys.argv[1:]]
assert a['report'] == b['report']
assert [r['chosen'] for r in a['episodes']] == [r['chosen'] for r in b['episodes']]
print('All 32 choices and summary metrics match.')
PY
```

`branches.npz` packs the original paired inputs losslessly. `release.log` and
`pairs.json` record both outcomes. `goal.npz` holds the common goal, source
indices and normalization constants. The ranker checks these constants against
the model and verifies the checkpoint digest. `ranking.json` contains the original
scores, decisions and summary. The replay reproduced that file byte for byte on
the original CPU environment. Floating-point distances may vary on other machines.

## Optional rebuild from source

Use the variables above. The first command uses curl byte ranges to fetch about
56 MB from the [course dataset](https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2).
It checks file lengths, hashes and train membership. The second command needs the
course MuJoCo environment and hand assets. The original rollouts used Python 3.12,
MuJoCo 3.13.0 and NumPy 2.5.3 on macOS. On headless Linux configure the course
renderer first. Rendering and physics differences may affect regenerated labels.

```bash
python "$A/prepare_goal.py" --cache "$RUN/data" --out "$RUN/goal.npz"
python "$A/release_screen.py" --workers 4 --out "$RUN" > "$RUN/release.log"
python "$A/rank_release.py" --model "$WM" --goal "$RUN/goal.npz" \
  --inputs "$RUN" --out "$RUN/rebuilt.json"
```
