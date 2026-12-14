# Experiment A · Final controller

Compare three release heights on the first 48 training scenes beginning at
414000. Load the calibration and controller arguments from [final.json](../../final.json).
The default action sequence comes from the initial two RGB views. For the other
two candidates, adjust each of the last five downward wrist Z commands by
−7/75 or +7/75 in normalized units (15 mm per unit per control). The release and
retreat end 7 mm lower or higher. Every earlier command and the timing are
identical. The decision occurs at the beginning of the first affected block.

For each scene, reset the course environment separately for all three candidates.
Use a 1,795-control horizon and four-box target. Store the three common camera
pairs, two prior action blocks and five proposed blocks. The [same frozen
Stage 4 model and 45-example goal](../README.md) rank the three proposals by
terminal squared latent distance after five blocks. Candidate order is default,
lower, higher. The first minimum wins. Only after selecting all 48 choices does
the analysis load outcomes. Compare ranked against always default using mean
peak, four-box hold success, and end count. The paired percentile intervals use
5,000 resamples of 48 scenes with replacement (seed 8). The oracle selects
the best observed candidate independently for each metric.

Run from the course checkout with the environments from the [parent instructions](../README.md).
Set `TEAM` to the submission root, `SIM` to the MuJoCo Python interpreter and
`WM` to the staff `jepa/smwm-c3/model.pt`. Use CPU PyTorch for ranking.

```bash
export PYTHONPATH="$PWD"
C="$TEAM/experiment_a/confirm"
RUN=$(mktemp -d)
"$SIM" "$C/collect.py" --workers 6 --out "$RUN"
python "$C/rank.py" --model "$WM" --inputs "$RUN"
python "$C/check.py" --inputs "$RUN"
```

`branches.npz` stores the model inputs, `artifacts.json` the configuration and
file hashes, `pairs.json` the original three outcomes per scene, and
`ranking.json` the distances, choices, outcomes and summary. To check and replay
the archived run without rerunning physics, use the commands below. Small
floating-point differences between CPU builds can affect distances.

```bash
python "$C/check.py"
python "$C/rank.py" --model "$WM" --out "$RUN/replay.json"
python "$C/check.py" --ranking "$RUN/replay.json"
python - "$C/ranking.json" "$RUN/replay.json" <<'PY'
import json, sys
a, b = [json.load(open(p)) for p in sys.argv[1:]]
assert a['report'] == b['report']
assert [r['chosen'] for r in a['episodes']] == [r['chosen'] for r in b['episodes']]
PY
```

This comparison uses the training split only. The deployed controller never
imports the experiment or its artifacts.
