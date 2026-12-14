# A fresh Code as Policies controller, trained on 200 layouts

The question is whether a new coding session can produce a policy that generalizes from 200 layouts to the remaining 100. This diagnostic uses the public validation pool. Keep it separate from the course submission.

## Experimental boundary

```text
300 public validation layouts in course order
 ├─ first 200  →  teacher recordings  →  fresh coding session  →  frozen policy
 └─ last 100   →  separate evaluator  ←─────────────────────────────────┘
                   3 runs per layout  →  100 independent layout units
```

- [Split manifest](records/split.json) was saved before any demonstrations were collected. The default course scene enumeration determines the split. Its SHA-256 is `a026d5298f790d53ce73fe116ec0148235ec00711119ad8204a22273d8a6c054`. Development uses IDs 100035 through 102221, and evaluation uses 102222 through 103240, with gaps because the course filters by split.
- [Collection](tools/record.py) uses the course's nominal scripted teacher with recovery. It can read simulator state to produce demonstrations. Each of the first 200 layouts produced one new trajectory. The student receives tiled RGB at five-control intervals, commanded actions, robot proprioception, target limits and action scales. It receives no scene IDs, object poses, object dimensions, success labels, seeds, goal images, teacher implementation or earlier controller files. Each [receipt](records/development.json) records the actual scene ID and file hash outside the student's workspace.
- **Fresh session.** A first attempt using a different reference was interrupted and its scratch files discarded. A second coding agent started without thread history, with a new empty workspace. Its only method reference was [Liang et al., Code as Policies](https://arxiv.org/pdf/2209.07753). The development shell used [macOS sandbox restrictions](tools/create_room.sh), a Python environment without the course simulator, read-only demonstration access and no network. Its separate paper reader was instructed to open only the linked PDF. The agent could request physics tests on development indices 0–199 through a [restricted broker](tools/preview.py). The parent process handling the split had prior project context and did not supply a policy, control heuristics, training labels for boxes or earlier results.
- **Adaptation.** Liang et al. use language-model programs to compose perception and control APIs. The course exposes low-level camera frames and actuator increments. The coding agent must implement the missing primitives from the 200 examples, then compose them from a language instruction. This is a task-specific adaptation of the paper. The demonstrations are additional information relative to a paper-only, zero-example policy.
- **Freeze.** [seal.py](tools/seal.py) binds the runtime files, split, development receipts, course revision and scoring adapter by SHA-256. The reserved evaluator supplies only the tiled RGB pair to the policy at each step. Its adapter discards reset arguments, including the episode seed. No evaluation results go back to the coding agent.

## Measurement

The [scoring adapter](tools/score.py) calls the unmodified [course evaluator](https://github.com/GMLR-Penn/cis6280-final-project/blob/9540172640099ac764e3eeca52d09265dbb018fb/assignment/training/planning/evaluate.py) with only the agent factory replaced. It uses the last 100 layouts, target 4, horizon 1,795, two 128 × 128 RGB views, sample seeds 0, 2 and 3, and the default termination rules. This subset run cannot replace the required 300-scene validation report or the separate staff held-out evaluation.

The primary metric averages the largest connected, hand-free box count reached in each episode. The final count and ten-control hold rate measure lasting success. [Analysis](tools/analyze.py) verifies the complete episode lists. It averages the three sample seeds per layout, then bootstraps those 100 values 10,000 times for a percentile 95% interval. This describes variability across the sampled layouts. It does not capture variability across coding sessions, choices of split or renderers.

The original project had previously evaluated these public layouts. Blindness applies to this new builder and its selection process. A matched comparison with archived results is descriptive because the two controllers had different development data and procedures.

## Reproduce

Start with the [one-episode instructions](README.md#run-one-physics-episode) to prepare an isolated course copy. On GitHub the saved launch command uses a relative output path, and the isolated refit log omits machine-specific setup lines. The three evaluator reports, runtime files and freeze receipt match the local originals byte for byte.

Use a clean checkout of course commit `9540172640099ac764e3eeca52d09265dbb018fb` with its prescribed assets and Python environment. Keep the experiment directory separate. The local runs use macOS, Apple Silicon, Python 3.12, NumPy 2.5.3, MuJoCo 3.13.0 and PyTorch 2.14.0. Below, set `RUN` before moving to the course checkout.

```bash
export RUN="$PWD/blind-rebuild"
cd /path/to/clean-course
export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=cgl
python "$RUN/tools/seal.py"
python "$RUN/tools/score.py" --workers 6 --destination "$RUN/new-evaluation"
python "$RUN/tools/analyze.py" --results "$RUN/new-evaluation"
```

Use `MUJOCO_GL=egl` on a configured Linux GPU host. The recorded artifacts describe local rendering only. The optional `--original` argument to `analyze.py` takes a directory containing three archived full-validation reports. It is used only after the new run is complete.

## Refit the controller from the saved inputs

The original 1.1 GB `demonstrations.zip` remains local. For an independent refit, run the following from the prepared course checkout. Allow roughly 6 GB for newly generated demonstrations. Local physics and rendering can affect the new fit.

```bash
NEW="$(mktemp -d)"
cp -R "$RUN/tools" "$NEW/tools"
mkdir -p "$NEW/records" "$NEW/room/demonstrations"
python "$NEW/tools/record.py" val 3
python "$NEW/tools/seal.py" --collect-evidence
cp -R "$RUN/builder" "$NEW/room/work"
cd "$NEW/room/work"
python fit.py 200
python check.py
```

### Verify the original archive if available

The next block requires the original local ZIP. Its 200 entries were verified against the [receipts](records/development.json). The [methods note](builder/METHODS.md) records the language instruction and how the agent synthesized each function. The [reproduction log](records/reproduction.log) shows how a fresh copy of the fitter recovered all eight arrays.

```bash
python "$RUN/tools/verify_inputs.py" --archive
TEMP="$(mktemp -d)"
unzip -q "$RUN/demonstrations.zip" -d "$TEMP"
cp -R "$RUN/builder" "$TEMP/work"
cd "$TEMP/work"
python fit.py 200
python check.py
python - "$RUN/frozen/parameters.npz" <<'PY'
import sys
import numpy as np
with np.load(sys.argv[1]) as a, np.load('parameters.npz') as b:
    assert sorted(a.files) == sorted(b.files)
    for k in a.files:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-8, atol=1e-9)
print("All fitted arrays match.")
PY
```

The agent received the task in natural language and the observation/action specification. Its code used the paper as an in-context reference and generated the hierarchy in one coding session. It ran two rounds of [development tests](development/) on the same 35 layouts. These checks evaluated first-view-only controllers, so the development broker rendered the first camera pair once per episode. During evaluation each call received the camera frames rendered by the full course loop. The new policy uses the first pair only. Six local workers ran the final diagnostic.

OpenAI Codex handled data collection, orchestration, synthesis in a fresh session, implementation, checks, scoring and analysis. No online language model, teacher, simulator queries, scene reconstruction, or seed lookup is part of the rebuilt policy. This experiment is saved separately from the original frozen submission.
