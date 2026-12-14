# Rebuilding the four-box controller with 200 layouts

**The fresh policy scored 3.95/4 on 100 reserved layouts.** It held all four for ten controls on 95 layouts. The [original submission](../team27/README.md) scored 3.97 on the same layouts. We froze the new controller before evaluating it and verified that its files stayed unchanged.

[Explore all 100 layouts](Results.html) · [Scene table](results/scenes.csv) · [Raw reports](results/) · [Frozen code](frozen/policy.py) · [How it was built](builder/METHODS.md) · [Protocol](PROTOCOL.md)

## Test the new controller

This branch includes the frozen parameters, the three original evaluator reports and the [data leakage audit](LEAKAGE.md). The checks and simulations below do not require any training data. Download or clone [Results.html](Results.html) and open it locally to inspect all 100 layouts.

### Verify the saved run

Use Python 3.12 from a terminal. The first check uses only the standard library.

```bash
git clone --branch codex/team27-blind-rebuild --single-branch https://github.com/simnlee/cis6280-final-project.git team27-rebuild
cd team27-rebuild
export RUN="$PWD/blind-rebuild"
python3 "$RUN/tools/verify_inputs.py"
```

### Run one physics episode

Continue from the repository root in the same terminal. The score adapter checks the exact course commit, so the commands create a clean course copy from your local clone. They leave your review branch untouched. The setup uses `uv` and the official Sharpa asset downloader. If you already have a clean course checkout at `95401726` with its environment and assets, activate that environment, change to that directory and start at `export PYTHONPATH`.

```bash
export LAB="$(mktemp -d)"
git clone --quiet --no-checkout . "$LAB/course"
cd "$LAB/course"
git checkout --quiet --detach 9540172640099ac764e3eeca52d09265dbb018fb
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements-lock.txt torch==2.14.0
python scripts/fetch_assets.py
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "$(uname -s)" = Darwin ]; then export MUJOCO_GL=cgl; else export MUJOCO_GL=egl; fi
python "$RUN/tools/test_one.py"
```

The default case illustrates a failure. Layout 102222 reached four boxes but ended with three. The expected check output is `Single-episode result matches the archive.` Try `python "$RUN/tools/test_one.py" --index 1 --sample-seed 2` for a successful hold. The script compares outcomes and control steps after simulation. Wall time can vary. Linux requires a working EGL renderer, and pixel differences across platforms can change the result.

### Repeat all 300 episodes

Keep the same shell and clean course directory. This is a diagnostic on 100 public validation layouts with three seeds. The commands write new results outside the archived folder.

```bash
export OUT="$(mktemp -d)/evaluation"
python "$RUN/tools/score.py" --workers 6 --destination "$OUT"
python "$RUN/tools/analyze.py" --results "$OUT" --original "$RUN/../team27/outputs/validation"
```

Check `"$OUT/summary.json"` and `"$OUT/scenes.csv"`. Lower `--workers` if memory is tight. The [protocol](PROTOCOL.md) explains how to regenerate the optional 200 demonstrations for refitting.

## What the experiment tested

A new coding session used [Liang et al., *Code as Policies*](https://arxiv.org/pdf/2209.07753) as its only methodological reference. It got the task instruction, the interface and 200 demonstrations from the course teacher. It had no access through its development shell to earlier solutions, the old scores, the simulator source or the other 100 layouts. The original submission was kept separate. We did not rescore the original agent to select the split.

```text
First 200 public validation layouts           Last 100 public validation layouts
       │                                                      │
Recorded RGB, robot states and actions                        │
       ↓                                                      │
New agent writes perception and motion functions              │
       ↓                                                      │
Two revisions tested on the same 35 development layouts       │
       ↓                                                      ↓
Frozen policy and parameter arrays ───────────────→ Course evaluator × 3 seeds
```

This tests a fresh builder on a restricted data budget. The original project had previously run all 300 public validation layouts. The 100 reserved layouts are blind to this builder only. The experiment cannot establish how the separate course held-out set will score.

## Matched comparison

| Policy on the same 100 layouts | Mean peak | Mean final | Reached four | Held four |
|---|---:|---:|---:|---:|
| Fresh 200-layout rebuild | 3.95 | 3.90 | 96/100 | 95/100 |
| Original controller, archived results | 3.97 | 3.93 | 97/100 | 96/100 |

The same policy outcomes repeated across sample seeds 0, 2 and 3. For each seed the new controller reached peaks of four on 96 layouts, three on three layouts and two on one layout. The mean was (96 × 4 + 3 × 3 + 1 × 2) / 100 = 3.95. The local evaluation took 484.8 seconds across all three passes with six workers.

The new controller won on three layouts, tied on 93 and lost on four. The paired mean difference was −0.02 boxes, with a 95% bootstrap interval of −0.08 to +0.04. The new mean alone had an interval of 3.89 to 3.99. Both use the 100 layouts as the resampling units. A small difference in either direction remains plausible. The original program was developed with different data and diagnostics, so the comparison cannot isolate the effect of dataset size.

## Where the new controller failed

| Layout | Peak boxes | Final boxes |
|---|---:|---:|
| 102222 | 4 | 3 |
| 102395 | 3 | 2 |
| 102511 | 2 | 1 |
| 102787 | 3 | 3 |
| 103185 | 3 | 1 |

On layout 102222, the stack reached four at control 1,366 but lost a box before it met the hold requirement. The first camera pair determines all commanded movements. A late slip therefore cannot trigger a correction. The episode summaries identify when counts changed but do not establish the mechanical cause of every failure.

## Evidence and reproducibility

- The [fixed split](records/split.json) and [200 recording receipts](records/development.json) identify every input. The 1.1 GB demonstration ZIP stays local. The repository includes the collection code and input hashes. A second fit reproduced all eight parameter arrays exactly, as shown in the [refit log](records/reproduction.log).
- The [development tests](development/) used indices 0–19 and 185–199 in both rounds. After the controller adjusted release coordinates for estimated drift, holds increased from 30 to 34 on those 35 layouts. The builder received only development outcomes.
- The [freeze receipt](records/freeze.json) binds the code, parameters, split, data receipts and adapter before scoring. The [summary](results/summary.json) includes raw file hashes, timing and paired results. The [protocol](PROTOCOL.md) includes commands and the AI-use disclosure.
- Run `python tools/verify_inputs.py` in this folder to check the recorded files and split with Python alone. Use `--archive` only with a local copy of the original demonstration ZIP. For the matched comparison, run `python "$RUN/tools/analyze.py" --original "$RUN/../team27/outputs/validation"` from the clean course checkout after the environment setup in the protocol. Then run `python "$RUN/tools/render_results.py"`.
