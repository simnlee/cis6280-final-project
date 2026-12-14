# Reproduce the experiments

For the GitHub review branch, set `TEAM="$PWD/team27"` at the repository root before cloning a separate course checkout. The [quick review](PROCESS.md) runs without a second checkout.

Use a clean [course checkout at 95401726](https://github.com/GMLR-Penn/cis6280-final-project/tree/9540172640099ac764e3eeca52d09265dbb018fb) and a separate copy of the Team 27 archive. All commands after setup start from the course root. Regenerate outputs in a copy to preserve the frozen artifacts.

## Setup

The evaluation ran on macOS on an Apple M4 Pro with Python 3.12, MuJoCo 3.13.0, NumPy 2.5.3 and PyTorch 2.14.0. Only the course evaluator needs PyTorch during validation. The controller uses NumPy. The optional pilot and offline model replay used Python 3.10, NumPy 1.26.4, scikit-learn 1.6.1 and PyTorch 2.2.2.

```bash
export TEAM="${TEAM:-/absolute/path/to/team27}"
git clone https://github.com/GMLR-Penn/cis6280-final-project.git course
cd course
git checkout 9540172640099ac764e3eeca52d09265dbb018fb
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements-lock.txt torch==2.14.0
python scripts/fetch_assets.py
export PYTHONPATH="$PWD:$TEAM" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Linux GPU users should use the course CUDA build of torch and export MUJOCO_GL=egl.
export CACHE="$(mktemp -d)"
python "$TEAM/check_policy.py"
```

## V · Validation

The original command was `python "$TEAM/run_validation.py" --workers 7`. It calls the course `evaluate.main`, replacing only the agent factory. Importing MuJoCo on macOS before worker initialization selects CGL. The original episode loop, every render, scene order, sample seeds, 1,795 controls, four targets, timer and scoring are unchanged. The launcher validates every case ID before resuming a complete seed. A fresh run uses a new output directory.

```bash
python "$TEAM/run_validation.py" --workers 7 --out-dir "$CACHE/fresh-validation"
```

The equivalent single invocation follows. Choose one launch method. Use the launcher above if the fresh run must also include the signature file needed by the analyzer. The submission preserves all JSON bytes, and uses shorter names for script reports because the raw configuration includes colons. [Filename map and SHA-256](outputs/evaluator_filenames.json) record the originals.

```bash
python "$TEAM/evaluate_script.py" "$TEAM/camera.npz" --kind df \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 --workers 7 \
  --configs '{"joint":true,"delta":[0,0,16],"short_profile":55,"grip":{"60x55":0.17}}' \
  --out-dir "$CACHE/single-command"
```

The `code` key in the official JSON refers to the course checkout. `outputs/validation-signature.json` binds the separate controller and calibration to their SHA-256 digests. Analyze the packaged results with these commands. To analyze another complete run, place its unmodified JSONs and sibling signature at the matching paths in a copy.

```bash
python "$TEAM/analyze.py" --baselines-only
python "$TEAM/analyze.py"
# Check the complete submission against its recorded evidence.
python "$TEAM/audit.py"
```

[Published results](https://huggingface.co/YongYong/cis6280-stack-world-models-v2/tree/main/eval/planning-val300) supplied the two complete reference rows. The six files are cached under `outputs/published`. The analyzer checks each report against a mean recomputed from 300 raw records and verifies pairing across methods. It uses 10,000 bootstrap resamples of scene means with seed 27. Below are the [course Stage 5 commands](https://github.com/GMLR-Penn/cis6280-final-project/blob/main/assignment/training/README.md) for independently reproducing the references on Linux with the indicated official files.

```bash
P=checkpoints/policy/df-smwm-c1-sigma04/policy.pt
WM=checkpoints/jepa/smwm-c3/model.pt
G=dataset/goals/scripted-val300-every80/goals.npz
python -m assignment.training.planning.evaluate "$P" --world-model "$WM" \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --configs '{"generate":16,"execute":1}'
python -m assignment.training.planning.evaluate "$P" --world-model "$WM" \
  --kind goal --goals "$G" --scenes 300 --target-count 4 --horizon 1795 \
  --sample-seeds 0 2 3 --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}'
```

## T · Compute

[Matched timing commands](timing/README.md) cover three validation scenes and three sample seeds with one worker per run on the same M4 Pro. The script uses NumPy and the planner uses MPS. The simulator uses the same GPU for rendering. The evaluator rounds agent time to 0.1 seconds. The second command computes a conservative bound conditional on including the measured nine planner episodes in a 900-episode total.

```bash
python "$TEAM/timing/ratio.py" "$TEAM/timing/mps-planner" "$TEAM/timing/mps-script"
python "$TEAM/timing/ratio.py" "$TEAM/timing/mps-planner" "$TEAM/outputs/validation"
```

## B1 · Camera measurements

The first 1,024 training scenes starting at 420000 fit four ridge regressions. The next 256 training scenes measure error. The stored `camera.npz` contains coefficients, intercepts and common actuator limits. Training labels are width, height and XY positions at reset. The runtime receives RGB only.

```bash
python "$TEAM/calibrate.py" --workers 3 --cache "$CACHE/features" --out "$CACHE/rebuilt.npz"
python "$TEAM/camera_check.py" --cache "$CACHE/features"
python "$TEAM/camera_stress.py" --collect --workers 1
```

The last command measures sensitivity by moving each crop one pixel left, right, up or down in both views. The same 256 training layouts serve all four conditions. To recompute metrics from the saved estimates without rerendering, omit `--collect`.

The first command writes a new fit in the cache. The second checks the submitted `camera.npz` on those same disjoint images. To compare a new fit to the submitted one, compare `coef`, `bias` and `limits` in both NPZ files with `numpy.testing.assert_allclose`.

The earlier `calibration.npz` was fitted to the 193 training records in the first 240 index entries of the [course BC dataset](https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2). To reproduce this diagnostic baseline, run the following in the optional Python 3.10 environment with curl and scikit-learn. The downloader uses byte ranges and checks metadata hashes.

```bash
mkdir -p "$CACHE/pilot"
(cd "$CACHE/pilot" && python "$TEAM/fetch_pilot.py" && \
 python "$TEAM/first_frames.py" && python "$TEAM/fit_pilot.py")
```

## B2 · Grasp and release measurements

All labels and privileged measurements in this section are training only. The offline harness generates the entire action sequence from pixels before measuring the physical trajectory. The eight deliberately selected examples illustrate failures. Do not treat them as a representative sample.

```bash
python "$TEAM/diagnose.py" --start 411000 --n 32 --workers 2
python "$TEAM/grasp_check.py" --workers 6
python "$TEAM/trace.py" "$TEAM/dev18.json" "$TEAM/outputs/dev18-traces.json" \
  412000 412003 410003 410023 410038 410207 410210 410225
```

## B3 · Selection and component tests

`screen.py` uses the course dynamics but renders only the first pair because the policy ignores later images. Those screens never supply official validation numbers. Rows are paired by training scene. `outputs/train_records.json` packs every outcome, including rejected variants. The last command alone rebuilds the summary from the packed records and computes paired bootstrap intervals with seed 27 and 5,000 resamples.

```bash
python "$TEAM/screen.py" "$TEAM/heights.json" --start 410000 --n 36 --workers 13 --out "$TEAM/outputs/train_heights"
python "$TEAM/screen.py" "$TEAM/tall.json" --start 410200 --n 26 --workers 12 --out "$TEAM/outputs/tall"
python "$TEAM/screen.py" "$TEAM/selection.json" --start 412000 --n 42 --workers 10 --out "$TEAM/outputs/selection"
python "$TEAM/screen.py" "$TEAM/refine.json" --start 413000 --n 44 --workers 9 --out "$TEAM/outputs/refine"
python "$TEAM/screen.py" "$TEAM/ablate.json" --start 416000 --n 64 --workers 3 --out "$TEAM/outputs/ablate"
python "$TEAM/summarize_train.py"
```

## A · Required world-model comparison

See [final three-way comparison](experiment_a/confirm/README.md) and [pilot](experiment_a/README.md) for complete methods, model download, building the common goal and physics commands. Both are offline training analyses. Only the comparison loads the supplied world model. The confirmatory collection command can be skipped when replaying the packaged frames and actions.

```bash
A="$TEAM/experiment_a"
WM=checkpoints/jepa/smwm-c3/model.pt
python "$A/rank_release.py" --model "$WM" --out "$CACHE/pilot-ranking.json"
python "$A/confirm/collect.py" --workers 2
python "$A/confirm/rank.py" --model "$WM"
python "$A/confirm/check.py"
```

### A2 · Initial script choice

The exploratory [earlier decision](experiment_a/EARLY.md) reuses three sets of B3 outcomes and the same 45 goal sources as the final-release comparison. It can be scored from the submitted choices with NumPy alone. Replay the model with the same CPU PyTorch environment as A1. The simulation step is optional when using the submitted arrays.

```bash
python "$A/early.py" collect --workers 2 --cache "$CACHE/pilot"
python "$A/early.py" choose --model "$WM"
python "$A/early.py" score
```

## D · Demonstration and report

The [demo instructions](demo/README.md) specify the training rollout, independent high-resolution rendering and playback rate. The PDF has a portable code archive attached, including the unmodified evaluation outputs. The video is a separate file.

Rebuild from the submitted Git checkout with Python, NumPy, ReportLab 5.1.0, pypdf 6.19.0, and either the macOS system fonts or Liberation fonts on Linux. The build checks that the ZIP, notebook and raw result summaries match before saving. Supplying an optional `--code-url` HTTPS argument adds a link to a hosted copy alongside the two attachments.

```bash
mkdir -p "$CACHE/submission"
python "$TEAM/freeze_notebook.py" "$CACHE/submission/team27-frozen.ipynb"
root="$(git -C "$TEAM" rev-parse --show-toplevel)"
tree=HEAD
if [ -n "$(git -C "$TEAM" rev-parse --show-prefix)" ]; then
  tree=HEAD:team27
fi
git -C "$root" archive --format=zip --prefix=team27/ --output="$CACHE/submission/team27-code.zip" "$tree"
python "$TEAM/report/build.py" --directory "$CACHE/submission"
```
