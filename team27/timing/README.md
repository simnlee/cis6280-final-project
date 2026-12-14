# Planner timing on a shared machine

[Stage 5](https://github.com/GMLR-Penn/cis6280-final-project/blob/main/assignment/training/README.md#L167-L191) times each call to `agent.step(frame)` and adds those durations over an episode. This directory contains a timing check for the official planner and Team 27's deterministic controller. Both run in the same environment on matching validation scenes and sample seeds. Each controller drives its own full episode, so later images and episode lengths can differ.

## Paired timing results

The [nine planner episodes](mps-planner/) took 480.4 seconds of total agent time, averaging 53.38 seconds. We used one worker for each agent on the same Apple M4 Pro. Other development runs were active during timing, so absolute times may vary. This sample measures compute and does not replace either 300-scene performance baseline.

| Validation scene | Seed 0 (s) | Seed 2 (s) | Seed 3 (s) |
|---|---:|---:|---:|
| 100035 | 61.7 | 55.5 | 57.8 |
| 100038 | 59.9 | 47.1 | 47.7 |
| 100057 | 58.2 | 46.3 | 46.2 |

The [nine controller episodes](mps-script/) all rounded to 0.0 seconds of agent time. The controller consumed at most **0.000938×** the planner's agent time on these nine paired runs after allowing for rounding. This upper bound concerns inference time only. Rendering and simulation still take time. See the [computed comparison](matched.json).

## Setup

Run the following from the root of the official course checkout at commit `9540172640099ac764e3eeca52d09265dbb018fb`. Use a fresh parent directory for the checkout and model files. Set `TEAM27` to the absolute path of the Team 27 repository. Install the hand assets with the course setup script. The timing run used an Apple M4 Pro with macOS 15.6, native CGL, Python 3.12.14, NumPy 2.5.3, MuJoCo 3.13.0 and PyTorch 2.14.0. For Linux GPU runs, install the appropriate CUDA build of PyTorch. For Apple Silicon, the macOS PyTorch package includes MPS support.

```bash
export TEAM27="/absolute/path/to/team27"
export PYTHONPATH="$PWD:$TEAM27"
export TEAM27_DEVICE=mps  # cuda on Linux with an NVIDIA GPU
mkdir -p ../bench27
curl -fLSs https://huggingface.co/YongYong/cis6280-stack-world-models-v2/resolve/main/policy/df-smwm-c1-sigma04/policy.pt -o ../bench27/policy.pt
curl -fLSs https://huggingface.co/YongYong/cis6280-stack-world-models-v2/resolve/main/jepa/smwm-c3/model.pt -o ../model.pt
curl -fLSs https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2/resolve/main/goals/scripted-val300-every80/goals.npz -o ../bench27/goals.npz
shasum -a 256 -c <<'SUMS'
8e1e0cea81ab55d0b2223ea28fa70c429227522f2543b98c43f3ae05048788f3  ../bench27/policy.pt
26590118c9cb38e6af88248a3379c6622c89160d605d68e7d48f586527e821aa  ../model.pt
806baf20fe85e4e48a071e97625624ac704a4cb5c1b1a2a98f6384ab134fa965  ../bench27/goals.npz
SUMS
```

Check that all three hashes match before loading the published files. Setting `TEAM27_DEVICE=cpu` runs the planner on the CPU for debugging. A working graphics backend is still required to render the scene.

## Reproduction

`launch.py` supplies the agent factory to the original `evaluate.main()`. The `goal` branch creates the released `GoalPlanningAgent` on the chosen device with unchanged planner settings. The `df` branch constructs `VisualScript` and performs all computation in NumPy on the CPU. On Apple Silicon the launcher imports MuJoCo with native CGL before the Linux worker initializer runs. The evaluator's renderer calls, scenario selection, scoring, timers and JSON writer are unchanged.

The timing subset consists of the first three validation scenes (100035, 100038, 100057) with each of the three sample seeds. The first planner job served as a device check. The second and third jobs completed the subset without reusing episodes. A single invocation with `--scenes 3 --sample-seeds 0 2 3` covers the same episodes. Separate invocations can have different startup overhead.

```bash
OUT="$PWD/../bench27/fresh-results"
time_course_planner() {
  python "$TEAM27/timing/launch.py" ../bench27/policy.pt \
    --world-model ../model.pt --goals ../bench27/goals.npz --kind goal \
    --target-count 4 --horizon 1795 \
    --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
    --workers 1 --out-dir "$OUT/planner" "$@"
}
time_course_planner --scenes 1 --sample-seeds 0
time_course_planner --scenes 1 --sample-seeds 2 3
time_course_planner --start-seed 100036 --scenes 2 --sample-seeds 0 2 3
```

For the controller, load exactly the checkpoint and settings selected in `final.json`. The local copy keeps the JSON checkpoint path portable.

```bash
CKPT="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["calibration"])' "$TEAM27/final.json")"
CONFIG="$(python -c 'import json,sys; d=json.load(open(sys.argv[1])); del d["calibration"]; print(json.dumps(d,separators=(",",":")))' "$TEAM27/final.json")"
cp "$TEAM27/$CKPT" "../bench27/$CKPT"
python "$TEAM27/timing/launch.py" "../bench27/$CKPT" --kind df \
  --scenes 3 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --configs "$CONFIG" --workers 1 --out-dir "$OUT/script"
python "$TEAM27/timing/ratio.py" "$OUT/planner" "$OUT/script"
```

For a full validation measurement, use one `time_course_planner --scenes 300 --sample-seeds 0 2 3` invocation and change the controller's scene count to 300. Keep worker settings matched and use fresh output directories. On the course NVIDIA machine, the normal upstream launcher `python -m assignment.training.planning.evaluate` can replace `python "$TEAM27/timing/launch.py"` for the planner. Apple Silicon and CPU timing checks cannot establish the course VM's device-specific compute ratio.

## How to interpret the times

`ratio.py` matches each baseline episode by split, scene and sample seed. It compares the means over those matched episodes and reports any extra controller episodes excluded. It assumes runs used the same machine, GPU and worker settings. The upstream JSON does not identify the hardware.

The [evaluator](https://github.com/GMLR-Penn/cis6280-final-project/blob/main/assignment/training/planning/evaluate.py#L112-L144) rounds every episode's `agent_s` to one decimal place. An episode showing 0.0 took at most 0.05 seconds under that timer. A conservative ratio bound for those runs is (mean rounded controller time + 0.05) / (mean rounded planner time − 0.05). It accounts for rounding only. It cannot bound unseen episodes or remove variation in machine load.

When the script directory contains all 900 validation episodes, `ratio.py` also checks their IDs and calculates a separate bound for a planner run that includes the timing subset. It keeps the measured contributions, subtracts 0.05 seconds from each for rounding, assigns zero to the unmeasured planner episodes, and divides the resulting total by 900. This gives a lower bound of (480.4 − 9 × 0.05) / 900 ≈ 0.53328 seconds per episode. Any nonnegative durations for the remaining episodes can only raise that denominator. For the numerator, the script uses the full controller mean plus 0.05 seconds. This calculation does not measure the full planner mean and does not apply to a new run on different hardware or held-out scenes.

Recompute the matched comparison from the archived JSON files with the first command. The second uses the controller's full validation reports once all three are available. The full controller run uses seven workers. The matched timing samples use one worker per agent.

```bash
python "$TEAM27/timing/ratio.py" "$TEAM27/timing/mps-planner" "$TEAM27/timing/mps-script"
python "$TEAM27/timing/ratio.py" "$TEAM27/timing/mps-planner" "$TEAM27/outputs/validation"
```
