# How Team 27 built and checked the controller

**The program is the policy.** Daniel proposed writing the hand controller as code. We trained a small model to read the cameras and wrote the motion rules by hand with Codex assistance. The final agent has no language model, simulator, goal image, scene lookup or world model in its control loop. It cannot correct a slip after the first observation.

[Open the 300 validation layouts and scores](validation-scenes.csv) · [Inspect the controller](controller.py) · [Run the experiments](COMMANDS.md)

## Review it locally

```bash
git clone --branch codex/team27-controller --single-branch https://github.com/simnlee/cis6280-final-project.git team27-review
cd team27-review
export TEAM="$PWD/team27" PYTHONPATH="$PWD:$PWD/team27"
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install numpy==2.5.3
python "$TEAM/check_policy.py"
python "$TEAM/check_splits.py"
python "$TEAM/audit.py"
```

These checks use the archived inputs and results. They verify action bounds and determinism, compare split membership and recompute metrics. To rerun physics, follow [setup and validation](COMMANDS.md) with a clean course checkout at `95401726` and a fresh output directory. Open [walkthrough.html](walkthrough.html) locally in a browser to click through an actual training example and the validation failures. GitHub displays the HTML source.

## Where the policy makes decisions

```text
Training only
1,024 camera pairs + simulator labels ── ridge regression ──► camera.npz
Training rollouts ── compare grip and release settings ────► final.json

During an episode
first front + side pair ──► 4 pairs of crops ──► widths, heights, pickup XY
                                                        │
                                                        ▼
hand ◄── five 25-value controls at a time ◄── ordered pick-and-place plan
```

1. **See.** [geometry.py](geometry.py) projects four known work areas into both cameras. A saturation and brightness mask suppresses the hand and table. Each slot yields two 17 × 17 crops, or 578 features.
2. **Estimate.** [VisualScript.estimate](controller.py) applies a separate linear fit to each slot. It chooses the closest allowed joint width assignment and rounds heights to 55 or 85 mm. It uses the fitted XY centers directly.
3. **Decide.** [VisualScript.plan](controller.py) takes short boxes first and breaks ties by width, widest first. It selects a public grasp profile. For a 60 mm wide, 55 mm tall box it uses the 55 mm profile with an extra 0.17 radians of flexion. It adds 16 mm to the 6 mm nominal release clearance.
4. **Execute.** The script interpolates the wrist and 22 finger commands for approach, grasp, lift, carry, release and retreat. It adds each planned height to the next placement target. `step()` streams blocks of five controls and returns zeros after the plan ends. The [adapter](evaluate_script.py) changes the agent factory. Course code still renders, times, terminates and scores the episode.

## Which scenes went where

| Use | Data | Role |
|---|---|---|
| [Pilot](fit_pilot.py) | 193 training records among the first 240 entries in the course dataset | Earlier `calibration.npz` for comparisons |
| [Final camera fit](calibrate.py) | 1,024 training resets, IDs 420000–421274 after split filtering | Two RGB views and labels for width, height, X and Y for 4,096 boxes. Four ridge regressions with penalty 1 produce `camera.npz` |
| [Camera checks](outputs/camera.json) | Next 256 training layouts, IDs 421275–421593 after filtering | Accuracy and alignment sensitivity, excluded from the fit |
| [Motion development](outputs/train_records.json) | 148 training layouts across four sweeps, 780 rollouts | Compare release, grasp and calibration settings |
| [Component tests](outputs/train_summary.json) | 64 other training layouts × 9 variants, 576 rollouts | Paired comparison after choosing settings |
| [World-model comparisons](experiment_a/confirm/README.md) | 48 training layouts at release, then reuse the 64 component-test layouts at reset | Rank alternatives offline using the supplied model |
| [Official validation](outputs/validation) | 300 validation layouts × 3 sample seeds | Scoring, baseline comparisons, timing and post-run failure analysis |

Simulator measurements supplied training labels and contact diagnostics. At evaluation the agent uses the first two RGB images and fixed calibration, task constants and hand presets. The original fit cache reproduced the frozen coefficients, intercepts and actuator limits exactly. [check_splits.py](check_splits.py) checks that the camera partitions and recorded motion sweeps have zero overlap with validation. The fit IDs are reconstructed from the stored split boundaries and the course split function. To independently refit from a dedicated B1 feature cache, use the following after [B1](COMMANDS.md#b1--camera-measurements).

```bash
python "$TEAM/check_splits.py" --cache "$CACHE/features"
```

## What the 300 scenes mean

A scene is one initial arrangement of four boxes. The [generator](../cube_pick/box_stacking.py) assigns two short and two tall boxes, shuffles materials and varies each pickup coordinate by up to 6 mm. [Footprint widths](../cube_pick/varied_boxes.py) include 50, 55 and 60 mm plus one repeat. The goal stays fixed. The [course evaluator](../assignment/training/planning/evaluate.py) starts at ID 100000 and takes the first 300 IDs assigned to `val` by the [split function](../assignment/training/data/signals.py). The first is 100035 and the last is 103240.

Each sample seed (0, 2, 3) changes the policy randomness on the same layouts. The script discards this seed. For each run of 300, 290 scenes peaked at four boxes, nine at three and one at two. That is **(290 × 4 + 9 × 3 + 1 × 2) / 300 = 3.9633**. Only 289 held four for ten controls. Mean final count was 3.9233. The [CSV](validation-scenes.csv) lists one row per layout and all three outcomes. Rebuild it from the official JSONs with `python "$TEAM/check_splits.py" --csv /tmp/team27-scenes.csv` using a fresh filename.

## What helped and what failed

- The 64-layout comparison produced 62 four-box holds. Reducing nominal clearance from 22 to 6 mm or replacing estimated XY with fixed centers each reduced holds to 37. Restoring the ordinary grasp produced 59. Breaking height ties by slot instead of width yielded 63. The data do not establish a benefit for every rule.
- [Ranking release offsets](experiment_a/confirm/README.md) tied the default on peak and holds (43/48). All three candidate offsets gave identical peaks on every scene. [Ranking scripts at reset](experiment_a/EARLY.md) also tied the default (62/64 holds), even though some scripts produced different outcomes.
- A deliberate [one-pixel crop shift](outputs/crop_errors.json) raised median XY error from 0.32 to 5.78 mm. Validation ran on an Apple M4 Pro. Cross-renderer parity on the course VM is unverified. The [matched timing comparison](timing/README.md) covers nine episode pairs.
- The separate 100-scene held-out evaluation determines performance points. No held-out score is included.

## Version history

The review commits preserve the original file trees under `team27/`. The parent is the unchanged [course release](https://github.com/simnlee/cis6280-final-project/commit/9540172640099ac764e3eeca52d09265dbb018fb).

| Snapshot | Original local commit | GitHub review commit |
|---|---|---|
| Controller frozen before evaluation | `6516156509669d5610e81373d2e63d8503de35cc` | [0ef58a98](https://github.com/simnlee/cis6280-final-project/commit/0ef58a980e5f9b0557f15778e38c6e67ef56ecf3) |
| Complete experiment archive | `ffa39e6585437234b05a43d49a51557854cdc915` | [6e5c6876](https://github.com/simnlee/cis6280-final-project/commit/6e5c6876a7c816ff801edf883dc84c01fa4d063f) |

The review guide, split checker, CSV, walkthrough and packaging notes were added after the experiment archive. The runtime and original evaluation JSONs are unchanged. See [AI use](README.md#ai-use) for the development disclosure.
