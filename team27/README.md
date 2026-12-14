# Four boxes from two views

**Chenglin Cai and Daniel Mika · Team 27 · CIS 6280 · Training track**

[Start here · process and data](PROCESS.md) · [All 300 scenes](validation-scenes.csv) · [Code](controller.py) · [Setup and commands](COMMANDS.md) · [Raw validation JSON](outputs/validation) · [Results](outputs/validation_summary.json) · [Timing](timing/README.md)

The controller estimates box dimensions and pickup centers from two 128 × 128 RGB images at reset. It plans every actuator command before the first grasp. Deterministic motion is especially useful in this environment because the goal, initial slots and camera poses are fixed. We tested whether grasp and release calibration improves the number of four-box holds and whether ranking alternative scripts with the supplied model can improve decisions.

```text
front + side RGB  →  four slot masks  →  ridge estimates of width, height and XY
                                                      ↓
5 × 25 actions    ←  wrist and finger interpolation  ←  ordered transfers
```

## Validation

| Controller | Seed 0 | Seed 2 | Seed 3 | Mean boxes | Mean end | Held all four |
|---|---:|---:|---:|---:|---:|---:|
| One policy sample | 1.213 | 1.280 | 1.310 | 1.268 | 1.024 | 6 / 900 |
| 16 candidates + world model | 1.440 | 1.413 | 1.373 | 1.409 | 1.158 | 19 / 900 |
| Two-view script | 3.963 | 3.963 | 3.963 | 3.963 | 3.923 | 867 / 900 |

The first two rows come from the six [published staff reports](outputs/published). The last row is our own full evaluation. All use the same 300 scenes and seeds 0, 2, 3. Mean boxes is the largest connected, hand-free stack reached at any time, averaged over episodes. Success requires four with no hand contact for ten consecutive controls. We also report the final count to expose collapses after a transient peak.

The script averaged **2.554 more boxes** than the planner. A paired 95% bootstrap interval over 300 scene means was [2.488, 2.618]. The controller reached four in 870 episodes. In 27 episodes, the final count was lower than the peak. The controller uses no sampler randomness. Moving both crops one pixel in a separate training stress test raised median XY error from 0.32 to 5.78 mm. The policy depends on the fixed camera setup.

**Compute.** A one-worker timing comparison used the same three scenes and three seeds on one Apple M4 Pro. The planner averaged 53.38 s per episode in `agent_s`. Every scripted run rounded to 0.0 s. Allowing for rounding gives an upper bound of 0.000938× on these nine matched pairs. The full script used seven workers. [This separate conditional calculation](timing/validation_bound.json) keeps the measured planner episodes and assigns zero time to all unmeasured episodes. We did not measure the full 900-episode planner mean on this machine or any times on the course VM.

## Run the frozen code

The original local runtime was frozen at `6516156509669d5610e81373d2e63d8503de35cc` before official validation. The later evidence commit adds reports, diagnostic scripts, experiments and the report generator. The six runtime files are byte-identical in both commits and in the companion notebook. The complete package includes additional data for the checks.

1. Follow the [setup](COMMANDS.md) using the unmodified [course code](https://github.com/GMLR-Penn/cis6280-final-project/tree/9540172640099ac764e3eeca52d09265dbb018fb).
2. Run the following from the course root with `TEAM` set to this directory. The first two checks use archived inputs and do not simulate any scenes.

```bash
python "$TEAM/check_policy.py"
python "$TEAM/audit.py"
python "$TEAM/run_validation.py" --workers 7 --out-dir "$CACHE/new-validation"
```

[The adapter](evaluate_script.py) replaces the agent factory only. The course environment supplies the standard two-view frame every five controls. The agent discards reset arguments, uses only the first RGB pair, and then streams blocks from the precomputed sequence. The upstream evaluator owns enumeration, rendering, timing, termination, scoring and reporting. We use the `df` interface so the agent is never passed a goal image. No test-time simulation, reconstruction by seed, scene-specific lookup or privileged measurement is used.

## Evidence

| Question | Files |
|---|---|
| How accurate is visual calibration? | [Calibration](calibrate.py), [measurements](outputs/camera.json), [width constraint](outputs/camera_joint.json), [one-pixel stress test](outputs/crop_errors.json) |
| What changed the chance of a stable release? | [Contact measurements](outputs/sag.json), [grasp diagnostics](outputs/grasp.json), [paired ablations](outputs/train_summary.json), [all training rows](outputs/train_records.json) |
| Does a world model pick a better script? | [Final release](experiment_a/confirm/README.md), [initial pickup](experiment_a/EARLY.md), [earlier pilot](experiment_a/README.md) |
| Where does it break? | [Matched grasp example and validation video replays](demo/README.md) |
| Which software and settings generated each number? | [Commands](COMMANDS.md), [final settings](final.json), [runtime hashes](outputs/validation-signature.json), [original output names](outputs/evaluator_filenames.json) |

The controller uses public camera geometry, actuator scales, workspace conventions and hand presets. We used course training images and labels, simulated training resets for the ridge fit, and training-only measurements of pose, size, material, support, contact and bounds for experiments. The development scripts and post hoc ranking analyses are separate from inference. The world model is used only for comparisons. We did not train a new neural policy or world model.

## Held-out evaluation

The December 14 code freeze precedes the staff's December 15 release of a different 100-scene set. Use the staff command for those exact scenes with the frozen entry point and [configuration](final.json). Keep sample seeds 0, 2 and 3 and all evaluation settings from staff. Save the original JSONs in a fresh destination. The validation launcher is pinned to validation. The repository's `test` split is a different set. Preserve the held-out goals for the planner and the ID check outside the agent.

After that run, [check_heldout.py](check_heldout.py) can compare the three reports to the scene IDs in the released goals file, assuming the Stage 5 schema. It never supplies information to the agent.

```bash
python "$TEAM/check_heldout.py" "$HELDOUT_REPORTS" "$HELDOUT_GOALS"
```

Submit the frozen version with the report by December 14 and the three original held-out reports by December 17. Only the later held-out comparison determines performance points and bonuses. No held-out score is claimed here.

## AI use

OpenAI Codex assisted with reading the assignment and related literature, developing and testing the image-based controller, running simulation and world-model comparisons, analyzing results, preparing figures and video, and drafting the report and documentation. The controller is an ordinary NumPy program and makes no language-model calls. The [course clarification](https://edstem.org/us/courses/104588/discussion/8560833?comment=19861123) classifies this as a Training submission.
