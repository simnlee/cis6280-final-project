# Four-box stacking with Code as Policies

The sole methodological reference was [Liang et al., *Code as Policies: Language Model Programs for Embodied Control*, Fig. 1 and §III](https://arxiv.org/pdf/2209.07753). I read the paper directly. I received the task, the RGB and incremental-action interface, and 200 development demonstrations. I did not receive simulator source, prior policies, external calibration, or reserved data.

## Language to executable code

I used the paper's examples as in-context guidance. Figure 1 identifies a container and blocks, then calls an ordered stacking routine. Section III expands an undefined stacking function into pairwise pick-and-place operations and illustrates spatial arithmetic with NumPy. I used these patterns in one coding session. Generation was manual and hierarchical within the LLM session, without a separate recursive prompting service or the paper's original model.

The instruction was “Use the robotic hand to pick up and stack all four boxes on the goal so they stay stacked without hand contact for at least 10 controls. Maximize the peak number of boxes connected in the stack, up to four, and the final stable count, within 1795 controls.”

The first abstraction was a Python loop over detected boxes. Each transfer adds the placed box's height to the next target. The hand withdraws and waits. I expanded the missing perception and motion functions into the following executable hierarchy.

```text
step → stack_on_goal
        ├─ detect_boxes → describe → features, hand → pred
        ├─ order by height, color and grasp category
        ├─ pick_and_place × 4
        │    ├─ approach → close → settle
        │    ├─ lift_and_carry → lower → open → withdraw
        │    └─ move_xy, move_z, move_fingers → interpolate
        └─ wait → queue five commands per call
```

## Adaptation to this hand

There was no ready-made object detector or pick-and-place API. I implemented both using the demonstrations. This is code synthesis with fitted primitives, and the fit is specific to this task.

* The first stereo pair supplies four fixed search regions. Soft color masks, moments and the initial hand silhouette feed slot-specific ridge regressions. Wrist targets near low pick-side approaches supply position, height class and grasp labels. The initial wrist coincides with the first slot. The fixed goal is implicit in the fitted release coordinates.
* Short boxes go first, followed by tall boxes. Ties follow the color and grasp preferences seen in the demonstrations. The inferred height increments are 55 and 85 mm. Three main postures and three colors index aggregate joint poses. Median early-lift offsets and constrained wrist waypoints yield a continuous sequence of normalized increments.
* After an initial development test, I fit release residuals against current and previous box categories to estimate lateral drift. The program offsets 80% of the estimated drift and adds 1 mm vertical clearance. Drift is a proxy inferred from wrist targets, without ground-truth box poses.
* The policy uses only the initial image pair, then executes open-loop and returns zero increments after withdrawal. It cannot detect slips or retry. It relies on fixed camera framing, slot locations, the initial hand convention and a static goal. It has no simulator, scene identifier, per-layout lookup, recorded scene replay or inference-time language model.

## Development evidence

Five-fold checks of the perception regressions used 794 labeled boxes from the 200 layouts. The six remaining labels could not be extracted. Per-slot x/y RMS errors in millimeters were 0.156/0.123, 0.143/0.244, 0.308/0.426 and 0.170/0.297. There were zero height errors and one grasp-class error. These measure agreement with derived teacher labels. Each slot's regression was refit on all its labels. All 200 generated action streams passed shape, dtype, bound, reset and final-pause checks. Plans lasted 1,379–1,436 controls including a 15-control pause.

The evaluator ran development physics on indices 0–19 and 185–199. The initial version averaged 3.857 boxes at peak and held four on 30/35. The frozen version peaked at four on 35/35, held four without contact for 10 controls on 34/35 and finished with four on 34/35. Demo 2 ended with two after momentarily reaching four. These were development tests on layouts used in fitting and tuning. They provide no blind evaluation estimate.

## Reproduction

Use Python 3.12 and NumPy. In a copy of this directory with the 200 numbered files in `../demonstrations/`, run the following commands. Fitting replaces the local parameter archive.

```sh
python fit.py 200
python check.py
```

Only `policy.py` and `parameters.npz` are needed at runtime. Instantiate `Policy()`, call `reset()` per episode, then pass each uint8 RGB pair of shape (128, 256, 3) to `step(rgb)`. Each return is a float32 array of shape (5, 25).
