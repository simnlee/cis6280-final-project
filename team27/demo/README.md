# Four-box stacking

The companion video is `stacking.mp4` in the submission folder. The recorder selects the first successful training scene among up to eight eligible scenes starting at 415000. This is an illustration of a successful rollout. Use the course evaluator for performance measurements.

## Reproduce

Run from the course checkout with the course simulation environment activated. Set `TEAM` to the absolute path to the directory containing `final.json`. The recorder needs Pillow, an FFmpeg executable with libx264, and either Avenir Next and Menlo on macOS or DejaVu Sans and DejaVu Sans Mono on Linux.

```sh
export TEAM=/absolute/path/to/team27
export PYTHONPATH="$PWD:$TEAM"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -u "$TEAM/demo/record.py"
```

The controller generates its entire action sequence from one pair of 128 × 128 RGB images. The recorder collects simulator states separately, then renders the trajectory using the same two camera poses after the policy has finished. No simulator data or high-resolution images are passed to the controller.

## Reading the video

The front view is on the left and the side view on the right. The video samples every second control step at 30 fps for 6× playback and pauses on the first and last frames. The live count comes from the course environment's largest connected tower in the target area. Success requires four boxes with no hand contact for ten consecutive controls, or one simulated second.

The [record](record.json) identifies the scene, configuration, control indices and tower counts. Five unlabelled 3200 × 1600 camera pairs show the [initial state](01-start.png), [first carry](02-carry.png), [two-box tower](03-pair.png), [final approach](04-approach.png) and [successful hold](05-complete.png).

## Matched failure and repair

Run `python -B -u "$TEAM/demo/compare.py"` from the checkout with the environment settings above. This separate comparison uses training scene 412003 and `dev18.json` for both runs. The repair changes only the grasp preset for 60 × 55 mm boxes from 60 to 55 and the extra finger flexion from 0.30 to 0.17 radians. Both use `camera.npz` and the same 12 mm vertical offset.

The [original grasp](before.png) and [revised grasp](after.png) views show the scene 35 controls after the first opening command begins. The [paired measurements](failure.json) verify identical initial RGB images and correct identification of the blue box in both runs.

| Observation | Original | Revised |
| --- | ---: | ---: |
| First table contact after lift, step | 207 | 291 |
| Start of lowering, step | 226 | 225 |
| Start of opening, step | 294 | 293 |
| Image, step | 329 | 328 |
| Horizontal distance to target center in image | 147.26 mm | 3.38 mm |
| Boxes in tower in image | 0 | 1 |
| Peak and final box counts | 1 and 1 | 4 and 4 |

The original grasp lost the box during transport. At step 207 the box touched the table without hand contact, before lowering began. The revised grasp carried it over the target and retained contact through touchdown. The tower then held four boxes for ten controls. This example tests the combined grasp change. It cannot distinguish the contribution of the preset from that of finger flexion or establish the average improvement.

## Two validation failure replays

After the controller was frozen, we selected the lowest peak in the first validation sample seed and its sole four-box peak without a hold. We ran the same official agent again with video enabled only for qualitative analysis. Replays do not contribute to the official results. Scene IDs in the following commands select evaluator jobs. The controller never receives a scene ID. The original 300-scene runs live in [outputs/validation](../outputs/validation).

Run these commands from the course root after the [standard setup](../COMMANDS.md). Install ImageIO, imageio-ffmpeg and an FFmpeg executable as well. The replay script checks every episode field against the full run except timing, then uses FFmpeg to extract RGB frames. Each video sample contains both views immediately before a five-command block.

```bash
for SCENE in 102626 101945; do
  python "$TEAM/evaluate_script.py" "$TEAM/camera.npz" --kind df \
    --configs '{"joint":true,"delta":[0,0,16],"short_profile":55,"grip":{"60x55":0.17}}' \
    --split val --start-seed "$SCENE" --scenes 1 --target-count 4 --horizon 1795 \
    --sample-seeds 0 --videos 1 --workers 1 --out-dir "$CACHE/failure-replays"
done
python "$TEAM/demo/replay_cases.py" "$CACHE/failure-replays" --out "$CACHE/replay-frames"
```
