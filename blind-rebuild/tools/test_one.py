"""Run a single reserved layout through the course loop, then compare its record."""

import argparse
import json

import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0, help="Layout index 0 through 99")
    parser.add_argument("--sample-seed", type=int, choices=(0, 2, 3), default=0)
    args = parser.parse_args()
    if not 0 <= args.index < 100:
        parser.error("Choose an index from 0 through 99.")
    if not __debug__:
        raise RuntimeError("Run without -O to keep the freeze checks enabled.")
    manifest = score.verify()
    scene = manifest["reserved"][args.index]
    checkpoint = str(score.ROOT / "frozen" / "policy.py")
    task = dict(target_count=4, horizon=1795, terminate_on_ground=False)
    job = ("df", checkpoint, None, {}, scene, task, 128, None, None, args.sample_seed)
    actual = score.evaluate.run_episode(job)

    # Compare only after the agent has finished the entire episode.
    report_dir = score.ROOT / "results"
    reports = [json.loads(p.read_text()) for p in report_dir.glob("*.df.*.json")]
    (source,) = [r for r in reports if r["sample_seed"] == args.sample_seed]
    expected = source["episodes"][args.index]
    keys = ("scene_seed", "max_placed", "final_count", "success", "steps", "stage_steps")
    print("Sample seed", args.sample_seed)
    for key in keys:
        print(key, actual[key], "archived", expected[key])
    score.verify()
    if any(actual[k] != expected[k] for k in keys):
        raise SystemExit("Outcome differs. Check the platform, renderer and package versions.")
    print("Single-episode result matches the archive.")


if __name__ == "__main__":
    main()
