"""Compare evaluator agent_s on matched episodes, allowing for 0.1 s rounding."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def records(path, kind):
    values = {}
    files = [path] if path.is_file() else sorted(path.glob("*.json"))
    common = None
    for file in files:
        report = json.loads(file.read_text())
        if report["kind"] != kind or report["task"] != {
            "target_count": 4,
            "horizon": 1795,
            "terminate_on_ground": False,
        }:
            raise ValueError(f"Unexpected agent or task in {file}")
        if kind == "goal" and report["config"] != {
            "candidates": 16,
            "generate": 16,
            "execute": 1,
            "tau": 0.25,
        }:
            raise ValueError(f"Expected the Stage 5 planner configuration in {file}")
        spec = [report[k] for k in ("config", "code", "policy", "world_model", "goals")]
        if common is not None and spec != common:
            raise ValueError(f"Mixed configurations or checkouts in {path}")
        common = spec
        for episode in report["episodes"]:
            key = report["split"], report["sample_seed"], episode["scene_seed"]
            if key in values:
                raise ValueError(f"Repeated episode {key} in {path}")
            seconds = episode["agent_s"]
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"Invalid agent_s for {key} in {file}")
            values[key] = seconds
    if not values:
        raise ValueError(f"No evaluator episodes in {path}")
    return values, common[1]


def full_validation_keys():
    """The benchmark's first 300 validation scenes, only for checking report IDs."""
    from assignment.training.data.signals import scene_split

    scenes = []
    seed = 100000
    while len(scenes) < 300:
        if scene_split(seed) == "val":
            scenes.append(seed)
        seed += 1
    return {("val", s, i) for s in (0, 2, 3) for i in scenes}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("planner", type=Path)
    p.add_argument("script", type=Path)
    args = p.parse_args()
    baseline, planner_code = records(args.planner, "goal")
    agent, script_code = records(args.script, "df")
    if planner_code != script_code:
        raise ValueError("Different versions of the course evaluator")
    if not baseline.keys() <= agent.keys():
        raise ValueError("Missing script runs for one or more planner episodes")
    planner_s = mean(baseline.values())
    script_s = mean(agent[k] for k in baseline)
    if planner_s <= 0.05:
        raise ValueError("Planner times too small to bound the denominator")
    result = {
        "matched_episodes": len(baseline),
        "script_episodes_excluded": len(agent) - len(baseline),
        "planner_mean_agent_s": planner_s,
        "script_mean_agent_s": script_s,
        "ratio_from_rounded_json": script_s / planner_s,
        "ratio_upper_bound_due_to_rounding": (script_s + 0.05) / (planner_s - 0.05),
    }
    if len(agent) == 900:
        if agent.keys() != full_validation_keys():
            raise ValueError(
                "The 900 episode keys do not match the official validation set"
            )
        # Retain only the measured planner contributions. Unknown episodes
        # have nonnegative time, even if none of them has been executed yet.
        lower = sum(max(0.0, x - 0.05) for x in baseline.values()) / len(agent)
        upper = mean(agent.values()) + 0.05
        result["validation_bound_with_observed_subset"] = {
            "script_episodes": len(agent),
            "planner_episodes_measured": len(baseline),
            "planner_episodes_unmeasured": len(agent) - len(baseline),
            "mean_planner_s_lower_bound": lower,
            "mean_script_s_upper_bound": upper,
            "ratio_upper_bound": upper / lower,
        }
    print(json.dumps(result, indent=2))
