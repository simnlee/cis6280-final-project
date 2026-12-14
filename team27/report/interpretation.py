from math import ceil
from layout import *


def interpretation(r, v, timing):
    r.new("Analysis     /     Validation and cost", "Validation outcomes and compute")
    r.title(84, "How often does a stack survive?", 23.5)
    a = v["script"]
    r.para(
        L,
        100,
        D,
        f"Across 900 episodes, the script reached four {a['peak_histogram'][4]} times and held four {a['held_count']} times. In {a['fallen_by_end']} episodes it finished below its peak. The evaluator ends a successful run after one released second. Longer-term stability and upright height remain unmeasured.",
        10.6,
        15,
        maxh=60,
    )
    r.marker(L, 170, "SHARE OF EPISODES REACHING EACH MILESTONE")
    groups = [
        ("single", "One sample", ORANGE),
        ("planner", "Planner", BLUE),
        ("script", "Script", GREEN),
    ]
    for j, (_, s, c) in enumerate(groups):
        x = 329 + 86 * j
        r.rect(x, 162, 9, 8, c)
        r.text(x + 13, 170, s, "B", 8.5, GRAY)
    for i in range(5):
        y = 341 - i * 37
        r.text(78, y + 3, f"{i * 25}%", "A", 8.6, GRAY, "right")
        r.line(85, y, 565, y, RULE, 0.6)
    for j, label in enumerate(
        ["At least 1", "At least 2", "At least 3", "Reached 4", "Held 4"]
    ):
        center = 133 + j * 96
        for i, (k, _, col) in enumerate(groups):
            w = v[k]
            p = (sum(w["peak_histogram"][j + 1 :]) / w["n"]) if j < 4 else w["held"]
            x = center - 27 + i * 19
            r.rect(x, 341 - p * 148, 16, p * 148, col)
        r.text(center, 358, label, "B", 9, INK, "center")
    r.cap(
        L,
        369,
        D,
        "V  /  Every method uses the same 300 scenes and three seeds. Each bar includes all 900 episodes. Reaching a count is an instantaneous event. Holding also requires ten consecutive steps with all four free of hand contact.",
    )
    z = v["versus_planner"]
    assert z["ties"] == 1 and z["losses"] == a["disagreements"] == 0
    r.para(
        L,
        412,
        D,
        f"After averaging seeds for each layout, the script beat the planner on {z['wins']} layouts and tied on one. The script’s peak was identical across seeds on every layout. Resampling 300 paired scene means 10,000 times gave a 95% interval of [{a['scene_ci'][0]:.3f}, {a['scene_ci'][1]:.3f}] for its mean and the interval on page 1 for the difference. The comparison changes both perception and control, so it cannot isolate the effect of planning.",
        10.35,
        14.45,
        maxh=74,
    )
    r.sub(500, "Compute on the same Apple M4 Pro")
    t = load("timing/matched.json")
    r.para(
        L,
        512,
        D,
        f"With one worker, the planner averaged {t['planner_mean_agent_s']:.2f} s of agent time across the first three scenes and all three seeds. Each script run rounded to 0.0 s. Allowing 0.05 s per measurement in either direction gives an upper ratio of <b>{t['ratio_upper_bound_due_to_rounding']:.6f}×</b> on those nine pairs. The planner uses MPS and the script uses NumPy. The timer excludes physics and rendering.",
        10.4,
        14.4,
        maxh=74,
    )
    b = timing["validation_bound_with_observed_subset"]
    r.para(
        L,
        585,
        D,
        f"All 900 script runs took {a['seconds'] / 60:.1f} minutes with seven workers. Their rounded agent times averaged {a['mean_rounded_agent_s']:.4f} s. For a 900-run planner total containing the nine measured times, even setting the other 891 to zero gives a lower mean of {b['mean_planner_s_lower_bound']:.3f} s after rounding. The corresponding ratio is at most {ceil(10000 * b['ratio_upper_bound']) / 10000:.4f}×, within the 3× cap under that assumption.",
        10.4,
        14.4,
        maxh=73,
    )
    r.cap(
        L,
        666,
        D,
        "T  /  We timed nine planner episodes locally. Its full performance row comes from the staff logs. Concurrent work can affect elapsed times. This bound applies only to a total including those observations. Course VM timing and held-out performance have yet to be measured.",
        48,
    )
