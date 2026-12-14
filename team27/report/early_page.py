from layout import *
from results import number, percent


def early(r, e):
    r.new("Experiment A2     /     First pickup", "Ranking at the first pickup")
    r.title(84, "Does choosing earlier help?", 24)
    r.para(
        L,
        100,
        D,
        "As a follow-up, we reused three conditions from the 64-scene component test. At reset, the ranker chooses a complete script. It can keep our default, use the standard wide grasp, or break height ties by slot. All three plans come from the same camera pair. Only the first 80 controls are scored.",
        10.6,
        14.9,
        maxh=60,
    )
    r.sub(181, "Separate the model prediction from the choice of goal")
    r.para(
        L,
        193,
        D,
        "We rolled the supplied model forward 16 blocks from the initial images. The target was the average step-80 embedding from the same 45 training demonstrations as on page 5. We picked the closest predicted embedding and broke ties in table order. For diagnosis, we also encoded the actual step-80 images from all three training rollouts and applied the same rule. This second ranking needs access to alternative futures.",
        10.4,
        14.4,
        maxh=74,
    )
    rows = []
    for key, label in [
        ("full", "Default script"),
        ("original_pose", "Standard wide grasp"),
        ("no_width_order", "Ties by slot"),
        ("uniform", "Uniform random, expectation"),
        ("predicted", "World-model ranking"),
        ("image", "Observed-image ranking"),
        ("best", "Hindsight best per metric"),
    ]:
        rows.append(
            [
                label,
                number(e["peak"][key]),
                number(e["last"][key]),
                percent(e["success"][key]),
            ]
        )
    r.table(
        276,
        ["Selector", "Mean peak", "Mean end", "Held 4"],
        [229, 98, 98, 97],
        rows,
        hot=(0, 4),
        row=20.6,
        fs=10,
    )
    r.cap(
        L,
        448,
        D,
        "A2  /  The choice uses one short prediction. The outcomes measure the entire script in simulation. The last two rows require privileged information and serve only as diagnostics. These 64 training scenes overlap exactly with B3.",
    )
    r.sub(504, "Which script did each ranking rule prefer?")
    rows = load("experiment_a/early_choices.json")
    items = [r0 for r0 in rows if r0["variable"]]
    grid = [
        [sum(s["predicted"] == u and s["image"] == v for s in items) for v in range(3)]
        for u in range(3)
    ]
    assert (
        len(items) == e["variable"]
        and sum(grid[i][i] for i in range(3)) == e["agreement_on_variable"]
    )
    labs = ["Default", "Standard", "Slot"]
    r.marker(L, 528, "PREDICTED    /    OBSERVED IMAGE")
    for j, label in enumerate(labs):
        r.text(L + 102 + j * 55, 546, label, "B", 8.85, GRAY, "center")
    for i, lab in enumerate(labs):
        yy = 553 + i * 23
        r.text(L, yy + 14, lab, "B", 9.55)
        for j, n in enumerate(grid[i]):
            r.rect(L + 75 + 55 * j, yy, 53, 21, GREEN if i == j else SOFT)
            r.text(
                L + 102 + 55 * j,
                yy + 14,
                n,
                "B",
                10.2,
                WHITE if i == j else INK,
                "center",
            )
    r.para(
        311,
        520,
        256,
        f"On {64 - len(items)} scenes every script began with identical controls. Among the other {len(items)}, the model and actual images picked the same script in {e['agreement_on_variable']}. Across all 64, the model selected the default {e['choices'][0]} times, the standard grasp once and the slot tie-break {e['choices'][2]} times.",
        10.05,
        13.9,
        maxh=108,
    )
    assert (
        e["success"]["different"] == 4
        and e["success"]["wins"] == e["success"]["losses"] == 0
    )
    r.callout(
        639,
        "Why a better forecast may still miss the goal",
        "Only four layouts differed in hold success. Ranking switched away from the default 12 times without changing any holds. Using the actual images recovered one hold on scene 416068 and lost one on 416046. Even the observed step-80 target was an imperfect guide to final stability.",
        88,
    )
