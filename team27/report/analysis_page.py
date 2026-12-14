from layout import *


def failure(r):
    r.new("Analysis     /     Failure cases", "Anatomy of three failures")
    r.title(84, "When a scripted transfer fails")
    r.para(
        L,
        101,
        D,
        "Both runs correctly identified a 60 × 55 mm blue box in training scene 412003. We replayed the same two initial images and changed only the grasp. The first run lost the box during transport, before the planned descent even began.",
        10.65,
        15,
        maxh=48,
    )
    for i, (fname, k, err) in enumerate(
        [
            ("before.png", "60 mm posture  /  0.30 rad", "147.3 mm"),
            ("after.png", "55 mm posture  /  0.17 rad", "3.4 mm"),
        ]
    ):
        x = L + i * 264
        r.photo(fname, x, 160, 258, 145, 1, 1, dy=-5)
        r.rect(x, 305, 258, 23, INK if not i else GREEN)
        r.text(x + 8, 320, k, "B", 9.05, WHITE)
        r.text(x + 250, 320, err, "B", 9.05, WHITE, "right")
    r.cap(
        L,
        336,
        D,
        "D  /  Horizontal error from the target center, 35 steps after opening began. Both runs use the earlier 18 mm gap to isolate posture and flexion together. The frozen controller uses 22 mm. See demo/failure.json.",
        34,
    )
    r.para(
        L,
        379,
        D,
        "In the first run the box hit the table without hand contact at step 207. Descent was scheduled for step 226. The script continued as though it had a base, reaching just one box. The smaller posture kept contact through lowering and finished with four held. This single paired example explains one failure mechanism. It cannot distinguish the palm offset from the finger margin.",
        10.35,
        14.5,
        maxh=73,
    )
    r.sub(460, "Two failures of the frozen controller on validation")
    cases = [
        (
            101945,
            [800, 900, 1400],
            0,
            "A dropped box breaks the plan",
            "The bottom two remain in place. Orange falls during the third carry. Purple ends up beside the stack. The script has no way to revise its assumed support height.",
        ),
        (
            102626,
            [1310, 1320, 1350],
            0,
            "Four boxes for less than a second",
            "The count first reached four at step 1,312. The orange box slid off before the ten-step hold. The other three remained standing, so this scored four and finished at three.",
        ),
    ]
    for i, (s, steps, cam, title, desc) in enumerate(cases):
        y = 475 + i * 109
        for j, step in enumerate(steps):
            x = L + 89 * j
            r.photo(
                f"replays/{s}-{step}.png",
                x,
                y,
                86,
                78,
                cam,
                1.33,
                dy=-11 if i == 0 else 1,
            )
            r.rect(x, y + 78, 86, 16, INK)
            r.text(x + 43, y + 89, f"Step {step:,}", "B", 8.05, WHITE, "center")
        r.marker(327, y + 10, f"SCENE {s}    /    SEED 0")
        r.text(327, y + 29, title, "B", 11.3, INK, limit=241)
        r.para(327, y + 36, 240, desc, 9.65, 12.65, BLACK, 56)
    r.cap(
        L,
        696,
        D,
        "D  /  We selected the lowest peak and the only four-box peak without a hold in seed 0. Crops come from diagnostic video replays with identical episode statistics apart from timing. These replays are excluded from the official results.",
        40,
    )
