from layout import *


def number(v):
    return f"{v:.3f}"


def percent(v):
    return f"{v:.1%}"


def front(r, v):
    r.new("Official validation", "Four boxes from two views")
    r.title(91, "Four boxes from two views", 31.2)
    r.text(
        L,
        114,
        "Calibrating a scripted robotic hand from a single pair of images",
        "G",
        14,
        GRAY,
    )
    r.text(
        L,
        137,
        "Chenglin Cai  •  Daniel Mika     /     University of Pennsylvania     /     December 14, 2026",
        "A",
        9.6,
        GRAY,
    )
    for i, (frame, tag) in enumerate(
        [
            ("01-start", "01     Estimate"),
            ("02-carry", "02     Carry"),
            ("05-complete", "03     Hold"),
        ]
    ):
        x = L + i * 176
        r.photo(frame + ".png", x, 154, 170, 139, side=0 if i < 2 else 1)
        r.rect(x, 293, 170, 23, INK)
        r.text(x + 10, 308, tag, "B", 8.75, WHITE)
    r.cap(
        L,
        324,
        D,
        "D  /  One successful training rollout, scene 415000, rendered again at high resolution. The controller used two 128 × 128 RGB inputs at reset. It produced the rest of the sequence without visual feedback.",
    )
    r.sub(379, "Can calibration substitute for replanning in a fixed workspace?")
    r.para(
        L,
        391,
        D,
        "Our hypothesis was that a fixed camera rig and a small set of box dimensions make the first observation informative enough to plan all four transfers. We fitted a linear readout for geometry, then scripted the wrist and finger motions. We predicted that correcting grasp and release errors would improve four-box holds, even when the official peak count changed little.",
        10.5,
        14.7,
        maxh=77,
    )
    a = v["script"]
    r.marker(L, 476, "OFFICIAL VALIDATION     /     300 SCENES × 3 SAMPLE SEEDS")
    rows = []
    for k, label in [
        ("single", "Single sample¹"),
        ("planner", "16 candidates + WM¹"),
        ("script", "Two-view script"),
    ]:
        s = v[k]
        rows.append(
            [
                label,
                *[number(x) for x in s["peak_by_seed"]],
                f"{s['peak']:.2f}",
                number(s["end"]),
                percent(s["held"]),
            ]
        )
    r.table(
        488,
        ["Policy", "Seed 0", "Seed 2", "Seed 3", "Mean boxes", "End", "Held 4"],
        [150, 60, 60, 60, 78, 54, 60],
        rows,
        hot=(2,),
        row=23,
        fs=10.1,
    )
    r.cap(
        L,
        589,
        D,
        "V  /  ¹ From six staff logs [2]. Mean boxes averages the largest connected, hand-free stack rooted in the goal zone at any step. End is the final count. Held 4 requires ten released steps in a row. Each episode allows 1,795 controls.",
        36,
    )
    delta = v["versus_planner"]
    lo, hi = delta["paired_ci"]
    r.callout(
        638,
        "Result   /   paired by scene",
        f"The script averaged <b>{a['peak']:.3f} boxes</b>. Its advantage over the planner was {delta['peak_diff']:.3f} boxes, with a 95% scene-bootstrap interval of [{lo:.3f}, {hi:.3f}]. It completed the four-box hold in <b>{a['held_count']} of 900</b> episodes. See page 8 for compute. Held-out scoring is separate.",
        87,
    )


def ablations(r, b):
    r.new("Experiment B     /     Control", "Component tests")
    r.title(84, "Which decisions kept the tower up?", 23)
    r.para(
        L,
        99,
        D,
        "We froze the controller before testing nine conditions on the same 64 new training scenes. Two simpler variants each held one more tower than our script. The results support careful pickup and release calibration. They provide little evidence that breaking ties by width or jointly decoding widths helps control.",
        10.55,
        14.8,
        maxh=60,
    )
    labels = [
        ("full", "Full script"),
        ("original_pose", "Standard grasp on 60 × 55 mm"),
        ("low_release", "Release at 6 mm instead of 22"),
        ("no_joint", "Independent width estimates"),
        ("old_fit", "Original camera fit, 193 scenes"),
        ("fixed_xy", "Nominal pickup and initial wrist XY"),
        ("no_width_order", "Shortest first, ties in slot order"),
        ("single_profile", "55 mm grasp + slot tie-break"),
        ("pilot", "Original script, all early settings"),
    ]
    tab = b["ablate"]
    rows = []
    for key, label in labels:
        t = tab[key]
        rows.append(
            [
                label,
                number(t["peak"]),
                number(t["end"]),
                f"{t['reached']}/64",
                f"{t['held']}/64",
                f"{t['held_wins']} / {t['held_losses']}" if key != "full" else "—",
            ]
        )
    r.table(
        163,
        ["Condition", "Peak", "End", "Hit 4", "Held 4", "Gains / losses"],
        [212, 53, 53, 55, 60, 89],
        rows,
        hot=(0,),
        row=20.5,
        fs=9.8,
    )
    r.cap(
        L,
        377,
        D,
        "B3  /  Gains and losses count holds gained and lost by each variant relative to the full script. The original camera fit used 193 course demonstration frames. B1 used fresh resets. The pilot differs in several ways. All runs used course dynamics.",
        38,
    )
    f = tab["full"]
    low = tab["low_release"]
    a = tab["original_pose"]
    lo, hi = low["hold_delta_ci"]
    r.sub(440, "Separate a brief fourth placement from a sustained one")
    r.para(
        L,
        453,
        D,
        f"Changing the nominal gap from 6 to 22 mm moved peak count from {low['peak']:.3f} to {f['peak']:.3f} and holds from {low['held']} to {f['held']}. The paired hold-rate change was {(f['held'] - low['held']) / 64 * 100:+.1f} percentage points (95% bootstrap interval {(-hi) * 100:+.1f} to {(-lo) * 100:+.1f}). Restoring nominal XY also cost 25 holds. The compact grasp added {f['held']-a['held']}.",
        10.55,
        14.8,
        maxh=61,
    )
    r.sub(535, "How we selected the grasp and release")
    r.para(
        L,
        548,
        D,
        "We tried 6, 8, 10 and 14 mm gaps on 36 earlier training scenes. Four-box holds rose from 22 at 6 mm to 33 at 14 mm. Adjusting only two tall sizes still missed 7 holds in 26 scenes. With the improved camera fit and original grasp, 14, 18 and 22 mm gaps held four in 37, 38 and 39 of 42 cases. The compact grasp tied at 43 of 44 in a new comparison of 18 and 22 mm. The earlier screen broke the tie in favor of 22 mm.",
        10.4,
        14.5,
        maxh=88,
    )
    r.callout(
        650,
        "Negative result   /   closing harder",
        "For 32 first placements of a 60 × 55 mm box at an 18 mm gap, median horizontal error 39 steps after opening rose from 11.4 to 14.8 mm as flexion increased from 0.30 to 0.40 rad. With the 55 mm preset and 0.17 rad it fell to 2.7 mm. All three placed the first box in all 32 cases. [B2]",
        83,
    )


def ranking(r, a):
    r.new("Experiment A1     /     Last release", "World-model ranking")
    r.title(84, "Can ranking improve the last release?", 22.1)
    r.para(
        L,
        100,
        D,
        "The deployed script uses no world model. To test the value of ranking, we changed only the final five downward commands and scored three possible continuations on 48 fresh training scenes. Each branch started from the same scene and followed the same prefix.",
        10.6,
        14.9,
        maxh=60,
    )
    r.marker(L, 174, "THE SAME CAMERA HISTORY    /    THREE POSSIBLE ENDINGS")
    r.rect(L, 189, D, 112, SOFT)
    r.text(60, 217, "Shared history", "B", 11, INK)
    r.text(60, 234, "3 image pairs", "A", 9.6, GRAY)
    r.text(60, 249, "2 prior blocks", "A", 9.6, GRAY)
    r.text(60, 273, "Decision point", "B", 9.1, BLUE)
    for j, (s, col) in enumerate(
        [("Lower 7 mm", ORANGE), ("Default", GREEN), ("Higher 7 mm", BLUE)]
    ):
        y = 210 + j * 34
        r.line(159, 244, 201, y, col, 1.4)
        r.rect(201, y - 12, 108, 24, col)
        r.text(255, y + 3, s, "B", 9.75, WHITE, "center")
        r.line(309, y, 340, 244, col, 1.2)
    r.rect(339, 200, 213, 89, INK)
    r.text(351, 220, "Frozen Stage 4 model", "B", 11.2, WHITE)
    r.text(351, 239, "Roll out 5 blocks (25 controls).", "A", 9.9, WHITE)
    r.text(351, 254, "Choose the terminal embedding", "A", 9.9, WHITE)
    r.text(351, 269, "closest to the common target.", "A", 9.9, WHITE)
    r.para(
        L,
        315,
        D,
        "The target is the mean of 45 training embeddings at the first observation on or after a labeled fourth placement. We normalized each proposed action with checkpoint statistics and used squared Euclidean distance in the 192-dimensional latent space. We ran all three branches independently and kept outcomes out of the ranking function.",
        10.35,
        14.3,
        maxh=61,
    )
    rows = []
    for key, label in [
        ("default", "Script, no ranking"),
        ("lower", "Always lower"),
        ("higher", "Always higher"),
        ("uniform_expected", "Uniform random, expectation"),
        ("ranked", "World-model ranking"),
        ("oracle_bound", "Hindsight best per metric"),
    ]:
        rows.append(
            [
                label,
                number(a["peak"][key]),
                number(a["last"][key]),
                percent(a["held"][key]),
            ]
        )
    r.table(
        391,
        ["Selector", "Mean peak", "Mean end", "Held 4"],
        [229, 98, 98, 97],
        rows,
        hot=(0, 4),
        row=20.5,
        fs=10,
    )
    d, l, h = a["choices"]
    r.cap(
        L,
        542,
        D,
        f"A  /  The model chose the default {d} times, the lower release {l} times and the higher release {h} times. The hindsight row uses the best observed branch separately for each metric and cannot be deployed.",
        36,
    )
    assert a["peak"]["different"] == 0 and a["held"]["different"] == 1
    r.sub(598, "How often did the choice matter?")
    r.para(
        L,
        611,
        D,
        "The three releases tied on peak in every scene. Forty-five reached four and three reached three. Only one scene, 414007, differed on hold success. Raising the release preserved all four. The model selected the lower release and finished with two. Both the ranked and default scripts held four on 43 of 48 scenes. With no variation in their paired differences, resampling cannot establish equivalence.",
        10.4,
        14.55,
        maxh=78,
    )
    r.cap(
        L,
        692,
        D,
        "An earlier 32-scene pilot tied at 3.781 mean peak with and without ranking. A late release cannot repair an earlier missed grasp. This motivated a second test at reset, where grasp and pickup order can still change.",
        40,
    )
