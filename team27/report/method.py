from layout import *


def method(r):
    r.new("Method     /     Controller", "From pixels to controls")
    r.title(84, "One look, four planned placements")
    r.para(
        L,
        100,
        D,
        "The task varies box size, material and position within a fixed workspace. We use the first RGB pair to estimate the geometry, then commit to a motion sequence. The controller never queries the simulator, goal images, joint sensors or episode identifier.",
        11,
        15.5,
        maxh=49,
    )
    labels = [
        ("01   OBSERVE", "2 RGB views", "128 × 128 each"),
        ("02   ESTIMATE", "4 box estimates", "Width, height, XY"),
        ("03   PLAN", "4 transfers", "Grasp, carry, release"),
        ("04   EXECUTE", "5 × 25 block", "One every 0.5 s"),
    ]
    for i, (label, main, detail) in enumerate(labels):
        x = L + i * 133
        r.rect(x, 166, 123, 77, INK if i == 3 else SOFT)
        r.marker(x + 10, 183, label, "#9EE2CB" if i == 3 else GREEN)
        r.text(x + 10, 206, main, "B", 12.4, WHITE if i == 3 else INK)
        r.text(x + 10, 228, detail, "A", 9, WHITE if i == 3 else GRAY)
        if i < 3:
            r.line(x + 123, 205, x + 132, 205, GREEN, 1.1)
            r.line(x + 129, 202, x + 132, 205, GREEN, 1.1)
            r.line(x + 129, 208, x + 132, 205, GREEN, 1.1)
    r.sub(273, "Estimate geometry at reset")
    r.para(
        L,
        284,
        311,
        "Project the nominal slots at z = 35 mm into the two fixed 58° cameras. Crop 17 × 17 pixels per view. For maximum and minimum RGB values M and m, multiply two terms clipped to [0, 1], namely 5((M − m)/(M + 1) − 0.38) and (M − 45)/50. Concatenate the masks. Fit one 578-feature ridge regression per slot on 1,024 training resets, with penalty 1 and a free intercept.",
        10.15,
        14.0,
        maxh=102,
    )
    r.para(
        L,
        391,
        311,
        "Round predicted heights above 70 mm to 85 mm and the rest to 55 mm. For width, minimize total squared error over the 36 assignments of 50, 55 and 60 mm in which each occurs at least once. This uses the public inventory rule. XY estimates stay continuous.",
        10.15,
        14.0,
        maxh=85,
    )
    r.photo("01-start.png", 382, 284, 185, 149, 0, 1)
    r.cap(
        382,
        440,
        185,
        "Training scene 415000. The policy sees the original low-resolution images.",
    )
    r.line(L, 481, R, 481)
    r.sub(509, "Convert pose targets into bounded increments")
    r.para(
        L,
        521,
        D,
        "Sort by increasing height, then decreasing width, keeping slot order on ties. Initialize the wrist at (x − 115, y, 205) mm from slot one and open at the 50 mm preset. Use the course posture matching width, except the 55 mm preset for 60 × 55 mm boxes. Add 0.17 rad of flexion, or 0.30 for 60 × 85 mm. Clip to actuator limits.",
        10.4,
        14.5,
        maxh=74,
    )
    r.para(
        L,
        596,
        D,
        "For height h and planned stack S, carry at max(180, S + h + 60) mm. Aim the box at (160, 0, S + h/2 + 22) mm. Subtract (125, 0, −55) mm for the 60 mm preset or (115, 0, −35) otherwise to get the wrist target. Interpolate jointly. Divide wrist and finger increments by 15 mm and 0.15 rad respectively. Add h to S after release. Send zeros when done.",
        10.4,
        14.5,
        maxh=77,
    )
    r.callout(
        679,
        "Motion schedule   /   10 Hz",
        "Clear at 8, approach at 10 and descend at 4 mm/step. Close for 15 steps and hold for 10. Lift at 6, carry at 5 and lower at 2. Open for 25 steps, pause 6, then retract 40 mm past carry height at 7 mm/step.",
        61,
    )


def calibration(r):
    r.new("Experiment B     /     Calibration", "Camera and hand calibration")
    r.title(84, "What the cameras resolve")
    r.para(
        L,
        99,
        D,
        "All camera fits use training resets. On 256 separate training layouts, both views brought median pickup error below half a millimeter. Using the known inventory improved the number of correct widths on eight layouts and reduced it on one. Height was correct for all 1,024 boxes in every row.",
        10.75,
        15,
        maxh=49,
    )
    d = load("outputs/camera.json")
    j = load("outputs/camera_joint.json")["camera.npz"]
    rows = []
    for k, label in [
        ("n193_v1", "193 scenes, front only"),
        ("n193_v2", "193 scenes, both views"),
        ("n1024_v1", "1,024 scenes, front only"),
        ("n1024_v2", "1,024 scenes, both views"),
    ]:
        a = d[k]
        rows.append(
            [
                label,
                f"{a['width_correct'] / 1024:.1%}",
                f"{a['all_sizes_correct']} / 256",
                f"{a['xy_mm_p50_p90'][0]:.2f} mm",
            ]
        )
    rows.append(
        [
            "Both views + width constraint",
            f"{j['correct'][1] / 1024:.1%}",
            f"{j['perfect'][1]} / 256",
            f"{d['n1024_v2']['xy_mm_p50_p90'][0]:.2f} mm",
        ]
    )
    r.table(
        159,
        ["Calibration", "Width correct", "All 4 sizes correct", "Median XY error"],
        [187, 94, 125, 116],
        rows,
        hot=(4,),
        row=21,
    )
    shifted = load("outputs/crop_errors.json")["all_shifts"]
    r.cap(
        L,
        292,
        D,
        f"B1  /  A one-pixel change matters. Shifting both crop centers left, right, up or down by one pixel on these same scenes raised median XY error from 0.32 to {shifted['xy_mm_p50_p90'][0]:.2f} mm and reduced width accuracy to {shifted['correct_width'] / shifted['boxes']:.1%} across 4,096 estimates. This stress test measures sensitivity of the camera fit alone.",
    )
    r.sub(347, "How far would the hand travel past contact?")
    r.para(
        L,
        360,
        D,
        "For the original script with independent widths and a 6 mm gap, we sampled each descent 45 controls before opening. We subtracted actual clearance under the box from the remaining commanded descent. Positive values estimate how far the hand would travel past contact if grasp and support stayed fixed.",
        10.4,
        14.5,
        maxh=60,
    )
    r.marker(L, 436, "PREDICTED OVERTRAVEL    /    MEDIAN MM")
    for x, lab, col in [(355, "55 mm tall", BLUE), (469, "85 mm tall", GREEN)]:
        r.rect(x, 429, 9, 8, col)
        r.text(x + 14, 436, lab, "B", 8.8, GRAY)
    x0 = 145
    for v in range(0, 31, 10):
        x = x0 + 12.25 * v
        r.line(x, 453, x, 568, RULE, 0.6)
        r.text(x, 582, str(v), "A", 8.7, GRAY, "center")
    m = load("outputs/sag.json")["sizes"]
    for i, w in enumerate([50, 55, 60]):
        y = 457 + i * 40
        r.text(L, y + 14, f"{w} mm wide", "B", 10)
        for jv, h in enumerate([55, 85]):
            a = m[f"{w}x{h}"]
            val = a["excess_mm"][1]
            col = (BLUE, GREEN)[jv]
            r.rect(x0, y + jv * 13, val * 12.25, 9, col)
            r.text(x0 + val * 12.25 + 6, y + 8 + jv * 13, f"{val:.1f}", "B", 9.1, col)
    r.cap(
        L,
        594,
        D,
        "B2  /  112 usable releases out of 128 in 32 training scenes. We excluded mismatched sizes, lost holds, premature contacts and incorrect prior supports. Height and order are confounded because short boxes always go first.",
        37,
    )
    r.para(
        L,
        641,
        D,
        "Taller boxes had greater predicted overtravel at every width. We therefore raised the shared release target and tested the change in simulation. This estimate includes tilt and slip already present at the measurement. It cannot establish actual penetration or determine a correction for each material.",
        10.45,
        14.7,
        maxh=60,
    )
    r.cap(
        L,
        710,
        D,
        "Training-only measurements used object bounds, contacts and tower membership. No privileged signal enters the action program. Commands B1 and B2 are indexed on page 9.",
    )


def footerpage(r, code_url=None):
    r.new("Reproduction     /     Code", "Code, evidence and disclosures")
    r.title(84, "Reproduce the result")
    r.para(
        L,
        101,
        D,
        "The submission includes the frozen controller, fitted parameters, experiment code, training records and untouched evaluator reports. Open the paperclip attachment in a desktop PDF reader or use the companion ZIP if your viewer hides attachments.",
        10.65,
        15,
        maxh=48,
    )
    r.rect(L, 161, D, 70, INK)
    r.text(
        L + 16, 182, "FROZEN CONTROLLER     /     14 DECEMBER 2026", "B", 8.5, "#A3E6D3"
    )
    r.text(
        L + 16,
        205,
        "6516156509669d5610e81373d2e63d8503de35cc",
        "Courier-Bold",
        10.85,
        WHITE,
    )
    r.text(
        L + 16,
        220,
        "team27-code.zip     /     See COMMANDS.md for the full invocation behind each table.",
        "A",
        8.9,
        WHITE,
    )
    for x, lab in [(471, "ZIP"), (527, "IPYNB")]:
        r.text(x, 182, lab, "B", 8.5, "#A3E6D3", "center")
    if code_url:
        r.text(546, 220, "Open code online", "B", 8.6, "#A3E6D3", "right")
        r.url(code_url, 448, 207, 104, 18)
    r.sub(261, "Command index")
    index = [
        ("V", "Validation", "run_validation.py --workers 7    /    analyze.py"),
        ("T", "Time comparison", "timing/launch.py    /    timing/ratio.py"),
        (
            "A",
            "Candidate ranking",
            "experiment_a/confirm/collect.py, rank.py, check.py and ../early.py",
        ),
        (
            "B1",
            "Camera fit",
            "calibrate.py    /    camera_check.py    /    camera_stress.py",
        ),
        (
            "B2",
            "Physical diagnostics",
            "diagnose.py    /    grasp_check.py    /    trace.py",
        ),
        ("B3", "Ablations", "screen.py ablate.json    /    summarize_train.py"),
        (
            "D",
            "Example rollout",
            "demo/record.py    /    compare.py    /    replay_cases.py",
        ),
    ]
    for i, (tag, label, cmd) in enumerate(index):
        y = 284 + i * 20
        r.marker(L, y, tag)
        r.text(80, y, label, "B", 9.7)
        r.text(214, y, cmd, "A", 9.6, GRAY, limit=351)
        r.line(L, y + 6, R, y + 6, RULE, 0.4)
    r.sub(450, "Data and implementation")
    r.para(
        L,
        462,
        D,
        "We used course camera geometry, grasp presets, simulation, logs and checkpoints. The course controller informed the choice to move short boxes first and add finger flexion. Training-only labels included dimensions, poses, material, contacts, bounds, supports and placement events. We saved common actuator limits, and simulation states for rendering the demo. No external demonstrations were used. Inspired by Pixel Code Policy [5], our script takes RGB inputs without access to simulator state, scene IDs, seeds or per-scene plans [6].",
        10.35,
        14.5,
        maxh=85,
    )
    r.sub(558, "AI-use statement")
    r.para(
        L,
        570,
        D,
        "OpenAI Codex was used to inspect the course code and literature, implement the deterministic controller and calibration, select and run training experiments, integrate the evaluator, analyze results and produce the report and video. Our policy runs a fixed NumPy program at evaluation time. The supplied world model is used only for comparisons.",
        10.3,
        14.4,
        maxh=73,
    )
    r.marker(L, 663, "PRIMARY SOURCES    /    CLICK TO OPEN")
    urls = [
        (
            "Course code and evaluation",
            "https://github.com/GMLR-Penn/cis6280-final-project/tree/9540172640099ac764e3eeca52d09265dbb018fb/assignment",
        ),
        (
            "Published validation logs",
            "https://huggingface.co/YongYong/cis6280-stack-world-models-v2/tree/main/eval/planning-val300",
        ),
        (
            "Training data and labels",
            "https://huggingface.co/datasets/YongYong/cis6280-stack-datasets-v2",
        ),
        (
            "World-model checkpoints",
            "https://huggingface.co/YongYong/cis6280-stack-world-models-v2/tree/main/jepa/smwm-c3",
        ),
        ("Pixel Code Policy, arXiv 2611.40331", "https://arxiv.org/abs/2611.40331"),
        (
            "Training-track clarification",
            "https://edstem.org/us/courses/104588/discussion/8560833?comment=19861123",
        ),
    ]
    for i, (lab, url) in enumerate(urls):
        x = L + 268 * (i % 2)
        y = 682 + 18 * (i // 2)
        r.text(x, y, f"[{i + 1}]   {lab}", "A", 9.5, BLUE)
        r.url(url, x, y - 11, 245, 15)
