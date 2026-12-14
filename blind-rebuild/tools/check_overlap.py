"""Post-run audit. Identify repeated observations and attribute combinations.
Only the auditor uses scene IDs. No policy is loaded and no fitting is performed.
"""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from seal import ROOT, verify

from assignment.training.data.task import StackTaskEnv, TaskConfig


def reset_hash(seed):
    env = StackTaskEnv(
        TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed
    )
    try:
        env.reset(("init", seed))
        env.env.resolution = 128
        image = np.concatenate(env.env.render(), axis=1)
        assert image.shape == (128, 256, 3)
        boxes = tuple(
            (round(o.size[0] * 1000), round(o.size[2] * 1000), str(o.material))
            for o in env.env.config.objects
        )
        xy = tuple(tuple(map(float, o.xy)) for o in env.env.config.objects)
        return hashlib.sha256(image.tobytes()).hexdigest(), boxes, xy
    finally:
        env.close()


if __name__ == "__main__":
    manifest = verify()
    train_ids = manifest["dev"]
    eval_ids = manifest["reserved"]
    tests = sorted((ROOT / "development").glob("*/test.json"))
    selected = [json.loads(p.read_text()) for p in tests]
    screen_ids = {train_ids[i] for trial in selected for i in trial["demonstrations"]}
    assert not screen_ids.intersection(eval_ids)
    assert (
        selected[-1]["files"]
        == json.loads((ROOT / "records/freeze.json").read_text())["files"]
    )
    with ProcessPoolExecutor(4) as pool:
        all_rows = list(pool.map(reset_hash, train_ids + eval_ids))
    tr, ev = all_rows[:200], all_rows[200:]
    train_types = {box for _, boxes, _ in tr for box in boxes}
    train_slots = {(slot, box) for _, boxes, _ in tr for slot, box in enumerate(boxes)}
    train_configs = {b for _, b, _ in tr}
    train_observations = {h for h, _, _ in tr}
    train_full = {(b, xy) for _, b, xy in tr}
    result = {
        "development": len(tr),
        "reserved": len(ev),
        "common_scene_ids": len(set(train_ids).intersection(eval_ids)),
        "development_screen_layouts": len(screen_ids),
        "screened_reserved": len(screen_ids.intersection(eval_ids)),
        "selected_files_equal_freeze": True,
        "unique_initial_rgb_pairs": len(set(x[0] for x in all_rows)),
        "reserved_exact_initial_rgb_matches": sum(
            h in train_observations for h, _, _ in ev
        ),
        "reserved_exact_sizes_materials_xy_matches": sum(
            (b, xy) in train_full for _, b, xy in ev
        ),
        "reserved_same_size_material_arrangement_ignoring_xy": sum(
            b in train_configs for _, b, _ in ev
        ),
        "distinct_train_width_height_material_combinations": len(train_types),
        "reserved_objects": sum(len(b) for _, b, _ in ev),
        "reserved_objects_known_width_height_material": sum(
            box in train_types for _, b, _ in ev for box in b
        ),
        "reserved_objects_same_slot_known_width_height_material": sum(
            (i, box) in train_slots for _, b, _ in ev for i, box in enumerate(b)
        ),
    }
    path = ROOT / "records/overlap.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path.read_text())
