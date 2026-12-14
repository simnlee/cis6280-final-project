"""Record the raw evaluator names and give JSON files ZIP-safe basenames.

The checkpoint options produce colons in filenames, which Windows rejects.
Keep a byte-level digest alongside the original name. No JSON is reserialized.
"""

import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "outputs/evaluator_filenames.json"


def normalize():
    index = json.loads(INDEX.read_text()) if INDEX.exists() else {}
    for folder in ["outputs/validation", "timing/mps-script"]:
        files = sorted((ROOT / folder).glob("*.json"))
        assert len(files) == 3
        for src in files:
            data = src.read_bytes()
            seed = json.loads(data)["sample_seed"]
            dest = src.with_name(f"script-seed{seed}.json")
            ref = dest.relative_to(ROOT).as_posix()
            digest = sha256(data).hexdigest()
            if dest != src:
                assert not dest.exists()
                index[ref] = dict(original=src.name, sha256=digest)
                src.rename(dest)
            assert index[ref]["sha256"] == digest
    INDEX.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    print("Intact outputs:", len(index))


if __name__ == "__main__":
    normalize()
