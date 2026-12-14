"""Make a standalone, auditable notebook of the frozen controller and evaluator entry."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from textwrap import dedent

TEAM = Path(__file__).resolve().parent
UPSTREAM = "9540172640099ac764e3eeca52d09265dbb018fb"
FROZEN = "6516156509669d5610e81373d2e63d8503de35cc"


def build(dest):
    cells = []

    def cell(text, md=False):
        obj = dict(
            cell_type="markdown" if md else "code",
            metadata={},
            source=dedent(text).strip().splitlines(True),
            id=f"team27-{len(cells):02d}",
        )
        if not md:
            obj.update(outputs=[], execution_count=None)
        cells.append(obj)

    cell(
        f"""# Four boxes from two views
Team 27 · Chenglin Cai and Daniel Mika · Training track

This notebook contains the exact runtime source and calibration frozen at commit `{FROZEN}`. It writes into a new directory, verifies SHA-256 hashes, then launches the original course evaluator with the scripted agent factory. The separate submission ZIP contains the training procedures, unmodified result JSONs, controls and analysis. No inference-time model download, scene identifier or privileged state is used.

## 1. Set up the course environment
Start this notebook from the root of the [course checkout](https://github.com/GMLR-Penn/cis6280-final-project/tree/{UPSTREAM}) at commit `{UPSTREAM}` after running its setup and fetching assets. The validation environment used Python 3.12, NumPy 2.5.3, MuJoCo 3.13.0 and PyTorch 2.14.0. On a Linux GPU use EGL. On macOS the launcher selects the native backend. The last cell runs all 900 episodes and may take considerable time.""",
        True,
    )
    cell("""import base64, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
course = Path.cwd()
assert (course/'assignment/training/planning/evaluate.py').is_file(), 'Start from the course root.'
assert (course/'assets/sharpa-size-grasps.json').is_file()
dest = Path(tempfile.mkdtemp(prefix='team27-', dir=course))
print('Submission extraction directory',dest)""")
    names = [
        "geometry.py",
        "controller.py",
        "evaluate_script.py",
        "run_validation.py",
        "final.json",
        "camera.npz",
    ]
    sig = json.loads((TEAM / "outputs/validation-signature.json").read_text())
    for n in names:
        data = (TEAM / n).read_bytes()
        h = hashlib.sha256(data).hexdigest()
        if n in sig:
            assert sig[n] == h
        cell(f"### {n}", True)
        if n.endswith(".npz"):
            b = base64.b64encode(data).decode("ascii")
            text = (
                "data = base64.b64decode(\n"
                + "\n".join("    " + repr(b[i : i + 96]) for i in range(0, len(b), 96))
                + "\n)"
            )
        else:
            assert "'''" not in data.decode()
            text = "data = r'''" + data.decode() + "'''.encode('utf-8')"
        cell(
            text
            + "\nassert hashlib.sha256(data).hexdigest() == "
            + repr(h)
            + "\n(dest/"
            + repr(n)
            + ").write_bytes(data)"
        )
    cell(
        """## 2. Validation
This cell runs all scenes and seeds independently. The original JSONs remain in the printed extraction directory. For the separate held-out evaluation, retain every file and use the forthcoming staff scene arguments with the same agent entry point. This cell runs validation only.""",
        True,
    )
    cell("""env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(course),str(dest)]), PYTHONDONTWRITEBYTECODE='1')
subprocess.run([sys.executable,str(dest/'run_validation.py'),'--workers','7'],env=env,cwd=course,check=True)
for p in sorted((dest/'outputs/validation').glob('*.json')):
    result=json.loads(p.read_text())
    print(result['sample_seed'],result['summary'])""")
    dest.write_text(
        json.dumps(
            dict(
                cells=cells,
                metadata=dict(
                    kernelspec=dict(
                        display_name="Python 3", language="python", name="python3"
                    )
                ),
                nbformat=4,
                nbformat_minor=5,
            ),
            indent=1,
            ensure_ascii=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    build(parser.parse_args().dest)
