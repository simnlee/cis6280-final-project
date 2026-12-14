#!/bin/bash
# Post-evaluation verification only. macOS with uv and sandbox-exec.
set -euo pipefail
EXP="$(cd "$(dirname "$0")/.." && pwd -P)"
: "${PY:?Set PY to a Python 3.12 interpreter with NumPy available}"
TEMP="$(mktemp -d /private/tmp/isolated-refit.XXXXXXXX)"
trap 'rm -rf -- "$TEMP"' EXIT
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
base="$("$PY" -c 'import sys,os;print(os.path.realpath(sys.executable))')"
mkdir -p "$TEMP/room/work"
uv venv --offline --python "$base" "$TEMP/room/env"
uv pip install --offline --python "$TEMP/room/env/bin/python" numpy==2.5.3
ln -sf "$base" "$TEMP/room/env/bin/python"
RUN="$TEMP" PY="$TEMP/room/env/bin/python" bash "$EXP/tools/create_room.sh"
cp "$EXP/builder/fit.py" "$EXP/frozen/policy.py" "$TEMP/room/work/"
"$PY" - "$EXP" "$TEMP/room" <<'PY'
import sys,hashlib,json,zipfile,shutil
from pathlib import Path
exp,dst=map(Path,sys.argv[1:])
files=json.loads((exp/'records/development.json').read_text())
assert len(files)==200
with zipfile.ZipFile(exp/'demonstrations.zip') as z:
    assert len(z.namelist())==200
    (dst/'demonstrations').mkdir()
    for i,rec in enumerate(files):
        n=f'demonstrations/demo_{i:03}.npz'
        with z.open(n) as src,(dst/n).open('xb') as f:
            shutil.copyfileobj(src,f,1024*1024)
        assert hashlib.sha256((dst/n).read_bytes()).hexdigest()==rec['sha256']
print('200 input archives recovered with matching hashes.')
PY
# Probe outside files from a separate invocation. Do not pass their paths to fit.py.
"$TEMP/room/go" <<SHELL
python - <<'PY'
from pathlib import Path
for path in [r"$EXP/frozen/parameters.npz",r"$EXP/records/split.json",r"$EXP/../team27/controller.py",r"$EXP/results/summary.json"]:
    try: Path(path).read_bytes()
    except PermissionError: pass
    else: raise RuntimeError("Unexpected access to prior results")
assert sorted(p.name for p in Path('.').iterdir())==['fit.py','policy.py']
print('Work directory contains fit.py and policy.py only. Access to existing fit, split, old policy and results blocked.')
PY
SHELL
"$TEMP/room/go" <<'SHELL'
python fit.py 200
SHELL
"$PY" - "$EXP/frozen/parameters.npz" "$TEMP/room/work/parameters.npz" <<'PY'
import numpy as np,sys
with np.load(sys.argv[1],allow_pickle=False) as before,np.load(sys.argv[2],allow_pickle=False) as after:
    assert set(before.files)==set(after.files)
    for k in before.files: np.testing.assert_array_equal(before[k],after[k])
    print('Exact match on all',len(before.files),'arrays:',', '.join(before.files))
PY
