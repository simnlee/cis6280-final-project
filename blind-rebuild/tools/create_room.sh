#!/bin/bash
set -eu
: "${RUN:?}" "${PY:?}"
work="$(cd "$RUN/room" && pwd -P)"
base=$("$PY" -c "import sys;print(sys.base_prefix)")
venv=$("$PY" -c "import sys;print(sys.prefix)")
cat > "$work/scope.sb" <<END
(version 1)
(allow default)
(deny network* file-write*)
(deny file-read* (subpath "/Users") (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/Volumes") (subpath "/opt") (subpath "/usr/local") (subpath "/private/var/tmp"))
(allow file-read* (subpath "$work/work") (subpath "$work/demonstrations") (subpath "$base") (subpath "$venv"))
(allow file-read-metadata (literal "$work") (literal "/private/tmp"))
(allow file-write* (subpath "$work/work") (literal "/dev/null") (literal "/dev/tty"))
END
cat > "$work/go" <<END
#!/bin/sh
cd "$work/work" || exit 1
exec /usr/bin/env -i PATH="$venv/bin:/usr/bin:/bin:/usr/sbin:/sbin" TMPDIR="$work/work" HOME="$work/work" LANG=en_US.UTF-8 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /usr/bin/sandbox-exec -f "$work/scope.sb" /bin/bash --noprofile --norc -se
END
chmod 700 "$work/go"
