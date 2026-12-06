#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
course_root=${COURSE_ROOT:-/nfs1}
run_dir=${CLOSING_OUTPUT:-"$course_root/outputs/tsp-neural-closing"}
python_bin=${PYTHON_BIN:-/opt/conda/bin/python}
mkdir -p "$run_dir" "$course_root/logs/tsp-neural-direct-next"
exec 9>"$course_root/logs/tsp-neural-direct-next/gpu.lock"
flock -n 9
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

spent=0
clock_file="$run_dir/elapsed-seconds"
if [[ -f "$clock_file" ]]; then
    read -r spent < "$clock_file"
fi
remaining=$((24 * 3600 - spent))
if (( remaining <= 0 )); then
    printf 'The experiment has exhausted its 24-hour allocation.\n' >&2
    exit 1
fi
SECONDS=0
trap 'printf "%s\n" "$((spent + SECONDS))" > "$clock_file.tmp" && mv "$clock_file.tmp" "$clock_file"' EXIT
timeout --signal=INT --kill-after=30s "${remaining}s" "$python_bin" -u -m tsp_neural.closing_run \
    --root "$course_root" --output "$run_dir" "$@"
