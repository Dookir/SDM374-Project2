#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

course_root=${COURSE_ROOT:-/nfs1}
run_dir=${EXTENDED_OUTPUT:-"$course_root/outputs/tsp-neural-extended-v2"}
python_bin=${PYTHON_BIN:-/opt/conda/bin/python}
mkdir -p "$run_dir" "$course_root/logs/tsp-neural-direct-next"
exec 9>"$course_root/logs/tsp-neural-direct-next/gpu.lock"
flock 9
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$python_bin" -u -m tsp_neural.extended_eval --root "$course_root" --output "$run_dir" "$@"
