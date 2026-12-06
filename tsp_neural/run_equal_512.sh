#!/usr/bin/env bash
# Run the fixed-budget public comparison sequentially on one GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON_BIN:-/opt/conda/bin/python}
root=${COURSE_ROOT:-/nfs1}
out=$root/outputs/tsp-neural-v2/equal-512
weights=$root/checkpoints/tsp-neural-v2
dataset=$root/datasets/ttpl/data/TSP/test/MCTS_tsp1000_test_concorde.txt
ref=$root/datasets/maskco/tsp1000_concorde_23.11812.npz
mkdir -p "$out/checkpoints"
exec 9>"$out/benchmark.lock"
flock -n 9
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
stage=preparing
trap 'rc=$?; printf "failed %s (%s)\n" "$stage" "$rc" > "$out/status"; exit "$rc"' ERR

announce() {
    stage=$1
    printf '%s %s\n' "$(date -Iseconds)" "$stage"
    printf '%s\n' "$stage" > "$out/status"
}

snapshot() {
    if [[ ! -s "$2" ]]; then
        cp "$1" "$2.tmp"
        mv "$2.tmp" "$2"
    fi
}

common=(--dataset "$dataset" --concorde-npz "$ref" --augmentations 8 --windows 512
        --window-batch 16 --policy random --seed 0 --instance-batch 8 --resume)

announce preparing
snapshot "$weights/sil-tsp1000.pt" "$out/checkpoints/sil-official.pt"
snapshot "$weights/supervised/latest.pt" "$out/checkpoints/sil-supervised-5000.pt"
snapshot "$weights/repair/latest.pt" "$out/checkpoints/sil-repair-3000.pt"
snapshot "$root/checkpoints/lehd/tsp100/checkpoint-150.pt" "$out/checkpoints/lehd-150.pt"

for method in sil-supervised-5000 sil-repair-3000 lehd-512 sil-official; do
    announce "$method"
    if [[ "$method" == lehd-512 ]]; then
        opts=(--checkpoint "$out/checkpoints/lehd-150.pt" --lehd-repo "$root/code/ttpl-d9687fc")
    else
        opts=(--amp --checkpoint "$out/checkpoints/$method.pt")
    fi
    "$py" -m tsp_neural.evaluate benchmark "${common[@]}" "${opts[@]}" --output "$out/$method"
done

announce comparing
"$py" -m tsp_neural.compare_512 "$out"
announce complete
