#!/usr/bin/env bash
# Course experiment with eight-view construction and no route reconstruction.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${COURSE_ROOT:-/nfs1}
py=${PYTHON_BIN:-/opt/conda/bin/python}
out=$root/outputs/tsp-neural-direct
data=$root/datasets/tsp-neural-direct
splits=$data/splits
weights=$root/checkpoints/tsp-neural-direct
logs=$root/logs/tsp-neural-direct
prior=$root/datasets/tsp-neural-v2/supervised.npz
init=$root/checkpoints/tsp-neural-v2/sil-tsp1000.pt
revised=$data/revised/revised.npz
ttpl=$root/datasets/ttpl/data/TSP
historical=$root/outputs/neural-tsp/quality-v1
public=$ttpl/test/MCTS_tsp1000_test_concorde.txt
concorde=$root/datasets/maskco/tsp1000_concorde_23.11812.npz
baseline=$root/outputs/neural-tsp/lehd-ttpl/routes.jsonl
stage=starting
cpu_pid=

mkdir -p "$out" "$data" "$weights" "$logs" "$root/.tmp"
exec 9>"$out/pipeline.lock"
flock -n 9
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

cleanup() {
    rc=$?
    if [[ "$rc" != 0 ]]; then
        printf 'failed %s (%s)\n' "$stage" "$rc" > "$out/status"
    fi
    if [[ -n "$cpu_pid" ]]; then
        kill "$cpu_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

announce() {
    stage=$1
    printf '%s %s\n' "$(date -Iseconds)" "$stage"
    printf '%s\n' "$stage" > "$out/status.tmp"
    mv "$out/status.tmp" "$out/status"
}

benchmark() {
    "$py" -u -m tsp_neural.evaluate benchmark --construct-only --amp --instance-batch 8 \
        --decode-nodes 64000 --checkpoint "$init" --resume "$@"
}

lehd() {
    local dataset=$1
    local output=$2
    shift 2
    if [[ ! -s "$output" ]]; then
        "$py" -u -m neural_tsp.lehd_baseline --variant ttpl --dataset "$dataset" --output "$output" \
            --repo "$root/code/ttpl-d9687fc" --weights "$root/checkpoints/lehd/tsp100/checkpoint-150.pt" "$@"
    fi
}

announce lock_splits
"$py" -u -m tsp_neural.construction_data split --root "$root" --output "$splits"

announce official_public
public_dir=$out/final/public
public_flags=(--dataset "$public" --baseline-jsonl "$baseline" --concorde-npz "$concorde")
benchmark "${public_flags[@]}" --output "$public_dir/official"

announce official_historical
benchmark --dataset "$root/datasets/iridia-rue/validation200/instances.txt" --csv --integer --integer-scale 1000000 \
    --baseline-jsonl "$historical/iridia-rue1000-200/baseline/routes.jsonl" --output "$out/history/iridia"
benchmark --dataset "$root/datasets/invit-msvdrp/tsp1000-holdout200/instances.txt" \
    --baseline-jsonl "$historical/invit-tsp1000-200/baseline/routes.jsonl" --output "$out/history/invit"

announce development_baselines
for family in uniform invit; do
    dataset=$splits/dev-$family.txt
    reference=$out/dev/lehd/$family/routes.jsonl
    lehd "$dataset" "$reference"
    benchmark --dataset "$dataset" --baseline-jsonl "$reference" --output "$out/dev/official/$family"
done

announce revising_training_labels
if [[ ! -s "$data/revised/label_audit.json" ]]; then
    "$py" -u -m tsp_neural.construction_data lkh --data "$prior" --output "$data/lkh" \
        --lkh "$root/code/vendor/LKH3/LKH" --scratch "$root/.tmp" --workers 6 > "$logs/lkh.log" 2>&1 &
    cpu_pid=$!
    "$py" -u -m tsp_neural.construction_data sil --data "$prior" --checkpoint "$init" \
        --amp --decode-nodes 64000 --batch 32 --output "$data/sil"
    wait "$cpu_pid"
    cpu_pid=
    "$py" -u -m tsp_neural.construction_data revise --data "$prior" --lkh "$data/lkh" \
        --sil "$data/sil" --output "$data/revised"
fi

announce train_original_labels
"$py" -u -m tsp_neural.construction_train fit --amp --data "$prior" --checkpoint "$init" \
    --splits "$splits" --dev "$out/dev" --output "$weights/original-labels"

announce train_revised_labels
"$py" -u -m tsp_neural.construction_train fit --amp --data "$revised" --checkpoint "$init" \
    --splits "$splits" --dev "$out/dev" --output "$weights/revised-labels"

announce freeze_model
"$py" -u -m tsp_neural.construction_train select --training "$weights" --output "$out/selection.json"
geometry=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["checkpoint"] or "")' \
    "$out/selection.json")
selected_flags=()
if [[ -n "$geometry" ]]; then
    selected_flags=(--geometry "$geometry")
fi

evaluate_selected() {
    local folder=$1
    shift
    if [[ -n "$geometry" ]]; then
        benchmark "${selected_flags[@]}" "$@" --output "$folder/selected"
    elif [[ ! -e "$folder/selected" ]]; then
        ln -s official "$folder/selected"
    fi
}

announce final_public
evaluate_selected "$public_dir" "${public_flags[@]}"

announce final_holdouts
for name in holdout-iridia holdout-invit; do
    folder=$out/final/$name
    dataset=$splits/$name.txt
    reference=$folder/lehd/routes.jsonl
    benchmark_flags=(--dataset "$dataset" --baseline-jsonl "$reference")
    if [[ "$name" == holdout-iridia ]]; then
        lehd "$dataset" "$reference" --tsplib
        benchmark_flags+=(--csv --integer --integer-scale 1000000)
    else
        lehd "$dataset" "$reference"
    fi
    benchmark "${benchmark_flags[@]}" --output "$folder/official"
    evaluate_selected "$folder" "${benchmark_flags[@]}"
done

announce submission
"$py" -u -m tsp_neural.evaluate submit --construct-only --amp --checkpoint "$init" "${selected_flags[@]}" \
    --references 444 --output "$out/instances/all_result.txt" -- instances/example.tsp
"$py" -u -m tsp_neural.construction_train report --output "$out" --splits "$splits"
announce complete
