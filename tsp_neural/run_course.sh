#!/usr/bin/env bash
# Run once in a persistent directory in the course container.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON_BIN:-/opt/conda/bin/python}
root=${COURSE_ROOT:-/nfs1}
data=$root/datasets/tsp-neural-v2
weights=$root/checkpoints/tsp-neural-v2
output=$root/outputs/tsp-neural-v2/course
scratch=$root/.tmp
ttpl=$root/datasets/ttpl/data/TSP
dev=$ttpl/val/validation_TSP1000_n128.txt
public=$ttpl/test/MCTS_tsp1000_test_concorde.txt
concorde=$root/datasets/maskco/tsp1000_concorde_23.11812.npz
baseline=$root/outputs/neural-tsp/lehd-ttpl/routes.jsonl
iridia=$root/datasets/iridia-rue/validation200/instances.txt
invit=$root/datasets/invit-msvdrp/tsp1000-holdout200/instances.txt
related=$root/outputs/neural-tsp/quality-v1
lkh=$root/code/vendor/LKH3/LKH
init=$weights/sil-tsp1000.pt
subset=$data/public-subset.npz
mkdir -p "$output" "$scratch" "$data" "$weights"
exec 9>"$output/pipeline.lock"
flock -n 9
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
stage=starting
trap 'rc=$?; printf "failed %s (%s)\n" "$stage" "$rc" > "$output/status"; exit "$rc"' ERR

announce() {
    stage=$1
    printf '%s %s\n' "$(date -Iseconds)" "$stage"
    printf '%s\n' "$stage" > "$output/status"
}

benchmark() {
    "$py" -m tsp_neural.evaluate benchmark --amp --resume --instance-batch 8 "$@"
}

announce prepare
if [[ ! -s "$data/teachers.npz" ]]; then
    "$py" -m tsp_neural.prepare teachers --public "$subset" --uniform 18500 --shifted 4000 \
        --old "$root/datasets/neural-tsp/pilot-v2" "$root/datasets/neural-tsp/mixed" \
        --exclude "$dev" "$public" "$concorde" "$iridia" "$invit" instances/example.tsp \
        --lkh "$lkh" --scratch "$scratch" --output "$data/teachers.npz"
fi
if [[ ! -s "$data/gains.npz" || ! -s "$data/supervised.npz" || ! -s "$data/mine.npz" ]]; then
    "$py" -m tsp_neural.prepare partition --data "$data/teachers.npz" --output "$data"
fi
announce supervised
"$py" -m tsp_neural.train fit --amp --resume --checkpoint "$init" \
    --data "$data/supervised.npz" --dev "$dev" --output "$weights/supervised"
supervised=$weights/supervised/best.pt

announce mine_repair
if [[ ! -s "$data/repair-windows.npz" ]]; then
    "$py" -m tsp_neural.train mine --amp --checkpoint "$supervised" --data "$data/mine.npz" \
        --lkh "$lkh" --scratch "$scratch" --output "$data/repair-windows.npz"
fi
announce fit_repair
"$py" -m tsp_neural.train fit --amp --resume --checkpoint "$supervised" \
    --data "$data/supervised.npz" --repair "$data/repair-windows.npz" --dev "$dev" \
    --dev-windows 32 --dev-limit 16 --steps 3000 --output "$weights/repair"
repair=$weights/repair/best.pt
announce train_window_selector
if [[ ! -s "$data/window-gains.npz" ]]; then
    "$py" -m tsp_neural.train mine --amp --gains --count 500 --checkpoint "$repair" \
        --data "$data/gains.npz" --output "$data/window-gains.npz"
fi
head=$weights/window-head.pt
"$py" -m tsp_neural.train head --data "$data/window-gains.npz" --output "$head"

announce evaluate_development
for profile in greedy views; do
    aug=1
    if [[ "$profile" == views ]]; then aug=8; fi
    benchmark --checkpoint "$init" --dataset "$dev" --limit 16 \
        --augmentations "$aug" --output "$output/dev/official-$profile"
done
benchmark --checkpoint "$init" --dataset "$dev" --limit 16 --augmentations 8 --windows 128 \
    --output "$output/dev/official-random"
for budget in 32 128 512; do
    for policy in random model; do
        benchmark --checkpoint "$repair" --head "$head" --dataset "$dev" --limit 16 --augmentations 8 \
            --policy "$policy" --windows "$budget" --output "$output/dev/$policy-$budget"
    done
done
read -r policy budget < <("$py" - "$output/dev" <<'PY'
import json
from pathlib import Path
import sys

choices = []
for policy in ("random", "model"):
    for budget in (32, 128, 512):
        result = json.loads((Path(sys.argv[1]) / f"{policy}-{budget}/summary.json").read_text())
        choices.append((result["avg_aug_gap"], result["seconds_per_instance"], policy, budget))
best = min(choices)
selection = min((row for row in choices if row[0] <= best[0] + 0.02), key=lambda row: (row[1], row[0]))
print(selection[2], selection[3])
PY
)
printf '%s %s\n' "$policy" "$budget" > "$output/selected-profile.txt"

announce evaluate_public
common=(--dataset "$public" --baseline-jsonl "$baseline" --concorde-npz "$concorde")
for name in official supervised repair; do
    case "$name" in
        official) checkpoint=$init ;;
        supervised) checkpoint=$supervised ;;
        repair) checkpoint=$repair ;;
    esac
    benchmark "${common[@]}" --checkpoint "$checkpoint" --output "$output/public/$name-greedy"
    benchmark "${common[@]}" --checkpoint "$checkpoint" --augmentations 8 --windows "$budget" \
        --output "$output/public/$name-random"
done
benchmark "${common[@]}" --checkpoint "$repair" --head "$head" --augmentations 8 \
    --policy model --windows "$budget" --output "$output/public/repair-model"

announce evaluate_generalization
final=(--checkpoint "$repair" --head "$head" --augmentations 8 --policy "$policy" --windows "$budget")
benchmark "${final[@]}" --dataset "$iridia" --csv --integer --integer-scale 1000000 \
    --baseline-jsonl "$related/iridia-rue1000-200/baseline/routes.jsonl" --output "$output/iridia"
benchmark "${final[@]}" --dataset "$invit" \
    --baseline-jsonl "$related/invit-tsp1000-200/baseline/routes.jsonl" --output "$output/invit"
for scale in 5000 10000; do
    benchmark --checkpoint "$repair" --dataset "$ttpl/val/validation_TSP${scale}_n16.txt" \
        --limit 1 --output "$output/scale-$scale"
done
announce submit_sample
"$py" -m tsp_neural.evaluate submit "${final[@]}" --references 444 --output "$output/instances/all_result.txt" \
    -- instances/example.tsp
announce complete
