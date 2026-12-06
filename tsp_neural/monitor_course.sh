#!/usr/bin/env bash
# Observe a single course run and queue its training-set evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON_BIN:-/opt/conda/bin/python}
root=${COURSE_ROOT:-/nfs1}
count=${TRAIN_SAMPLE_COUNT:-256}
interval=${STATUS_SECONDS:-20}
data=$root/datasets/tsp-neural-v2
logs=$root/logs/tsp-neural-v2
course=$root/outputs/tsp-neural-v2/course
weights=$root/checkpoints/tsp-neural-v2
target=$course/train-set
mkdir -p "$target"
exec 9>"$target/monitor.lock"
flock -n 9
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

pid=$(cat "$logs/course.pid")
stage=starting
trap 'rc=$?; printf "failed %s (%s)\n" "$stage" "$rc" > "$target/status"; exit "$rc"' ERR

set_status() {
    stage=$1
    printf '%s\n' "$stage" > "$target/status"
    printf '%s %s\n' "$(date -Iseconds)" "$stage"
}

course_stage() {
    cat "$course/status"
}

health() {
    {
        printf 'checked=%s\n' "$(date -Iseconds)"
        printf 'course_pid=%s\ncourse_stage=%s\n' "$pid" "$1"
        printf 'monitor_stage=%s\n' "$stage"
        awk -v stage="$1" '
            /Shifted training routes:/ { prep=$0 }
            /^Step [0-9]/ { fit=$0 }
            /^Mined [0-9]/ { mine=$0 }
            /^Head step [0-9]/ { head=$0 }
            /^Development gap at step/ { dev=$0 }
            END {
                if (stage=="prepare") print prep
                if (stage=="supervised" || stage=="fit_repair") { print fit; print dev }
                if (stage=="mine_repair" || stage=="train_window_selector") { print mine; print head }
            }
        ' "$logs/course.log"
    } > "$target/health.txt.tmp"
    mv "$target/health.txt.tmp" "$target/health.txt"
}

set_status waiting_for_frozen_weights
while :; do
    current=$(course_stage)
    health "$current"
    case "$current" in
        evaluate_*|submit_sample|complete|failed\ evaluate_*|failed\ submit_sample*) break ;;
        failed*) set_status "training_$current"; exit 1 ;;
    esac
    if ! kill -0 "$pid" 2>/dev/null; then
        set_status course_process_stopped_before_freeze
        exit 1
    fi
    sleep "$interval"
done

set_status sampling_training_instances
sample=$target/sample.txt
"$py" -m tsp_neural.prepare training-sample --data "$data/supervised.npz" --count "$count" --output "$sample"

# The course runner already owns the GPU for the public benchmarks. Wait for
# that run to release it to keep timing on the training sample comparable.
set_status queued_for_course_gpu
while :; do
    current=$(course_stage)
    health "$current"
    case "$current" in
        complete|failed\ evaluate_*|failed\ submit_sample*) break ;;
    esac
    if ! kill -0 "$pid" 2>/dev/null; then
        printf '%s\n' "Course runner exited after weights were frozen. Continuing the training-set comparison."
        break
    fi
    sleep "$interval"
done

policy=random
budget=128
if [[ -s "$course/selected-profile.txt" ]]; then
    read -r policy budget < "$course/selected-profile.txt"
fi
set_status evaluating_lehd
baseline=$target/lehd/routes.jsonl
if [[ ! -s "$baseline" ]]; then
    "$py" -m neural_tsp.lehd_baseline --repo "$root/code/ttpl-d9687fc" \
        --weights "$root/checkpoints/lehd/tsp100/checkpoint-150.pt" --dataset "$sample" \
        --variant ttpl --batch 128 --output "$baseline"
fi
set_status evaluating_frozen_neural_model
"$py" -m tsp_neural.evaluate benchmark --resume --amp --instance-batch 8 --dataset "$sample" \
    --baseline-jsonl "$baseline" --checkpoint "$weights/repair/best.pt" --head "$weights/window-head.pt" \
    --augmentations 8 --policy "$policy" --windows "$budget" --output "$target/neural"
set_status complete
health "$(course_stage)"
