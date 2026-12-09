"""Benchmark the six v2 constructors and native course LEHD on additional datasets."""
import argparse
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
import time

import numpy as np
import torch

from .closing_run import ClosingExperiment
from .construction_data import sha256
from .data import write_json
from .direct_decode import COURSE, SQUARE
from .direct_metrics import benchmark, comparison, read_metrics
from .extended_splits import prepare_public
from .extended_synthetic import prepare_synthetic
from .next_gate_eval import lock_json
from .released import ANCHOR, BIDIRECTIONAL, GEOMETRY, MODEL_HEAD, MODELS, SIL, TTPL_FILES, WEIGHTS


BASELINE = "course-native"
VARIANTS = (BASELINE, *MODELS)
BATCH = 8
RESAMPLES = 4000


def check_release(experiment):
    finished = experiment.root / "outputs/tsp-neural-closing/weights"
    paths = {ANCHOR: finished / "anchor/step-000050.pt",
             BIDIRECTIONAL: finished / "bidirectional/step-000500.pt",
             SIL: experiment.sil, GEOMETRY: experiment.geometry}
    for asset, path in paths.items():
        if sha256(path) != WEIGHTS[asset]:
            raise ValueError(f"Checkpoint differs from release v2: {asset}")
    lehd_files = experiment.repo / "lehd/TSP"
    for name, (_, digest) in TTPL_FILES.items():
        path = experiment.lehd if name == "checkpoint-150.pt" else lehd_files / name
        if sha256(path) != digest:
            raise ValueError(f"Course LEHD input differs from the pinned upstream file: {name}")
    return {model: paths[weight] for model, weight in MODEL_HEAD.items()}


def cohort_record(cohort):
    return dict(ids=cohort.keys, families=cohort.families, metric=cohort.metric,
                cities=int(cohort.points.shape[1]),
                points_sha256=hash_bytes(np.ascontiguousarray(cohort.points, dtype="<f8").tobytes()).hexdigest(),
                references_sha256=hash_bytes(np.ascontiguousarray(cohort.references, dtype="<f8").tobytes()).hexdigest())


def evaluate(experiment, name, cohort, model, checkpoint):
    mode = COURSE if model == BASELINE else SQUARE
    folder = experiment.output / "routes" / name / model
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "routes.jsonl"
    started = time.monotonic()
    lock_json(folder / "config.json", dict(mode=mode, checkpoint=sha256(checkpoint) if checkpoint else None,
                                          batch=BATCH))
    timing_path = output.with_suffix(".json")
    if output.exists() and timing_path.exists():
        rows = read_metrics(output)
    else:
        solver = experiment.solver(model, checkpoint)
        rows = benchmark(solver, cohort, mode, output, batch=BATCH)
    timing = json.loads(timing_path.read_text())
    if [row["id"] for row in rows] != cohort.keys or timing["valid_tours"] != len(cohort.keys):
        raise ValueError(f"Incomplete results for {name}/{model}")
    print(f"finished {name}/{model}: {len(rows)} routes, {time.monotonic() - started:.1f}s wall", flush=True)
    return rows, timing


def compare_cohort(by_model, *, individual):
    course = by_model[BASELINE][0]
    reference = by_model["a2-learned"][0] if "a2-learned" in by_model else None
    result = {}
    for model, (rows, timing) in by_model.items():
        against_course = comparison(rows, course, individual=individual, resamples=RESAMPLES)
        record = dict(against_course=against_course, timing=timing)
        if reference is not None:
            record["against_v2_default"] = comparison(rows, reference, individual=individual, resamples=RESAMPLES)
        result[model] = record
    return result


def summarize_tsplib(sizes):
    all_models = {}
    for model in VARIANTS:
        rows = [dict(results[model][0][0], family="tsplib") for results in sizes.values()]
        timings = [results[model][1] for results in sizes.values()]
        seconds = np.array([t["batch_seconds"] for t in timings])
        all_models[model] = (rows, dict(valid_tours=len(rows), batch_size=1, batch_seconds=float(seconds.sum()),
                                       instances_per_second=float(len(rows) / seconds.sum()),
                                       latency_cases=len(rows), latency_median=float(np.median(seconds))))
    return compare_cohort(all_models, individual=True)


def run(experiment, workers, smoke):
    experiment.status("preparing_cohorts")
    heads = check_release(experiment)
    cohorts = prepare_public(experiment.root, experiment.output, smoke=smoke)
    cohorts["synthetic-stress"] = prepare_synthetic(experiment.root, experiment.output, workers=workers, smoke=smoke)
    code = Path(__file__).parent
    sources = ("extended_eval.py", "extended_splits.py", "extended_synthetic.py", "next_gate_eval.py",
               "closing_run.py", "direct_metrics.py", "released.py")
    contract = dict(models=list(VARIANTS), batch=BATCH, post_generation_reconstructions=0,
                    weights=WEIGHTS, lehd={name: digest for name, (_, digest) in TTPL_FILES.items()},
                    device=str(experiment.device), torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(experiment.device) if experiment.device.type == "cuda" else None,
                    sources={name: sha256(code / name) for name in sources},
                    cohorts={name: cohort_record(cohort) for name, cohort in cohorts.items()})
    lock_json(experiment.output / "experiment.json", contract)

    report = dict(models=list(VARIANTS), course_model=BASELINE, publication="tsp-neural-construct-v2",
                  configured_cohorts=list(cohorts), cohorts={})
    tsplib = {}
    for name, cohort in sorted(cohorts.items(), key=lambda item: (len(item[1].keys) != 1, len(item[1].keys), item[0])):
        by_model = {}
        for model in VARIANTS:
            experiment.status(f"evaluating/{name}/{model}")
            by_model[model] = evaluate(experiment, name, cohort, model, heads.get(model))
        individual = cohort.metric == "EUC_2D"
        report["cohorts"][name] = dict(count=len(cohort.keys), cities=int(cohort.points.shape[1]),
                                       metric=cohort.metric, gap="mean-instance" if individual else "length-ratio",
                                       results=compare_cohort(by_model, individual=individual))
        if name.startswith("tsplib-"):
            tsplib[name] = by_model
            report["tsplib_suite"] = dict(count=len(tsplib), cases=list(tsplib), metric="EUC_2D",
                                          gap="mean-instance", results=summarize_tsplib(tsplib))
        write_json(experiment.output / "comparison.json", report)
    experiment.status("completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/nfs1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reference-workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    experiment = ClosingExperiment(args.root, args.output, args.device)
    experiment.output.mkdir(parents=True, exist_ok=True)
    try:
        run(experiment, args.reference_workers, args.smoke)
    except Exception as exc:
        status = experiment.output / "status.json"
        old = json.loads(status.read_text()) if status.exists() else {}
        write_json(status, dict(stage="failed", failed_stage=old.get("stage"), error=str(exc), time=time.time()))
        raise


if __name__ == "__main__":
    main()
