"""Score archived or freshly decoded D24 tours using the original SDM374 evaluator."""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path

from tsp_neural.checkpoints import sha256
from tsp_neural.closing_decode import replay
from tsp_neural.reporting import print_result, write_report


ROOT = Path(__file__).resolve().parent
D24_MODELS = ("d24", "d24_scale", "multi")
LEHD_MODELS = ("lehd_fused", "lehd_aug8")
D24 = "a8f310ba24fcd7bc8a8228796e0af0e2f8c5df685c95ce6d762c6b2274c621ab"
LEHD = "ead8dc462d9b1f6a09fa77025ac8a0c594660f3f1f02fb0d104eeffe48fffa8c"
WEIGHTS = {
    "d24": {"d24": D24},
    "multi": {"d24": D24, "multi": "b32698a85133a8d14d7418a10aa97aa27b0bf8cb0590fcfbf77e2cb11074ecc5"},
    "d24_scale": {"d24": D24, "scale": "eb5f812e0a04a817cc061827d7430df1a4ac8ec46684f5d2b9dcf3e7d26eac32"},
    "lehd_fused": {"lehd": LEHD}, "lehd_aug8": {"lehd": LEHD},
}
EVALUATOR = "280ff42323baf86e65f8067448dec095218104ef63c83672154bb266b8d3b563"


def official_module(path):
    if sha256(path) != EVALUATOR:
        raise ValueError("The validation evaluator changed since it was reviewed")
    spec = importlib.util.spec_from_file_location("sdm374_official", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def check_run(raw, model, digest, names):
    expected_mode = "course-fusion" if model == "lehd_fused" else "square"
    if (raw["inputs_sha256"] != digest or raw["rrc"] != 0 or raw["model"] != model
            or raw["weights"] != WEIGHTS[model] or set(raw["cases"]) != set(names)
            or not raw["zero_based"] or raw["mode"] != expected_mode):
        raise ValueError("Mismatched inference run for " + model)
    if model == "multi":
        for row in raw["cases"].values():
            if (row.get("view_ids") != list(range(8))
                    or row.get("strategy_codes") != [0, 0, 1, 1, 2, 2, 3, 3]):
                raise ValueError("Expected the fixed Multi view and strategy order")


def select_views(row, count, distances, evaluator):
    views, actions = row["view_tours"], row["view_actions"]
    if len(views) != count or len(actions) != count:
        raise ValueError("Wrong number of candidates")
    for path, trace in zip(views, actions):
        if any(type(x) is not int for x in path) or path != replay(trace, len(distances)):
            raise ValueError("Candidate differs from the action trace")
    tours = [[x + 1 for x in t] for t in views]
    lengths = [evaluator.tour_length(t, distances) for t in tours]
    index = lengths.index(min(lengths))
    return tours[index], tours[0], dict(view_index_zero_based=index, lengths=lengths)


def paired(lengths, other):
    differences = [lengths[k] - other[k] for k in lengths]
    return dict(wins=sum(x < 0 for x in differences), ties=differences.count(0),
                losses=sum(x > 0 for x in differences))


def primary_model(models):
    return next(m for m in ("multi", "d24_scale", "d24") if m in models)


def report_cases(output, model, cases, primary):
    """Use the measured decoding time, including when replaying archived routes."""
    print(f"{model} | Closed tour lengths and recorded inference times")
    for case in cases:
        print_result(*case)
    write_report(output / f"{model}_length.txt", cases)
    if model == primary:
        write_report(output / "all_length.txt", cases)


def score(data, output, raw_dir, models=None, lehd_raw=None):
    # Explicit model lists isolate fresh runs from any older files in the output folder.
    if models is None:
        models = [name for name in D24_MODELS if (raw_dir / (name + ".json")).is_file()]
        if lehd_raw is None and any((raw_dir / (m + ".json")).is_file() for m in LEHD_MODELS):
            lehd_raw = raw_dir
    if not models:
        raise ValueError("Missing raw D24 traces in " + str(raw_dir))
    sources = {m: lehd_raw for m in LEHD_MODELS} if lehd_raw else {}
    sources.update({m: raw_dir for m in D24_MODELS if m in models})
    ours = primary_model(sources)
    output.mkdir(parents=True, exist_ok=True)
    evaluator = official_module(data / "evaluate.py")
    instances = evaluator.load_instances()
    with (data / "reference.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = {r["instance"]: dict(r) for r in csv.DictReader(source)}
    digests = {f: sha256(data / f) for f in
               ("inputs_xy.npz", "distances.npz", "reference.csv", "evaluate.py")}
    lengths, timing, selections, weights = {}, {}, {}, {}
    for key in ("greedy", "aug8"):
        lengths["csv_" + key] = {k: int(r[key + "_length"]) for k, r in rows.items()}
        for k, r in rows.items():
            gap = 100 * (int(r[key + "_length"]) / instances[k][2] - 1)
            if abs(gap - float(r[key + "_gap_percent"])) > 0.00000051:
                raise ValueError("Reference Gap and integer length disagree for " + k)
    for model, folder in sources.items():
        source = folder / (model + ".json")
        raw = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=evaluator.unique_keys)
        fused = model == "lehd_fused"
        check_run(raw, model, digests["inputs_xy.npz"], instances)
        weights[model] = raw["weights"]
        best, first, selections[model], times = {}, {}, {}, {}
        for name, (_, matrix, _) in instances.items():
            row = raw["cases"][name]
            best[name], first[name], selections[model][name] = select_views(
                row, 1 if fused else 8, matrix, evaluator)
            times[name] = row["seconds"]
            rows[name][model + "_seconds"] = times[name]
            rows[name][model + "_view_0based"] = selections[model][name]["view_index_zero_based"]
        timing[model] = dict(mean_seconds=math.fsum(times.values()) / len(times),
                             device=raw["device"], torch=raw["torch"])
        outputs = {model: best}
        if not fused:
            outputs[model + "_view0"] = first
        for label, tours in outputs.items():
            scores, mean = evaluator.score(tours)
            lengths[label] = {k: v[0] for k, v in scores.items()}
            if label == model:
                # View zero has no separate timing. Report only the actual solver output.
                cases = [(k, scores[k][0], times[k], instances[k][2]) for k in instances]
                report_cases(output, model, cases, ours)
            save(output / (label + "_tours.json"), tours)
            lines = [" ".join(map(str, tours[k])) + f" {scores[k][2]:.2f}%\n" for k in instances]
            (output / (label + "_all_result.txt")).write_text("".join(lines), encoding="utf-8")
            print(f"{label:18s} {mean:.6f}%  {len(scores)} legal tours")
    summary = {}
    for label, values in lengths.items():
        gaps = {}
        for k, value in values.items():
            optimal = instances[k][2]
            gaps[k] = 100 * (value - optimal) / optimal
            rows[k][label + "_length"] = value
            rows[k][label + "_gap_percent"] = gaps[k]
        summary[label] = dict(mean_gap_percent=math.fsum(gaps.values()) / len(gaps),
                              optimal_count=sum(g == 0 for g in gaps.values()),
                              against={k: paired(values, v) for k, v in lengths.items() if k != label})
    save(output / "view_selection.json", selections)
    save(output / "summary.json", dict(instances=len(instances), data_sha256=digests, weights=weights,
         metric="Arithmetic mean of ten unrounded per-instance percent gaps",
         timing_scope="Warm per-instance solve_many incl. replay, excluding offline integer scoring",
         timing=timing, reconstruction_budget=0, results=summary))
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        columns = [k for k in next(iter(rows.values())) if not k.startswith("csv_")]
        writer = csv.DictWriter(stream, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows.values())
    labels = ("csv_greedy", "csv_aug8", *sources)
    titles = {"csv_greedy": "CSV Greedy", "csv_aug8": "CSV Aug8", "lehd_fused": "课程 LEHD 融合",
              "lehd_aug8": "LEHD 独立八视图", "d24": "D24", "d24_scale": "D24 校准版", "multi": "Multi"}
    short = "校准版" if ours == "d24_scale" else titles[ours]
    opponents = [m for m in labels if m not in ("csv_greedy", ours)]
    with (output / "paired.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["题号", "城市数", "距离类型", "最优长度"] +
                        [titles[m] + " Gap" for m in labels] +
                        [short + "对 " + titles[m].replace("课程 ", "") for m in opponents])
        for k, row in rows.items():
            optimum = instances[k][2]
            gaps = [f"{(lengths[m][k] - optimum) / optimum:.6%}" for m in labels]
            length = lengths[ours][k]
            outcomes = ["胜" if length < lengths[m][k] else "负" if length > lengths[m][k] else "平"
                        for m in opponents]
            writer.writerow([k, row["cities"], row["distance"], optimum, *gaps, *outcomes])
        means = [f"{summary[m]['mean_gap_percent']:.6f}%" for m in labels]
        records = ["{wins}胜{ties}平{losses}负".format(**summary[ours]["against"][m]) for m in opponents]
        writer.writerow(["逐题平均", "", "", "", *means, *records])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Official evaluate.py, reference.csv and both NPZ files")
    parser.add_argument("--raw", type=Path, default=ROOT / "validation10/raw", help="D24 traces, optionally with LEHD")
    parser.add_argument("--lehd-raw", type=Path, help="Separate directory of recorded LEHD traces")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/validation10-replay")
    args = parser.parse_args(argv)
    score(args.data, args.output, args.raw, lehd_raw=args.lehd_raw)


if __name__ == "__main__":
    main()
