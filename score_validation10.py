"""Replay the saved neural decisions and score SDM374 validation with its official evaluator.

Run python score_validation10.py after copying the GPU run's raw/ to
outputs/sdm374-validation-10/raw/. The one-based JSONs go directly into evaluate.py.
"""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path

from tsp_neural.checkpoints import sha256
from tsp_neural.closing_decode import replay


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets/sdm374-validation-10/TSPLIB_validation_10_SDM374"
OUTPUT = ROOT / "outputs/sdm374-validation-10"
MODELS = ("lehd_fused", "lehd_aug8", "d24", "d24_scale")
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


def score(data, output):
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
    for model in MODELS:
        source = output / "raw" / (model + ".json")
        raw = json.loads(source.read_text(), object_pairs_hook=evaluator.unique_keys)
        fused = model == "lehd_fused"
        if (raw["inputs_sha256"] != digests["inputs_xy.npz"] or raw["rrc"] != 0
                or raw["model"] != model or set(raw["cases"]) != set(instances)
                or not raw["zero_based"] or raw["mode"] != ("course-fusion" if fused else "square")):
            raise ValueError("Mismatched inference run for " + model)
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
            save(output / (label + "_tours.json"), tours)
            lines = [" ".join(map(str, tours[k])) + f" {scores[k][2]:.2f}%\n" for k in instances]
            (output / (label + "_all_result.txt")).write_text("".join(lines), encoding="utf-8")
            print(f"{label:18s} {mean:.6f}%  {len(scores)} legal tours")
    if (weights["lehd_fused"] != weights["lehd_aug8"] or
            weights["d24"]["d24"] != weights["d24_scale"]["d24"]):
        raise ValueError("Paired models must use the same backbone weights")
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
    labels = ("csv_greedy", "csv_aug8", *MODELS)
    with (output / "paired.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["题号", "城市数", "距离类型", "最优长度", "CSV Greedy Gap", "CSV Aug8 Gap",
                         "课程 LEHD 融合 Gap", "LEHD 独立八视图 Gap", "D24 Gap", "D24 校准版 Gap",
                         "校准版对 CSV Aug8", "校准版对 LEHD 融合", "校准版对 LEHD 独立八视图",
                         "校准版对 D24"])
        opponents = ("csv_aug8", "lehd_fused", "lehd_aug8", "d24")
        for k, row in rows.items():
            optimum = instances[k][2]
            gaps = [f"{(lengths[m][k] - optimum) / optimum:.6%}" for m in labels]
            ours = lengths["d24_scale"][k]
            outcomes = ["胜" if ours < lengths[m][k] else "负" if ours > lengths[m][k] else "平"
                        for m in opponents]
            writer.writerow([k, row["cities"], row["distance"], optimum, *gaps, *outcomes])
        means = [f"{summary[m]['mean_gap_percent']:.6f}%" for m in labels]
        records = ["{wins}胜{ties}平{losses}负".format(**summary["d24_scale"]["against"][m])
                   for m in opponents]
        writer.writerow(["逐题平均", "", "", "", *means, *records])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    score(args.data, args.output)
