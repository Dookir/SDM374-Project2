"""Score a fresh Multi export with the original SDM374 test matrices and CSV."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory with distances.npz and reference.csv")
    parser.add_argument("tours", type=Path, help="One-based multi_tours.json")
    args = parser.parse_args()
    tours = json.loads(args.tours.read_text(encoding="utf-8"))
    with (args.data / "reference.csv").open(encoding="utf-8-sig", newline="") as stream:
        refs = list(csv.DictReader(stream))
    with Path(__file__).with_name("paired.csv").open(encoding="utf-8", newline="") as stream:
        saved = {row["instance"]: row for row in csv.DictReader(stream)}

    gaps = {key: [] for key in ("multi", "greedy", "aug8")}
    outcomes = {key: [] for key in ("greedy", "aug8")}
    changed = []
    with np.load(args.data / "distances.npz", allow_pickle=False) as matrices:
        names = {row["instance"] for row in refs}
        if len(names) != len(refs) or not names == set(matrices.files) == set(tours) == set(saved):
            raise ValueError("Expected one entry per SDM374 test instance in each input")
        for row in refs:
            name = row["instance"]
            expected = saved[name]
            for key in ("cities", "distance", "optimal", "greedy_length", "aug8_length"):
                column = "csv_" + key if key.endswith("_length") else key
                if row[key] != expected[column]:
                    raise ValueError(f"{name} reference mismatch for {key}")
            n, optimal = int(row["cities"]), int(row["optimal"])
            matrix = matrices[name]
            path = np.asarray(tours[name])
            if matrix.shape != (n, n) or matrix.dtype.kind not in "iu":
                raise ValueError(f"{name} invalid distance matrix")
            if (path.shape != (n,) or path.dtype.kind not in "iu" or path[0] != 1
                    or not np.array_equal(np.sort(path), np.arange(1, n + 1))):
                raise ValueError(f"{name} invalid one-based tour")
            order = path.astype(np.int64) - 1
            length = int(matrix[order, np.roll(order, -1)].sum(dtype=np.int64))
            if length != int(expected["multi_length"]):
                changed.append(name)
            gaps["multi"].append(100 * (length - optimal) / optimal)
            for key in outcomes:
                baseline = int(row[key + "_length"])
                gaps[key].append(100 * (baseline - optimal) / optimal)
                outcomes[key].append("W" if length < baseline else "L" if length > baseline else "T")
            print(f"{name:12} {length:7}  {gaps['multi'][-1]:9.5f}%  vs Aug8 {outcomes['aug8'][-1]}")
    for key, values in gaps.items():
        print(f"{key} mean Gap {fmean(values):.6f}%")
    for key, values in outcomes.items():
        print(f"Multi vs {key} W/T/L", *(values.count(s) for s in "WTL"))
    if changed:
        raise SystemExit("Lengths differ from the archived CPU run for " + ", ".join(changed))
    print("All Multi lengths match paired.csv")


if __name__ == "__main__":
    main()
