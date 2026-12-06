"""Report matched-window benchmarks on the public 128-instance course set."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .data import write_json
from .evaluate import read_baseline, summarize


def compare(directory):
    names = ("sil-official", "sil-supervised-5000", "sil-repair-3000", "lehd-512")
    routes = {name: read_baseline(directory / name / "routes.jsonl") for name in names}
    keys = set(routes[names[0]])
    if len(keys) != 128 or any(set(rows) != keys for rows in routes.values()):
        raise ValueError("Expected identical, complete 128-instance route sets")
    ordered = {name: [rows[key] for key in sorted(keys)] for name, rows in routes.items()}
    reference = [(row["reference"], row["concorde_reference"]) for row in ordered[names[0]]]
    for name, rows in ordered.items():
        if any(row["windows"] != 512 for row in rows):
            raise ValueError(f"{name} did not attempt 512 windows on every instance")
        if [(row["reference"], row["concorde_reference"]) for row in rows] != reference:
            raise ValueError(f"{name} used different reference objectives")
    methods = {name: summarize(rows) for name, rows in ordered.items()}
    comparisons = []
    for first, second in combinations(names, 2):
        a, b = methods[first], methods[second]
        difference = np.array([x["length"] - y["length"]
                               for x, y in zip(ordered[first], ordered[second])])
        wins = int((difference < -1e-8).sum())
        ties = int((abs(difference) <= 1e-8).sum())
        comparisons.append({
            "first": first, "second": second, "wins": wins, "ties": ties, "losses": 128 - wins - ties,
            "first_win_rate": wins / 128,
            "first_minus_second_gap_points": a["avg_aug_gap"] - b["avg_aug_gap"],
            "first_minus_second_concorde_gap_points": a["concorde_gap"] - b["concorde_gap"],
            "first_minus_second_seconds_per_instance": a["seconds_per_instance"] - b["seconds_per_instance"],
            "first_over_second_time": a["seconds_per_instance"] / b["seconds_per_instance"],
        })
    return {"instances": 128, "augmentations": 8, "windows_per_instance": 512,
            "window_sizes": [32, 64, 128], "window_batch": 16, "seed": 0,
            "methods": methods, "pairwise": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = compare(args.directory)
    write_json(args.directory / "comparison.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
