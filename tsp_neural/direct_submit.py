"""Generate, verify, and independently score end-to-end TSPLIB submissions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import read_tsp, write_json
from .direct_decode import VIEWS
from .direct_metrics import validate_output


def load_selected(root, run, device):
    from .direct_run import Experiment

    selection = json.loads((run / "selection.json").read_text())
    chosen = selection["selected"]
    mode = chosen.get("mode") or selection["view_mode"]
    if mode not in VIEWS:
        raise ValueError("The frozen selection must specify an eight-view construction mode")
    checkpoint = chosen.get("checkpoint")
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        if not checkpoint.is_absolute():
            checkpoint = run / checkpoint
    solver = Experiment(root, run, device).solver(chosen["variant"], checkpoint)
    return solver, chosen["variant"], mode


def generate(solver, variant, mode, instances, routes):
    if mode not in VIEWS or not instances:
        raise ValueError("Expected a frozen eight-view mode and one or more input files")
    rows = []
    for filename in instances:
        path = Path(filename).resolve()
        points = read_tsp(path)
        row = solver.solve_many(points[None], mode=mode, metric="EUC_2D", include_views=True)[0]
        validate_output(points, row, 8, "EUC_2D")
        rows.append(dict(row, file=str(path), variant=variant, mode=mode, windows=0,
                         tour=(np.asarray(row["tour"]) + 1).tolist(),
                         view_tours=(np.asarray(row["view_tours"]) + 1).tolist()))
    routes.parent.mkdir(parents=True, exist_ok=True)
    write_json(routes, rows)


def verify(routes, selected=None):
    rows = json.loads(routes.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected saved nonempty course submissions")
    for row in rows:
        points = read_tsp(Path(row["file"]))
        tours, tour = np.asarray(row["view_tours"]), np.asarray(row["tour"])
        if (row["mode"] not in VIEWS or row["windows"] != 0 or tours.dtype.kind not in "iu"
                or tour.dtype.kind not in "iu"):
            raise ValueError("Expected integer city IDs from eight direct constructions")
        trace = dict(row, view_tours=tours - 1, tour=tour - 1)
        validate_output(points, trace, 8, "EUC_2D")
        if selected is not None:
            solver, variant, mode = selected
            if variant != row["variant"] or mode != row["mode"]:
                raise ValueError("This submission identifies a different frozen selection")
            replay = solver.solve_many(points[None], mode=mode, metric="EUC_2D", include_views=True)[0]
            validate_output(points, replay, 8, "EUC_2D")
            if not np.array_equal(replay["view_tours"], trace["view_tours"]):
                raise ValueError("At least one stored tour differs from the model's decoded sequence")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser("solve", help="Generate raw routes from .tsp files")
    check = commands.add_parser("verify", help="Check the eight candidates and optionally replay the model")
    score = commands.add_parser("score", help="Read submitted routes and compute two-decimal course Gaps")
    for command in (solve, check, score):
        command.add_argument("--routes", type=Path, required=True)
    for command in (solve, check):
        command.add_argument("--root", type=Path, default=Path("/nfs1"))
        command.add_argument("--run", type=Path, required=command is solve, help="Frozen run with selection.json")
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    solve.add_argument("instances", nargs="+", type=Path)
    score.add_argument("--references", nargs="+", type=float, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        from .evaluate import score_submission

        if args.routes.resolve() == args.output.resolve():
            parser.error("Choose a separate output file for the scored text")
        verify(args.routes)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        score_submission(args.routes, args.references, args.output)
        return
    selected = load_selected(args.root, args.run, torch.device(args.device)) if args.run else None
    if args.command == "solve":
        if args.routes.resolve() in {p.resolve() for p in args.instances}:
            parser.error("Choose a routes file separate from the input instances")
        generate(*selected, args.instances, args.routes)
        return
    print(f"Verified {verify(args.routes, selected)} submissions")


if __name__ == "__main__":
    main()
