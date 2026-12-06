"""Save and independently replay eight edge traces for a frozen TSPLIB submission."""
import argparse
import json
import os
from pathlib import Path

from .closing_decode import certify_output
from .data import read_tsp, write_json
from .direct_decode import SQUARE
from .evaluate import score_submission


def generate(runner, selection, instances, output):
    chosen = selection["selected"]
    checkpoint = Path(chosen["checkpoint"]) if chosen["checkpoint"] else None
    solver = runner.solver(chosen["variant"], checkpoint)
    generate_routes(solver, chosen["variant"], instances, output)


def generate_routes(solver, variant, instances, output):
    rows = []
    for file in instances:
        points = read_tsp(file)
        row = solver.solve_many(points[None], mode=SQUARE, metric="EUC_2D", include_views=True)[0]
        certify_output(points, row, 8, "EUC_2D")
        # The scorer reads a one-based tour. Certificates keep the constructor's zero-based actions.
        input_path = os.path.relpath(file.resolve(), output.resolve().parent)
        rows.append(dict(row, variant=variant, mode=SQUARE, windows=0,
                         generated_tour=row["tour"], tour=[city + 1 for city in row["tour"]],
                         file=input_path))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, rows)


def verify(path):
    rows = json.loads(path.read_text())
    if not rows:
        raise ValueError("Expected at least one certified submission")
    for row in rows:
        if [city - 1 for city in row["tour"]] != row["generated_tour"]:
            raise ValueError("The one-based submission differs from the generated tour")
        point_path = path.resolve().parent / row["file"]
        certify_output(read_tsp(point_path), dict(row, tour=row["generated_tour"]), 8, "EUC_2D")
    return len(rows)


def submit_example(runner, selection):
    output = runner.output / "submission"
    routes = output / "example.routes.json"
    example = Path(__file__).resolve().parent.parent / "instances/example.tsp"
    generate(runner, selection, [example], routes)
    verify(routes)
    score_submission(routes, [444], output / "example.txt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser("solve")
    solve.add_argument("--run", type=Path, required=True)
    solve.add_argument("--root", type=Path, default=Path("/nfs1"))
    solve.add_argument("--device", default="cuda")
    solve.add_argument("instances", type=Path, nargs="+")
    check = commands.add_parser("verify")
    score = commands.add_parser("score")
    score.add_argument("--references", type=float, nargs="+", required=True)
    score.add_argument("--output", type=Path, required=True)
    for command in (solve, check, score):
        command.add_argument("--routes", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "solve":
        from .closing_run import ClosingExperiment

        runner = ClosingExperiment(args.root, args.run, args.device)
        if args.routes.resolve() in {p.resolve() for p in args.instances}:
            parser.error("The routes path must differ from the input instance files")
        generate(runner, json.loads((args.run / "selection.json").read_text()), args.instances, args.routes)
    elif args.command == "score":
        if args.output.resolve() == args.routes.resolve():
            parser.error("The scored output path must differ from the route certificate")
        verify(args.routes)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        score_submission(args.routes, args.references, args.output)
    else:
        print(f"Verified {verify(args.routes)} submissions")


if __name__ == "__main__":
    main()
