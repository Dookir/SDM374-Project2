# /// script
# requires-python = ">=3.8"
# dependencies = ["numpy>=1.24", "torch>=1.13"]
# ///
"""Solve instances/example.tsp with D24 Multi and write instances/all_result.txt by default."""
import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


class Once(argparse.Action):
    """Reject repeated destinations or model selectors instead of silently taking the last."""
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"{option_string} may only be supplied once")
        setattr(namespace, self.dest, values)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("instances", nargs="*", help="EUC_2D input files in result order")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", choices=("multi", "base", "scale", "hidden", "both"), action=Once,
                        help="Default Multi. Use both only for the two sample demos under runs/base and runs/scale.")
    models.add_argument("--adapter", action=Once, help="Use a custom D24 calibration head")
    parser.add_argument("--lab-weights", action=Once, metavar="DIR",
                        help="Directory containing multi.pt (default: weights/)")
    parser.add_argument("--device", choices=("cpu", "cuda"), action=Once, help="Default CUDA if available, else CPU")
    parser.add_argument("--references", nargs="+", action=Once, help="One reference length per input, in order")
    parser.add_argument("--score-only", action=Once, metavar="CERTIFICATE", help="Rescore saved routes")
    parser.add_argument("--output", action=Once, help="Destination for one model, default instances/all_result.txt")
    args = parser.parse_args(argv)
    if args.model == "both" and (args.instances or any(
            x is not None for x in (args.output, args.references, args.score_only))):
        parser.error("--model both only runs the bundled demo. Use a single model for custom inputs or output.")
    if args.model and args.score_only is not None:
        parser.error("--score-only uses saved routes and cannot select a model")
    try:
        import torch
        import submit_transformer
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Missing {exc.name}. Install dependencies with:\n"
                         f'"{sys.executable}" -m pip install -r "{ROOT / "requirements.txt"}"') from exc
    if args.device == "cuda" and args.score_only is None and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu.")

    for variant in (("base", "scale") if args.model == "both" else (args.model,)):
        options = []
        output = args.output
        if args.model == "both":
            output = ROOT / "runs" / variant / "all_result.txt"
        adapter = args.adapter
        if variant in ("scale", "hidden"):
            adapter = ROOT / "weights" / (variant + "-0900.pt")
        elif variant is not None:
            options.append(f"--model={variant}")
        for name, value in (("--device", args.device), ("--output", output), ("--adapter", adapter),
                            ("--lab-weights", args.lab_weights), ("--score-only", args.score_only)):
            if value is not None:
                options.append(f"{name}={value}")
        if args.references is not None:
            options.extend(["--references", *args.references])
        if args.instances:
            options.extend(["--", *args.instances])
        # One common path handles reference counts, overwrite protection, scoring and verification.
        submit_transformer.main(options)

        if args.model == "both":
            row, = json.loads(output.with_suffix(".routes.json").read_text(encoding="utf-8"))
            value = output.read_text(encoding="utf-8").split()[-1]
            gap = value if value.endswith("%") else "unscored"
            print(f"{variant}: length {row['length']:.0f}, gap {gap}, selected view {row['view'] + 1}/8")
            print("Tour:", *row["tour"])


if __name__ == "__main__":
    main()
