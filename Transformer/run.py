# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy>=1.24", "torch>=1.13"]
# ///
"""Run the bundled twenty-city example. Each model submits its own unmodified route."""
import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["both", "base", "scale", "hidden"], default="both")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Default: CUDA if available, else CPU")
    args = parser.parse_args()
    try:
        import torch
        import submit_transformer
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Missing {exc.name}. Install dependencies with:\n"
                         f'"{sys.executable}" -m pip install -r "{ROOT / "requirements.txt"}"') from exc
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu.")
    print(f"D24-W128 | {device} | 20 cities | 8 independent views | no reconstruction")
    for variant in (("base", "scale") if args.model == "both" else (args.model,)):
        output = ROOT / "runs" / variant / "all_result.txt"
        options = ["--device", device, "--output", str(output)]
        if variant != "base":
            options += ["--adapter", str(ROOT / "weights" / (variant + "-0900.pt"))]
        submit_transformer.main(options)
        row, = json.loads(output.with_suffix(".routes.json").read_text(encoding="utf-8"))
        print(f"{variant}: length {row['length']:.0f}, gap {output.read_text().split()[-1]}, "
              f"selected view {row['view'] + 1}/8")
        print("Tour:", *row["tour"])


if __name__ == "__main__":
    main()
