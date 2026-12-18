"""Train paired D24 score heads on teacher tours, or run a tiny synthetic smoke test."""
import argparse
import json
from pathlib import Path

import torch

from tsp_neural.scale_train import load_examples, train
from tsp_neural.strategy import train_strategies


ROOT = Path(__file__).resolve().parent
D24 = ROOT / "weights/D24_W128_step60000.pt"


def progress(stage, **values):
    print(json.dumps(dict(stage=stage, **values)), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Training NPZ with points [B,N,2] and zero-based tours [B,N]")
    source.add_argument("--smoke", action="store_true", help="Use eight synthetic 12-city circles only")
    parser.add_argument("--output", type=Path, help="New run directory (default runs/train or runs/smoke)")
    parser.add_argument("--steps", type=int, help="Total steps (default 900, smoke 3)")
    parser.add_argument("--batch", type=int, help="Prefix states per step (default 32, smoke 4)")
    parser.add_argument("--stage", choices=("scale", "multi"), default="scale",
                        help="scale fits the original controls. multi fits the paired strategy heads.")
    parser.add_argument("--seed", type=int, help="Defaults to 3742048 for multi and 3742040 for scale")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true", help="Continue the matching checkpoint in the output weights directory")
    args = parser.parse_args(argv)
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif not torch.cuda.is_available():
        parser.error("CUDA unavailable, use --device cpu")
    steps = args.steps if args.steps is not None else (3 if args.smoke else 900)
    batch = args.batch if args.batch is not None else (4 if args.smoke else 32)
    output = args.output or ROOT / "runs" / ("smoke" if args.smoke else "train")
    seed = args.seed if args.seed is not None else (3742048 if args.stage == "multi" else 3742040)
    if args.stage == "multi" and args.output is None:
        output = output.with_name(output.name + "-multi")
    if (output / "weights").resolve() == D24.parent.resolve():
        parser.error("Training output must be separate from the submitted weights")
    try:
        if args.stage == "multi":
            folder = output / "weights"
            resume = folder / "strategy_resume.pt"
            if args.resume != resume.exists():
                parser.error("Use --resume only when continuing an existing strategy run")
            points, tours = load_examples(args.data, seed)
            paths = train_strategies(points, tours, D24, folder, args.device, steps=steps,
                                     batch=batch, seed=seed, notify=progress)
        else:
            paths = train(output, D24, steps, batch, seed, args.device, progress,
                          training=args.data, resume=args.resume)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    for arm, path in paths.items():
        print(f"{arm}: {path}")


if __name__ == "__main__":
    main()
