"""Generate the course's all_result.txt with D24-W128 Multi."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from tsp_neural.checkpoints import sha256
from tsp_neural.closing_decode import ClosingSolver
from tsp_neural.data import read_tsp
from tsp_neural.deep_decoder import DEEP_CONFIGS, DeepDecoder, deep_weights_path
from tsp_neural.submission_format import generate_routes, score_submission, validate_references, verify


ROOT = Path(__file__).resolve().parent
MODEL = "deep-d24-w128"
MODEL_ASSETS = ROOT / "weights"
DEFAULT_MODEL = "multi"
SAMPLE = ROOT / "instances" / "example.tsp"
# Only used for scoring the supplied example, independent of comments or line endings.
EXAMPLE_COORDINATES_SHA256 = "3263b74ccd44a9360a57b864b3af180c02419a8d626179dc6da31c8712514e9d"
RESULT = ROOT / "instances" / "all_result.txt"


def add_model_args(parser):
    """Register the model options shared by submission and TTPL evaluation."""
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", choices=("base", "multi"),
                        help="D24 variant (default: multi). Multi requires eight views.")
    models.add_argument("--adapter", type=Path, help="Optional local D24 score head")
    parser.add_argument("--lab-weights", type=Path, default=MODEL_ASSETS, metavar="DIR",
                        help="Directory containing multi.pt (default: bundled weights/)")


def resolve_model(model, adapter):
    if model is None:
        return "base" if adapter is not None else DEFAULT_MODEL
    if model not in ("base", "multi") or (model == "multi" and adapter is not None):
        raise ValueError("Use Multi alone or specify a separate D24 adapter")
    return model


def load_solver(device=None, *, adapter=None, model=None, lab_weights=None):
    """Load the final Multi solver offline. Baseline comparisons are opt-in."""
    model = resolve_model(model, adapter)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    path = deep_weights_path(MODEL_ASSETS, MODEL)
    if model == "multi":
        from tsp_neural.multi import MultiSolver
        from tsp_neural.strategy import StrategyDecoder
        folder = Path(lab_weights or MODEL_ASSETS)
        head = folder / "multi.pt"
        if folder.resolve() == MODEL_ASSETS.resolve():
            meta = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
            if sha256(head) != meta["checkpoints"]["multi"]["sha256"]:
                raise ValueError("Bundled Multi checkpoint checksum mismatch")
        transformer = StrategyDecoder.restore(path, head)
        if transformer.head.arm != "multi":
            raise ValueError("Expected the Multi strategy checkpoint")
        return MultiSolver(transformer.to(device).eval())
    if adapter is None:
        transformer = DeepDecoder(path, *DEEP_CONFIGS[MODEL])
    else:
        from tsp_neural.scale_decoder import ScaleDecoder
        adapter = Path(adapter)
        if adapter.resolve().parent == MODEL_ASSETS.resolve():
            manifest = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
            checksums = {Path(entry["path"]).name: entry["sha256"]
                         for entry in manifest["checkpoints"].values()}
            if sha256(adapter) != checksums.get(adapter.name):
                raise ValueError(f"Unknown or damaged bundled head: {adapter.name}")
        transformer = ScaleDecoder.restore(path, adapter)
    return ClosingSolver(transformer.to(device).eval(), view_batch=8)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instances", type=Path, nargs="*", help="Input .tsp files in output order")
    parser.add_argument("--references", type=float, nargs="+",
                        help="One length per input in order. Without them, new cases get tours only.")
    parser.add_argument("--score-only", type=Path, metavar="CERTIFICATE",
                        help="Verify and score previously generated routes without loading the model")
    parser.add_argument("--output", type=Path, default=RESULT)
    add_model_args(parser)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.score_only and (args.instances or args.references is None or args.adapter or args.model is not None):
        parser.error("--score-only takes --references in certificate order and no input instances or model")
    instances = [] if args.score_only else (args.instances or [SAMPLE])
    output = args.output
    certificate = args.score_only or output.with_suffix(".routes.json")
    destinations = {output.resolve(), certificate.resolve()}
    protected = [*instances, SAMPLE]
    for directory in {MODEL_ASSETS, args.lab_weights}:
        protected.extend(directory.glob("*.pt"))
        protected.append(directory / "frozen.json")
    if args.adapter:
        protected.append(args.adapter)
    if len(destinations) != 2 or any(path.resolve() in destinations for path in protected):
        parser.error("The input, output, and certificate paths must be distinct")
    try:
        references = args.references
        if references is None and len(instances) == 1:
            points = read_tsp(instances[0]).astype("<f8", copy=False)
            if hashlib.sha256(points.tobytes()).hexdigest() == EXAMPLE_COORDINATES_SHA256:
                references = [444.0]
        if not args.score_only:
            if references is not None:
                validate_references(references, len(instances))
            if args.device == "cpu":
                torch.set_num_threads(min(4, torch.get_num_threads()))
            args.model = resolve_model(args.model, args.adapter)
            solver = load_solver(args.device, adapter=args.adapter, model=args.model, lab_weights=args.lab_weights)
            label = MODEL if args.model == "base" else f"{MODEL}/{args.model}"
            if args.adapter is not None:
                label = f"{MODEL}/{solver.model.head.arm}/{sha256(args.adapter)}"
            print(f"{label} | 8 independent views | RRC=0")
            generate_routes(solver, label, instances, certificate)
        count = verify(certificate)
        score_submission(certificate, references, output)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(f"{exc}. No new result was written to {output}")
    if references is None:
        print(f"Saved {count} verified route(s) to {output} (unscored, Gap omitted).")
        print(f'Score later with --score-only "{certificate}" --references LENGTH ... --output "{output}"')
    else:
        print(f"Saved {count} verified route(s) with Gap to {output}")


if __name__ == "__main__":
    main()
