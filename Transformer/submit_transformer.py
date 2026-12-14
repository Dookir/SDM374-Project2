"""Generate the course's all_result.txt with the frozen D24-W128 Transformer."""
import argparse
import json
from pathlib import Path

import torch

from tsp_neural.checkpoints import sha256
from tsp_neural.closing_decode import ClosingSolver
from tsp_neural.deep_decoder import DEEP_CONFIGS, DeepDecoder, deep_weights_path
from tsp_neural.submission_format import generate_routes, score_submission, validate_references, verify


ROOT = Path(__file__).resolve().parent
MODEL = "deep-d24-w128"
MODEL_ASSETS = ROOT / "weights"
SAMPLE = ROOT / "instances" / "example.tsp"
SAMPLE_SHA256 = "e1f0ed70cae7106971b2dad8763be7fe58d09fa7408d6eb75b86b2911caf4b69"
RESULT = ROOT / "instances" / "all_result.txt"


def load_solver(device=None, *, adapter=None):
    """Return the frozen coordinate-to-tour solver, with independent eight views by default."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    path = deep_weights_path(MODEL_ASSETS, MODEL)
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
    parser.add_argument("--adapter", type=Path, help="Optional local D24 score head (default: unmodified D24)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.score_only and (args.instances or args.references is None or args.adapter):
        parser.error("--score-only takes --references in certificate order and no input instances")
    instances = [] if args.score_only else (args.instances or [SAMPLE])
    output = args.output
    certificate = args.score_only or output.with_suffix(".routes.json")
    destinations = {output.resolve(), certificate.resolve()}
    protected = [*instances, *MODEL_ASSETS.glob("*.pt"), SAMPLE]
    if args.adapter:
        protected.append(args.adapter)
    if len(destinations) != 2 or any(path.resolve() in destinations for path in protected):
        parser.error("The input, output, and certificate paths must be distinct")
    try:
        references = args.references
        if references is None and len(instances) == 1 and sha256(instances[0]) == SAMPLE_SHA256:
            references = [444.0]
        if not args.score_only:
            if references is not None:
                validate_references(references, len(instances))
            if args.device == "cpu":
                torch.set_num_threads(min(4, torch.get_num_threads()))
            solver = load_solver(args.device, adapter=args.adapter)
            label = MODEL if args.adapter is None else f"{MODEL}/{solver.model.head.arm}/{sha256(args.adapter)}"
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
