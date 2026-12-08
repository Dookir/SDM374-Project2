"""Fetch the pinned LEHD backbone and generate certified tours with released weights."""
import argparse
from pathlib import Path
import shutil
import ssl
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import torch

from .closing_decode import ClosingSolver
from .closing_submit import generate_routes
from .construction_data import sha256
from .direct_decode import DirectSolver
from .direct_lehd import DirectLEHD
from .ending import EndingModel
from .geometry import GeometrySIL


TTPL_SOURCE = (
    "https://raw.githubusercontent.com/CIAM-Group/TTPL/"
    "d9687fc310080a0dc67fe2a646440161d11ed025/TTPL/lehd/TSP/"
)
TTPL_FILES = {
    "TSPModel.py": (
        "TSPModel.py", "bab8a1703cbd493baa92e9f8006afabb62d4056793cb780a95e8e15f58c1e281",
    ),
    "projection.py": (
        "projection.py", "9f2e169c8a165b2acc22e8d00fc0987961d435affe82a3583519c2b4172c57f5",
    ),
    "checkpoint-150.pt": (
        "result/TSP100_model/checkpoint-150.pt",
        "ead8dc462d9b1f6a09fa77025ac8a0c594660f3f1f02fb0d104eeffe48fffa8c",
    ),
}
BIDIRECTIONAL = "lehd-bidirectional-step-000500.pt"
ANCHOR = "lehd-anchor-step-000050.pt"
SIL = "sil-tsp1000.pt"
GEOMETRY = "sil-geometry-step-0500.pt"
WEIGHTS = {
    BIDIRECTIONAL: "4b57fe1ba6e348865fbb2637832d67cafb5c5c14ccb6fabf19ba6048381e028a",
    ANCHOR: "fb104ac75de1c0eb2fb9544eda77f325be8703448f90c754ce32e224248dfe6f",
    SIL: "681c832a1dddf1960668b22c4604930d1dd7feab91caa4c76add16ac2f0078f5",
    GEOMETRY: "eff70a5e898afde0231f2975f330e5cc7b6df50abf57f3799bc33af9d924e24b",
}
MODEL_HEAD = {
    "a2-learned": BIDIRECTIONAL,
    "a2-right": BIDIRECTIONAL,
    "a1-anchor-nearest": ANCHOR,
    "a1-anchor-learned": ANCHOR,
}
MODELS = (*MODEL_HEAD, "sil-current", "lehd-original")


def fetch_lehd(assets):
    """Cache only the three upstream files required for the course backbone."""
    folder = assets / "ttpl" / "lehd" / "TSP"
    folder.mkdir(parents=True, exist_ok=True)
    trust = ssl.create_default_context()
    system_certs = Path("/etc/ssl/cert.pem")
    if not trust.cert_store_stats()["x509_ca"] and system_certs.is_file():
        trust.load_verify_locations(cafile=str(system_certs))
    for name, (remote, digest) in TTPL_FILES.items():
        destination = folder / name
        if destination.is_file() and sha256(destination) == digest:
            continue
        with NamedTemporaryFile(dir=folder, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with urlopen(TTPL_SOURCE + remote, context=trust, timeout=30) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if sha256(temporary) != digest:
                raise ValueError(f"Checksum mismatch for the upstream {name}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return folder


def _asset(path, digest, source):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. {source}")
    if sha256(path) != digest:
        raise ValueError(f"Checksum mismatch for {path}. {source}")
    return path


def load_solver(assets, model="a2-learned", device="cpu"):
    """Load a frozen constructor from local, verified assets."""
    assets = Path(assets)
    if model not in MODELS:
        raise ValueError(f"Unknown released model {model}")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")

    def weight(name):
        return _asset(assets / name, WEIGHTS[name], "Download the named file from the GitHub Release.")

    if model == "sil-current":
        constructor = GeometrySIL(weight(SIL), weight(GEOMETRY)).to(device).eval()
        return ClosingSolver(baseline=DirectSolver(constructor, amp=True))
    head = weight(MODEL_HEAD[model]) if model in MODEL_HEAD else None
    ttpl = assets / "ttpl"
    folder = ttpl / "lehd" / "TSP"
    for name, (_, digest) in TTPL_FILES.items():
        _asset(folder / name, digest, "Run python -m tsp_neural.released fetch --assets DIR.")
    backbone = folder / "checkpoint-150.pt"
    if model == "lehd-original":
        constructor = DirectLEHD(ttpl, backbone).to(device).eval()
        return ClosingSolver(baseline=DirectSolver(constructor))
    constructor = EndingModel(ttpl, backbone, model).load_heads(head)
    return ClosingSolver(constructor.to(device).eval(), view_batch=64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="Fetch the pinned TTPL LEHD source and backbone")
    solve = commands.add_parser("solve", help="Generate and certify eight independently decoded tours")
    for command in (fetch, solve):
        command.add_argument("--assets", type=Path, required=True)
    solve.add_argument("--model", choices=MODELS, default="a2-learned")
    solve.add_argument("--device", default="cpu")
    solve.add_argument("--routes", type=Path, required=True)
    solve.add_argument("instances", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            print(f"Verified LEHD assets in {fetch_lehd(args.assets)}")
            return
        if args.routes.resolve() in {instance.resolve() for instance in args.instances}:
            parser.error("The routes path must differ from the input instance files")
        if torch.device(args.device).type == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        solver = load_solver(args.assets, args.model, args.device)
        generate_routes(solver, args.model, args.instances, args.routes)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
