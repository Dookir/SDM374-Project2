"""Frozen Efficient Decoder Scaling checkpoints for neural tour construction."""
import argparse
from functools import lru_cache
from importlib import import_module
from pathlib import Path
import shutil
import ssl
import sys
from tempfile import NamedTemporaryFile
from types import ModuleType
from typing import NamedTuple
from urllib.request import Request, urlopen

import torch
from torch import nn

from .checkpoints import load_checkpoint, sha256


UPSTREAM_COMMIT = "fbd29a492c7cfaea69fe0a7e9682022f979c4c3c"
UPSTREAM_URL = (
    "https://raw.githubusercontent.com/CIAM-Group/Efficient-Decoder-Scaling/"
    f"{UPSTREAM_COMMIT}/eval/"
)
UPSTREAM_FILES = {
    "TSPModel.py": "1f39bac8e640d6d044930e7d15c26633186f68d5205f266f947171327dc19fab",
    "ResidualNorm.py": "5f276d8dd7567b0260758b7ab7e4baa06b39aae1319e972d6456663a217d5382",
}
WEIGHT_DIRECTORY = "https://drive.google.com/drive/folders/1cK2d5ANbhJ4LzlP93qUmctGbIqOo4OVk"
DOWNLOAD_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
DEEP_CONFIGS = {
    "deep-d6-w128": (6, 128),
    "deep-d24-w128": (24, 128),
    "deep-d24-w256": (24, 256),
    "deep-d42-w128": (42, 128),
    "deep-d42-w512": (42, 512),
}
# The public folder identifies immutable evaluation-step files by their Drive IDs.
DEEP_ASSETS = {
    "deep-d6-w128": (
        "1f9wwTU5aJVpeQcTsem1Kq6ME2R4fR6wv", 5292835,
        "05853ccb7cdace70218c292bb3514711867b1e2a2c879875d1fad65cc812c89b",
    ),
    "deep-d24-w128": (
        "13Jd6ROjAgyOCIFO8JqRXWiCqZU1glQLf", 20764545,
        "a8f310ba24fcd7bc8a8228796e0af0e2f8c5df685c95ce6d762c6b2274c621ab",
    ),
    "deep-d24-w256": (
        "1Eys7bdEsSyiJKkBZMsT_d2d-x30cnLpU", 82589377,
        "245bcc90e8826318b562165296ab5dfb3cc16a9699df61a706ee666eca6fa0cb",
    ),
    "deep-d42-w128": (
        "1K9yv-As4j0ps2ekXwLkIHk3tGcYy-Coi", 36236397,
        "feac8d434ff1bfe04716973694eb2bd586d697f0dee31c81ce9bb5ebd766211c",
    ),
    "deep-d42-w512": (
        "15esTJkHmLJWebPwIYIg1Zpw-i7s4kChA", 575404525,
        "56d9d9ccee057d9040b5163fbfd56716296972d08aa5b0322643574f1370ee1c",
    ),
}


def deep_weights_path(assets, model):
    depth, width = DEEP_CONFIGS[model]
    return Path(assets) / f"D{depth}_W{width}_step60000.pt"


def _matches(path, digest, size):
    return (path.is_file() and (size is None or path.stat().st_size == size)
            and sha256(path) == digest)


def _download(url, destination, digest, trust, *, size=None):
    if _matches(destination, digest, size):
        return
    # A failed or concurrent download must never leave a partial checkpoint.
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        partial = Path(stream.name)
    try:
        request = Request(url, headers={"User-Agent": "Project2 neural TSP benchmark"})
        with urlopen(request, context=trust, timeout=60) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        if not _matches(partial, digest, size):
            raise ValueError(f"Downloaded bytes do not match the published asset {destination.name}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def fetch_deep_assets(assets, models=tuple(DEEP_CONFIGS)):
    """Download pinned upstream modules and selected checkpoints into an asset directory."""
    assets = Path(assets)
    source = assets / "upstream"
    source.mkdir(parents=True, exist_ok=True)
    trust = ssl.create_default_context()
    system_certs = Path("/etc/ssl/cert.pem")
    if not trust.cert_store_stats()["x509_ca"] and system_certs.is_file():
        trust.load_verify_locations(cafile=str(system_certs))
    for name, digest in UPSTREAM_FILES.items():
        _download(UPSTREAM_URL + name, source / name, digest, trust)
    paths = {}
    for model in models:
        drive_id, size, digest = DEEP_ASSETS[model]
        path = deep_weights_path(assets, model)
        _download(DOWNLOAD_URL.format(id=drive_id), path, digest, trust, size=size)
        paths[model] = path
    return paths


@lru_cache(maxsize=1)
def _upstream_model(source):
    for name, digest in UPSTREAM_FILES.items():
        if not _matches(source / name, digest, None):
            raise ValueError(f"Missing or altered upstream decoder source {source / name}")
    package_name = "_project2_efficient_decoder_scaling"
    package = ModuleType(package_name)
    package.__path__ = [str(source)]
    sys.modules[package_name] = package
    return import_module(package_name + ".TSPModel").TSPModel


class DeepCache(NamedTuple):
    points: torch.Tensor
    embedded: torch.Tensor


class DeepDecoder(nn.Module):
    """Official gated decoder with a common conditional endpoint interface."""

    def __init__(self, checkpoint, depth, width, *, source=None):
        super().__init__()
        checkpoint = Path(checkpoint)
        source = Path(source) if source is not None else checkpoint.parent / "upstream"
        self.backbone = _upstream_model(source.resolve())(
            mode="test", embedding_dim=width, decoder_layer_num=depth,
            qkv_dim=32 if width == 512 else 16, head_num=8 if width == 128 else 16,
            ff_hidden_dim=width * 4, rezero_norm=True, dropout=0.0, batchnorm=False,
        )
        weights = load_checkpoint(checkpoint)
        self.backbone.load_state_dict(weights.get("model_state_dict", weights), strict=True)
        self.requires_grad_(False).eval()

    @property
    def device(self):
        return next(self.parameters()).device

    def prepare(self, points):
        return DeepCache(points, self.backbone.decoder.embedding(points))

    def hidden(self, cache, available, start, current):
        decoder = self.backbone.decoder
        rows = torch.arange(len(available), device=self.device)
        tokens = torch.cat((
            decoder.embedding_first_node(cache.embedded[rows, start])[:, None],
            cache.embedded[rows[:, None], available],
            decoder.embedding_last_node(cache.embedded[rows, current])[:, None],
        ), dim=1)
        for layer in decoder.layers:
            tokens = layer(tokens, cache.points.size(1))
        return tokens[:, 1:-1]

    def logits(self, cache, available, start, current, previous, *, fused=False):
        if fused:
            raise ValueError("The deep decoder supports independent views")
        return self.backbone.decoder.Linear_final(
            self.hidden(cache, available, start, current)
        ).squeeze(-1)

    @torch.inference_mode()
    def construct(self, points):
        """Return [batch, city, 2] edges in the order committed."""
        points = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        if points.ndim != 3 or points.shape[1] < 3 or points.shape[2] != 2:
            raise ValueError("Expected a batch of at least three 2-D cities")
        cache = self.prepare(points)
        rows = torch.arange(len(points), device=self.device)
        start = previous = current = torch.zeros_like(rows)
        available = torch.arange(1, points.size(1), device=self.device).expand(len(points), -1)
        edges = []
        for remaining in range(available.size(1), 1, -1):
            scores = self.logits(cache, available, start, current, previous)
            position = scores.argmax(dim=1)
            next_city = available[rows, position]
            edges.append(torch.stack((current, next_city), dim=1))
            previous, current = current, next_city
            keep = torch.arange(remaining - 1, device=self.device)[None]
            available = available.gather(1, keep + (keep >= position[:, None]))
        last = available[:, 0]
        edges.extend((torch.stack((current, last), dim=1), torch.stack((last, start), dim=1)))
        return torch.stack(edges, dim=1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--models", choices=tuple(DEEP_CONFIGS), nargs="+", default=tuple(DEEP_CONFIGS))
    options = parser.parse_args()
    for model, path in fetch_deep_assets(options.assets, options.models).items():
        print(f"{model} {path} {sha256(path)}")


if __name__ == "__main__":
    main()
