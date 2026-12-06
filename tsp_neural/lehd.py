"""Course TTPL/LEHD construction and fixed-endpoint decoding for shared repair."""
import importlib
import sys

import numpy as np
import torch

from .model import load_checkpoint
from .solver import NeuralSolver


class LEHDSolver(NeuralSolver):
    def __init__(self, repo, checkpoint, device, window_batch=16):
        # Upstream TTPL allocates its intermediate tensors on the default device.
        # This adapter runs in the standalone evaluator process.
        sys.path.insert(0, str(repo.resolve()))
        module = importlib.import_module("lehd.TSP.TSPModel")
        projection = importlib.import_module("lehd.TSP.projection")
        model = module.TSPModel(mode="test", embedding_dim=128, sqrt_embedding_dim=128 ** .5,
                                decoder_layer_num=6, qkv_dim=16, head_num=8, ff_hidden_dim=512,
                                knearest=True, k_nearest_nodes=100, coor_projection=True)
        model.load_state_dict(load_checkpoint(checkpoint)["model_state_dict"])
        super().__init__(model.to(device).eval(), window_batch=window_batch)
        self.projection = projection.projection_1k
        if hasattr(torch, "set_default_device"):
            torch.set_default_device(self.device)
        elif self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            torch.set_default_tensor_type(torch.cuda.FloatTensor)

    @torch.inference_mode()
    def decode(self, coords, fixed_end=False):
        points = torch.as_tensor(coords, dtype=torch.float32, device=self.device)
        batch, count = points.shape[:2]
        order = torch.zeros((batch, count), dtype=torch.long, device=self.device)
        if fixed_end:
            # LEHD conditions on the first selected city as the return target.
            order[:, 0] = count - 1
        for step in range(2 if fixed_end else 1, count):
            scores = self.model.decoder(self.model.encoder, points, order[:, :step],
                                        projection=self.projection, MVDF=not fixed_end)
            order[:, step] = scores.argmax(dim=1)
        if fixed_end:
            order = order.roll(-1, dims=1)
        return order.cpu().numpy()

    def construct_many(self, coords, augmentations, integer=False):
        if augmentations != 8:
            raise ValueError("The course LEHD comparison requires its eight-view construction")
        tours = self.decode(coords)
        return tours, np.full(len(coords), -1, dtype=np.int64)
