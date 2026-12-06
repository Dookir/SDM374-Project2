"""SIL TSP architecture with the official TSP1000 checkpoint layout.

Adapted from CIAM-Group/SIL at 9ec783e90a1631f7b95f84eb20f8f9751cb45c10.
The decoder scores a supplied set of legal candidates and returns raw logits.
"""
import inspect
import math

import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 128
HEADS = 8


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.W1 = nn.Linear(WIDTH, 512)
        self.W2 = nn.Linear(512, WIDTH)

    def forward(self, x):
        return self.W2(self.W1(x).relu())


def attention(query, key, value):
    def heads(x):
        return x.reshape(x.size(0), x.size(1), HEADS, -1).transpose(1, 2)

    q, k, v = map(heads, (query, key, value))
    if hasattr(F, "scaled_dot_product_attention"):
        result = F.scaled_dot_product_attention(q, k, v)
    else:
        weights = (q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))).softmax(dim=-1)
        result = weights @ v
    return result.transpose(1, 2).reshape_as(query)


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.Wq = nn.Linear(WIDTH, WIDTH, bias=False)
        self.Wk = nn.Linear(WIDTH, WIDTH, bias=False)
        self.Wv = nn.Linear(WIDTH, WIDTH, bias=False)
        self.Wq_2 = nn.Linear(WIDTH, WIDTH, bias=False)
        self.Wk_2 = nn.Linear(WIDTH, WIDTH, bias=False)
        self.Wv_2 = nn.Linear(WIDTH, WIDTH, bias=False)
        self.multi_head_combine = nn.Linear(WIDTH, WIDTH)
        self.multi_head_combine_2 = nn.Linear(WIDTH, WIDTH)
        self.feedForward = FeedForward()
        self.feedForward_2 = FeedForward()

    def forward(self, context, tokens):
        update = attention(self.Wq(context), self.Wk(tokens), self.Wv(tokens))
        context = context + self.multi_head_combine(update)
        context = context + self.feedForward(context)
        update = attention(self.Wq_2(tokens), self.Wk_2(context), self.Wv_2(context))
        tokens = tokens + self.multi_head_combine_2(update)
        return context, tokens + self.feedForward_2(tokens)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding_first_node = nn.Linear(WIDTH, WIDTH)
        self.embedding_last_node = nn.Linear(WIDTH, WIDTH)
        for index in range(2, 16):
            setattr(self, f"embedding_last_node_{index}", nn.Linear(WIDTH, WIDTH))
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(6))
        self.Linear_final = nn.Linear(WIDTH, 1)

    def forward(self, target, current, candidates):
        # SIL uses 16 endpoint tokens in this order, including 15 current-city projections.
        context = torch.stack([
            self.embedding_first_node(target),
            *(getattr(self, f"embedding_last_node_{i}")(current) for i in range(2, 16)),
            self.embedding_last_node(current),
        ], dim=1)
        tokens = torch.cat((context, candidates), dim=1)
        for layer in self.layers:
            context, tokens = layer(context, tokens)
        return self.Linear_final(tokens[:, 16:]).squeeze(-1)


class SIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.embedding = nn.Linear(2, WIDTH)
        self.decoder = Decoder()

    def encode(self, coords):
        return self.encoder.embedding(coords)

    def forward(self, coords, target, current, candidates):
        encoded = self.encode(coords)
        batch = torch.arange(len(coords), device=coords.device)
        return self.decoder(encoded[batch, target], encoded[batch, current],
                            encoded[batch[:, None], candidates])


class WindowHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.city = nn.Linear(5, 48)
        self.readout = nn.Sequential(nn.Linear(97, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, coords):
        count = coords.size(1)
        delta = coords[:, 1:] - coords[:, :-1]
        edges = torch.linalg.vector_norm(delta, dim=-1)
        relative = edges / edges.mean(dim=1, keepdim=True).clamp_min(1e-8)
        order = torch.linspace(0, 1, count, device=coords.device)
        features = torch.cat((coords, F.pad(relative, (1, 0))[:, :, None],
                              F.pad(relative, (0, 1))[:, :, None],
                              order[None, :, None].expand(len(coords), -1, -1)), dim=-1)
        hidden = F.silu(self.city(features))
        size = torch.full_like(hidden[:, :1, 0], math.log2(count) / 7)
        return self.readout(torch.cat((hidden.mean(1), hidden.amax(1), size), dim=1)).squeeze(1)


def load_checkpoint(path):
    if "weights_only" in inspect.signature(torch.load).parameters:
        return torch.load(path, map_location="cpu", weights_only=True)
    return torch.load(path, map_location="cpu")


def load_policy(path, device):
    data = load_checkpoint(path)
    model = SIL()
    model.load_state_dict(data["model_state_dict"])
    return model.to(device).eval()


def load_head(path, device):
    data = load_checkpoint(path)
    head = WindowHead()
    head.load_state_dict(data["head"])
    return head.to(device).eval()
