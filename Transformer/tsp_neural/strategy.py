"""Teacher-prefix training for a shared, strategy-conditioned D24 score head."""
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .checkpoints import load_checkpoint, sha256
from .deep_decoder import DEEP_ASSETS, DeepDecoder
from .scale_decoder import BASE, ScoreHead, ScaleDecoder, geometry, neighborhood
from .scale_train import prefix_batch, save_checkpoint


FORMAT = "d24-strategy-v1"
ARMS = ("single", "multi")
STRATEGIES = ("local", "transition", "closure", "straight")
SCALE_PATH = Path(__file__).resolve().parents[1] / "weights" / "scale-0900.pt"
SCALE_SHA256 = "eb5f812e0a04a817cc061827d7430df1a4ac8ec46684f5d2b9dcf3e7d26eac32"


class StrategyHead(nn.Module):
    """One shared MLP. Each code rescales and shifts its 64 preactivations."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown strategy arm")
        self.arm = arm
        self.net = ScoreHead("scale").net
        self.affine = nn.Parameter(torch.zeros(len(STRATEGIES), 2 * self.net[0].out_features))

    @classmethod
    def warm_start(cls):
        if sha256(SCALE_PATH) != SCALE_SHA256:
            raise ValueError("Unexpected scale-0900 initialization")
        head = cls("single")
        state = load_checkpoint(SCALE_PATH)["head"]
        head.net.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("net.")})
        return head

    def forward(self, hidden, features, codes):
        """Score B batches of C candidates for S codes each, returning [B,S,C]."""
        x = torch.cat((F.layer_norm(hidden, (128,)), features), dim=-1)
        z = self.net[0](x)[:, None]
        # The single arm always uses the uniform mixture of the same parameters.
        affine = self.affine
        if self.arm == "single":
            affine = affine.mean(0, keepdim=True).expand_as(affine)
        scale, shift = affine[codes].unsqueeze(-2).chunk(2, dim=-1)
        active = self.net[1](z * (1 + scale) + shift)
        return 2 * self.net[2](active).squeeze(-1).tanh()


class StrategyDecoder(ScaleDecoder):
    """Reuse D24's immutable edge loop and the scale decoder's zero-gain shortcut."""

    _codes = None

    @classmethod
    def restore(cls, checkpoint, adapter):
        state = load_checkpoint(adapter)
        if (state.get("format") != FORMAT or state.get("backbone_sha256") != DEEP_ASSETS[BASE][2]
                or state.get("strategies") != STRATEGIES):
            raise ValueError("Incompatible strategy checkpoint")
        head = StrategyHead(state["arm"])
        head.load_state_dict(state["head"], strict=True)
        if not all(torch.isfinite(p).all().item() for p in head.parameters()):
            raise ValueError("Nonfinite strategy weights")
        return cls(checkpoint, head)

    @torch.inference_mode()
    def construct_with_codes(self, frames, codes):
        """Dispatch one strategy per normalized view and return [B,N,2] edge actions."""
        codes = np.asarray(codes)
        if (not len(frames) or codes.shape != (len(frames),) or codes.dtype.kind not in "iu"
                or (codes < 0).any() or (codes >= len(STRATEGIES)).any()):
            raise ValueError("Expected one integer strategy code in [0,3] per view")
        # Share the frozen modules but keep request-specific codes off the model.
        request = copy.copy(self)
        request._codes = torch.tensor(codes.tolist(), dtype=torch.long, device=self.device)[:, None]
        return request.construct(frames)

    def logits(self, cache, available, start, current, previous, *, fused=False):
        if fused:
            raise ValueError("D24 uses independent views")
        base, context = cache
        hidden = self.hidden(base, available, start, current)
        scores = self.backbone.decoder.Linear_final(hidden).squeeze(-1)
        if context is None:
            return scores
        features = geometry(base.points, context, available, start, current, previous)
        codes = self._codes if self._codes is not None else torch.zeros_like(start)[:, None]
        return scores + context.gain * self.head(hidden, features, codes).squeeze(1)


def teacher_weights(features, label):
    """Soft assignments based on the *training* next edge. Each prefix has unit mass."""
    edge = features[torch.arange(len(label), device=label.device), label]
    # geometry columns: log(1 + length/radius), log density-radius ratio,
    # incoming angle cosine, live fraction of eight neighbors, remaining fraction.
    local = (-edge[:, 1]).exp() * edge[:, 8]
    transition = 1 - (-edge[:, 1] - edge[:, 3].abs()).exp()
    closure = (1 - edge[:, 13]).pow(3)
    straight = edge[:, 6].clamp_min(0)
    affinity = torch.stack((local, transition, closure, straight), dim=1)
    return (4 * affinity).softmax(1)


def _loss(base, delta, gain, label, weights):
    """Weighted version of scale_train.head_loss, including its ungated auxiliary CE."""
    raw = (base[:, None] + delta).log_softmax(-1)
    gated = (base[:, None] + gain[:, None] * delta).log_softmax(-1)
    base_log = base[:, None].log_softmax(-1)
    kl = (base_log.exp() * (base_log - raw)).sum(-1)
    target = label[:, None, None].expand(-1, delta.size(1), 1)
    ce = -(.65 * gated + .35 * raw).gather(-1, target).squeeze(-1)
    return ((ce + .25 * kl) * weights).sum(1).mean()


def _update(model, heads, optimizers, examples):
    points, available, start, current, previous, label = (
        torch.as_tensor(v, device=model.device) for v in examples)
    with torch.no_grad():
        hidden = model.hidden(model.prepare(points), available, start, current)
        base = model.backbone.decoder.Linear_final(hidden).squeeze(-1)
        context = neighborhood(points)
        features = geometry(points, context, available, start, current, previous)
        weights = teacher_weights(features, label)
        codes = torch.arange(len(STRATEGIES), device=model.device).expand(len(points), -1)
    losses = []
    for arm in ARMS:
        head, optimizer = heads[arm], optimizers[arm]
        optimizer.zero_grad(set_to_none=True)
        delta = head(hidden, features, codes)
        assignment = weights if arm == "multi" else torch.full_like(weights, 1 / len(STRATEGIES))
        loss = _loss(base, delta, context.gain, label, assignment)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses)


def train_strategies(points, tours, checkpoint, out, device, *, steps, batch, seed, notify):
    """Fit both arms from the same states. Matching interrupted runs resume automatically."""
    points, tours = np.asarray(points), np.asarray(tours)
    if (tours.ndim != 2 or not len(tours) or tours.shape[1] < 3
            or points.shape != (*tours.shape, 2) or points.dtype.kind not in "iuf"
            or not np.isfinite(points).all() or tours.dtype.kind not in "iu"
            or not (np.sort(tours, axis=1) == np.arange(tours.shape[1])).all()):
        raise ValueError("Expected finite [B,N,2] points and zero-based [B,N] teacher cycles")
    if steps < 1 or batch < 1 or seed < 0:
        raise ValueError("Use positive steps and batch, and nonnegative seed")
    points = np.ascontiguousarray(points, dtype=np.float64)
    tours = np.ascontiguousarray(tours, dtype=np.int64)
    data_digest = hashlib.sha256(points)
    data_digest.update(tours)
    config = dict(format=FORMAT, strategies=STRATEGIES, batch=batch, seed=seed,
                  backbone_sha256=DEEP_ASSETS[BASE][2], scale_sha256=SCALE_SHA256,
                  training_sha256=data_digest.hexdigest(), shape=tours.shape)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {arm: out / f"{arm}.pt" for arm in ARMS}
    resume = out / "strategy_resume.pt"
    saved = load_checkpoint(resume) if resume.is_file() else None
    if saved and (saved["config"] != config or saved["step"] > steps):
        raise ValueError("Resume requires matching data, batch and seed, and no reduction in steps")

    torch.manual_seed(seed)
    model = DeepDecoder(checkpoint, 24, 128).to(device)
    single = StrategyHead.warm_start().to(device)
    multi = copy.deepcopy(single)
    multi.arm = "multi"
    heads = dict(single=single, multi=multi)
    optimizers = {
        arm: torch.optim.AdamW([dict(params=h.net.parameters(), lr=.0003),
                                dict(params=[h.affine], lr=.01)], weight_decay=.01)
        for arm, h in heads.items()
    }
    # Use separate streams for shuffled graphs and randomly augmented prefixes.
    order = np.random.default_rng(seed)
    epochs = (steps * batch + len(points) - 1) // len(points)
    schedule = np.concatenate([order.permutation(len(points)) for _ in range(epochs)])
    rng = np.random.default_rng(seed + 1)
    start = 0
    if saved:
        start = saved["step"]
        rng.bit_generator.state = saved["rng"]
        for arm in ARMS:
            heads[arm].load_state_dict(saved["heads"][arm])
            optimizers[arm].load_state_dict(saved["optimizers"][arm])

    def publish(step):
        for arm, path in paths.items():
            save_checkpoint(path, **config, arm=arm, step=step, head=heads[arm].state_dict())

    if start == steps:
        publish(start)
        notify("strategy_train", step=start, steps=steps, loss=saved["loss"])
        return paths

    window = []
    for step in range(start + 1, steps + 1):
        ids = schedule[(step - 1) * batch:step * batch]
        phase = (step - 1) % min(3, tours.shape[1] - 2)
        examples = prefix_batch(points, tours, ids, rng, phase)
        window.append(_update(model, heads, optimizers, examples))
        if step == 1 or step % 50 == 0 or step == steps:
            losses = dict(zip(ARMS, torch.stack(window).mean(0).tolist()))
            window.clear()
            save_checkpoint(resume, config=config, step=step, rng=rng.bit_generator.state,
                            loss=losses, heads={k: h.state_dict() for k, h in heads.items()},
                            optimizers={k: opt.state_dict() for k, opt in optimizers.items()})
            publish(step)
            notify("strategy_train", step=step, steps=steps, loss=losses)
    return paths
