"""Exact supervised-loss execution slices for causal decoder blocks."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class LayerPlan:
    query: torch.Tensor | None
    admissible: torch.Tensor | None
    rows: int
    keys: int


@dataclass(frozen=True)
class Plan:
    positions: torch.Tensor
    layers: tuple[LayerPlan, ...]
    final: torch.Tensor | None

    @property
    def queries(self):
        return sum(layer.rows for layer in self.layers)

    @property
    def keys(self):
        return sum(layer.keys for layer in self.layers)


def expand(queries, window):
    if window is None:
        return tuple(range(queries[-1] + 1))
    neighbors = set()
    for i in queries:
        neighbors.update(range(max(0, i - window + 1), i + 1))
    return tuple(sorted(neighbors))


def compile_plan(length, supervised, windows, mode="live"):
    targets = tuple(supervised)
    if not targets or tuple(sorted(set(targets))) != targets or targets[0] < 0 or targets[-1] >= length:
        raise ValueError("supervision must have increasing distinct in-range positions")
    if not windows or any(w is not None and w < 1 for w in windows):
        raise ValueError("provide at least one full or positive causal window")
    needed = [targets]
    for window in reversed(windows):
        needed.append(expand(needed[-1], window))
    states = list(reversed(needed))
    if mode in ("full", "crop", "last"):
        start = 0 if mode == "full" else states[0][0]
        interval = tuple(range(start, targets[-1] + 1))
        states = [interval] * (len(windows) + 1)
        if mode == "last":
            states[-1] = targets
    elif mode != "live":
        raise ValueError(f"unknown execution mode {mode}")

    layers = []
    for before, after, window in zip(states, states[1:], windows):
        indices = {pos: i for i, pos in enumerate(before)}
        select = None if before == after else torch.tensor([indices[pos] for pos in after])
        if window is None and before == after:
            # Normal dense causal SDPA. Positions are sorted in absolute time.
            mask = None
        else:
            q = torch.tensor(after)[:, None]
            k = torch.tensor(before)[None, :]
            mask = k <= q
            if window is not None:
                mask &= k >= q - window + 1
        layers.append(LayerPlan(select, mask, len(after), len(before)))
    loc = {pos: i for i, pos in enumerate(states[-1])}
    final = None if states[-1] == targets else torch.tensor([loc[i] for i in targets])
    return Plan(torch.tensor(states[0]), tuple(layers), final)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm_attention = nn.LayerNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2 * width, bias=False)
        self.mix = nn.Linear(width, width, bias=False)
        self.norm_ffn = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def heads_view(self, x):
        batch, rows, width = x.shape
        return x.reshape(batch, rows, self.heads, width // self.heads).transpose(1, 2)

    def forward(self, x, layer):
        hidden = self.norm_attention(x)
        if layer.query is None:
            query_input, residual = hidden, x
        else:
            query_input = hidden.index_select(1, layer.query)
            residual = x.index_select(1, layer.query)
        q = self.heads_view(self.q(query_input))
        k, v = (self.heads_view(z) for z in self.kv(hidden).chunk(2, dim=-1))
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=layer.admissible, is_causal=layer.admissible is None
        )
        y = residual + self.mix(a.transpose(1, 2).reshape_as(residual))
        return y + self.ffn(self.norm_ffn(y))


class Decoder(nn.Module):
    def __init__(self, depth=8, width=96, heads=4, max_length=2048):
        super().__init__()
        self.token = nn.Embedding(256, width)
        self.position = nn.Embedding(max_length, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.top = nn.LayerNorm(width)
        self.head = nn.Linear(width, 256, bias=False)

    def forward(self, tokens, plan):
        if len(plan.layers) != len(self.blocks):
            raise ValueError("schedule depth does not match model depth")
        x = self.token(tokens.index_select(1, plan.positions)) + self.position(plan.positions)
        for block, layer in zip(self.blocks, plan.layers):
            x = block(x, layer)
        if plan.final is not None:
            x = x.index_select(1, plan.final)
        return self.head(self.top(x))


def objective(model, tokens, targets, plan):
    logits = model(tokens, plan)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())
