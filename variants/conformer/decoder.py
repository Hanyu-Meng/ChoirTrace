"""Conformer temporal decoder for the frozen-MERT note transcriber.

Keep the original FiLM head, stem predictor and the 100 Hz grid. A 96-wide
bottleneck makes four attention-and-convolution blocks close to the five-layer
TCN in trainable parameter count. No autoregressive event generation.
"""
import torch
from torch import nn
from model import ChoirNet
from .blocks import ConformerBlock

CONFIG = dict(width=96, heads=4, ff_mult=2, kernel=15, window=128, depth=4,
              shift=64, dropout=0.1)


class TemporalStack(nn.Module):
    def __init__(self, dim):
        super().__init__()
        cfg = CONFIG
        width = cfg["width"]
        self.down = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.blocks = nn.ModuleList(
            ConformerBlock(dim=width, heads=cfg["heads"], ff_mult=cfg["ff_mult"],
                           kernel=cfg["kernel"], dropout=cfg["dropout"],
                           window=cfg["window"], shift=cfg["shift"] if i % 2 else 0)
            for i in range(cfg["depth"])
        )
        self.up = nn.Linear(width, dim)

    def forward(self, x, valid):
        pad = ~valid[..., None]
        x = x.masked_fill(pad, 0)
        y = self.down(x).masked_fill(pad, 0)
        for block in self.blocks:
            y = block(y, valid)
        return (x + self.up(y)).masked_fill(pad, 0)


class ConformerChoirNet(ChoirNet):
    def __init__(self, **kwargs):
        # All shared head and frontend parameters start identically to the TCN.
        # Keep temporal initialization independent of whether JEPA is enabled.
        branch_seed = torch.initial_seed() ^ 0x434F4E46
        super().__init__(**kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(branch_seed)
            self.temporal = nn.ModuleList([TemporalStack(kwargs["dim"])])
