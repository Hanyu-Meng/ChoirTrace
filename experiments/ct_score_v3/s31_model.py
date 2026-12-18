"""S31 song-level meter classification from frozen one-second MERT means."""

import torch
from torch import nn

METERS = ("2/4", "3/4", "4/4", "2/2", "3/2", "4/2")


class _TemporalBlock(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding):
        # LayerNorm has a learned bias. Clear it before the next temporal mix.
        y = self.norm(x).masked_fill(padding, 0)
        y = self.conv(y.transpose(1, 2)).transpose(1, 2)
        y = self.dropout(self.activation(y))
        return (x + y).masked_fill(padding, 0)


class MeterTCN(nn.Module):
    """Return [B,6] raw logits ordered by METERS for right-padded [B,T,1024].

    lengths is a vector of valid one-second feature counts, including any
    final partial second. The three symmetric convolutions span 15 seconds.
    Global moments pool across valid frames only. This predicts one meter
    per song and does not infer beat timestamps or meter changes.
    """

    def __init__(self, dropout=0.1):
        super().__init__()
        width = 64
        self.project = nn.Linear(1024, width)
        self.blocks = nn.ModuleList(
            _TemporalBlock(width, dilation, dropout) for dilation in (1, 2, 4)
        )
        self.head = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, len(METERS)))

    def forward(self, x, lengths):
        if x.ndim != 3 or x.size(2) != 1024 or not x.is_floating_point():
            raise ValueError("x must have floating shape [B,T,1024]")
        lengths = torch.as_tensor(lengths, device=x.device)
        if lengths.shape != (x.size(0),) or lengths.dtype not in (
            torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
        ):
            raise ValueError("lengths must contain one integer per song")
        lengths = lengths.long()
        if torch.any((lengths < 1) | (lengths > x.size(1))):
            raise ValueError("every song must have between 1 and T valid frames")

        padding = (torch.arange(x.size(1), device=x.device)[None, :] >= lengths[:, None])
        padding = padding.unsqueeze(-1)
        # Clear unused cache entries before projection so even NaN padding
        # cannot contaminate the weight gradients in the backward pass.
        x = x.to(dtype=self.project.weight.dtype).masked_fill(padding, 0)
        x = self.project(x).masked_fill(padding, 0)
        for block in self.blocks:
            x = block(x, padding)

        count = lengths.unsqueeze(1)
        mean = x.sum(dim=1) / count
        centered = (x - mean.unsqueeze(1)).masked_fill(padding, 0)
        std = (centered.square().sum(dim=1) / count + 1e-6).sqrt()
        return self.head(torch.cat((mean, std), dim=1))
