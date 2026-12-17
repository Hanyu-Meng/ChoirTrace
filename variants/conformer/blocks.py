"""Windowed Conformer block for the 100 Hz ChoirNet decoder.

A default block has 560,640 trainable parameters. For a stack, alternate
shift=0 and shift=64. Each 128-frame window spans 1.28 seconds, and the
shifted partition connects adjacent windows without joining the clip ends.
Attention costs O(T * window * dim) at fixed width. This limits the context
per layer compared with full-song attention. The local convolution can cross
window boundaries. Frame-wise LayerNorm avoids mixing padding into statistics.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _feed_forward(dim, inner, dropout):
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(inner, dim),
        nn.Dropout(dropout),
    )


class ConformerBlock(nn.Module):
    """Pre-norm macaron Conformer with bidirectional local rotary attention.

    x is [batch, frames, dim]. valid is [batch, frames], true for real frames
    including JEPA mask tokens. Only padding should have valid=False.
    """

    def __init__(self, dim=192, heads=4, ff_mult=2, kernel=15, dropout=0.1,
                 window=128, shift=0):
        super().__init__()
        if heads < 1 or dim % heads or dim // heads < 2:
            raise ValueError("Each attention head needs at least two channels and equal width")
        if kernel < 1 or kernel % 2 != 1:
            raise ValueError("kernel must be a positive odd integer")
        if window < 1 or not 0 <= shift < window:
            raise ValueError("Expected window > 0 and 0 <= shift < window")
        if ff_mult < 1:
            raise ValueError("ff_mult must be positive")

        self.heads, self.head_dim = heads, dim // heads
        self.window, self.shift = window, shift
        self.ff1 = _feed_forward(dim, dim * ff_mult, dropout)
        self.attn_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attn_out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.attn_dropout = dropout

        # Rotary dot products depend on relative position, so each window
        # can reuse the same table. An odd head width leaves one scalar intact.
        pairs = self.head_dim // 2
        inv_freq = 10000.0 ** (-2 * torch.arange(pairs).float() / self.head_dim)
        angles = torch.outer(torch.arange(window).float(), inv_freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

        self.conv_in = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GLU(dim=-1)
        )
        self.depth = nn.Conv1d(dim, dim, kernel, groups=dim, padding=kernel // 2,
                               bias=False)
        self.conv_out = nn.Sequential(
            nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, dim), nn.Dropout(dropout)
        )
        self.ff2 = _feed_forward(dim, dim * ff_mult, dropout)
        self.norm = nn.LayerNorm(dim)

    def _rotate(self, z):
        n = self.head_dim // 2
        a, b = z[..., :n], z[..., n:2 * n]
        c, s = self.cos.to(z.dtype), self.sin.to(z.dtype)
        return torch.cat((a * c - b * s, b * c + a * s, z[..., 2 * n:]), dim=-1)

    def _attention(self, x, valid):
        b, t, d = x.shape
        w, left = self.window, self.shift
        right = (-(t + left)) % w
        # Left padding shifts the partition without a cyclic roll.
        windows = F.pad(self.attn_norm(x), (0, 0, left, right)).reshape(-1, w, d)
        keys = F.pad(valid, (left, right), value=False).reshape(-1, w)
        # Empty windows have no retained queries. Allow their dummy keys so
        # SDPA never normalizes a row of all -inf, including in backward.
        keys = keys | ~keys.any(dim=-1, keepdim=True)
        qkv = self.qkv(windows).reshape(-1, w, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(
            self._rotate(q), self._rotate(k), v, attn_mask=keys[:, None, None, :],
            dropout_p=self.attn_dropout if self.training else 0.0, is_causal=False,
        )
        y = y.transpose(1, 2).reshape(b, -1, d)
        return self.attn_out(y[:, left:left + t])

    def forward(self, x, valid):
        if x.ndim != 3 or valid.shape != x.shape[:2] or x.shape[1] == 0:
            raise ValueError("Expected x [B,T,D], valid [B,T], and T > 0")
        valid = valid.bool()
        pad = ~valid[..., None]
        x = x.masked_fill(pad, 0)
        x = x + 0.5 * self.ff1(x)
        x = x + self._attention(x, valid)
        # Suppress pointwise biases on invalid frames before the only
        # convolution that mixes time. All remaining operations are per-frame.
        y = self.conv_in(x).masked_fill(pad, 0)
        y = self.depth(y.transpose(1, 2)).transpose(1, 2)
        x = x + self.conv_out(y)
        x = x + 0.5 * self.ff2(x)
        return self.norm(x).masked_fill(pad, 0)
