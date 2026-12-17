"""MERT conditioning and a separate, voice-conditioned masked stem loss.

The main pass can add MertAdapter to projected mel frames. For the auxiliary
pass, recompute the mel prefix from mask_wave's output, bypass the full-mix
MERT residual, and run the shared decoder. Its visible hidden states supply
the keys and values. Teacher features enter only the loss.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _align(x, frames):
    if x.size(1) == frames:
        return x
    return F.interpolate(x.transpose(1, 2), size=frames, mode="linear",
                         align_corners=False).transpose(1, 2)


class MertAdapter(nn.Module):
    """Zero-initialized 25 Hz MERT residual on a projected mel prefix."""

    def __init__(self, dim=768, mert_dim=1024):
        super().__init__()
        self.norm = nn.LayerNorm(mert_dim, elementwise_affine=False)
        self.proj = nn.Linear(mert_dim, dim, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, mel_projected, mert):
        if (mel_projected.ndim != 3 or mert.ndim != 3 or
                mel_projected.size(0) != mert.size(0) or mert.size(1) == 0):
            raise ValueError("Expected mel_projected [B,T,D] and nonempty mert [B,L,H]")
        residual = self.proj(self.norm(mert.to(self.proj.weight.dtype)))
        return mel_projected + _align(residual, mel_projected.size(1)).to(mel_projected.dtype)


class StemPredictor(nn.Module):
    """Independent voice-time queries cross-attend to visible student frames.

    Voice IDs 0..voices-1 select named parts. The extra ID voices is anonymous
    and -1 skips a row. The target is an aligned, detached MERT stem vector.
    """

    def __init__(self, dim=768, mert_dim=1024, voices=12):
        super().__init__()
        width = min(dim, 256)
        heads = next(h for h in (4, 2, 1) if width % h == 0)
        self.memory = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width, bias=False))
        self.voice = nn.Embedding(voices + 1, width)
        self.query_norm = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, mert_dim))
        frequency = 10000.0 ** (-torch.arange(0, width, 2).float() / width)
        self.register_buffer("frequency", frequency, persistent=False)

    def forward(self, hidden, visible, targets, stem_voice, teacher):
        b, t, _ = hidden.shape
        if (not t or visible.shape != (b, t) or targets.shape != (b, t)
                or stem_voice.shape != (b,) or teacher.ndim != 3
                or teacher.size(0) != b or teacher.size(1) == 0):
            raise ValueError("Expected hidden [B,T,D], two [B,T] masks, IDs [B], teacher [B,L,H]")

        # A query never sees its target or any other hidden frame as memory.
        visible = visible.bool() & ~targets.bool()
        has_context = visible.any(dim=1, keepdim=True)
        active = targets.bool() & has_context & (stem_voice[:, None] >= 0)
        memory = self.memory(hidden.masked_fill(~visible[..., None], 0))
        frames = torch.arange(t, device=hidden.device)
        angles = frames[:, None] * self.frequency.float()
        pos = torch.cat((angles.sin(), angles.cos()), dim=-1)[:, :memory.size(-1)]
        pos = pos.to(memory.dtype)

        # Pack selected times, retaining one dummy query in wholly empty batches
        # so a zero loss still has a valid autograd graph.
        n = max(1, int(active.sum(dim=1).max()))
        times = torch.where(active, frames, t).sort(dim=1).values[:, :n]
        keep = times < t
        times = times.clamp_max(t - 1)
        voice = self.voice(stem_voice.long().clamp_min(0)).to(memory.dtype)
        query = self.query_norm(voice[:, None, :] + pos[times])
        # Empty rows have zero loss. Give them finite attention logits.
        key_padding = ~visible & has_context
        context, _ = self.cross(query, memory + pos, memory,
                                key_padding_mask=key_padding, need_weights=False)
        prediction = self.readout(query + context).float()
        with torch.no_grad():
            aligned = _align(teacher.detach().float(), t)
            index = times[..., None].expand(-1, -1, aligned.size(-1))
            target = aligned.gather(1, index).masked_fill(~keep[..., None], 0)
        distance = 1 - F.cosine_similarity(prediction, target, dim=-1, eps=1e-6)
        return distance.masked_fill(~keep, 0).sum() / keep.sum().clamp_min(1)


def mask_wave(wav, valid_frames, seed=6416):
    """Mask 5 s mono audio at 16 kHz before any centered 2048-point mel STFT.

    On a 100 Hz grid choose one 30-frame target per third with 18 additional
    hidden frames on either side. Skip a third without 66 consecutive valid
    frames. A 501st frame is centered at the right endpoint and has no hop of
    its own. Identical seeds give the same spans for either frame convention.
    """
    if (wav.ndim != 2 or wav.size(1) != 80000 or valid_frames.ndim != 2
            or valid_frames.size(0) != wav.size(0) or valid_frames.size(1) not in (500, 501)):
        raise ValueError("Expected wav [B,80000] and valid_frames [B,500] or [B,501]")
    valid = valid_frames.to(device=wav.device, dtype=torch.bool)
    span, guard, hop = 30, 18, 160
    block = span + 2 * guard
    generator = torch.Generator(device=wav.device).manual_seed(int(seed))
    frames = torch.arange(valid.size(1), device=wav.device)
    targets = torch.zeros_like(valid)
    for lo, hi in ((0, 166), (166, 333), (333, 500)):
        eligible = valid[:, lo:hi].unfold(1, block, 1).all(dim=-1)
        score = torch.rand(eligible.shape, device=wav.device, generator=generator)
        start = score.masked_fill(~eligible, -1).argmax(dim=1, keepdim=True) + lo + guard
        targets |= eligible.any(dim=1, keepdim=True) & (frames >= start) & (frames < start + span)
    blocked = F.max_pool1d(targets[:, None].float(), 2 * guard + 1,
                           stride=1, padding=guard).squeeze(1).bool()
    visible = valid & ~blocked
    no_context = ~visible.any(dim=1, keepdim=True)
    targets = targets & ~no_context
    visible = visible | (valid & no_context)
    # Erase both guards and invalid padding, even if input contains nonfinite
    # values there. The 18-hop guard exceeds a full 2048-sample analysis window.
    keep_samples = visible[:, :500].repeat_interleave(hop, dim=1)
    return wav.masked_fill(~keep_samples, 0), visible, targets
