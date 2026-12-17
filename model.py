"""Voice-conditioned polyphonic note heads and a training-only stem predictor.

Both input sequences span the same padded audio window. The spectral branch
defines the output grid. Preserve a fixed per-frame scale on its log spectrum.
A clip-dependent peak normalization would leak masked samples into the context.
"""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


EVENTS = ("onset", "frame", "offset")


def _align(x, length):
    if x.size(1) == length:
        return x
    return F.interpolate(x.transpose(1, 2), size=length, mode="linear",
                         align_corners=False).transpose(1, 2)


class _TemporalBlock(nn.Module):
    """Depthwise temporal filtering, then pointwise gated channel mixing."""

    def __init__(self, dim, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.depth = nn.Conv1d(dim, dim, 5, groups=dim, dilation=dilation,
                               padding=2 * dilation, bias=False)
        self.mix = nn.Sequential(nn.Linear(dim, dim * 2), nn.GLU(dim=-1),
                                 nn.Dropout(dropout), nn.Linear(dim, dim))

    def forward(self, x, valid):
        y = self.norm(x).masked_fill(~valid[..., None], 0)
        y = self.depth(y.transpose(1, 2)).transpose(1, 2)
        return (x + self.mix(y)).masked_fill(~valid[..., None], 0)


class ChoirNet(nn.Module):
    """Non-autoregressive, one query per named part including divisi voices.

    hidden: [B, L, hidden_dim] frozen mixture embeddings
    spectral: [B, T, spectral_dim] local log spectrum
    valid: optional [B, T] frame mask
    stem: optional [B, Ls, hidden_dim] frozen isolated-part embeddings
    stem_voice: [B] named part indices, -1 for missing stems
    jepa_mask: optional [B, T] target positions (additional guard is automatic)

    Output logits have shape [B, T, V, P]; presence is [B, V]. Each pitch
    has its own sigmoid, so multiple parts may sing the very same pitch.
    Only hidden and spectral are needed at inference.
    """

    def __init__(self, hidden_dim, spectral_dim, voices, pitches, dim=192,
                 jepa=False, guard=18, mask_span=30, dropout=0.1):
        super().__init__()
        if min(hidden_dim, spectral_dim, voices, pitches, dim, mask_span) < 1 or guard < 0:
            raise ValueError("Dimensions and mask_span must be positive, guard nonnegative")
        self.voices, self.pitches = voices, pitches
        self.guard, self.mask_span, self.jepa = guard, mask_span, jepa
        self.acoustic = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, dim),
                                      nn.LayerNorm(dim))
        self.spectrum = nn.Sequential(nn.Linear(spectral_dim, dim), nn.LayerNorm(dim))
        self.fuse = nn.Linear(2 * dim, dim)
        self.temporal = nn.ModuleList(
            _TemporalBlock(dim, d, dropout) for d in (1, 3, 9, 27, 81)
        )
        self.norm = nn.LayerNorm(dim)
        self.voice = nn.Embedding(voices, dim)
        self.film = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim))
        self.activity = nn.Linear(dim, voices)
        self.readout = nn.Linear(dim, len(EVENTS) * pitches)
        self.voice_bias = nn.Parameter(torch.zeros(voices, len(EVENTS), pitches))
        nn.init.constant_(self.readout.bias, -2.5)
        if self.jepa:
            self.teacher = deepcopy(self.acoustic).requires_grad_(False)
            self.mask_token = nn.Parameter(torch.randn(dim) * 0.02)
            self.predictor = nn.Sequential(nn.Linear(dim, dim), nn.GELU(),
                                           nn.Linear(dim, dim), nn.LayerNorm(dim))

    @torch.no_grad()
    def update_ema(self, momentum=0.996):
        """Call once per successful optimizer step. Teacher is in state_dict."""
        if not 0 <= momentum <= 1:
            raise ValueError("EMA momentum must be in [0, 1]")
        if self.jepa:
            for target, online in zip(self.teacher.parameters(), self.acoustic.parameters()):
                target.lerp_(online.detach(), 1 - momentum)

    def _context(self, x, valid):
        for block in self.temporal:
            x = block(x, valid)
        return self.norm(x).masked_fill(~valid[..., None], 0)

    def _voice_features(self, context, queries):
        gain, bias = self.film(queries).chunk(2, dim=-1)
        return F.silu(context * (1 + gain.tanh()) + bias)

    def _stem_prediction(self, spectral, valid, stem, stem_voice, jepa_mask):
        b, t, _ = spectral.shape
        if stem_voice is None or stem_voice.shape != (b,) or stem.shape[0] != b:
            raise ValueError("Provide one stem and one stem_voice index per example")
        if jepa_mask is None:
            span = min(self.mask_span, max(1, t // 8))
            phase = torch.randint(5 * span, (b, 1), device=valid.device)
            jepa_mask = (torch.arange(t, device=valid.device) + phase) % (5 * span) < span
        elif jepa_mask.shape != (b, t):
            raise ValueError("jepa_mask must have shape [B,T]")
        targets = jepa_mask.bool() & valid & (stem_voice[:, None] >= 0)
        # For the centered STFT with 4096 samples and hop 240, a guard of
        # 18 frames prevents any spectrum sharing samples with a target.
        block = F.max_pool1d(targets[:, None].float(), 2 * self.guard + 1,
                             stride=1, padding=self.guard).squeeze(1).bool()
        visible = valid & ~block
        targets = targets & visible.any(dim=1, keepdim=True)

        # Precomputed full-mixture embeddings may already encode the hidden
        # region via attention. Exclude them entirely from this auxiliary pass.
        spec = self.spectrum(spectral.masked_fill(~visible[..., None], 0))
        student = self._context(torch.where(visible[..., None], spec,
                                           self.mask_token.to(spec.dtype)), valid)
        query = self.voice(stem_voice.long().clamp_min(0))[:, None, :]
        prediction = self.predictor(self._voice_features(student, query)).float()
        with torch.no_grad():
            reference = _align(self.teacher(stem.detach()), t).float()

        weight = targets.float()
        distance = 1 - F.cosine_similarity(prediction, reference, dim=-1, eps=1e-6)
        alignment = (weight * distance).sum() / weight.sum().clamp_min(1)
        # Penalize time-constant predictions within each queried part.
        n = weight.sum(dim=1, keepdim=True)
        w = weight[..., None] / n.clamp_min(1)[..., None]
        mean = (prediction * w).sum(1, keepdim=True)
        variance = ((prediction - mean).square() * w).sum(dim=1)
        hinge = F.relu(0.5 - (variance + 1e-4).sqrt()).mean(-1)
        usable = (n[:, 0] > 1).float()
        return alignment + 0.1 * (hinge * usable).sum() / usable.sum().clamp_min(1)

    def forward(self, hidden, spectral, valid=None, stem=None, stem_voice=None, jepa_mask=None):
        b, t, _ = spectral.shape
        if hidden.shape[0] != b or min(t, hidden.shape[1]) < 1:
            raise ValueError("Empty time axis or mismatched batch")
        if valid is None:
            valid = torch.ones((b, t), dtype=torch.bool, device=spectral.device)
        if valid.shape != (b, t):
            raise ValueError("valid must have shape [B,T]")
        valid = valid.bool()
        spec = self.spectrum(spectral)
        sound = _align(self.acoustic(hidden), t)
        mix = spec + self.fuse(torch.cat((spec, sound), dim=-1))
        context = self._context(mix, valid)
        # Length-normalized log-sum-exp preserves evidence from short entries.
        evidence = self.activity(context).float().masked_fill(~valid[..., None], -1e4)
        length = valid.sum(dim=1, keepdim=True).float().clamp_min(1)
        presence = torch.logsumexp(evidence, dim=1) - length.log()
        features = self._voice_features(context[:, :, None, :], self.voice.weight)
        notes = self.readout(features).view(b, t, self.voices, len(EVENTS), self.pitches)
        notes = notes + self.voice_bias.to(notes.dtype)
        notes = notes.masked_fill(~valid[..., None, None, None], -1e4)
        out = dict(zip(EVENTS, notes.unbind(dim=3)))
        out["presence"] = presence
        out["jepa"] = context.new_zeros((), dtype=torch.float32)
        if stem is not None:
            if not self.jepa:
                raise ValueError("Isolated stems require jepa=True")
            out["jepa"] = self._stem_prediction(spectral, valid, stem, stem_voice, jepa_mask)
        return out


def note_loss(pred, targets, valid=None, jepa_weight=0.0):
    """Masked independent BCE. voice_valid[B,V] excludes unannotated parts.

    Absent, annotated voices remain weak negatives to discourage hallucinations.
    Presence is predicted separately and can gate event decoding at inference.
    """
    b, t, v, p = pred["frame"].shape
    if valid is None:
        valid = torch.ones((b, t), device=pred["frame"].device, dtype=torch.bool)
    if valid.shape != (b, t):
        raise ValueError("valid must have shape [B,T]")
    valid = valid.bool()
    present = targets.get("presence")
    if present is None:
        present = ((targets["frame"] > 0) & valid[:, :, None, None]).any(-1).any(1)
    if present.shape != (b, v):
        raise ValueError("presence must have shape [B,V]")
    annotated = valid.any(dim=1, keepdim=True).expand(b, v)
    if "voice_valid" in targets:
        if targets["voice_valid"].shape != (b, v):
            raise ValueError("voice_valid must have shape [B,V]")
        annotated = annotated & targets["voice_valid"].bool()
    terms = {}
    a = annotated.float()
    pcost = F.binary_cross_entropy_with_logits(pred["presence"].float(), present.float(),
                                               reduction="none")
    terms["presence"] = (pcost * a).sum() / a.sum().clamp_min(1)
    weights = valid[:, :, None].float() * (a * (0.15 + 0.85 * present.float()))[:, None, :]
    denominator = (weights.sum() * p).clamp_min(1)
    for name, positive in zip(EVENTS, (40.0, 6.0, 25.0)):
        if targets[name].shape != pred[name].shape:
            raise ValueError(f"{name} target must have shape [B,T,V,P]")
        logits = pred[name].float()
        error = F.binary_cross_entropy_with_logits(
            logits, targets[name].float(), pos_weight=logits.new_tensor(positive), reduction="none")
        terms[name] = (error * weights[..., None]).sum() / denominator
    terms["jepa"] = pred["jepa"]
    total = (terms["onset"] + terms["frame"] + terms["offset"] +
             0.25 * terms["presence"] + jepa_weight * terms["jepa"])
    terms["loss"] = total
    return total, {key: value.detach() for key, value in terms.items()}
