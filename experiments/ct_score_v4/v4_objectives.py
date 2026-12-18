"""CT-Score S40 objective prototype. All masks are explicit and unbroadcast."""

import math
from typing import Dict, Mapping, NamedTuple, Optional

import torch
from torch import Tensor
from torch.nn import functional as F

TASKS = ("midi", "meter", "beat", "downbeat", "score", "residual")
ALIGNED = frozenset(("beat", "downbeat", "score", "residual"))
CATEGORICAL = frozenset(("midi", "meter", "score"))


class LossReport(NamedTuple):
    total: Optional[Tensor]
    losses: Dict[str, Tensor]
    counts: Dict[str, int]


def _check_mask(mask, target, task):
    if mask.dtype != torch.bool or mask.shape != target.shape or mask.device != target.device:
        raise ValueError(f"{task} needs a boolean mask on the exact target grid")


def _check_shape(name, prediction, target):
    if not prediction.is_floating_point() or prediction.device != target.device:
        raise ValueError(f"{name} needs floating predictions on the target device")
    if target.ndim != (1 if name == "meter" else 2):
        raise ValueError(f"incorrect target rank for {name}")
    if name in CATEGORICAL:
        if prediction.shape[:-1] != target.shape or prediction.size(-1) < 2:
            raise ValueError(f"{name} needs a final class dimension")
        if name == "meter" and prediction.size(-1) != 6:
            raise ValueError("meter needs six classes")
        if target.dtype != torch.long:
            raise ValueError(f"{name} targets must be int64")
    elif prediction.shape != target.shape or not target.is_floating_point():
        raise ValueError(f"{name} needs floating predictions and targets of equal shape")


def joint_loss(
    predictions: Mapping[str, Tensor],
    targets: Mapping[str, Tensor],
    valid: Mapping[str, Tensor],
    aligned: Optional[Mapping[str, Tensor]] = None,
    *,
    weights: Optional[Mapping[str, float]] = None,
    delta_seconds: float = 0.05,
) -> LossReport:
    """Mean per valid position, then weighted mean across available tasks.

    Optional unlabeled heads may be omitted from targets and valid together.
    Every supplied temporal score/beat/residual target needs its own alignment
    mask, even if entirely false. See README.md for the evidence each requires.
    If no objective contributes, total is None. Skip backward AND optimizer.step.
    """
    aligned = {} if aligned is None else aligned
    weights = {} if weights is None else weights
    names = set(targets)
    if not names <= set(predictions) <= set(TASKS) or set(valid) != names:
        raise ValueError("invalid task keys, missing prediction or missing validity mask")
    if set(aligned) != names & ALIGNED:
        raise ValueError("provide an alignment mask for every supplied alignment-dependent task")
    if not set(weights) <= set(TASKS):
        raise ValueError("unknown weight key")
    if not math.isfinite(delta_seconds) or delta_seconds <= 0:
        raise ValueError("delta_seconds must be positive and finite")
    scales = {name: float(weights.get(name, 1.0)) for name in TASKS}
    if any(not math.isfinite(w) or w < 0 for w in scales.values()):
        raise ValueError("weights must be finite and nonnegative")

    counts = {name: 0 for name in TASKS}
    losses = {}
    batch = device = None
    for name in TASKS:
        if name not in names:
            continue
        prediction, target, keep = predictions[name], targets[name], valid[name]
        _check_shape(name, prediction, target)
        if batch is None:
            batch, device = target.size(0), target.device
        if batch != target.size(0) or device != target.device:
            raise ValueError("all supervised heads must share a batch and device")
        _check_mask(keep, target, name)
        if name in ALIGNED:
            _check_mask(aligned[name], target, name)
            keep = keep & aligned[name]
        counts[name] = int(keep.sum().item())
        if not counts[name] or scales[name] == 0:
            continue

        # Select first. Multiplying a dense loss by zero cannot remove NaNs
        # and would still send invalid class IDs to cross_entropy.
        p, y = prediction[keep], target[keep]
        if p.dtype in (torch.float16, torch.bfloat16):
            p = p.float()
        if not torch.isfinite(p).all() or not torch.isfinite(y).all():
            raise ValueError(f"nonfinite active prediction or target for {name}")
        if name in CATEGORICAL:
            if ((y < 0) | (y >= p.size(-1))).any():
                raise ValueError(f"active class ID out of range for {name}")
            loss = F.cross_entropy(p, y)
        elif name == "residual":
            loss = F.huber_loss(p, y.to(p.dtype), delta=delta_seconds)
        else:
            if ((y < 0) | (y > 1)).any():
                raise ValueError(f"{name} targets must be probabilities")
            loss = F.binary_cross_entropy_with_logits(p, y.to(p.dtype))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss for {name}")
        losses[name] = loss

    if not losses:
        return LossReport(None, losses, counts)
    denom = sum(scales[name] for name in losses)
    total = sum(value * (scales[name] / denom) for name, value in losses.items())
    return LossReport(total, losses, counts)
