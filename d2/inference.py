"""Offline MuScriptor transcription from one 24 kHz mono mixture only."""
import warnings

import numpy as np
from scipy.signal import resample_poly
import torch

from frontend import SR, HOP, embed
from . import events
from .mel import FRAMES, SAMPLES

_STEP = events.WINDOW * SR
_PARENT = 30 * SR
_MERT_STEP = events.WINDOW * 25


def _context(enc, audio, start, device):
    """Replicate the zero-padded thirty-second training crop and fp16 cache."""
    block = np.zeros(_PARENT, dtype=np.float32)
    segment = audio[start:start + _PARENT]
    block[:len(segment)] = segment
    features = embed(enc, torch.from_numpy(block)[None].to(device)).half().float()
    if features.shape != (1, 750, 1024) or not torch.isfinite(features).all():
        raise ValueError(f"Invalid mixture embedding at {start / SR:g}s")
    return features


@torch.inference_mode()
def transcribe(enc, net, audio, device, *, audit=None, limit=events.MAX_LEN):
    """Return (part, MIDI pitch, onset_s, offset_s) tuples for a full recording.

    Pass a fresh audit={} to retain generation diagnostics. Recoverable event
    errors and exhausted budgets warn, retaining usable notes for scoring.
    Model exceptions or altered tie prompts abort the recording.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Expected a finite, nonempty mono recording")
    if getattr(net, "training", False) is True:
        raise ValueError("Set the transcriber to eval mode before inference")
    if net.use_mix and enc is None:
        raise ValueError("A MERT encoder is required for the mixture adapter")
    if type(limit) is not int or not 2 <= limit <= events.MAX_LEN:
        raise ValueError("Invalid per-window token budget")
    device = torch.device(device)
    stats = audit if audit is not None else {}
    stats.update(windows=0, tokens=0, limit_hits=0, missing_eos=0,
                 issues={}, anomalies=[], notes=0)
    decoder = events.Decoder()
    # One continuous FIR pass preserves context and phase across clip edges.
    signal = resample_poly(audio, 2, 3)
    if not np.isfinite(signal).all():
        raise ValueError("Invalid resampled recording")
    centers = torch.arange(FRAMES, device=device)[None] * HOP
    for i, start in enumerate(range(0, len(audio), _STEP)):
        size = min(_STEP, len(audio) - start)
        valid = centers < size
        wave = np.zeros(SAMPLES, dtype=np.float32)
        segment = signal[i * SAMPLES:(i + 1) * SAMPLES]
        wave[:len(segment)] = segment
        wav = torch.from_numpy(wave)[None].to(device)
        mix = None
        if net.use_mix:
            if start % _PARENT == 0:
                context = _context(enc, audio, start, device)
            first = (start % _PARENT // _STEP) * _MERT_STEP
            mix = context[:, first:first + _MERT_STEP]

        previous = tuple(decoder.prefix())
        before = decoder.issues.copy()
        try:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                tokens = net.generate(wav, valid, mix, previous=previous, limit=limit)
            if len(tokens) > limit or tuple(tokens[:len(previous)]) != previous:
                raise ValueError("Token budget or carry prompt violated")
            decoder.feed(tokens)
        except Exception as exc:
            stats["failed_window"] = i
            raise RuntimeError(f"Generation failed at window {i} ({start / SR:g}s): {exc}") from exc
        reached = len(tokens) == limit
        stats["windows"] += 1
        stats["tokens"] += len(tokens)
        stats["limit_hits"] += int(reached)
        stats["missing_eos"] += int(events.EOS not in tokens)
        delta = decoder.issues - before
        if delta or reached:
            stats["anomalies"].append(dict(window=i, tokens=len(tokens), issues=dict(delta)))
    notes = decoder.finish(duration=len(audio) / SR)
    stats.update(issues=dict(decoder.issues), notes=len(notes))
    if stats["anomalies"]:
        warnings.warn(f"Decode anomalies in {len(stats['anomalies'])}/{stats['windows']} windows, "
                      f"limit_hits={stats['limit_hits']}, missing_eos={stats['missing_eos']}, "
                      f"issues={stats['issues']}", RuntimeWarning, stacklevel=2)
    return notes
