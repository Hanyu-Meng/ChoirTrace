"""Offline, mixture-only note transcription and voice-separated MIDI export."""
import io
import math
from pathlib import Path
import tempfile

import numpy as np
import torch

from frontend import SR, HOP, FPS, LABELS, MIN_PITCH, PITCHES, spectrum, embed
from metrics import decode


_WINDOW = 30 * FPS
_STRIDE = 25 * FPS
_KEYS = ("onset", "frame", "offset")
_FRAME_BYTES = np.dtype(np.float16).itemsize * len(_KEYS)
_RAM_BYTES = 128 * 1024**2
_STRIP_BYTES = 8 * 1024**2


def _starts(n):
    # The final overlap can grow so that a 30.01 s song doesn't leave a 5.01 s
    # isolated tail. At least half a window between starts avoids triple overlap.
    result = [0]
    while result[-1] + _WINDOW < n:
        last = result[-1]
        result.append(min(last + _STRIDE, max(last + _WINDOW // 2, n - _WINDOW)))
    return result


def _strips(n):
    # Each pitch is decoded over the whole song. This layout bounds the size
    # of any float32 conversion even for long recordings.
    width = max(1, min(PITCHES, _STRIP_BYTES // (n * _FRAME_BYTES)))
    for voice in range(len(LABELS)):
        for key in range(0, PITCHES, width):
            yield (voice, key, min(width, PITCHES - key),
                   (voice * PITCHES + key) * n * _FRAME_BYTES)


def _predict(enc, net, audio, start, count, device):
    # start and count use the target frame grid. Pad samples, never the logits.
    samples = np.zeros(_WINDOW * HOP, dtype=np.float32)
    segment = audio[start * HOP:(start + count) * HOP]
    samples[:len(segment)] = segment
    wave = torch.from_numpy(samples)[None].to(device)
    valid = (torch.arange(_WINDOW, device=device) < count)[None]
    hidden = embed(enc, wave)
    fine = spectrum(wave)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=device.type == "cuda"):
        out = net(hidden, fine, valid=valid)
    logits = torch.stack([out[k][0, :count] for k in _KEYS], dim=-1).float().cpu().numpy()
    presence = out["presence"][0].float().cpu().numpy()
    if (logits.shape != (count, len(LABELS), PITCHES, 3) or
            presence.shape != (len(LABELS),) or not np.isfinite(presence).all()
            or not np.isfinite(logits).all()):
        raise ValueError("Unexpected shape or non-finite transcription logits")
    return logits, presence


def _blend_windows(enc, net, audio, device, n, storage):
    starts = _starts(n)
    carry = None
    presence = np.full(len(LABELS), -np.inf, dtype=np.float32)
    for i, start in enumerate(starts):
        count = min(_WINDOW, n - start)
        current, active = _predict(enc, net, audio, start, count, device)
        np.maximum(presence, active, out=presence)
        if carry is not None:
            overlap = len(carry)
            x = (np.arange(overlap, dtype=np.float32) + .5) / overlap
            fade = (.5 - .5 * np.cos(np.pi * x))[:, None, None, None]
            current[:overlap] *= fade
            current[:overlap] += (1. - fade) * carry
        commit = starts[i + 1] - start if i + 1 < len(starts) else count
        carry = current[commit:].copy()
        block = current[:commit].astype(np.float16)
        if not np.isfinite(block).all():
            raise ValueError("Logits exceed float16 range")
        for v, p, width, position in _strips(n):
            storage.seek(position + start * width * _FRAME_BYTES)
            storage.write(np.ascontiguousarray(block[:, v, p:p + width, :]))
        del current, block
    return presence


@torch.inference_mode()
def transcribe(enc, net, audio, device, **decode_kwargs):
    """Return sorted (part, MIDI pitch, onset_s, offset_s) from mono 24 kHz audio.

    Windows use raised-cosine interpolation in logit space. Optional presence
    gating uses each part's maximum window score, so a part may enter late.
    Small recordings stay in memory. Longer ones use an automatically closed
    anonymous temporary file for half-precision logits (about 38 MB/minute).
    """
    audio = np.asarray(audio)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Expected a nonempty, finite mono waveform")
    device = torch.device(device)
    n = (len(audio) + HOP - 1) // HOP
    size = n * len(LABELS) * PITCHES * _FRAME_BYTES
    modules = [(m, m.training) for m in (enc, net) if isinstance(m, torch.nn.Module)]
    with (io.BytesIO() if size <= _RAM_BYTES else tempfile.TemporaryFile()) as storage:
        try:
            for module, _ in modules:
                module.eval()
            presence = _blend_windows(enc, net, audio, device, n, storage)
        finally:
            for module, training in modules:
                module.train(training)
        events = []
        duration = len(audio) / SR
        for v, p, width, position in _strips(n):
            storage.seek(position)
            buf = storage.read(n * width * _FRAME_BYTES)
            a = np.frombuffer(buf, dtype=np.float16).reshape(n, 1, width, len(_KEYS))
            pred = {k: a[..., i] for i, k in enumerate(_KEYS)}
            pred["presence"] = presence[v:v + 1]
            part = decode(pred, [LABELS[v]], min_pitch=MIN_PITCH + p, fps=FPS,
                          **decode_kwargs)
            for label, pitch, on, off in part:
                end = min(duration, off)
                if on < end and end - on + 1e-9 >= decode_kwargs.get("min_duration", .05):
                    events.append((label, pitch, on, end))
    return sorted(events, key=lambda x: (x[2], x[0], x[1], x[3]))


def write_midi(events, path):
    """Write a new type-1 MIDI with one track per active part, resolution 1 ms.

    Accepts a binary stream or an unused destination filename. Choir Aahs is
    the playback preset. MIDI percussion channel 10 is skipped.
    """
    import mido

    tracks = {}
    for label, pitch, on, off in events:
        if (not isinstance(label, str) or not label or not float(pitch).is_integer()
                or not 0 <= pitch <= 127 or not (0 <= on < off and math.isfinite(off))):
            raise ValueError("Invalid note tuple")
        start = round(on * 1000)
        stop = max(start + 1, round(off * 1000))
        part = tracks.setdefault(label, [])
        part.append((start, 1, int(pitch)))
        part.append((stop, 0, int(pitch)))
    channels = [i for i in range(16) if i != 9]
    if len(tracks) > len(channels):
        raise ValueError("More than 15 active melodic parts")
    midi = mido.MidiFile(type=1, ticks_per_beat=500)
    order = {k: i for i, k in enumerate(LABELS)}
    names = sorted(tracks, key=lambda k: (order.get(k, len(order)), k))
    for index, label in enumerate(names or [None]):
        track = mido.MidiTrack()
        midi.tracks.append(track)
        if index == 0:
            track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        if label is None:
            break  # Empty input still yields a valid MIDI with a tempo track.
        track.name = label
        channel = channels[index]
        track.append(mido.Message("program_change", channel=channel, program=52, time=0))
        previous = 0
        # Same-pitch rearticulations must release before the next attack.
        for tick, active, pitch in sorted(tracks[label]):
            track.append(mido.Message("note_on" if active else "note_off", note=pitch,
                                      velocity=80 if active else 0, channel=channel,
                                      time=tick - previous))
            previous = tick
    if hasattr(path, "write"):
        midi.save(file=path)
    else:
        with Path(path).open("xb") as f:
            midi.save(file=f)
