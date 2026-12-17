"""MuScriptor-small log Mel features, up to the input of output_proj.

Reference implementation and settings in muscriptor/modules/{conditioners,
mel_spectrogram}.py and muscriptor/transcription_model.py at
https://github.com/muscriptor/muscriptor/tree/2d8f3289cd65b743fb2aee9ce78131214a744ca4

Keep all 501 frames. The caller applies the learned linear projection in
float32 and zeros frame 500 *after* projection to mask its bias as well.
"""
from contextlib import nullcontext
from functools import lru_cache

import torch


SR = 16_000
SAMPLES = 5 * SR
N_FFT = 2048
HOP = 160
N_MELS = 512
FRAMES = 1 + SAMPLES // HOP


@lru_cache(maxsize=4)
def _constants(device):
    # Use CPU float32 for the HTK edge frequencies, even during GPU training.
    cpu = dict(device="cpu", dtype=torch.float32)
    nyquist = SR / 2
    upper = 2595 * torch.log10(1 + torch.tensor(nyquist, **cpu) / 700)
    ticks = torch.linspace(0, upper.item(), N_MELS + 2, **cpu)
    hz = 700 * (10 ** (ticks / 2595) - 1)
    bins = torch.linspace(0, nyquist, N_FFT // 2 + 1, **cpu)[:, None]
    widths = hz.diff()
    rise = (bins - hz[:-2]) / widths[:-1]
    fall = (hz[2:] - bins) / widths[1:]
    bank = torch.minimum(rise, fall).clamp_min_(0)
    window = torch.hann_window(N_FFT, periodic=True, **cpu)
    return window.to(device), bank.to(device)


@torch.no_grad()
def mel(wav: torch.Tensor, *, constants=None) -> torch.Tensor:
    """Map [B, 80000] mono 16 kHz waveforms to [B, 501, 512] float32 features."""
    if wav.ndim != 2 or wav.shape[0] == 0 or wav.shape[1] != SAMPLES:
        raise ValueError("Expected a nonempty batch of 80000-sample mono clips")
    if not wav.is_floating_point():
        raise TypeError("Expected floating-point audio")
    kind = wav.device.type
    context = torch.autocast(kind, enabled=False) if kind in ("cuda", "cpu") else nullcontext()
    with context:
        window, bank = _constants(wav.device) if constants is None else constants
        if window.shape != (N_FFT,) or bank.shape != (N_FFT // 2 + 1, N_MELS):
            raise ValueError("Unexpected analysis window or Mel filter bank")
        stft = torch.stft(wav.float(), n_fft=N_FFT, hop_length=HOP,
                          win_length=N_FFT, window=window, center=True,
                          pad_mode="reflect", normalized=False, onesided=True,
                          return_complex=True)
        magnitude = stft.abs().transpose(1, 2)
        return (magnitude @ bank).add_(1e-6).log_()
