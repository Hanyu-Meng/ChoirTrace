"""Training-only QA for a rendered, nominally monophonic vocal stem.

Positive shift means add seconds to both MIDI boundaries. A pass is evidence
of approximate pitch/energy correspondence, not of 50 ms boundary accuracy.
Do not run this against external recordings or adapt held-out references.
"""

import numpy as np
from scipy.fft import irfft, rfft, next_fast_len

STEP = 0.02
RADIUS = 2.0
WINDOW = 0.080
MAX_FRAMES = 800


def _observe(audio, sr, times):
    """Independent coarse F0 by normalized autocorrelation, 48 frames at a time."""
    half = round(sr * WINDOW / 2)
    n_fft = next_fast_len(4 * half)
    lo, hi = max(2, sr // 1150), int(sr / 55)
    lags = np.arange(lo - 1, hi + 2)
    centers = np.rint(sr * times).astype(int)
    rms, midi, confidence = np.empty((3, times.size))
    for start in range(0, len(times), 48):
        sl = slice(start, start + 48)
        chunks = centers[sl, None] + np.arange(-half, half)
        x = audio[chunks].astype(np.float32, copy=False)
        if not np.all(np.isfinite(x)):
            return None
        x -= x.mean(1, keepdims=True)
        spec = rfft(x, n=n_fft, axis=1)
        corr = irfft(np.abs(spec) ** 2, n=n_fft, axis=1)[:, lags]
        sq = np.cumsum(x * x, axis=1, dtype=np.float64)
        total = sq[:, -1:]
        rms[sl] = np.sqrt(total[:, 0] / x.shape[1])
        den = sq[:, -lags - 1] + total - sq[:, lags - 1]
        score = 2 * corr / np.maximum(den, 1e-10)
        # Earliest strong peak reduces period doubling. Keep poor frames unvoiced.
        middle = score[:, 1:-1]
        peaks = (middle >= score[:, :-2]) & (middle > score[:, 2:])
        height = np.where(peaks, middle, 0.0)
        first = np.argmax(height >= 0.90 * height.max(1, keepdims=True), axis=1)
        confidence[sl] = height[np.arange(len(first)), first]
        midi[sl] = 69 + 12 * np.log2((sr / (first + lo)) / 440)
    return rms, midi, confidence


def assess(audio, sr, notes):
    """Return JSON-ready diagnostics. Never apply an uncertain candidate shift."""
    out = dict(ok=False, shift_sec=0.0, candidate_shift_sec=None, grid_sec=STEP,
               method="stem_pitch_energy_v1")
    def reject(reason):
        return dict(out, reason=reason)

    x = np.asarray(audio)
    if x.ndim != 1 or sr < 8000 or len(x) < sr * 0.6:
        return reject("invalid_or_short_audio")
    score = np.asarray(notes, dtype=float)
    if score.ndim != 2 or score.shape[1] != 3 or not np.all(np.isfinite(score)):
        return reject("invalid_notes")
    pitch, onset, offset = score[np.argsort(score[:, 1])].T
    if np.any(offset <= onset) or np.any(onset < 0) or np.any((pitch < 0) | (pitch > 127)):
        return reject("invalid_notes")
    if len(pitch) < 4 or np.count_nonzero(np.diff(pitch)) < 3:
        return reject("uninformative_notes")
    if np.any(onset[1:] < offset[:-1] - .030):
        return reject("overlapping_notes")
    duration = len(x) / sr
    if offset[-1] > duration + RADIUS + .15:
        return reject("score_too_long")
    left = max(WINDOW/2, onset[0] - RADIUS)
    right = min(duration - WINDOW/2, offset[-1] + RADIUS)
    if right - left < .5:
        return reject("insufficient_span")
    # Spread samples over the score, with additional anchors near pitch changes.
    uniform = np.linspace(left, right, min(MAX_FRAMES - 192, 1 + int((right-left)/STEP)))
    changes = onset[1:][np.diff(pitch) != 0]
    anchors = changes[np.linspace(0, len(changes)-1, min(64, len(changes)), dtype=int)]
    around = (anchors[:, None] + np.array([-.09, .03, .14])).ravel()
    times = np.unique(np.round(np.concatenate([uniform, around]), 4))
    times = times[(times >= left) & (times <= right)]
    observations = _observe(x, sr, times)
    if observations is None:
        return reject("invalid_audio")
    rms, f0, strength = observations
    reference = float(np.percentile(rms, 95))
    out.update(windows=int(len(times)), notes=int(len(onset)))
    if reference < 1e-5:
        return reject("silence")
    sound = rms >= reference * 0.035
    voiced = sound & (strength >= .55)
    if np.sum(voiced) < 16:
        return reject("insufficient_voicing")

    shifts = np.arange(-round(RADIUS/STEP), round(RADIUS/STEP)+1) * STEP
    query = times[None, :] - shifts[:, None]
    idx = np.searchsorted(onset, query, side="right") - 1
    active = (idx >= 0) & (query < offset[idx])
    error = np.abs(pitch[idx] - f0)
    agreement = np.exp(-0.5 * (error / .80) ** 2)
    similarity = .85 * agreement * voiced + .15 * sound

    def curve(where):
        # Dice-like normalization penalizes spurious voicing during rests.
        return (2 * (similarity[:, where] * active[:, where]).sum(1)
                / np.maximum(active[:, where].sum(1) + sound[where].sum(), 1))

    scores = curve(np.ones(len(times), dtype=bool))
    best = int(scores.argmax())
    candidate = float(shifts[best])
    contrast = scores[best] - scores[np.abs(shifts-candidate) >= .22].max()
    note_mask = active[best]
    count = int(note_mask.sum())
    recall = np.sum(note_mask & sound) / max(count, 1)
    precision = np.sum(note_mask & sound) / int(sound.sum())
    pitch_hit = np.sum(note_mask & voiced & (error[best] <= 1.0)) / max(count, 1)
    out.update(candidate_shift_sec=round(candidate, 3), score=round(float(scores[best]), 4),
               margin=round(float(contrast), 4), energy_recall=round(float(recall), 4),
               energy_precision=round(float(precision), 4), pitch_hit=round(float(pitch_hit), 4))
    if count < 20 or abs(candidate) >= RADIUS - STEP:
        return reject("insufficient_support_or_search_limit")
    if min(recall, precision) < .65 or pitch_hit < .58 or scores[best] < .55:
        return reject("poor_pitch_or_energy_agreement")
    if contrast < .025:
        return reject("ambiguous_shift")
    span = offset[-1] - onset[0]
    thirds = np.clip(np.floor(3*(times-onset[0]-candidate) / span), 0, 2)
    local = []
    for segment in range(3):
        mask = thirds == segment
        if np.count_nonzero(mask & note_mask) < 12:
            continue
        region = curve(mask)
        # Only regard a local disagreement as evidence if it is well supported.
        if region.max() - region[np.abs(shifts-shifts[region.argmax()]) >= .25].max() >= .02:
            local.append(round(float(shifts[region.argmax()]), 3))
    out["supported_local_shifts_sec"] = local
    if len(local) >= 2 and max(local) - min(local) > .20:
        return reject("inconsistent_local_shifts")
    return dict(out, ok=True, shift_sec=round(candidate, 3), reason="coarse_agreement")

