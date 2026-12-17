"""MuScriptor-small compatible token IDs for the twelve PawChorale parts.

Independent subset of the documented 100 Hz event stream. References:
https://github.com/muscriptor/muscriptor/blob/main/muscriptor/tokenizer/notes.py
https://github.com/muscriptor/muscriptor/blob/main/muscriptor/tokenizer/mt3.py
https://github.com/muscriptor/muscriptor/blob/main/muscriptor/events.py
https://github.com/muscriptor/muscriptor/blob/main/muscriptor/models/lm.py

Adaptations: twelve non-representative program IDs have local part semantics.
No drums, generic-instrument grouping, beat correction or MIDI export. The
released reader defines a stream format, not a unique teacher-forcing target.
We use ordered ties, absolute in-window shifts, and omit unchanged state.
At EOF we clip open notes to waveform end instead of the upstream minimum
duration fallback. Do not use reference ties or part lists for generation.
"""
from collections import Counter
import math
from operator import index

FPS, WINDOW, MAX_LEN = 100, 5, 2000
PAD, EOS, UNK = 0, 1, 2
SHIFT, PITCH, OFF, ON, TIE, PROGRAM, DRUM = 3, 1004, 1132, 1133, 1134, 1135, 1265
CARD = BOS = 1393  # Input embedding has CARD+1 rows. Output has CARD rows.
VOICE_TOKEN = PROGRAM + 52
LABELS = ("S1", "S2", "S3", "A1", "A2", "T1", "T2", "T3", "T4", "T5", "B1", "B2")
PART_PROGRAM = dict(zip(LABELS, (44, 45, 49, 51, 53, 54, 59, 62, 63, 73, 74, 75)))
PART_TOKEN = {label: PROGRAM + p for label, p in PART_PROGRAM.items()}
PART_TOKENS = tuple(PART_TOKEN.values())
_TOKEN_PART = {value: key for key, value in PART_TOKEN.items()}
# Static allowlist for decoding five-second clips, excluding pad, BOS and shift 0.
ALLOWED = (EOS, *range(SHIFT + 1, SHIFT + FPS * WINDOW),
           *range(PITCH, TIE + 1), *PART_TOKENS)


def _prefix(keys):
    ids = []
    previous = None
    for part, pitch in sorted(keys):
        if previous != part:
            ids.append(part)
            previous = part
        ids.append(PITCH + pitch)
    return ids + [TIE]


def encode_clip(notes, start=0., duration=5.):
    """Encode absolute (label, MIDI, onset_s, release_s) notes, excluding BOS.

    Quantize the whole timeline before slicing. Attacks and releases on the
    right boundary belong to the next clip. A release at its first tick thus
    has a preceding tie. This matches carry-over from a previous prediction.
    """
    if not (math.isfinite(start) and start >= 0 and 0 < duration <= WINDOW):
        raise ValueError("Expected a nonnegative start and a clip of at most 5 seconds")
    left, length = round(start * FPS), round(duration * FPS)
    if length == 0:
        raise ValueError("Clip shorter than one tick")
    right = left + length
    ties, changes = [], []
    ends = {}
    rows = []
    for label, pitch, a, b in notes:
        if not (0 <= a < b and math.isfinite(b) and label in PART_TOKEN
                and 0 <= pitch <= 127 and int(pitch) == pitch):
            raise ValueError(f"Invalid part, pitch or time: {(label, pitch, a, b)}")
        first = round(a * FPS)
        last = max(first + 1, round(b * FPS))
        if first < right and last >= left:
            rows.append((first, last, PART_TOKEN[label], int(pitch)))
    for first, last, part, pitch in sorted(rows):
        key = (part, pitch)
        if first < ends.get(key, -1):
            raise ValueError("Overlapping same-part unisons cannot share a program/pitch key")
        ends[key] = last
        if first < left:
            ties.append(key)
        else:
            changes.append((first - left, part, ON, pitch))
        if last < right:
            changes.append((last - left, part, OFF, pitch))

    ids = _prefix(ties)
    tick, current, state = 0, None, None
    # Sorting gives release before attack on rearticulation at the same tick.
    for t, part, velocity, pitch in sorted(changes):
        if t != tick:
            ids.append(SHIFT + t)
        if part != current:
            ids.append(part)
        if velocity != state:
            ids.append(velocity)
        ids.append(PITCH + pitch)
        tick, current, state = t, part, velocity
    ids.append(EOS)
    if len(ids) > MAX_LEN:
        raise ValueError(f"Clip needs {len(ids)} tokens, limit is {MAX_LEN}")
    return ids


class Decoder:
    """One state per recording. Pass complete windows including ties and EOS.

    By default count bad generated events in issues and retain usable notes.
    strict=True raises on malformed data, useful for verifying training labels.
    """

    def __init__(self, strict=False):
        self.strict = strict
        self.issues = Counter()
        self._open = {}
        self._notes = []
        self._tick = 0

    def prefix(self):
        """Prompt for the next clip, derived only from previously decoded notes."""
        return _prefix(self._open)

    def _problem(self, kind):
        if self.strict:
            raise ValueError(kind)
        self.issues[kind] += 1

    def _close(self, key, time):
        start = self._open.pop(key)
        if time > start:
            self._notes.append((_TOKEN_PART[key[0]], key[1], start / FPS, time / FPS))
        else:
            self._problem("nonpositive duration")

    def feed(self, tokens):
        """Consume one five-second window. Padding after the first EOS is ignored."""
        start = self._tick
        self._tick += FPS * WINDOW
        ties = set()
        prologue = True
        t, part, velocity = start, None, None
        for pos, value in enumerate(tokens):
            token = index(value)
            if pos >= MAX_LEN:
                self._problem("token limit")
                break
            if token == EOS:
                break
            if token in _TOKEN_PART:
                part = token
            elif PROGRAM <= token < DRUM:
                part = None
                self._problem("unknown part")
            elif prologue and token == TIE:
                for key in self._open.keys() - ties:
                    self._close(key, start)
                prologue = False
            elif prologue and PITCH <= token < OFF and part is not None:
                ties.add((part, token - PITCH))
            elif prologue:
                self._problem("invalid tie section")
                if SHIFT <= token < PITCH:
                    break
            elif SHIFT <= token < PITCH:
                tick = start + token - SHIFT
                if not t <= tick < self._tick:
                    self._problem("invalid shift")
                    break
                t = tick
            elif token in (ON, OFF):
                velocity = token
            elif PITCH <= token < OFF and part is not None and velocity is not None:
                key = (part, token - PITCH)
                if key in self._open:
                    self._close(key, t)
                elif velocity == OFF:
                    self._problem("unmatched release")
                if velocity == ON:
                    self._open[key] = t
            else:
                self._problem("invalid event")
        else:
            self._problem("missing EOS")
        if prologue:
            self._problem("missing TIE")
            for key in list(self._open):
                self._close(key, start)

    def finish(self, duration=None):
        """Close sustained notes at EOF, trimming the last padded clip."""
        end = self._tick / FPS if duration is None else float(duration)
        if not (0 <= end <= self._tick / FPS):
            raise ValueError("Duration outside decoded timeline")
        for key in list(self._open):
            self._close(key, self._tick)
        result = [(v, p, a, min(b, end)) for v, p, a, b in self._notes if a < end]
        return sorted(result, key=lambda item: (item[2], item[0], item[1], item[3]))


def decode_song(clips, duration=None, *, strict=False):
    """Decode consecutive five-second windows to absolute-time note tuples."""
    decoder = Decoder(strict=strict)
    for clip in clips:
        decoder.feed(clip)
    return decoder.finish(duration)
