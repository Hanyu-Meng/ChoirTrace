"""CT-Score v1. Frozen performance-note baseline, no reference or audio access.

Estimate a single quarter pulse from weighted predicted onsets. Infer a 3/4
or 4/4 bar period from the recurring accent pattern. Snap note boundaries to
sixteenths, keeping simultaneous pitches and separate voices in each part.
Assume the first predicted attack opens the score, a neutral key signature,
concert pitch, and no meter/tempo changes, repeats, tuplets or text.
"""
from __future__ import annotations

import heapq
import math
import re
import xml.etree.ElementTree as ET

import numpy as np

DIV = 4                           # subdivisions per quarter
PARTS = dict(S="Soprano", A="Alto", T="Tenor", B="Bass")
PITCH = (("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
         ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0))
TYPES = {16: "whole", 12: "half", 8: "half", 6: "quarter",
         4: "quarter", 3: "eighth", 2: "eighth", 1: "16th"}


def _family(family):
    s = str(family).strip().upper()
    if not re.fullmatch(r"(S(?:OPRANO)?|A(?:LTO)?|T(?:ENOR)?|B(?:ASS)?)[0-9]*", s):
        raise ValueError("Expected an SATB label")
    return s[0]


def _tempo(on, weight):
    """Pulse via an oversampled onset periodogram. Times relative to first attack."""
    if len(on) < 4 or on[-1] < 2:
        return 96.0, 0.0
    # 100 Hz impulse train, minimum 16x zero padding. Fractional sample
    # placement avoids a systematic 10 ms onset phase error.
    x = on * 100
    pos = x.astype(np.int64)
    frac = x - pos
    train = (np.bincount(pos, weights=weight * (1 - frac), minlength=pos[-1] + 2)
             + np.bincount(pos + 1, weights=weight * frac))
    size = 1 << max(15, (16 * len(train) - 1).bit_length())
    spectrum = np.abs(np.fft.rfft(train, size)) / weight.sum()
    resolution = 6000 / size
    k = np.arange(math.ceil(48 / resolution), int(180 / resolution) + 1)
    strength = .60 * spectrum[k] + .27 * spectrum[2*k] + .13 * spectrum[4*k]
    prior = .08 * np.log2((k * resolution) / 96.0) ** 2
    objective = strength - prior
    i = int(np.argmax(objective))
    # Fractional-bin peak, keeping the frequency in the original search band.
    shift = 0.0
    if 0 < i < len(k) - 1:
        a, b, c = objective[i-1:i+2]
        if 2*b > a + c:
            shift = .5 * (c - a) / (2*b - a - c)
    return float((k[i] + shift) * resolution), float(strength[i])


def _bar_grid(ticks, weights):
    """Compare recurrent downbeat accents with a mild 4/4, opening-beat prior."""
    nbeats = int(ticks[-1]) // DIV + 1
    if nbeats < 9:
        return 4, 0
    accents = np.bincount(ticks // DIV, weights=weights * (ticks % DIV == 0))
    if accents.sum() == 0:
        return 4, 0
    choices = []
    for length in (4, 3):
        if nbeats < length * 3:
            continue
        for phase in range(length):
            aligned = accents[phase::length]
            down = aligned.mean()
            others = (accents.sum() - aligned.sum()) / (nbeats - len(aligned))
            contrast = (down - others) / max(1e-9, down + others)
            score = contrast + .08 * (length == 4) + .10 * (phase == 0)
            choices.append((score, length, -phase))
    score, length, phase = max(choices)
    return (length, -phase) if score > .24 else (4, 0)


def decode(notes):
    """Input (SATB, MIDI pitch, start seconds, end seconds). Output quarter units.

    A single 16th is the minimum predicted duration. Output notes are continuous
    across tie boundaries. Voice number suffixes collapse to their SATB family.
    Out-of-range MIDI pitches below C0 cannot be written at concert pitch and
    are dropped with a diagnostic. Other invalid or non-finite input is an error.
    """
    events, low = [], 0
    for family, pitch, start, end in notes:
        f = _family(family)
        p, a, b = float(pitch), float(start), float(end)
        if not (p.is_integer() and 0 <= p <= 127 and math.isfinite(b) and 0 <= a < b):
            raise ValueError("Invalid predicted pitch or time")
        if p < 12:
            low += 1
            continue
        events.append((a, b, f, int(p)))
    events.sort()
    if not events:
        return dict(notes=[], meter="4/4", bars=[0.0], bpm=96.0, pulse_strength=0.0,
                    first_onset_seconds=None, pickup_quarters=0, low_pitch_dropped=low)
    origin = events[0][0]
    on = np.array([a - origin for a, _, _, _ in events])
    off = np.array([b - origin for _, b, _, _ in events])
    weight = np.array([1.2 if f == "B" else 1. for _, _, f, _ in events])
    weight *= .5 + .5 * np.minimum(1., (off - on) / .5)
    bpm, strength = _tempo(on, weight)
    rate = DIV * bpm / 60
    # Estimate a single fractional tick correction from all predicted attacks.
    z = np.average(np.exp(2j * math.pi * on * rate), weights=weight)
    phase = float(np.angle(z) / (2 * math.pi)) if abs(z) > .2 else 0.0
    start = np.maximum(0, np.floor(on * rate - phase + .5)).astype(np.int64)
    start[on == 0] = 0
    stop = np.maximum(start + 1, np.floor(off * rate - phase + .5).astype(np.int64))
    length, pickup = _bar_grid(start, weight)
    bars = [0.] + [i / DIV for i in range((pickup or length) * DIV, int(stop.max()), length * DIV)]
    quantized = [(f, p, int(a) / DIV, int(b - a) / DIV)
                 for (_, _, f, p), a, b in zip(events, start, stop)]
    quantized.sort(key=lambda e: (e[2], e[0], e[1], e[3]))
    return dict(notes=quantized, meter=f"{length}/4", bars=bars, bpm=bpm,
                first_onset_seconds=origin, pulse_strength=strength,
                pickup_quarters=pickup, low_pitch_dropped=low)


def _ticks(value):
    raw = float(value) * DIV
    if not (math.isfinite(raw) and raw >= 0 and raw.is_integer()):
        raise ValueError("Expected a nonnegative sixteenth grid value")
    return int(raw)


def _lanes(events):
    """Stable interval coloring per family preserves overlaps without truncation."""
    active, vacant = [], []
    next_id = 1
    for a, b, pitch in sorted(events):
        while active and active[0][0] <= a:
            heapq.heappush(vacant, heapq.heappop(active)[1])
        if not vacant:
            heapq.heappush(vacant, next_id)
            next_id += 1
        voice = heapq.heappop(vacant)
        heapq.heappush(active, (b, voice))
        yield a, b, pitch, voice


def _element(parent, tag, value):
    ET.SubElement(parent, tag).text = str(value)


def _span(measure, voice, start, stop, pitch=None, tied_in=False, tied_out=False, altered=()):
    """Place aligned lengths in ticks, splitting rests and tying note fragments."""
    t = start
    while t < stop:
        # Avoid crossing beats with off-beat fragments in simple meter.
        end = min(stop, t + DIV - t % DIV) if t % DIV else stop
        size = next(k for k in TYPES if k <= end - t)
        note = ET.SubElement(measure, "note")
        ties = []
        if pitch is None:
            ET.SubElement(note, "rest")
        else:
            step, alter = PITCH[pitch % 12]
            pitched = ET.SubElement(note, "pitch")
            _element(pitched, "step", step)
            if alter:
                _element(pitched, "alter", alter)
            _element(pitched, "octave", pitch // 12 - 1)
            if tied_in or t != start:
                ties.append("stop")
            if tied_out or t + size < stop:
                ties.append("start")
        _element(note, "duration", size)
        for kind in ties:
            ET.SubElement(note, "tie", type=kind)
        _element(note, "voice", voice)
        _element(note, "type", TYPES[size])
        if size in (3, 6, 12):
            ET.SubElement(note, "dot")
        if pitch is not None and "stop" not in ties:
            # Include naturals on affected staff positions across all voices,
            # even if the other voice occurs later in MusicXML serialization.
            if alter or (step, pitch // 12) in altered:
                _element(note, "accidental", {1: "sharp", 0: "natural", -1: "flat"}[alter])
        if ties:
            marks = ET.SubElement(note, "notations")
            for kind in ties:
                ET.SubElement(marks, "tied", type=kind)
        t += size


def _write_part(root, staff, data, edges, length, bpm):
    part = ET.SubElement(root, "part", id=staff)
    content = [{} for _ in edges[:-1]]
    for a, b, p, voice in _lanes(data):
        index = max(0, 1 + (a - edges[1]) // (length * DIV))
        while index < len(content) and edges[index] < b:
            left, right = edges[index:index+2]
            content[index].setdefault(voice, []).append(
                (max(a, left) - left, min(b, right) - left, p, a < left, b > right))
            index += 1
    pickup = edges[1] < length * DIV
    for i, voices in enumerate(content):
        width = edges[i+1] - edges[i]
        measure = ET.SubElement(part, "measure", number=str(i + (0 if pickup else 1)))
        if i == 0:
            if pickup:
                measure.set("implicit", "yes")
            attr = ET.SubElement(measure, "attributes")
            _element(attr, "divisions", DIV)
            _element(ET.SubElement(attr, "key"), "fifths", 0)
            time = ET.SubElement(attr, "time")
            _element(time, "beats", length)
            _element(time, "beat-type", 4)
            clef = ET.SubElement(attr, "clef")
            treble = staff in ("P1", "P2")
            _element(clef, "sign", "G" if treble else "F")
            _element(clef, "line", 2 if treble else 4)
            if staff == "P1":
                direction = ET.SubElement(measure, "direction", placement="above")
                metro = ET.SubElement(ET.SubElement(direction, "direction-type"), "metronome")
                _element(metro, "beat-unit", "quarter")
                _element(metro, "per-minute", f"{bpm:.2f}")
                ET.SubElement(direction, "sound", tempo=f"{bpm:.6f}")
        if not voices:
            if pickup and i == 0:
                _span(measure, 1, 0, width)
            else:
                rest = ET.SubElement(measure, "note")
                ET.SubElement(rest, "rest", measure="yes")
                _element(rest, "duration", width)
                _element(rest, "voice", 1)
            continue
        altered = {(PITCH[p % 12][0], p // 12) for spans in voices.values()
                   for _, _, p, _, _ in spans if PITCH[p % 12][1]}
        for j, (voice, spans) in enumerate(sorted(voices.items())):
            if j:
                _element(ET.SubElement(measure, "backup"), "duration", width)
            cursor = 0
            for a, b, pitch, previous, following in spans:
                _span(measure, voice, cursor, a)
                _span(measure, voice, a, b, pitch, previous, following, altered)
                cursor = b
            _span(measure, voice, cursor, width)


def to_xml(pred_dict):
    """Serialize a decoded prediction as a four-part MusicXML 4.0 document."""
    length = {"3/4": 3, "4/4": 4}[pred_dict["meter"]]
    bpm = float(pred_dict["bpm"])
    edges = list(map(_ticks, pred_dict["bars"]))
    if not (math.isfinite(bpm) and bpm > 0 and edges and edges[0] == 0):
        raise ValueError("Invalid tempo or bar starts")
    edges.append(edges[-1] + length * DIV)
    if not (0 < edges[1] <= length * DIV and
            all(b - a == length * DIV for a, b in zip(edges[1:], edges[2:]))):
        raise ValueError("Invalid bar widths")
    data = {f: [] for f in PARTS}
    for f, p, onset, duration in pred_dict["notes"]:
        a, size = _ticks(onset), _ticks(duration)
        if not (float(p).is_integer() and 12 <= p <= 127 and size and a + size <= edges[-1]):
            raise ValueError("Invalid score event")
        data[_family(f)].append((a, a + size, int(p)))
    root = ET.Element("score-partwise", version="4.0")
    part_list = ET.SubElement(root, "part-list")
    for i, (f, name) in enumerate(PARTS.items(), 1):
        part = ET.SubElement(part_list, "score-part", id=f"P{i}")
        _element(part, "part-name", name)
        _element(part, "part-abbreviation", f)
    for i, f in enumerate(PARTS, 1):
        _write_part(root, f"P{i}", data[f], edges, length, bpm)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)
