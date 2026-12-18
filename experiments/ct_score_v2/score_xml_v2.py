"""CT-Score v2. Write a single shared SATB grid as MusicXML 4.0.

Predictions use quarter notes for all coordinates and quarters per minute
for bpm. The printed beat depends on the meter. The MusicXML sound element
always uses quarters per minute. A shortened opening measure is a pickup.
No reference score, model, or audio input is used by this module.
"""
from __future__ import annotations

from bisect import bisect_right
from functools import partial
import heapq
import math
import re
import xml.etree.ElementTree as ET

METERS = ("2/2", "3/2", "4/2", "2/4", "3/4", "4/4")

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


def _span(measure, voice, start, stop, pitch=None, tied_in=False, tied_out=False,
          altered=(), *, beat_ticks, pickup_offset):
    """Place aligned lengths in ticks, splitting rests and tying note fragments."""
    t = start
    while t < stop:
        # Align fractional starts to the next quarter, then to the notated
        # beat. Count the pickup backwards from the first complete bar.
        pos = t + pickup_offset
        unit = DIV if pos % DIV else beat_ticks
        phase = pos % unit
        end = min(stop, t + unit - phase) if phase else stop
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


def _write_part(root, staff, data, edges, beats, denominator, bpm):
    beat_ticks = DIV * 4 // denominator
    measure_ticks = beats * beat_ticks
    part = ET.SubElement(root, "part", id=staff)
    content = [{} for _ in edges[:-1]]
    for a, b, p, voice in _lanes(data):
        index = bisect_right(edges, a) - 1
        while index < len(content) and edges[index] < b:
            left, right = edges[index:index+2]
            content[index].setdefault(voice, []).append(
                (max(a, left) - left, min(b, right) - left, p, a < left, b > right))
            index += 1
    pickup = edges[1] < measure_ticks
    for i, voices in enumerate(content):
        width = edges[i+1] - edges[i]
        span = partial(_span, beat_ticks=beat_ticks, pickup_offset=measure_ticks - width)
        measure = ET.SubElement(part, "measure", number=str(i + (0 if pickup else 1)))
        if i == 0:
            if pickup:
                measure.set("implicit", "yes")
            attr = ET.SubElement(measure, "attributes")
            _element(attr, "divisions", DIV)
            _element(ET.SubElement(attr, "key"), "fifths", 0)
            time = ET.SubElement(attr, "time")
            _element(time, "beats", beats)
            _element(time, "beat-type", denominator)
            clef = ET.SubElement(attr, "clef")
            treble = staff in ("P1", "P2")
            _element(clef, "sign", "G" if treble else "F")
            _element(clef, "line", 2 if treble else 4)
            if staff == "P1":
                direction = ET.SubElement(measure, "direction", placement="above")
                metro = ET.SubElement(ET.SubElement(direction, "direction-type"), "metronome")
                _element(metro, "beat-unit", "half" if denominator == 2 else "quarter")
                displayed = f"{bpm * (denominator / 4):.6f}".rstrip("0").rstrip(".")
                _element(metro, "per-minute", displayed)
                ET.SubElement(direction, "sound", tempo=f"{bpm:.6f}")
        if not voices:
            if pickup and i == 0:
                span(measure, 1, 0, width)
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
                span(measure, voice, cursor, a)
                span(measure, voice, a, b, pitch, previous, following, altered)
                cursor = b
            span(measure, voice, cursor, width)


def to_xml(pred_dict):
    """Serialize a decoded prediction as a four-part MusicXML 4.0 document."""
    meter = pred_dict["meter"]
    if meter not in METERS:
        raise ValueError("Unsupported meter")
    beats, denominator = map(int, meter.split("/"))
    measure_ticks = beats * 4 * DIV // denominator
    bpm = float(pred_dict["bpm"])
    edges = list(map(_ticks, pred_dict["bars"]))
    if not (math.isfinite(bpm) and bpm > 0 and edges and edges[0] == 0):
        raise ValueError("Invalid tempo or bar starts")
    edges.append(edges[-1] + measure_ticks)
    if not (0 < edges[1] <= measure_ticks and
            all(b - a == measure_ticks for a, b in zip(edges[1:], edges[2:]))):
        raise ValueError("Invalid bar widths")
    data = {f: [] for f in PARTS}
    for f, p, onset, duration in pred_dict["notes"]:
        a, size = _ticks(onset), _ticks(duration)
        p = float(p)
        if not (p.is_integer() and 12 <= p <= 127 and size and a + size <= edges[-1]):
            raise ValueError("Invalid score event")
        data[_family(f)].append((a, a + size, int(p)))
    root = ET.Element("score-partwise", version="4.0")
    part_list = ET.SubElement(root, "part-list")
    for i, (f, name) in enumerate(PARTS.items(), 1):
        part = ET.SubElement(part_list, "score-part", id=f"P{i}")
        _element(part, "part-name", name)
        _element(part, "part-abbreviation", f)
    for i, f in enumerate(PARTS, 1):
        _write_part(root, f"P{i}", data[f], edges, beats, denominator, bpm)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)
