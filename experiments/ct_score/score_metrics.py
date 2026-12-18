"""CT-Score v1 diagnostics on *written* SATB notes, with ties merged upstream.

No performance seconds, global time alignment, key transposition, repeat
expansion or permutation of voices. The reference and the estimate each use
their own bar starts, including any pickup as bar index 0. Both are projected
to a 10,080 tick/quarter grid. This represents binary subdivisions through
1/32 of a quarter and tuplets with denominators 3, 5, 7 or 9 exactly. Other
fractions are rounded independently to the nearest tick, halves up.

Onset matches require family, sounding MIDI pitch, zero-based bar index and
within-bar position. Strict matches add total duration in quarters. Equality
is tested on the grid with no additional tolerance. The metrics do not assess
engraving, accidentals, key, clefs, lyrics, explicit rests, tie segmentation,
changes of meter, repeats or part subdivisions. They are not MV2H or WER.

compare(ref, pred) accepts mappings with notes (family, pitch, onset, duration),
bars (quarter positions of bar starts, no terminal sentinel) and initial meter
(a string, empty if unknown). For an unparseable prediction, record the failure
upstream and pass {"notes": [], "meter": "", "bars": []} so it is scored as
empty. aggregate(rows) pools each family across recordings before averaging
over families present in the reference or predictions. Do not pool notes
across recordings before matching.
"""

from bisect import bisect_right
from collections import Counter
import math
from numbers import Real


FAMILIES = "SATB"
TICKS_PER_QUARTER = 10080
PROTOCOL = "ct-score-v1"


def _ticks(value):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value < 0):
        raise ValueError("Expected a finite, non-negative quarter position or duration")
    return math.floor(value * TICKS_PER_QUARTER + 0.5)


def _project(score):
    bars = [_ticks(x) for x in score["bars"]]
    if bars and (bars[0] != 0 or any(a >= b for a, b in zip(bars, bars[1:]))):
        raise ValueError("Bar starts must increase from zero on the score grid")
    meter = score["meter"]
    if not isinstance(meter, str):
        raise ValueError("Expected a meter string, empty if unknown")
    voices = {v: [] for v in FAMILIES}
    for v, pitch, onset, duration in score["notes"]:
        if v not in voices:
            raise ValueError("Expected a fixed S, A, T or B family")
        if (isinstance(pitch, bool) or not isinstance(pitch, Real)
                or not 0 <= pitch <= 127 or int(pitch) != pitch):
            raise ValueError("Expected an integer MIDI pitch")
        t, length = _ticks(onset), _ticks(duration)
        if not bars or length <= 0:
            raise ValueError("Each note must have a bar and a positive length on the grid")
        bar = bisect_right(bars, t) - 1
        voices[v].append((bar, t - bars[bar], int(pitch), length))
    return voices, len(bars), meter.strip()


def _edit_distance(a, b):
    """Unit-cost Levenshtein distance on one pair of monophonic pitch streams."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def _counts(reference, estimated, tp):
    return dict(reference=reference, estimated=estimated, tp=tp,
                fp=estimated-tp, fn=reference-tp,
                precision=tp / max(1, estimated), recall=tp / max(1, reference),
                f1=2 * tp / max(1, reference+estimated))


def _report(reference, estimated, strict, onset, edits):
    return dict(strict=_counts(reference, estimated, strict),
                onset=_counts(reference, estimated, onset),
                pitch_edits=edits, pitch_error_rate=edits / reference if reference else None)


def _sum(rows):
    rows = list(rows)
    return _report(sum(r["strict"]["reference"] for r in rows),
                   sum(r["strict"]["estimated"] for r in rows),
                   sum(r["strict"]["tp"] for r in rows),
                   sum(r["onset"]["tp"] for r in rows),
                   sum(r["pitch_edits"] for r in rows))


def _summary(per_family, recordings, empty, known, correct, bar_error):
    micro = _sum(per_family.values())
    active = [v for v in FAMILIES if per_family[v]["strict"]["reference"]
              or per_family[v]["strict"]["estimated"]]

    def macro(kind):
        return sum(per_family[v][kind]["f1"] for v in active) / max(1, len(active))

    return dict(protocol=PROTOCOL, ticks_per_quarter=TICKS_PER_QUARTER,
                recordings=recordings, empty_predictions=empty, families=active,
                micro=micro, per_family=per_family,
                macro_strict_f1=macro("strict"), macro_onset_f1=macro("onset"),
                pitch_error_rate=micro["pitch_error_rate"],
                meter_known=known, meter_correct=correct,
                meter_accuracy=correct / known if known else None,
                bar_count_absolute_error=bar_error, bar_count_mae=bar_error / recordings)


def compare(ref, pred):
    """Score a single recording. Duplicate notes are matched one-to-one.

    Pitch edits ignore meter, tempo and all onset/duration values except for
    ordering notes by onset, with ascending pitches at a common onset. The
    error rate divides total edits by total reference notes. It can exceed
    one and is undefined (None) when there are no reference pitches.
    """
    ref_notes, ref_bars, ref_meter = _project(ref)
    pred_notes, pred_bars, pred_meter = _project(pred)
    results = {}
    for v in FAMILIES:
        r, p = sorted(ref_notes[v]), sorted(pred_notes[v])
        strict = sum((Counter(r) & Counter(p)).values())
        a = Counter(x[:3] for x in r)
        b = Counter(x[:3] for x in p)
        onset = sum((a & b).values())
        edits = _edit_distance([x[2] for x in r], [x[2] for x in p])
        results[v] = _report(len(r), len(p), strict, onset, edits)
    known = int(bool(ref_meter))
    return _summary(results, 1, int(not any(pred_notes.values())), known,
                    known * int(ref_meter == pred_meter), abs(ref_bars - pred_bars))


def aggregate(rows):
    """Pool compare() outputs, including empty predictions, with no cross-song matches."""
    rows = list(rows)
    if not rows:
        raise ValueError("Expected at least one scored recording")
    if any(r["protocol"] != PROTOCOL or r["ticks_per_quarter"] != TICKS_PER_QUARTER
           for r in rows):
        raise ValueError("Mismatched score protocol")
    results = {v: _sum(r["per_family"][v] for r in rows) for v in FAMILIES}
    return _summary(results, *(sum(r[key] for r in rows) for key in
                              ("recordings", "empty_predictions", "meter_known",
                               "meter_correct", "bar_count_absolute_error")))
