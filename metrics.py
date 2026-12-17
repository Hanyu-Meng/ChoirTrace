"""CPU note decoding and SATB-family evaluation.

Note tuples are (part_label, MIDI_pitch, onset_s, offset_s). Match within each
recording and family, using integer pitches and the default timing criteria at
https://mir-eval.readthedocs.io/latest/api/transcription.html#mir_eval.transcription.match_notes
All reported F scores range from 0 to 1.
"""
import bisect
from collections import defaultdict
import math
import re

import numpy as np


FAMILIES = "SATB"


def _logit(q):
    if not 0 < q < 1:
        raise ValueError("Probability thresholds must be strictly inside (0,1)")
    return math.log(q / (1 - q))


def _peaks(x, threshold, radius):
    """Use the earliest sample on plateaus, then greedy NMS by descending height."""
    candidates = np.flatnonzero((x >= threshold) &
                                (x > np.r_[-np.inf, x[:-1]]) &
                                (x >= np.r_[x[1:], -np.inf]))
    if len(candidates) < 2 or radius == 0 or np.diff(candidates).min() > radius:
        return candidates
    blocked = np.zeros(len(x), dtype=bool)
    keep = []
    for t in candidates[np.argsort(-x[candidates], kind="stable")]:
        if not blocked[t]:
            keep.append(int(t))
            blocked[max(0, t - radius): t + radius + 1] = True
    return np.asarray(sorted(keep), dtype=np.int64)


def _runs(mask, gap):
    # End indices are exclusive. Treat very short sustain gaps as dropouts.
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    start, end = changes[::2], changes[1::2]
    if not start.size:
        return ()
    split = (start[1:] - end[:-1]) > gap
    return zip(start[np.r_[True, split]], end[np.r_[split, True]])


def decode(pred, labels, min_pitch=21, fps=100, *, onset_threshold=0.50,
           frame_threshold=0.50, release_threshold=0.30, offset_threshold=0.50,
           presence_threshold=None, nms=0.04, min_duration=0.05, max_gap=0.02,
           frame_fallback=True):
    """Decode [time, part, pitch] logits. Times and durations are in seconds.

    A confident onset may start a note in a weak sustain run. Without an onset,
    a new run requires the higher frame threshold and frame_fallback=True. An
    offset peak ends the note early; another onset rearticulates the same key.
    Make whole-recording predictions before decoding where possible. A chunk's
    absent part is not evidence of absence throughout a recording.
    """
    if fps <= 0 or min(nms, min_duration, max_gap) < 0:
        raise ValueError("Invalid fps or duration")
    onset, frame, offset = (np.asarray(pred[k], dtype=np.float32)
                            for k in ("onset", "frame", "offset"))
    if (onset.ndim != 3 or frame.shape != onset.shape or offset.shape != onset.shape
            or len(labels) != frame.shape[1] or len(set(labels)) != len(labels)):
        raise ValueError("Expected three [time, part, pitch] logits and unique part labels")
    if not all(np.isfinite(array).all() for array in (onset, frame, offset)):
        raise ValueError("Non-finite note logits")
    if release_threshold > frame_threshold:
        raise ValueError("release_threshold may not exceed frame_threshold")
    high, low = _logit(frame_threshold), _logit(release_threshold)
    attack = _logit(onset_threshold)
    end_level = _logit(offset_threshold)
    radius = int(round(nms * fps))
    gap = int(round(max_gap * fps))
    duration = max(1, int(math.ceil(min_duration * fps - 1e-9)))
    # A strong onset may precede the first sustain estimate by up to 20 ms.
    anticipation = int(round(0.02 * fps))
    eligible = (frame >= low).any(axis=0)
    if presence_threshold is not None:
        presence = np.asarray(pred["presence"], dtype=np.float32)
        if presence.shape != (len(labels),) or not np.isfinite(presence).all():
            raise ValueError("Expected one finite presence logit per part")
        eligible &= (presence >= _logit(presence_threshold))[:, None]

    events = []
    for v, p in zip(*np.nonzero(eligible)):
        sustain = frame[:, v, p]
        peaks = _peaks(onset[:, v, p], attack, radius)
        stops = _peaks(offset[:, v, p], end_level, radius)
        high_frames = np.flatnonzero(sustain >= high) if frame_fallback else ()
        prior_end = 0
        for a, b in _runs(sustain >= low, gap):
            l = bisect.bisect_left(peaks, max(prior_end, a - anticipation))
            r = bisect.bisect_left(peaks, b, l)
            starts = peaks[l:r].tolist()
            prior_end = b
            if frame_fallback:
                hi = bisect.bisect_left(high_frames, a)
                if hi < len(high_frames) and high_frames[hi] < b:
                    first = int(high_frames[hi])
                    if not starts or starts[0] - first > max(radius, duration):
                        starts.insert(0, first)
            for s, e in zip(starts, starts[1:] + [int(b)]):
                k = bisect.bisect_left(stops, s + duration)
                if k < len(stops):
                    e = min(e, int(stops[k]))
                if e - s >= duration:
                    events.append((str(labels[v]), int(p + min_pitch), s / fps, e / fps))
    return sorted(events, key=lambda row: (row[2], row[0], row[1], row[3]))


def _canonical(events, merge_same_attack=False):
    result = []
    for label, pitch, start, end in events:
        label = str(label).strip().upper()
        if not re.fullmatch(r"(?:S(?:OPRANO)?|A(?:LTO)?|T(?:ENOR)?|B(?:ASS)?)\d*", label):
            raise ValueError(f"Expected a named vocal part, got {label!r}")
        pitch, start, end = float(pitch), float(start), float(end)
        if not (pitch.is_integer() and 0 <= pitch <= 127 and
                math.isfinite(end) and 0 <= start < end):
            raise ValueError("Invalid note. Expected integer MIDI pitch and 0 <= onset < offset.")
        result.append((label[0], int(pitch), start, end))
    if merge_same_attack:
        merged = {}
        for family, pitch, on, off in result:
            key = (family, pitch, round(on * 100))
            first, last = merged.get(key, (on, off))
            merged[key] = min(first, on), max(last, off)
        result = [(f, p, a, b) for (f, p, _), (a, b) in merged.items()]
    return sorted(result, key=lambda row: (row[2], row[3], row[0], row[1]))


def _matches(ref, est, offsets, family=True):
    """Maximum cardinality via sparse augmenting paths, returning reference IDs.

    With discrete MIDI labels the 50-cent tolerance reduces to equal pitch.
    A sorted onset index keeps the candidate graph local, even for long works.
    """
    buckets = defaultdict(list)
    for j, (voice, pitch, on, _) in enumerate(est):
        buckets[(voice if family else None, pitch)].append((on, j))
    graph = []
    for voice, pitch, on, off in ref:
        bucket = buckets.get((voice if family else None, pitch), ())
        # Pad search by 0.1 ms to cover the rounding boundary in mir_eval.
        a = bisect.bisect_left(bucket, (on - .0501, -1))
        b = bisect.bisect_right(bucket, (on + .0501, len(est)))
        limit = max(.05, .2 * (off - on))
        graph.append([j for t, j in bucket[a:b] if round(abs(t - on) * 1e4) <= 500
                      and (not offsets or round(abs(est[j][3] - off) * 1e4) / 1e4 <= limit)])
    # For each new reference, search alternating matched/unmatched edges for
    # a free estimate. This avoids greedy under-counting on repeated notes.
    left, right = {}, {}
    for root, neighbors in enumerate(graph):
        if not neighbors:
            continue
        frontier, seen, previous = [root], {root}, {}
        for i in frontier:
            for j in graph[i]:
                if j in previous:
                    continue
                previous[j] = i
                if j not in right:
                    while j is not None:
                        node = previous[j]
                        left[node], right[j], j = j, node, left.get(node)
                    break
                if right[j] not in seen:
                    frontier.append(right[j])
                    seen.add(right[j])
            else:
                continue
            break
    return set(left)


def _ambiguous(ref):
    """Reference notes overlapping another family for at least 30 ms.

    'crossed' means a lower family is higher in pitch during overlap. This
    labels a register-order inversion, not an estimate of a crossing instant.
    """
    groups = {"unison": set(), "crossed": set()}
    active = []
    for i, (voice, pitch, on, off) in enumerate(ref):
        active = [j for j in active if ref[j][3] > on]
        for j in active:
            other, p, _, stop = ref[j]
            if other == voice or min(off, stop) - on < .03 - 1e-9:
                continue
            if pitch == p:
                groups["unison"].update((i, j))
            elif (FAMILIES.index(voice) - FAMILIES.index(other)) * (pitch - p) > 0:
                groups["crossed"].update((i, j))
        active.append(i)
    return groups


def _counts(truth, estimated, tp):
    return {"reference": truth, "estimated": estimated, "tp": tp,
            "fp": estimated - tp, "fn": truth - tp, "precision": tp / max(1, estimated),
            "recall": tp / max(1, truth), "f1": 2 * tp / max(1, truth + estimated)}


def evaluate(pairs, merge_same_attack=True):
    """Pool counts within each SATB family across all (reference, estimate) pairs.

    One pair is one recording. Numbered divisi collapse to their parent family.
    By default, same-family, same-pitch simultaneous attacks on a fixed 10 ms
    grid merge symmetrically in both lists (see protocols/README.md).
    Report macro F1 over families appearing in either
    side of the evaluation, plus micro F1 and its counts. Presence records the
    presence of one or more decoded notes per recording and family. Diagnostics
    are recalls over overlapping reference notes matched with the onset metric.
    """
    # Columns: ref, estimate, onset TP, offset-aware TP, present reference,
    # present estimate, presence TP.
    columns = {f: [0] * 7 for f in FAMILIES}
    hard = {"unison": [0, 0], "crossed": [0, 0]}
    tracks, agnostic = 0, 0
    for reference, estimate in pairs:
        tracks += 1
        ref = _canonical(reference, merge_same_attack)
        est = _canonical(estimate, merge_same_attack)
        matched = _matches(ref, est, False)
        matched_off = _matches(ref, est, True)
        agnostic += len(_matches(ref, est, False, family=False))
        for name, indices in _ambiguous(ref).items():
            hard[name][0] += len(indices)
            hard[name][1] += len(indices & matched)
        for f in FAMILIES:
            indices = {i for i, e in enumerate(ref) if e[0] == f}
            nr, ne = len(indices), sum(1 for e in est if e[0] == f)
            row = [nr, ne, len(indices & matched), len(indices & matched_off),
                   int(nr > 0), int(ne > 0), int(nr > 0 and ne > 0)]
            columns[f] = [x + y for x, y in zip(columns[f], row)]

    def report(row):
        r, e, a, b, i, j, k = row
        return {"onset": _counts(r, e, a), "offset": _counts(r, e, b),
                "presence": _counts(i, j, k)}

    per = {f: report(row) for f, row in columns.items()}
    total = report(list(map(sum, zip(*columns.values()))))
    included = [f for f, row in columns.items() if row[0] or row[1]]

    def macro(method):
        return sum(per[f][method]["f1"] for f in included) / max(1, len(included))

    return {
        "recordings": tracks, "families": included, "per_family": per,
        "merge_same_attack": bool(merge_same_attack),
        "macro_f1": macro("onset"), "macro_offset_f1": macro("offset"),
        "presence_f1": macro("presence"), "micro_f1": total["onset"]["f1"],
        "micro_offset_f1": total["offset"]["f1"], "micro": total,
        "voice_agnostic_micro_f1": _counts(total["onset"]["reference"],
                                           total["onset"]["estimated"], agnostic)["f1"],
        "diagnostics": {k: {"reference": r, "tp": t, "recall": t / r if r else None}
                        for k, (r, t) in hard.items()},
    }
