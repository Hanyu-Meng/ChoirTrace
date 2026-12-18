"""Independent paired CT-Score audit from two complete QA + scoring inventories.

Recompute every aggregate from matched per-recording counts, including empty
exports. The original v1 rows only store correctness and absolute bar errors,
so those sufficient statistics are checked against raw fields where supplied.
Positive F1 deltas favor v2. Negative bar-count error deltas favor v2.
No identifiers, paths, note streams or input metadata enter the result.
"""
from collections import Counter, defaultdict
import math
import random
import re

_VOICES = "SATB"
_METRICS = ("macro_onset_f1", "macro_strict_f1", "meter_accuracy", "bar_count_mae")
_QA = ("status", "source", "sha", "declared", "flags", "meter", "parts",
       "events", "pitch_onset", "pitch_onset_dur", "min_onset")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _count(value):
    _require(type(value) is int and value >= 0, "Expected a nonnegative integer count")
    return value


def _index(rows):
    index = {}
    for row in rows:
        rid = row["id"]
        _require(isinstance(rid, str) and rid.strip() and rid not in index,
                 "Missing or duplicate recording ID")
        _require(row["status"] in ("eligible", "structure", "symbolic_mismatch",
                                   "reader_failed", "midi_error"), "Invalid QA status")
        _require(("scores" in row) == (row["status"] == "eligible"),
                 "Score coverage disagrees with eligibility")
        index[rid] = row
    return index


def _vector(row):
    score = row["scores"]
    _require(score["protocol"] == "ct-score-v1" and score["ticks_per_quarter"] == 10080
             and score["recordings"] == 1, "Mismatched scoring protocol")
    meter = row["meter"]
    _require(isinstance(meter, str) and (not meter or
             re.fullmatch(r"[1-9][0-9]*(?:\+[1-9][0-9]*)*/[1-9][0-9]*", meter)),
             "Invalid reference meter")
    known, correct, error, empty = (_count(score[k]) for k in
        ("meter_known", "meter_correct", "bar_count_absolute_error", "empty_predictions"))
    _require(known == int(bool(meter)) and correct <= known, "Invalid meter counts")
    if "pred_meter" in row:
        _require(correct == known * int(meter == row["pred_meter"]), "Wrong meter match")
    if "ref_bars" in row and "pred_bars" in row:
        _require(error == abs(_count(row["ref_bars"]) - _count(row["pred_bars"])),
                 "Wrong absolute bar error")
    per = score["per_family"]
    _require(set(per) == set(_VOICES), "Expected SATB family counts")
    result = [1, known, correct, error, empty]
    for v in _VOICES:
        onset, strict = per[v]["onset"], per[v]["strict"]
        r, p, hits = (_count(onset[k]) for k in ("reference", "estimated", "tp"))
        exact = _count(strict["tp"])
        _require(r == _count(strict["reference"]) and p == _count(strict["estimated"])
                 and exact <= hits <= min(r, p), "Inconsistent per-family note counts")
        result.extend((r, p, hits, exact))
    _require(empty == int(sum(result[6::4]) == 0), "Incorrect empty prediction flag")
    if "events" in row:
        _require(sum(result[5::4]) == _count(row["events"]), "Wrong reference total")
    return result


def _pool(vectors):
    return [sum(column) for column in zip(*vectors)]


def _summary(counts):
    n, known, correct, error, empty = counts[:5]
    per = {}
    active = []
    for j, v in enumerate(_VOICES):
        r, p, hits, exact = counts[5+j*4:9+j*4]
        if r + p:
            active.append(v)
        per[v] = {kind: dict(reference=r, estimated=p, tp=tp, f1=2*tp/max(1, r+p))
                  for kind, tp in (("onset", hits), ("strict", exact))}
    def macro(kind):
        return sum(per[v][kind]["f1"] for v in active) / max(1, len(active))
    return dict(recordings=n, meter_known=known, meter_correct=correct,
                meter_accuracy=correct/known if known else None,
                bar_count_absolute_error=error, bar_count_mae=error/n,
                empty_predictions=empty, families=active, per_family=per,
                macro_onset_f1=macro("onset"), macro_strict_f1=macro("strict"))


def _report(pairs):
    a, b = (_summary(_pool(rows)) for rows in zip(*pairs))
    delta = {k: b[k]-a[k] if a[k] is not None else None for k in _METRICS}
    return dict(v1=a, v2=b, delta=delta)


def _interval(values):
    ordered = sorted(values)
    def quantile(p):
        x = (len(ordered)-1)*p
        i = math.floor(x)
        return ordered[i] + (x-i)*(ordered[math.ceil(x)] - ordered[i])
    return [quantile(.025), quantile(.975)]


def _bootstrap(groups, draws, seed):
    """Each draw samples whole works together for both systems, then re-pools SATB."""
    works = [tuple(_pool(rows) for rows in zip(*groups[g])) for g in sorted(groups)]
    rng = random.Random(seed)
    samples = {key: [] for key in _METRICS}
    for _ in range(draws):
        result = _report(rng.choices(works, k=len(works)))
        for k, value in result["delta"].items():
            if value is not None:
                samples[k].append(value)
    return dict(works=len(works), seed=seed, draws=draws,
                ci95={k: _interval(v) if len(v) == draws and len(works) > 1 else None
                      for k, v in samples.items()})


def audit(before, after, *, work_by_id=None, draws=2000, seed=42):
    """Audit all rows. Pass a recording-to-work map if any eligible works repeat.

    The default assumes one recording per eligible work. Set draws=0 to omit
    the exploratory paired percentile intervals, which cover works only.
    """
    a, b = _index(before), _index(after)
    _require(a and a.keys() == b.keys(), "Different or empty recording sets")
    _require(type(draws) is int and draws >= 0 and type(seed) is int, "Invalid bootstrap settings")
    paired, meters, groups = [], defaultdict(list), defaultdict(list)
    for rid in sorted(a):
        left, right = a[rid], b[rid]
        _require(all(left.get(k) == right.get(k) for k in _QA), "Reference QA mismatch")
        if left["status"] != "eligible":
            continue
        pair = _vector(left), _vector(right)
        _require(pair[0][5::4] == pair[1][5::4], "Reference SATB counts differ")
        if "ref_bars" in left and "ref_bars" in right:
            _require(left["ref_bars"] == right["ref_bars"], "Reference bar counts differ")
        group = rid if work_by_id is None else work_by_id.get(rid)
        _require(isinstance(group, str) and group.strip(), "Missing group for eligible recording")
        paired.append(pair)
        groups[group].append(pair)
        meters[left["meter"]].append(pair)
    _require(paired, "No eligible recordings")
    coverage = dict(total=len(a), eligible=len(paired), works=len(groups),
                    status=dict(Counter(r["status"] for r in a.values())))
    return dict(coverage=coverage, overall=_report(paired),
                by_meter={m: _report(meters[m]) for m in sorted(meters)},
                bootstrap=_bootstrap(groups, draws, seed) if draws else None)
