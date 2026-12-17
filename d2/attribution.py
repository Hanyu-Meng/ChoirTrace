"""Paired SATB attribution conditioned on shared, unambiguous detections.

Inputs are (label, MIDI pitch, onset seconds, offset seconds) notes. Apply
metrics' same-family divisi collapse on the 100 Hz grid to both sides. Each
reference pitch/frame is then one attack with a set of families. A prediction
is a candidate for an attack if its pitch agrees and its onset is within
50 ms of any member, using metrics' 0.1 ms rounding. Ignore labels and release
times when finding candidates. Never link across recordings.

For a single-family attack, require a mutual singleton in each system. That
means exactly one candidate prediction and no other candidate reference attack
for that prediction. Even if a global tie-break could resolve a competing
edge, we abstain. Coverage divides common hits by single-family attacks.
Confusion rows are truth and columns are prediction. A/T errors are directional
mislabels, not necessarily two simultaneous notes exchanged.

For multi-family attacks, score each system on *all* such reference groups.
Predictions that could match several attacks are withheld from every set and
counted as ambiguous. Distinct predicted families form one set per attack.
Misses contribute the empty set. These diagnostics condition on reference
attacks; false alarms elsewhere remain part of the primary transcription F1.
Undefined rates are None. All other rates are fractions.
"""
from bisect import bisect_left
from collections import Counter, defaultdict

from metrics import FAMILIES, _canonical


def _ratio(a, b):
    return a / b if b else None


def _references(notes):
    groups = defaultdict(set)
    by_pitch = defaultdict(list)
    for family, pitch, onset, _ in _canonical(notes, merge_same_attack=True):
        key = pitch, round(onset * 100)
        groups[key].add(family)
        by_pitch[pitch].append((onset, key))  # _canonical orders by time
    return groups, by_pitch


def _candidates(notes, by_pitch, counts):
    result = defaultdict(list)
    for family, pitch, onset, _ in _canonical(notes, merge_same_attack=True):
        bucket = by_pitch.get(pitch, ())
        # Pad the binary search slightly, then apply the scoring predicate.
        left = bisect_left(bucket, (onset - .0501,))
        right = bisect_left(bucket, (onset + .0501,))
        keys = {key for t, key in bucket[left:right] if round(abs(onset - t) * 1e4) <= 500}
        if len(keys) > 1:
            counts["ambiguous_predictions"] += 1
        for key in keys:
            # Keep the collision visible even if another prediction is unique.
            result[key].append(family if len(keys) == 1 else None)
    return result


def _singleton(candidates, counts):
    if len(candidates) == 1 and candidates[0] is not None:
        counts["unique"] += 1
        return candidates[0]
    counts["ambiguous" if candidates else "missed"] += 1
    return None


def _unison(truth, candidates, counts):
    predicted = set(candidates) - {None}
    hits = len(predicted & truth)
    counts["group_ambiguous"] += int(None in candidates)
    counts["empty"] += int(not predicted)
    counts["exact"] += int(predicted == truth)
    counts["estimated"] += len(predicted)
    counts["tp"] += hits
    counts["sum_f1"] += 2 * hits / (len(truth) + len(predicted))


def _report(counts, groups, reference):
    matrix = {v: {p: counts[v, p] for p in FAMILIES} for v in FAMILIES}
    support = {v: sum(row.values()) for v, row in matrix.items()}
    per = {v: dict(n=support[v], correct=matrix[v][v],
                   accuracy=_ratio(matrix[v][v], support[v])) for v in FAMILIES}
    active = [per[v]["accuracy"] for v in FAMILIES if support[v]]
    correct = sum(matrix[v][v] for v in FAMILIES)
    common = sum(support.values())
    at = matrix["A"]["T"] + matrix["T"]["A"]
    inner = support["A"] + support["T"]
    hits, estimated = counts["tp"], counts["estimated"]
    return dict(
        unique=counts["unique"], missed=counts["missed"], ambiguous=counts["ambiguous"],
        ambiguous_predictions=counts["ambiguous_predictions"],
        common=common, correct=correct, accuracy=_ratio(correct, common),
        macro_accuracy=_ratio(sum(active), len(active)), per_family=per, confusion=matrix,
        at_confusions=dict(a_to_t=matrix["A"]["T"], t_to_a=matrix["T"]["A"],
                           n=inner, errors=at, rate=_ratio(at, inner)),
        unison=dict(groups=groups, reference=reference, estimated=estimated,
                    tp=hits, fp=estimated - hits, fn=reference - hits,
                    f1=_ratio(2 * hits, reference + estimated),
                    mean_group_f1=_ratio(counts["sum_f1"], groups),
                    empty_groups=counts["empty"], exact_groups=counts["exact"],
                    ambiguous_groups=counts["group_ambiguous"]))


def evaluate(triples):
    """Pool counts over (reference, base, variant) triples, one per recording."""
    recordings = groups = unison_notes = 0
    eligible, common = Counter(), Counter()
    base, variant = Counter(), Counter()
    for ref, first, second in triples:
        recordings += 1
        attacks, by_pitch = _references(ref)
        a = _candidates(first, by_pitch, base)
        b = _candidates(second, by_pitch, variant)
        for key, truth in attacks.items():
            if len(truth) > 1:
                groups += 1
                unison_notes += len(truth)
                _unison(truth, a[key], base)
                _unison(truth, b[key], variant)
                continue
            family, = truth
            eligible[family] += 1
            x = _singleton(a[key], base)
            y = _singleton(b[key], variant)
            if x is not None and y is not None:
                common[family] += 1
                base[family, x] += 1
                variant[family, y] += 1
    if not recordings:
        raise ValueError("Expected at least one paired recording")
    n, m = sum(eligible.values()), sum(common.values())
    first = _report(base, groups, unison_notes)
    second = _report(variant, groups, unison_notes)
    return dict(
        protocol="satb_mutual_unique_50ms_v1", recordings=recordings,
        reference=n + unison_notes, singletons=n, common=m, coverage=_ratio(m, n),
        coverage_all=_ratio(m, n + unison_notes),
        per_family={v: dict(singletons=eligible[v], common=common[v],
                            coverage=_ratio(common[v], eligible[v])) for v in FAMILIES},
        base=first, variant=second,
        accuracy_delta=second["accuracy"] - first["accuracy"] if m else None,
        unison_f1_delta=second["unison"]["f1"] - first["unison"]["f1"] if groups else None)


def paired(ref, base, variant):
    """Compare two systems on one recording. Delta is variant minus base."""
    return evaluate([(ref, base, variant)])
