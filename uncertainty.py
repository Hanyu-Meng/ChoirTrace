"""Paired 95% percentile interval for variant minus baseline SATB macro onset F1.

Each bootstrap draw samples whole works with replacement, preserving all their
recordings and the pairing across models. This quantifies variation across works
for these fixed fitted models. It does not include training-seed uncertainty.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from metrics import FAMILIES


def _index(records):
    result = {}
    for row in records:
        rid, group, scores = row["id"], row["group"], row["scores"]
        if not all(isinstance(x, str) and x.strip() for x in (rid, group)) or rid in result:
            raise ValueError("Expected unique recording IDs and nonempty work labels")
        if scores["recordings"] != 1 or scores["merge_same_attack"] is not True:
            raise ValueError(f"{rid}: expected metrics.evaluate on one recording with default projection")
        counts = []
        for voice in FAMILIES:
            onset = scores["per_family"][voice]["onset"]
            r, e, tp = (onset[key] for key in ("reference", "estimated", "tp"))
            if not all(type(x) is int for x in (r, e, tp)) or not 0 <= tp <= min(r, e):
                raise ValueError(f"{rid}: invalid onset counts")
            counts.append((r, e, tp))
        result[rid] = group, np.asarray(counts, dtype=np.float64)
    return result


def _macro(totals):
    """Match metrics.evaluate by including each family with any reference or estimate."""
    denominator = totals[..., 0] + totals[..., 1]
    included = (denominator > 0).sum(axis=-1)
    f1 = 2 * totals[..., 2] / np.maximum(1, denominator)
    return f1.sum(axis=-1) / np.maximum(1, included)


def paired(base, variant, seed=42, n=2000):
    """Return paired variant-minus-base delta, CI, model scores and sample sizes."""
    if type(n) is not int or n <= 0:
        raise ValueError("n must be a positive integer")
    a, b = _index(base), _index(variant)
    if not a or a.keys() != b.keys():
        raise ValueError("Expected identical nonempty recording ID sets")
    works = {}
    for rid in sorted(a):
        group, left = a[rid]
        other, right = b[rid]
        if group != other or not np.array_equal(left[:, 0], right[:, 0]):
            raise ValueError(f"{rid}: mismatched group or reference counts")
        if group not in works:
            works[group] = np.zeros((2, len(FAMILIES), 3))
        works[group] += np.stack([left, right])
    pool = np.stack([works[g] for g in sorted(works)])
    baseline, candidate = _macro(pool.sum(axis=0))
    rng = np.random.default_rng(seed)
    draws = np.empty(n)
    for i in range(0, n, 128):
        indices = rng.integers(len(pool), size=(min(n - i, 128), len(pool)))
        scores = _macro(pool[indices].sum(axis=1))
        draws[i:i + len(indices)] = scores[:, 1] - scores[:, 0]
    return dict(recordings=len(a), groups=len(works), seed=seed, n=n,
                base_macro_f1=float(baseline), variant_macro_f1=float(candidate),
                delta=float(candidate - baseline), ci95=np.percentile(draws, [2.5, 97.5]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("variant", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=2000)
    args = parser.parse_args()
    records = [json.loads(p.read_text(encoding="utf-8"))["records"] for p in (args.base, args.variant)]
    print(json.dumps(paired(*records, seed=args.seed, n=args.n), allow_nan=False))


if __name__ == "__main__":
    main()
