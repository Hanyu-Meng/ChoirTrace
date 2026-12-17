"""Build a compact note comparison for the dashboard from the bundled synthetic check."""
from collections import Counter
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def build():
    row = json.loads((ROOT / "experiments/d2/standard.json").read_text())
    # Same pitches, timing and ordering as variants.conformer.probe.signal.
    chords = {"S1": [67, 69, 71, 72], "A1": [60, 62, 64, 60],
              "T1": [57, 62, 65, 57], "B1": [48, 47, 45, 43]}
    target = [[label, sequence[i % 4], 2*i, 2*i+2]
              for i in range(15) for label, sequence in chords.items()]
    pred = row["predictions"]
    assert row["steps"] == row["songs"] == 0 and row["per_window_cap"] == 2000
    assert len(target) == row["reference_notes"] == 60
    assert len(pred) == row["midi_note_count"] == row["audit"]["notes"]
    assert Counter(n[0] for n in pred) == row["parts_pred"]
    assert all(v[0] in "SATB" and 0 <= p <= 127 and 0 <= t < u <= 30
               for v,p,t,u in pred)
    return dict(reference=target, predicted=pred, seconds=30)


if __name__ == "__main__":
    (ROOT / "docs/roll.json").write_text(json.dumps(build(), separators=(",",":")) + "\n")
