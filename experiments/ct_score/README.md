# CT-Score v1

CT-Score converts predicted SATB notes in seconds to four-part MusicXML. The decoder estimates a shared tempo, picks 3/4 or 4/4 from repeated accents and snaps notes to sixteenths. It supports overlapping notes and splits tied notes across measures. The rule-based decoder uses no reference tempo, reference notes or audio stems.

## Try a synthetic chord

From the repository root with Python 3.11, NumPy and Mido 1.3.3, run the 26 original decoder, reader and metric tests plus four archive tests. No recordings, GPU or weights are needed.

```bash
CUDA_VISIBLE_DEVICES="" python -I -B experiments/ct_score/run_tests.py
python -B - <<'PY'
from experiments.ct_score.score_decode import decode, to_xml
from experiments.ct_score.score_read import read_score
from experiments.ct_score.score_metrics import compare

# Voice, MIDI pitch, start seconds, end seconds
notes = [(v, p, 0.0, 1.5) for v, p in zip("SATB", [72, 65, 57, 48])]
prediction = decode(notes)
xml_bytes = to_xml(prediction)
reloaded = read_score(xml_bytes, {})
print(reloaded["meter"], reloaded["part_families"], len(reloaded["notes"]))
print("Round-trip F1", compare(prediction, reloaded)["macro_strict_f1"])
PY
```

The expected output is four voices, four notes and a round-trip F1 of 1. This checks serialization only. The optional `--deployment` test also reads the XML with music21 and checks the full environment. It requires the [project dependencies](../../requirements.txt), music21, mir_eval, pretty_midi, librosa and lxml.

## Registered validation with private inputs

The CLI requires an authorized, verified archive and the sealed work-disjoint split described in [REPRODUCE.md](../../REPRODUCE.md#3-private-training-inputs). Use the same project environment and host settings. Record the reviewed SHA-256 values for `manifests/final/splits.csv` and the frozen `runs/d201/val_greedy/result.json` as `SPLIT_SHA256` and `D2_SHA256`. The validation report must come from the aligned D2 baseline with 2,000 steps and seed 6416. This release accepts these two digests as arguments to keep private artifacts out of Git.

1. Check the training inventory. This stage performs no training updates.

   ```bash
   CUDA_VISIBLE_DEVICES="" python -I -B experiments/ct_score/ct_run.py train --split-sha256 "$SPLIT_SHA256"
   ```

2. Review `runs/ct-score-train01/result.json` and the per-recording checks before validating. The registered inventory has 151 eligible references among 792 training scores. Use the same code and split for both stages.

   ```bash
   CUDA_VISIBLE_DEVICES="" python -I -B experiments/ct_score/ct_run.py val --split-sha256 "$SPLIT_SHA256" --d2-sha256 "$D2_SHA256"
   ```

Both stages take the project lock and create a new private output directory. They refuse to overwrite runs or proceed after the final decision. There is no test-fold command. Keep the exported scores, per-recording data and local receipts private.

## What the numbers mean

- **Coverage.** All 98 validation predictions are exported and read back before any reference score is opened. Only 19 validation works pass the strict reference checks. Empty or unreadable exports still count as empty estimates on eligible references.
- **Eligibility.** References need a clear one-part-per-voice SATB mapping with no unresolved structural flags. Pickups, short final bars and tuplets are allowed. Each voice must reach 95% pitch-and-onset F1 against its part MIDI. Pooled F1 including duration must reach 90%. This check uses a 48-tick grid per quarter. A missing source XML digest is reported separately. A supplied but mismatched digest stops the run.
- **Score.** In `runs/ct-score-val01/result.json`, `score.macro_onset_f1` matches voice, pitch, bar and position within the bar. `score.macro_strict_f1` also requires the tied duration. Both use 10,080 ticks per quarter, matching one-to-one within each work before pooling counts by voice. Meter and bar count errors appear separately. These metrics do not assess engraving, spelling or lyrics.
- **Performance.** `midi_same_subset` pools D2's original seconds-based note counts over those same eligible recordings. Compare MIDI models on the same subset. Keep this measure separate from score F1.

A single estimated tempo and restricted meter choices can cause sustained bar errors. Successful XML readback alone cannot establish transcription accuracy or full MusicXML schema compliance.
