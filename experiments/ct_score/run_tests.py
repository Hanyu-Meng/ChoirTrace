"""Check synthetic fixtures, MIDI boundaries, and optionally the full MIR environment."""
import argparse
from importlib import metadata
import io
import os
from pathlib import Path
import sys
import unittest

if not (__debug__ and sys.flags.isolated and os.environ.get('CUDA_VISIBLE_DEVICES') == ''):
    raise SystemExit('Run on CPU with CUDA_VISIBLE_DEVICES="" python -I -B')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mido
from score_decode import decode, to_xml
from score_read import read_score
from score_metrics import compare
from score_qa import midi_notes, agree
import test_decode
import test_metrics_v1
import test_read
import test_qa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deployment', action='store_true', help='also run the full MIR environment check')
    args = parser.parse_args()
    modules = (test_decode, test_metrics_v1, test_read, test_qa)
    cases = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(mod) for mod in modules)
    if cases.countTestCases() != 30 or not unittest.TextTestRunner(verbosity=1).run(cases).wasSuccessful():
        raise SystemExit(1)
    pred = decode([(v, p, 0., 1.5) for v, p in zip('SATB', [72, 65, 57, 48])])
    data = to_xml(pred)
    rec = read_score(data, {})
    assert compare(pred, rec)['macro_strict_f1'] == 1
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mid.add_track()
    tr.append(mido.Message('note_on', note=60, velocity=60, time=0))
    tr.append(mido.Message('note_off', note=60, time=480))
    raw = io.BytesIO()
    mid.save(file=raw)
    a = midi_notes(raw.getvalue(), 'S')
    assert agree(a, [('S', 60, 0., 1.)], 'dur') == 1 and agree(a, [('A', 60, 0., 1.)], 'on') == 0
    print('CT_SCORE_FIXTURES_OK')
    if args.deployment:
        import music21, mir_eval, pretty_midi, torch, scipy, librosa, lxml.etree, soundfile
        assert not torch.cuda.is_available()
        versions = ('mido', 'music21', 'mir_eval', 'pretty_midi', 'numpy', 'torch', 'scipy',
                    'librosa', 'lxml', 'soundfile')
        print('MIR_ENV', [(k, metadata.version(k)) for k in versions])
        score = music21.converter.parseData(data.decode('utf-8'), format='musicxml')
        assert len(score.parts) == 4
        print('CT_SCORE_ENV_OK')


if __name__ == '__main__':
    main()
