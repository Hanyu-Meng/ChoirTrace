"""Four public synthetic archive fixtures for the structural and symbolic gates."""
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mido
from score_qa import inspect
from test_read import manifest, note, score


def fixture(declared='equal', change_voice=None, split='train'):
    root = 'organized_mp3_200/9999/'
    row = dict(song_id='9999', split=split, source='synthetic', review_part_map='0',
               manifest=root + 'manifest.json')
    meta = manifest()
    xml = score([note()])
    if declared != 'missing':
        meta['source_xml_sha256'] = hashlib.sha256(xml).hexdigest() if declared == 'equal' else '0' * 64
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr(root + 'choral_music_score.xml', xml)
        for part in meta['parts']:
            name = part['detected_voice']
            part['midi_file'] = name + '.mid'
            mid = mido.MidiFile(ticks_per_beat=480)
            tr = mid.add_track()
            key = 61 if name == change_voice else 60
            tr.append(mido.Message('note_on', note=key, velocity=60, time=0))
            tr.append(mido.Message('note_off', note=key, time=4 * 480))
            raw = io.BytesIO()
            mid.save(file=raw)
            z.writestr(root + part['midi_file'], raw.getvalue())
        z.writestr(row['manifest'], json.dumps(meta))
    with zipfile.ZipFile(archive) as z:
        return inspect(z, row)


class InventoryTests(unittest.TestCase):
    def test_full_agreement(self):
        rec, ref = fixture(split='val')
        self.assertEqual(rec['declared'], 'equal')
        self.assertEqual(rec['status'], 'eligible')
        self.assertEqual(rec['pitch_onset_dur'], 1)
        self.assertEqual(len(ref['notes']), 4)

    def test_legacy_provenance(self):
        rec, ref = fixture('missing')
        self.assertEqual(rec['declared'], 'missing')
        self.assertIsNotNone(ref)
        rec, ref = fixture('missing', change_voice='Alto')
        self.assertEqual(rec['status'], 'symbolic_mismatch')
        self.assertEqual(rec['min_onset'], 0)
        self.assertIsNone(ref)

    def test_wrong_digest(self):
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            fixture('different')

    def test_disallow_test_fold(self):
        with self.assertRaises(AssertionError):
            fixture(split='test')


if __name__ == '__main__':
    unittest.main()
