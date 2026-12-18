"""Offline CT-Score MusicXML fixtures. No dataset or external packages."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_read import read_score

NAMES = ['Soprano', 'Alto', 'Tenor', 'Bass']
ATTR = ('<attributes><divisions>4</divisions><time><beats>4</beats>'
        '<beat-type>4</beat-type></time></attributes>')


def note(duration=16, step='C', octave=4, tags='', voice='1', chord=False):
    ch = '<chord/>' if chord else ''
    return (f'<note>{ch}<pitch><step>{step}</step><octave>{octave}</octave></pitch>'
            f'<duration>{duration}</duration><voice>{voice}</voice>{tags}</note>')


def score(measures, labels=NAMES):
    names = ''.join(f'<score-part id="P{k}"><part-name>{s}</part-name></score-part>'
                    for k, s in enumerate(labels, 1))
    ms = ''.join(f'<measure number="{i}">{ATTR if i == 1 else ""}{n}</measure>'
                 for i, n in enumerate(measures, 1))
    body = ''.join(f'<part id="P{k}">{ms}</part>' for k in range(1, len(labels) + 1))
    return f'<score-partwise><part-list>{names}</part-list>{body}</score-partwise>'.encode()


def manifest():
    return {'parts': [dict(part_index=k, part_id=f'P{k}', detected_voice=v)
                      for k, v in enumerate(NAMES, 1)]}


class ReaderTest(unittest.TestCase):
    def test_satb(self):
        m = manifest()
        m['parts'].reverse()
        a = read_score(score([note(), note()]), m)
        self.assertEqual(a['flags'], [])
        self.assertEqual(a['part_families'], list('SATB'))
        self.assertEqual(a['bars'], [0., 4.])
        self.assertEqual(a['meter'], '4/4')
        self.assertEqual(a['part_note_counts'], [2] * 4)
        self.assertIn(('B', 60, 4., 4.), a['notes'])

    def test_mapping(self):
        a = read_score(score([note()], ['P1', 'P2', 'P3', 'P4']), manifest())
        self.assertEqual(a['part_families'], list('SATB'))
        for names in [['Tenor', 'Alto', 'Soprano', 'Bass'], NAMES[:3]]:
            a = read_score(score([note()], names), manifest())
            self.assertEqual(a['notes'], [])
            self.assertIn('unmapped', a['flags'])
        a = read_score(score([note()], ['P1', 'P2', 'P3', 'P4']), {})
        self.assertIn('unmapped', a['flags'])

    def test_namespace_and_part_indices(self):
        m = manifest()
        for r in m['parts']:
            r['part_id'] = r['detected_voice']
        x = score([note()], ['Superius', 'Altus', 'T.', 'Bassus'])
        x = x.replace(b'<score-partwise>', b'<score-partwise xmlns="http://www.musicxml.org/ns/musicxml">')
        self.assertEqual(read_score(x, m)['part_families'], list('SATB'))

    def test_octave(self):
        clef = ('<attributes><clef><sign>G</sign><line>2</line>'
                '<clef-octave-change>-1</clef-octave-change></clef></attributes>')
        x = score([clef + note()])
        self.assertEqual(read_score(x, {})['notes'][0][1], 60)
        trans = ('<attributes><transpose><chromatic>-2</chromatic>'
                 '<octave-change>-1</octave-change></transpose></attributes>')
        a = read_score(score([clef + trans + note()]), {})
        self.assertIn('transpose', a['flags'])
        self.assertEqual(a['notes'][0][1], 46)

    def test_backup_chord_forward(self):
        seq = (note(8) + note(8, 'G', chord=True) + note(8, 'D') +
               '<backup><duration>16</duration></backup><forward><duration>4</duration></forward>' +
               note(12, 'E', voice='2'))
        a = read_score(score([seq]), {})
        self.assertEqual(a['duration_quarters'], 4)
        self.assertIn('polyphony', a['flags'])
        self.assertIn(('A', 64, 1., 3.), a['notes'])
        self.assertIn(('T', 67, 0., 2.), a['notes'])

    def test_tie_pickup_and_meter(self):
        tie = '<tie type="start"/>'
        stop = '<tie type="stop"/>'
        a = read_score(score([note(4, tags=tie), note(tags=stop+tie), note(12, tags=stop)]), {})
        self.assertEqual(a['bars'], [0., 1., 5.])
        self.assertEqual(a['flags'], ['pickup', 'short_final'])
        self.assertEqual(len(a['notes']), 4)
        self.assertEqual(a['notes'][0][3], 8.)
        self.assertIn('tie_error',read_score(score([note(tags=stop)]), {})['flags'])

    def test_tuplet_and_rest(self):
        seq = ('<attributes><divisions>3</divisions></attributes>'
               '<note><rest/><duration>10</duration></note>' +
               note(2, tags='<time-modification><actual-notes>3</actual-notes>'
                            '<normal-notes>2</normal-notes></time-modification>'))
        a = read_score(score([seq]), {})
        self.assertEqual(a['flags'], ['tuplet'])
        self.assertAlmostEqual(a['notes'][0][2], 10/3)
        self.assertAlmostEqual(a['notes'][0][3], 2/3)

    def test_complexity_markers(self):
        seq = ('<attributes><staves>2</staves></attributes>'
               '<note><grace/><pitch><step>C</step><octave>4</octave></pitch></note>'
               + note() + '<barline><repeat direction="backward"/></barline>')
        changed = ATTR.replace('<beats>4', '<beats>3') + note(12)
        a = read_score(score([seq,changed]), {})
        self.assertEqual(a['flags'], ['grace','meter_change','multiple_staves','repeat'])
        self.assertEqual(a['duration_quarters'], 7)
        self.assertEqual(a['meter'], '4/4')

    def test_missing_meter(self):
        x = score([note()]).replace(b'<time><beats>4</beats><beat-type>4</beat-type></time>',b'')
        a = read_score(x, {})
        self.assertEqual(a['meter'], '')
        self.assertIn('meter_missing', a['flags'])

    def test_unsafe_or_malformed(self):
        for x in [b'<!DOCTYPE score-partwise [<!ENTITY e "x">]>' + score([note()]),
                  b'<score-timewise/>', b'<bad', score([note(0)]),
                  score(['<backup><duration>1</duration></backup>']),
                  score([note(chord=True)]), score([note()]).replace(b'>C<', b'>Z<')]:
            with self.assertRaises(ValueError):
                read_score(x, {})


if __name__ == '__main__':
    unittest.main()
