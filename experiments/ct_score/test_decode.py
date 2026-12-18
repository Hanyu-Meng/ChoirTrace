"""Synthetic fixtures only. Run with python -I -B test_decode.py."""
import json
from pathlib import Path
import random
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_decode import decode, to_xml
from score_read import read_score


class DecoderTests(unittest.TestCase):
    def roundtrip(self, prediction):
        data = to_xml(prediction)
        xml = ET.fromstring(data)
        self.assertEqual(xml.tag, "score-partwise")
        self.assertEqual(xml.get("version"), "4.0")
        self.assertEqual([p.text for p in xml.findall("./part-list/score-part/part-name")],
                         ["Soprano", "Alto", "Tenor", "Bass"])
        self.assertEqual([p.text for p in xml.findall("./part/measure/attributes/clef/sign")],
                         ["G", "G", "F", "F"])
        self.assertIsNone(xml.find(".//transpose"))
        self.assertEqual(len(xml.findall("./part")), 4)
        durations = {"whole": 16, "half": 8, "quarter": 4, "eighth": 2, "16th": 1}
        for part in xml.findall("./part"):
            self.assertEqual(len(part.findall("measure")), len(prediction["bars"]))
            for i, m in enumerate(part.findall("measure")):
                width = int(prediction["meter"][0]) * 4
                if i == 0 and len(prediction["bars"]) > 1:
                    width = int(prediction["bars"][1] * 4)
                cursor = 0
                for el in m:
                    if el.tag == "backup":
                        self.assertEqual(cursor, width)
                        cursor -= int(el.findtext("duration"))
                        self.assertEqual(cursor, 0)
                    elif el.tag == "note":
                        self.assertIsNotNone(el.find("voice"))
                        dur = int(el.findtext("duration"))
                        if el.find('rest[@measure="yes"]') is None:
                            expected = durations[el.findtext("type")]
                            if el.find("dot") is not None:
                                expected *= 1.5
                            self.assertEqual(dur, expected)
                        self.assertEqual([t.get("type") for t in el.findall("tie")],
                                         [t.get("type") for t in el.findall("./notations/tied")])
                        cursor += dur
                self.assertEqual(cursor, width)
        read = read_score(data, {})
        self.assertEqual(read["meter"], prediction["meter"])
        self.assertEqual(read["bars"], prediction["bars"])
        self.assertEqual(sorted(read["notes"]), sorted(prediction["notes"]))
        self.assertFalse(set(read["flags"]) & {"bar_mismatch", "broken_tie", "unmapped"})
        return xml

    def test_empty(self):
        pred = decode([])
        self.assertEqual(pred["notes"], [])
        self.assertEqual(pred["bars"], [0.])
        self.assertEqual(len(self.roundtrip(pred).findall(".//rest")), 4)

    def test_invalid(self):
        for event in [("P",60,0,1), ("T",1.5,0,1), ("B",60,-.5,1),
                      ("S",60,1,1), ("B",60,0,float("inf")), ("A",128,1,2)]:
            with self.assertRaises(ValueError):
                decode([event])
        pred = decode([("T1",11,0,1), ("B",12,0,1), ("S",127,0,1)])
        self.assertEqual(pred["low_pitch_dropped"], 1)
        self.roundtrip(pred)

    def test_short(self):
        pred = decode([("S1",60,7.2,7.21), ("S2",60,7.2,7.6)])
        self.assertEqual(pred["notes"][0], ("S",60,0,.25))
        self.assertEqual(len(pred["notes"]), 2)
        self.assertEqual(pred["bpm"], 96)
        self.roundtrip(pred)

    def test_tied_notes_overlaps_accidentals(self):
        pred = dict(notes=[("A",61,0.,11.75), ("A",60,1.,1.75), ("A",63,.25,4.5),
                           ("A",61,.75,8.5), ("T",60,3.,.25), ("S",63,4.,3.5),
                           ("S",62,4.25,2.), ("B",41,10.,2.)],
                    bars=[0.,4.,8.], meter="4/4", bpm=82.)
        root = self.roundtrip(pred)
        self.assertGreater(len(root.findall(".//backup")), 1)
        self.assertTrue(root.findall(".//tie"))
        self.assertTrue({"sharp", "flat", "natural"} <= {x.text for x in root.findall(".//accidental")})

    def test_pulse_meter_and_pickup(self):
        for beats in (3,4):
            for pickup in (0,1):
                events = [(v, 66 - i * 5, 4.3 + j * .5, 4.3 + (j+1) * .5)
                          for j in range(40)
                          for i, v in enumerate("SATB" if j%beats==pickup else "S")]
                pred = decode(events)
                self.assertEqual(pred["meter"], f"{beats}/4")
                self.assertEqual(pred["pickup_quarters"], pickup)
                self.assertAlmostEqual(pred["bpm"],120,delta=.05)
                self.assertEqual(pred["bars"][1], pickup or beats)
                self.assertEqual(pred,decode(events[::-1]))
                self.roundtrip(pred)

    def test_random_and_deterministic(self):
        rng = random.Random(6416)
        events = []
        for _ in range(300):
            s = rng.uniform(.2, 65)
            events.append((rng.choice("SATB"), rng.randrange(35,84), s, s + rng.uniform(.06,4)))
        pred = decode(events)
        self.assertEqual(len(pred["notes"]), len(events))
        self.assertEqual(to_xml(json.loads(json.dumps(pred))), to_xml(pred))
        self.roundtrip(pred)


if __name__ == "__main__":
    unittest.main()
