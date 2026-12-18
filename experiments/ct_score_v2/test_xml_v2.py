"""Synthetic round trips for CT-Score v2. No training or validation assets."""
from importlib.util import find_spec
from pathlib import Path
import random
import sys
import unittest
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "ct_score")]
from score_xml_v2 import to_xml
from score_read import read_score


WIDTHS = {"2/2": 4, "3/2": 6, "4/2": 8, "2/4": 2, "3/4": 3, "4/4": 4}


class XMLWriterTests(unittest.TestCase):
    def check_roundtrip(self, data):
        xml = to_xml(data)
        self.assertIsInstance(xml, bytes)
        root = ET.fromstring(xml)
        self.assertEqual(root.tag, "score-partwise")
        self.assertEqual(root.get("version"), "4.0")
        width = WIDTHS[data["meter"]]
        beats, unit = data["meter"].split("/")
        edges = [*data["bars"], data["bars"][-1] + width]
        self.assertEqual(len(root.findall("part")), 4)
        for part in root.findall("part"):
            measures = part.findall("measure")
            self.assertEqual(len(measures), len(data["bars"]))
            self.assertEqual(measures[0].findtext("attributes/time/beats"), beats)
            self.assertEqual(measures[0].findtext("attributes/time/beat-type"), unit)
            self.assertEqual(measures[0].findtext("attributes/divisions"), "4")
            for left, right, m in zip(edges, edges[1:], measures):
                ticks = int(4 * (right - left))
                cursor = 0
                for element in m:
                    if element.tag == "backup":
                        self.assertEqual(cursor, ticks)
                        self.assertEqual(int(element.findtext("duration")), ticks)
                        cursor = 0
                    if element.tag == "note":
                        dur = int(element.findtext("duration"))
                        self.assertGreater(dur, 0)
                        if element.find('rest[@measure="yes"]') is None:
                            types = dict(whole=16, half=8, quarter=4, eighth=2)
                            types["16th"] = 1
                            base = types[element.findtext("type")]
                            self.assertEqual(dur, base * (1.5 if element.find("dot") is not None else 1))
                        self.assertEqual([t.get("type") for t in element.findall("tie")],
                                         [t.get("type") for t in element.findall("notations/tied")])
                        cursor += dur
                self.assertEqual(cursor, ticks)
        mark, = root.findall(".//metronome")
        self.assertEqual(mark.findtext("beat-unit"), "half" if unit == "2" else "quarter")
        self.assertAlmostEqual(float(mark.findtext("per-minute")), data["bpm"] * int(unit) / 4, places=5)
        sound, = root.findall(".//sound")
        self.assertAlmostEqual(float(sound.get("tempo")), data["bpm"], places=5)
        recovered = read_score(xml, {})
        self.assertEqual(recovered["bars"], data["bars"])
        self.assertEqual(recovered["meter"], data["meter"])
        self.assertEqual(recovered["part_families"], list("SATB"))
        self.assertEqual(recovered["duration_quarters"], edges[-1])
        self.assertEqual(sorted(recovered["notes"]), sorted(data["notes"]))
        self.assertFalse(set(recovered["flags"]) & {"tie_error", "bar_mismatch", "unmapped"})
        self.assertEqual("pickup" in recovered["flags"], edges[1] < width)
        return root

    def test_fixed_meters_empty_scores(self):
        for meter, width in WIDTHS.items():
            with self.subTest(meter=meter):
                root = self.check_roundtrip(dict(meter=meter, bars=[0], notes=[], bpm=96))
                self.assertEqual(len(root.findall('.//rest[@measure="yes"]')), 4)
                self.assertEqual(root.findtext(".//note/duration"), str(4 * width))

    def test_four_two_one_bar_six_seconds_at_qpm_80(self):
        data = dict(meter="4/2", bars=[0, 8], bpm=80,
                    notes=[("S", 72, t, 2) for t in range(0, 16, 2)])
        root = self.check_roundtrip(data)
        part = root.find("part")
        self.assertEqual([len(m.findall("note")) for m in part.findall("measure")], [4, 4])
        self.assertEqual(float(root.findtext(".//per-minute")), 40)
        self.assertEqual(float(root.find(".//sound").get("tempo")), 80)
        self.assertEqual(60 * 8 / data["bpm"], 6)

    def test_cut_time_keeps_bar_edges_but_changes_beat(self):
        for meter in ("2/2", "4/4"):
            with self.subTest(meter=meter):
                self.check_roundtrip(dict(meter=meter, bars=[0, 4, 8], bpm=194,
                                          notes=[("T", 57, 3.75, 4.5)]))

    def test_fractional_pickup_and_silent_parts(self):
        for meter, width in WIDTHS.items():
            with self.subTest(meter=meter):
                for upbeat in (0.25, 0.75, width - 0.25):
                    data = dict(meter=meter, bpm=87.123456, bars=[0, upbeat, upbeat + width],
                                notes=[("A", 61, 0, upbeat + width + 0.25),
                                       ("A", 61, upbeat, width), ("B", 38, upbeat + width, 1)])
                    root = self.check_roundtrip(data)
                    self.assertEqual(len(root.findall('.//measure[@implicit="yes"]')), 4)
                    self.assertEqual(len(root.findall('.//measure[@number="0"]')), 4)
                    self.assertIsNotNone(root.find(".//backup"))
                    self.assertIsNotNone(root.find(".//tie"))

    def test_overlap_accidentals_and_ties(self):
        data = dict(meter="4/2", bars=[0, 8, 16], bpm=108, notes=[
            ("S", 61, 0, 21.25), ("S", 61, 7.75, 10), ("S", 60, 0.25, 2),
            ("S", 63, 1.25, 18), ("B", 48, 8, 8), ("T", 50, 16, 8)])
        root = self.check_roundtrip(data)
        self.assertTrue({"sharp", "flat", "natural"} <= {e.text for e in root.findall(".//accidental")})
        self.assertEqual(to_xml(data), to_xml(dict(data, notes=list(reversed(data["notes"])))))

    def test_random_roundtrips(self):
        rng = random.Random(6416)
        for meter, width in WIDTHS.items():
            with self.subTest(meter=meter):
                notes = []
                for _ in range(64):
                    a = rng.randrange(width * 12)
                    b = rng.randint(a + 1, width * 12)
                    notes.append((rng.choice("SATB"), rng.randint(12, 127), a / 4, (b - a) / 4))
                self.check_roundtrip(dict(meter=meter, bars=[0, width, 2*width], bpm=103.5, notes=notes))

    def test_invalid_grid(self):
        base = dict(meter="4/2", bars=[0, 8], bpm=80, notes=[])
        for bad in (dict(meter="6/8"), dict(bars=[]), dict(bars=[0, 8, 12]),
                    dict(bars=[0, 0]), dict(bars=[0, 1.125]), dict(bpm=float("nan")),
                    dict(bpm=0), dict(bars=[1, 9]), dict(bars=[0, 10])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                to_xml(dict(base, **bad))

    def test_invalid_notes(self):
        for event in [("A", 61, 15, 1.25), ("A", 61, 0, 0), ("T", 12.5, 0, 1),
                      ("S", 11, 0, 1), ("S", 128, 0, 1), ("B", 88, 0, 0.125),
                      ("P", 60, 0, 1), ("B", 61, float("inf"), 1)]:
            with self.subTest(event=event), self.assertRaises(ValueError):
                to_xml(dict(meter="4/2", bars=[0, 8], bpm=80, notes=[event]))

    @unittest.skipUnless(find_spec("music21"), "music21 not available in this environment")
    def test_music21_meter_roundtrip(self):
        from music21 import converter, meter, stream
        for name, width in WIDTHS.items():
            with self.subTest(meter=name):
                pred = dict(meter=name, bars=[0, width], bpm=108,
                            notes=[(v, p, 0, width + 1) for v, p in zip("SATB", (72, 65, 57, 48))])
                score = converter.parseData(to_xml(pred).decode("utf-8"), format="musicxml")
                self.assertEqual(len(score.parts), 4)
                for part in score.parts:
                    measures = list(part.getElementsByClass(stream.Measure))
                    self.assertEqual([m.offset for m in measures], [0, width])
                    signatures = list(part.recurse().getElementsByClass(meter.TimeSignature))
                    self.assertEqual(signatures[0].ratioString, name)


if __name__ == "__main__":
    unittest.main()
