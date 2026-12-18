"""Read CT-Score v1 partwise MusicXML with an explicit SATB mapping.

The output is *written order*, measured in quarter notes from the beginning
of the first measure. No repeat expansion, transposition guesses, staff
splitting, or reconstruction of missing lyrics/notes. Use flags for gating
before computing a metric. Clef octave marks change the display. Only an
explicit MusicXML transpose changes the MIDI pitch of an encoded note.
"""
from collections import Counter
from fractions import Fraction as Q
import re
import xml.etree.ElementTree as ET


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _root(data):
    _require(isinstance(data, bytes) and 0 < len(data) <= 24 * 1024**2, 'xml_size')
    # Standard exported MusicXML includes a public DTD reference. ElementTree
    # does not resolve it. Disallow entity declarations and internal subsets.
    _require(b'\x00' not in data and not re.search(
        br'<!\s*(?:ENTITY\b|DOCTYPE\b[^>]*\[)', data, re.I), 'unsafe_xml')
    try:
        root = ET.fromstring(data)
    except (ET.ParseError, LookupError) as exc:
        raise ValueError('malformed_xml') from exc
    prefix = root.tag[:-len('score-partwise')]
    _require(root.tag == 'score-partwise' or (
        root.tag.endswith('}score-partwise') and prefix.startswith('{')), 'not_partwise')
    for e in root.iter():
        if prefix and e.tag.startswith(prefix):
            e.tag = e.tag[len(prefix):]
        _require(not e.tag.startswith('{'), 'mixed_xml_namespaces')
    return root


def _label(value):
    word = re.sub(r'[\s.\-_]+', '', str(value or '').lower())
    match = re.fullmatch(
        r'(soprano|sop|superius|sopran|alto|altus|alt|tenor|tenore|ten|bass|basso|bassus|[satb])'
        r'(?:[1-9]\d?|i{1,3}|iv|v|vi{1,3})?', word)
    return match[1][0].upper() if match else ''


def _families(parts, listed, manifest, flags):
    ids = [p.get('id') for p in parts]
    named = {p.get('id'): p for p in listed}
    _require(ids and all(ids) and len(set(ids)) == len(ids) == len(listed)
             and set(named) == set(ids), 'invalid_part_ids')
    # ACE has two source formats: some manifest IDs are the exact XML IDs,
    # others are human-readable labels. Require an unambiguous index in the
    # latter case, plus agreement of available role labels. Never infer a
    # family from pitch height, track order, or the missing fourth voice.
    rows = manifest.get('parts')
    if not manifest:
        data = {pid: {} for pid in ids}
    elif (not isinstance(rows, list) or len(rows) != len(ids)
          or not all(isinstance(row, dict) for row in rows)):
        flags.add('part_count_mismatch')
        return [''] * len(ids)
    elif {row.get('part_id') for row in rows} == set(ids):
        data = {row['part_id']: row for row in rows}
    else:
        idx = {str(row.get('part_index')): row for row in rows}
        if set(idx) != {str(i + 1) for i in range(len(ids))}:
            flags.add('part_index_mismatch')
            return [''] * len(ids)
        data = {p.get('id'): idx[str(i + 1)] for i, p in enumerate(listed)}
    result = []
    for pid in ids:
        xml, meta = named[pid], data[pid]
        hints = {_label(xml.findtext(k)) for k in ('part-name', 'part-abbreviation')} - {''}
        declared = {_label(meta.get(k)) for k in
                    ('voice_label', 'detected_voice', 'original_name', 'ace_part_name')} - {''}
        labels = hints | declared
        kind = str(meta.get('part_kind') or '').lower()
        if kind not in ('', 'voice', 'vocal'):
            flags.add('nonvocal')
            result.append('')
        elif len(labels) != 1 or (manifest and not declared):
            if len(labels) > 1:
                flags.add('role_conflict')
            result.append('')
        else:
            result.append(next(iter(labels)))
    return result


def _number(s, *, integer=False):
    _require(isinstance(s, str) and re.fullmatch(r'[+-]?\d{1,10}(?:\.\d{1,8})?', s.strip()),
             'invalid_number')
    value = Q(s.strip())
    _require(not integer or value.denominator == 1, 'noninteger_pitch_or_count')
    return int(value) if integer else value


def _time(elem):
    beats, units = elem.findall('beats'), elem.findall('beat-type')
    if elem.find('senza-misura') is not None:
        return '', Q(0)
    _require(len(beats) == len(units) == 1, 'unsupported_composite_meter')
    terms = [_number(s, integer=True) for s in (beats[0].text or '').split('+')]
    unit = _number(units[0].text, integer=True)
    _require(all(v > 0 for v in terms) and unit > 0, 'invalid_meter')
    return '+'.join(map(str, terms)) + '/' + str(unit), Q(4 * sum(terms), unit)


def _key(n, transpose):
    p = n.find('pitch')
    _require(p is not None, 'unpitched_note')
    step = 'CDEFGAB'.find(p.findtext('step', ''))
    _require(step >= 0 and len(p.findtext('step', '')) == 1, 'invalid_step')
    midi = (12 * (_number(p.findtext('octave'), integer=True) + 1)
            + (0, 2, 4, 5, 7, 9, 11)[step]
            + _number(p.findtext('alter', '0'), integer=True) + transpose)
    _require(0 <= midi <= 127, 'out_of_range')
    return midi


def _part(part, flags):
    div = None
    shift = 0
    meter, nominal = '', Q(0)
    measures = []
    for m in part.findall('measure'):
        cursor = width = Q(0)
        anchor = None
        events = []
        for elem in m:
            tag = elem.tag
            if tag == 'attributes':
                if elem.find('divisions') is not None:
                    div = _number(elem.findtext('divisions'))
                    _require(div > 0, 'invalid_divisions')
                if _number(elem.findtext('staves', '1'), integer=True) > 1:
                    flags.add('multiple_staves')
                for trans in elem.findall('transpose'):
                    flags.add('transpose')
                    _require(trans.find('double') is None, 'unsupported_doubling')
                    shift = (_number(trans.findtext('chromatic', '0'), integer=True)
                             + 12 * _number(trans.findtext('octave-change', '0'), integer=True))
                for t in elem.findall('time'):
                    old = meter
                    meter, nominal = _time(t)
                    if (old and meter != old) or cursor:
                        flags.add('meter_change')
                continue
            if tag not in ('note', 'backup', 'forward'):
                continue
            if elem.find('grace') is not None:
                flags.add('grace')
                anchor = None
                continue
            if elem.find('cue') is not None:
                flags.add('cue')
            if elem.find('time-modification') is not None or elem.find('notations/tuplet') is not None:
                flags.add('tuplet')
            if elem.findtext('staff', '1') != '1':
                flags.add('multiple_staves')
            _require(div is not None, 'missing_divisions')
            dur = _number(elem.findtext('duration')) / div
            _require(dur > 0, 'invalid_duration')
            voice = elem.findtext('voice', '1')
            if tag == 'backup':
                cursor -= dur
                _require(cursor >= 0, 'negative_cursor')
                anchor = None
                continue
            if tag == 'forward':
                cursor += dur
                width = max(width, cursor)
                anchor = None
                continue
            chord = elem.find('chord') is not None
            if chord:
                _require(anchor is not None and anchor[1] == voice, 'orphan_chord')
                onset = anchor[0]
                flags.add('polyphony')
            else:
                onset = cursor
                cursor += dur
                anchor = (onset, voice)
            width = max(width, onset + dur)
            if elem.find('rest') is not None or elem.find('cue') is not None:
                anchor = None
                continue
            pitch = _key(elem, shift)
            ties = {t.get('type') for t in (elem.findall('tie') or elem.findall('notations/tied'))}
            if 'continue' in ties:
                ties.update(('stop', 'start'))
            events.append((onset, dur, pitch, (elem.findtext('staff', '1'), voice, pitch),
                           'stop' in ties, 'start' in ties))
        if width == 0:
            flags.add('bar_mismatch')
        measures.append((width, meter, nominal, events))
    _require(measures, 'missing_measures')
    return measures


def _merge(part, bars, flags):
    # Maintain a separate tie chain per track/staff/logical voice/pitch.
    result, open_ties = [], {}
    for start, (_, _, _, events) in zip(bars, part):
        for on, dur, pitch, key, stop, begin in sorted(events, key=lambda e: e[0]):
            on += start
            prev = open_ties.pop(key, None)
            if prev is not None and stop and prev[1] + prev[2] == on:
                prev[2] += dur
                note = prev
            else:
                if stop or prev is not None:
                    flags.add('tie_error')
                note = [pitch, on, dur]
                result.append(note)
            if begin:
                open_ties[key] = note
    if open_ties:
        flags.add('tie_error')
    if any(a[1] + a[2] > b[1] for a, b in zip(result, result[1:])):
        flags.add('polyphony')
    return result


def read_score(xml_bytes, manifest_dict):
    """Return SATB note events, measure starts, initial meter, mappings and flags.

    Pass a complete manifest for a reference. Pass {} only for standalone
    scores whose explicit part labels are the sole authority. Any ambiguous
    role leaves the entire notes array empty. Structural ambiguity is flagged
    rather than silently quantizing, expanding, or shifting the score.
    """
    _require(isinstance(manifest_dict, dict), 'bad_manifest')
    root = _root(xml_bytes)
    parts = root.findall('part')
    flags = set()
    families = _families(parts, root.findall('part-list/score-part'), manifest_dict, flags)
    if '' in families:
        flags.add('unmapped')
    if len(families) != 4 or set(families) != set('SATB'):
        flags.add('multipart')
    if any(n > 1 for f, n in Counter(families).items() if f):
        flags.add('divisi')
    if (root.find('.//repeat') is not None or root.find('.//ending') is not None
            or any(set(e.attrib) & {'dacapo', 'dalsegno', 'tocoda', 'fine'}
                   for e in root.iter('sound'))):
        flags.add('repeat')
    if root.find('.//octave-shift') is not None:
        flags.add('octave_shift')
    tracks = [_part(p, flags) for p in parts]
    sizes = {len(track) for track in tracks}
    if len(sizes) != 1:
        flags.add('bar_mismatch')
    bars, current = [], Q(0)
    meter = tracks[0][0][1]
    if not meter:
        flags.add('meter_missing')
    for i in range(max(sizes)):
        ms = [p[i] for p in tracks if i < len(p)]
        bars.append(current)
        width = max(m[0] for m in ms)
        if len({m[:3] for m in ms}) > 1:
            flags.add('bar_mismatch')
        expected = ms[0][2]
        if not i and width < expected:
            flags.add('pickup')
        elif expected and width != expected:
            if i + 1 != max(sizes) or width > expected:
                flags.add('bar_mismatch')
            else:
                flags.add('short_final')
        current += width or expected
    notes, counts = [], []
    for label, track in zip(families, tracks):
        events = _merge(track, bars, flags)
        counts.append(len(events))
        if not events:
            flags.add('empty_part')
        if 'unmapped' not in flags:
            notes.extend((label, pitch, float(on), float(dur)) for pitch, on, dur in events)
    notes.sort(key=lambda e: (e[2], e[0], e[1], e[3]))
    return dict(notes=notes, meter=meter, bars=[float(b) for b in bars],
                flags=sorted(flags), part_families=families,
                part_note_counts=counts, duration_quarters=float(current))
