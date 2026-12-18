"""CT-Score v1. Training inventory or frozen D2 synthetic validation only."""
import argparse
import csv
import fcntl
from importlib import metadata
import json
import os
from pathlib import Path
import re
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DECISION = ROOT / 'manifests/final/decision.json'
sys.path[:0] = [str(HERE), str(ROOT)]

from frontend import checksum
from metrics import _counts
from protocol import ZIP, CSV, RUNS, must, protocol, read
from score_decode import decode, to_xml
from score_metrics import aggregate, compare
from score_qa import inspect, summary
from score_read import read_score


def write(path, raw):
    with path.open('xb') as stream:
        stream.write(raw)


def dump(path, data):
    write(path, json.dumps(data, allow_nan=False).encode())


def digest(value):
    if not re.fullmatch('[0-9a-f]{64}', value):
        raise argparse.ArgumentTypeError('expected a lowercase SHA-256 digest')
    return value


def code_digest():
    manifest = HERE / 'SHA256SUMS'
    expected = {p.name for p in HERE.glob('*.py')}
    for line in manifest.read_text().splitlines():
        sha, name = line.split('  ')
        must(name in expected and checksum(HERE / name) == digest(sha), 'score code changed')
        expected.remove(name)
    must(not expected, 'incomplete score code manifest')
    return checksum(manifest)


def midi_scores(samples):
    out = {}
    for v in 'SATB':
        out[v] = {}
        for tag in ('onset', 'offset'):
            out[v][tag] = _counts(*(sum(s['scores']['per_family'][v][tag][key] for s in samples)
                                     for key in ('reference', 'estimated', 'tp')))
    return dict(per_family=out, macro_onset=sum(out[f]['onset']['f1'] for f in 'SATB') / 4,
                macro_offset=sum(out[f]['offset']['f1'] for f in 'SATB') / 4)


def validation_inputs(rows, info, manifest, expected_d2):
    prior = RUNS / 'ct-score-train01'
    must(prior.resolve() == prior and (prior / 'stage.exit').read_text().strip() == '0',
         'complete the training inventory first')
    qa = read(prior / 'result.json')
    must(qa['mode'] == 'train' and qa['manifest'] == manifest and qa['split'] == info['splits']
         and qa['inventory']['n'] == 792 and qa['inventory']['status']['eligible'] == 151
         and checksum(prior / 'records.jsonl') == qa['records_sha'], 'training inventory changed')

    source = RUNS / 'd201/val_greedy/result.json'
    must(source.resolve() == source and checksum(source) == expected_d2, 'D2 report changed')
    base = read(source)
    must(base['data'] == info and base['fold'] == 'val' and base['run'] == 'd201'
         and base['arm'] == 'D2' and base['mode'] == 'aligned'
         and base['decoder'] == 'muscriptor-small' and base['decoding']['method'] == 'greedy'
         and base['seed'] == 6416 and base['steps'] == 2000, 'expected the registered D2 run')
    items = {r['id']: r for r in base['records']}
    must(len(items) == len(base['records']) == 98 and len({r['group'] for r in items.values()}) == 97
         and items.keys() <= rows.keys() and set(rows) - set(items) == set(base['excluded'])
         and len(base['excluded']) == 3, 'unexpected validation coverage')
    must(all(i.isdecimal() and rows[i]['split'] == 'val' and rows[i]['group_id'] == item['group']
             for i, item in items.items()), 'work or split mismatch')
    return items


def blind_export(items, folder, out):
    """Use only predicted events. Round-trip all estimates before opening reference scores."""
    scores = folder / 'xml'
    scores.mkdir(mode=0o700)
    estimates, files, errors = {}, {}, {}
    parsed = empty = dropped = 0
    for sid, record in items.items():
        pred = decode(record['predictions'])
        dropped += pred['low_pitch_dropped']
        try:
            path = scores / (sid + '.musicxml')
            write(path, to_xml(pred))
            files[sid] = checksum(path)
            check = read_score(path.read_bytes(), {})
            assert check['meter'] == pred['meter'] and check['bars'] == pred['bars']
            assert sorted(check['notes']) == sorted(pred['notes'])
            estimates[sid] = check
            parsed += 1
        except (ValueError, AssertionError) as ex:
            estimates[sid] = dict(notes=[], meter='', bars=[])
            errors[sid] = type(ex).__name__ + ': ' + str(ex)[:90]
        empty += int(not estimates[sid]['notes'])
    out.update(exports=len(files), parsed=parsed, failures=len(errors), empty=empty, out_of_range=dropped)
    dump(folder / 'exports.json', dict(sha=files, errors=errors))
    print('BLIND_EXPORT', len(items), len(files), parsed, empty, dropped)
    return estimates, errors


def run(mode, expected_split, expected_d2):
    start = time.perf_counter()
    info = protocol()
    must(info['splits'] == expected_split, 'unregistered split')
    with CSV.open() as stream:
        rows = {r['song_id']: r for r in csv.DictReader(stream) if r['split'] == mode}
    must(len(rows) == (792 if mode == 'train' else 101), 'unexpected split size')
    manifest = code_digest()
    packages = ('numpy', 'mido', 'torch', 'scipy', 'soundfile')
    out = dict(mode=mode, version='ct-score-v1', manifest=manifest, split=info['splits'],
               environment={k: metadata.version(k) for k in packages})
    if mode == 'val':
        items = validation_inputs(rows, info, manifest, expected_d2)
        rows = {i: rows[i] for i in items}
        out['d2'] = expected_d2

    folder = RUNS / ('ct-score-' + mode + '01')
    must(folder.resolve() == folder, 'redirected output directory')
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    if mode == 'val':
        estimates, errors = blind_export(items, folder, out)

    records, comparisons, used = [], [], []
    with zipfile.ZipFile(ZIP) as z, (folder / 'records.jsonl').open('x') as stream:
        for sid in sorted(rows, key=int):
            rec, ref = inspect(z, rows[sid])
            records.append(rec)
            if mode == 'val' and ref is not None:
                rec['scores'] = compare(ref, estimates[sid])
                comparisons.append(rec['scores'])
                used.append(items[sid])
            stream.write(json.dumps(rec, allow_nan=False) + '\n')
    out['inventory'] = summary(records)
    must(protocol() == info and code_digest() == manifest and not os.path.lexists(DECISION),
         'protocol or code changed, or selection is closed')
    if mode == 'val':
        must(comparisons and len(comparisons) == out['inventory']['status']['eligible'],
             'no eligible references or incomplete scoring')
        out['score'] = aggregate(comparisons)
        out['midi_same_subset'] = midi_scores(used)
        out['works'] = len({x['group'] for x in used})
        out['scored_failed_exports'] = sum(x['id'] in errors for x in used)
        print('SCORE', len(comparisons), out['score']['macro_strict_f1'], out['score']['macro_onset_f1'])
    print('QA', out['inventory'])
    out['records_sha'] = checksum(folder / 'records.jsonl')
    out['elapsed'] = time.perf_counter() - start
    dump(folder / 'result.json', out)
    print('CT_SCORE_OK', mode, checksum(folder / 'result.json'))
    write(folder / 'stage.exit', b'0\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'val'))
    parser.add_argument('--split-sha256', required=True, type=digest)
    parser.add_argument('--d2-sha256', type=digest)
    args = parser.parse_args()
    if (args.mode == 'val') != bool(args.d2_sha256):
        parser.error('--d2-sha256 is required for val and forbidden for train')
    must(__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode
         and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and ROOT == Path.cwd(),
         'run from project root on CPU with python -I -B')
    os.umask(0o077)
    lock = ROOT / 'gpu.lock'
    must(not lock.is_symlink(), 'redirected project lock')
    with lock.open('a+') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        must(not os.path.lexists(DECISION), 'validation closed')
        run(args.mode, args.split_sha256, args.d2_sha256)


if __name__ == '__main__':
    main()
