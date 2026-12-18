"""CT-Score v2. Offline training calibration, blind export and paired scoring."""

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import unittest
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V1 = HERE.parent / 'ct_score'
RUNS = ROOT / 'runs'
OLD = RUNS / 'ct-score-val01'
TR = RUNS / 'ct-score-train01'
SRC = RUNS / 'd201/val_greedy/result.json'
DECISION = ROOT / 'manifests/final/decision.json'
MODES = ('smoke', 'train', 'export', 'score')
sys.path[:0] = [str(HERE), str(V1), str(ROOT)]

from score_qa import inspect
from score_read import read_score
from score_metrics import compare, aggregate
from score_xml_v2 import to_xml
from meter_v2 import train, candidates, choose, decode, vote, OPTIONS
from train_source_v2 import load_training
from audit_v2 import audit


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    if not re.fullmatch('[0-9a-f]{64}', value):
        raise argparse.ArgumentTypeError('Expected a lowercase SHA-256 digest')
    return value


def regular(path):
    require(path.is_file() and path.resolve() == path, 'Missing or redirected artifact')
    return path


def sha(path):
    return hashlib.sha256(regular(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(regular(path).read_bytes())


def rows(path):
    return [json.loads(line) for line in regular(path).read_bytes().splitlines()]


def dump(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)


def code_digest(folder):
    manifest = regular(folder / 'SHA256SUMS')
    expected = {p.name for p in folder.glob('*.py')}
    for line in manifest.read_text().splitlines():
        pin, name = line.split('  ')
        require(name in expected and sha(folder / name) == digest(pin), 'Code digest mismatch')
        expected.remove(name)
    require(not expected, 'Incomplete code manifest')
    return sha(manifest)


def stage(mode):
    require(mode in MODES, 'Unknown stage')
    return RUNS / ('ct-score-v2-' + mode + '01')


def previous(mode, pins, args):
    folder = stage(mode)
    require(read(folder / 'stage.exit') == 0, 'Previous stage did not finish')
    report = folder / 'result.json'
    require(sha(report) == args.previous_sha256, 'Previous stage digest mismatch')
    state = read(report)
    require(
        state['mode'] == mode and all(state[k] == v for k, v in pins.items()),
        'Previous stage used different code or data',
    )
    return state


def v1_result(folder, mode, expected, pins):
    require(read(folder / 'stage.exit') == 0, 'Incomplete CT-Score v1 stage')
    require(sha(folder / 'result.json') == expected, 'CT-Score v1 report changed')
    state = read(folder / 'result.json')
    require(
        state['version'] == 'ct-score-v1'
        and state['mode'] == mode
        and state['manifest'] == pins['v1_code']
        and state['split'] == pins['split']
        and sha(folder / 'records.jsonl') == state['records_sha'],
        'Incompatible CT-Score v1 inventory',
    )
    return state


def smoke(deployment=False):
    tests = unittest.defaultTestLoader.discover(str(HERE), pattern='test_*_v2.py')
    result = unittest.TextTestRunner(verbosity=1).run(tests)
    require(result.wasSuccessful() and result.testsRun >= 29, 'Failed or missing unit tests')
    if deployment:
        require(not result.skipped, 'All checks including music21 must pass before calibration')
    return dict(tests=result.testsRun, skipped=len(result.skipped))


def calibration(folder, index, archive, pins, args):
    previous('smoke', pins, args)
    prior_report = v1_result(TR, 'train', args.v1_train_sha256, pins)
    prior = rows(TR / 'records.jsonl')
    assert len(prior) == len(index) == 792
    with zipfile.ZipFile(archive) as z:
        items = list(load_training(z, index, prior))
    assert len(items) == 151 and all(x['work'] == index[x['id']]['group_id'] for x in items)
    print('TRAIN_ONLY', len(items), Counter(x['meter'] for x in items))
    cfg, trees = train(items)
    assert cfg['meters'] == prior_report['inventory']['eligible_meters']
    model = folder / 'tables.npz'
    with model.open('xb') as f:
        np.savez_compressed(f, **trees)
    cfg.update(
        v1_train=args.v1_train_sha256,
        tables_sha=sha(model),
        inventory=sha(TR / 'records.jsonl'),
        midi_qpm={
            m: list(
                map(
                    float, np.percentile([x['qpm'] for x in items if x['meter'] == m], [10, 50, 90])
                )
            )
            for m in cfg['meters']
        },
    )
    print('CALIBRATION', json.dumps(cfg))
    return cfg


def export(folder, index, info, pins, args):
    cfg = previous('train', pins, args)
    table = stage('train') / 'tables.npz'
    assert sha(table) == cfg['tables_sha']
    with np.load(table, allow_pickle=False) as z:
        trees = {k: z[k] for k in z.files}
    assert len(trees) == cfg['trees']
    require(sha(SRC) == args.d2_sha256, 'D2 report changed')
    base = read(SRC)
    assert base['fold'] == 'val' and base['run'] == 'd201' and base['data'] == info
    require(
        base['arm'] == 'D2'
        and base['mode'] == 'aligned'
        and base['decoder'] == 'muscriptor-small'
        and base['decoding']['method'] == 'greedy'
        and base['seed'] == 6416
        and base['steps'] == 2000,
        'Expected frozen aligned D2 validation',
    )
    ids = [r['id'] for r in base['records']]
    require(
        len(set(ids)) == len(ids) == 98
        and len(index) == 101
        and len(base['excluded']) == 3
        and set(ids) <= set(index)
        and set(index) - set(ids) == set(base['excluded'])
        and all(index[i]['split'] == 'val' and i.isdecimal() for i in ids),
        'Unexpected validation coverage',
    )
    assert len({index[i]['group_id'] for i in ids}) == 97
    assert all(index[r['id']]['group_id'] == r['group'] for r in base['records'])
    # Extract only prediction events, never use labels or MIDI at inference.
    pending = [(r['id'], candidates(r['predictions'])) for r in base['records']]
    inputs = [a['x'] for _, a in pending if a is not None]
    x = np.concatenate(inputs) if inputs else np.empty((0, cfg['features']), dtype=np.float32)
    assert x.shape[1] == cfg['features'] and np.isfinite(x).all()
    scores = iter(vote(trees, x).reshape(-1, len(OPTIONS)))
    xml = folder / 'xml'
    xml.mkdir(mode=0o700)
    files = {}
    errors = {}
    reports = {}
    for sid, item in pending:
        assert sid.isdecimal()
        probs = next(scores) if item is not None else np.zeros(len(OPTIONS))
        best = int(choose(probs, cfg['prior']))
        pred = decode(item, best)
        entry = {k: v for k, v in pred.items() if k not in ('notes', 'bars')}
        reports[sid] = dict(
            entry,
            bar_count=len(pred['bars']),
            events=len(pred['notes']),
            votes=probs.tolist(),
            best=best,
        )
        try:
            p = xml / (sid + '.musicxml')
            with p.open('xb') as f:
                f.write(to_xml(pred))
            check = read_score(p.read_bytes(), {})
            assert check['meter'] == pred['meter'] and check['bars'] == pred['bars']
            assert sorted(check['notes']) == sorted(pred['notes'])
            files[sid] = sha(p)
        except (ValueError, AssertionError) as exc:
            errors[sid] = type(exc).__name__
    dump(folder / 'exports.json', dict(files=files, reports=reports, errors=errors))
    print(
        'BLIND_EXPORT',
        len(files),
        'failures',
        len(errors),
        'meter counts',
        Counter(a['meter'] for a in reports.values()),
    )
    return dict(
        d2=sha(SRC),
        train=sha(stage('train') / 'result.json'),
        exports=sha(folder / 'exports.json'),
        parsed=len(files),
        failures=len(errors),
        empty=sum(not x['events'] for x in reports.values()),
        out_of_range=sum(x.get('low_pitch_dropped', 0) for x in reports.values()),
    )


def score(folder, index, archive, pins, args):
    ex = previous('export', pins, args)
    source = stage('export')
    assert ex['train'] == sha(stage('train') / 'result.json') and ex['d2'] == sha(SRC)
    assert ex['exports'] == sha(source / 'exports.json')
    exports = read(source / 'exports.json')
    baseline = v1_result(OLD, 'val', args.v1_val_sha256, pins)
    require(
        baseline['d2'] == ex['d2'] and sha(OLD / 'exports.json') == args.v1_exports_sha256,
        'CT-Score v1 used different D2 input or exports',
    )
    old_inventory = read(OLD / 'exports.json')
    oldfiles = old_inventory['sha']
    old_errors = old_inventory['errors']
    require(
        set(exports['files']).isdisjoint(exports['errors'])
        and set(exports['files']) | set(exports['errors']) == set(exports['reports']),
        'Incomplete v2 export inventory',
    )
    before = rows(OLD / 'records.jsonl')
    assert set(exports['reports']) == (set(oldfiles) | set(old_errors)) == {r['id'] for r in before}
    assert len(before) == 98 and len(index) == 101
    after = []
    byid = {}
    comparison = Counter()
    with zipfile.ZipFile(archive) as z, (folder / 'records.jsonl').open('x') as stream:
        for row in before:
            sid = row['id']
            assert sid in index and index[sid]['split'] == 'val'
            rec, ref = inspect(z, index[sid])
            if ref is not None:
                old = OLD / 'xml' / (sid + '.musicxml')
                if sid in oldfiles:
                    assert sha(old) == oldfiles[sid]
                v1 = (
                    dict(meter='', bars=[], notes=[])
                    if sid in old_errors
                    else read_score(old.read_bytes(), {})
                )
                assert compare(ref, v1) == row['scores']
                row.update(
                    ref_bars=len(ref['bars']), pred_meter=v1['meter'], pred_bars=len(v1['bars'])
                )
                if sid in exports['errors']:
                    pred = dict(meter='', bars=[], notes=[])
                else:
                    p = source / 'xml' / (sid + '.musicxml')
                    assert sha(p) == exports['files'][sid]
                    pred = read_score(p.read_bytes(), {})
                rec.update(
                    scores=compare(ref, pred),
                    ref_bars=len(ref['bars']),
                    pred_bars=len(pred['bars']),
                    pred_meter=pred['meter'],
                )
                comparison[(ref['meter'], pred['meter'])] += 1
                byid[sid] = index[sid]['group_id']
            after.append(rec)
            stream.write(json.dumps(rec, allow_nan=False) + '\n')
    stats = audit(before, after, work_by_id=byid, draws=2000, seed=42)
    assert stats['coverage']['eligible'] == stats['coverage']['works'] == 19
    new = aggregate([r['scores'] for r in after if 'scores' in r])
    for version, summary in [('v1', baseline['score']), ('v2', new)]:
        for key in ['macro_onset_f1', 'macro_strict_f1', 'meter_correct', 'bar_count_mae']:
            assert math.isclose(stats['overall'][version][key], summary[key], abs_tol=1e-10)
    stats.update(
        new=new,
        v1_exports=args.v1_exports_sha256,
        baseline=sha(OLD / 'result.json'),
        blind=sha(source / 'result.json'),
        predictions=ex,
        records_sha=sha(folder / 'records.jsonl'),
        confusion=[(m, p, n) for (m, p), n in sorted(comparison.items())],
    )
    print('PAIRED', stats['coverage'], stats['overall']['delta'], stats['confusion'])
    return stats


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in MODES:
        sub = modes.add_parser(mode)
        sub.add_argument('--split-sha256', required=True, type=digest)
        if mode != 'smoke':
            sub.add_argument('--previous-sha256', required=True, type=digest)
        if mode == 'train':
            sub.add_argument('--v1-train-sha256', required=True, type=digest)
        if mode == 'export':
            sub.add_argument('--d2-sha256', required=True, type=digest)
        if mode == 'score':
            sub.add_argument('--v1-val-sha256', required=True, type=digest)
            sub.add_argument('--v1-exports-sha256', required=True, type=digest)
    return parser.parse_args(argv)


def run(args):
    require(
        __debug__
        and sys.flags.isolated
        and sys.flags.dont_write_bytecode
        and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and ROOT == Path.cwd(),
        'Run from project root on CPU with python -I -B',
    )
    os.umask(0o077)
    from protocol import protocol, CSV, ZIP

    lock = ROOT / 'gpu.lock'
    require(not lock.is_symlink(), 'Redirected project lock')
    with lock.open('a+') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not os.path.lexists(DECISION), 'Validation closed')
        start = time.monotonic()
        info = protocol()
        require(info['splits'] == args.split_sha256, 'Split digest mismatch')
        pins = dict(split=info['splits'], code=code_digest(HERE), v1_code=code_digest(V1))
        mode = args.mode
        dest = stage(mode)
        require(dest.resolve() == dest, 'Redirected output directory')
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        if mode == 'smoke':
            result = smoke(deployment=True)
        else:
            fold = 'train' if mode == 'train' else 'val'
            with CSV.open() as f:
                index = {r['song_id']: r for r in csv.DictReader(f) if r['split'] == fold}
            require(len(index) == (792 if fold == 'train' else 101), 'Unexpected fold size')
            if mode == 'train':
                result = calibration(dest, index, ZIP, pins, args)
            elif mode == 'export':
                result = export(dest, index, info, pins, args)
            else:
                result = score(dest, index, ZIP, pins, args)
            result['previous_sha256'] = args.previous_sha256
        require(
            protocol() == info
            and not os.path.lexists(DECISION)
            and code_digest(HERE) == pins['code']
            and code_digest(V1) == pins['v1_code'],
            'Data or code changed, or validation closed',
        )
        result.update(
            mode=mode,
            **pins,
            elapsed=time.monotonic() - start,
            versions={k: metadata.version(k) for k in ('numpy', 'scikit-learn', 'music21', 'mido')}
        )
        dump(dest / 'result.json', result)
        print('CT_SCORE_V2_OK', mode, sha(dest / 'result.json'), result['elapsed'])
        with (dest / 'stage.exit').open('x') as f:
            f.write('0\n')


if __name__ == '__main__':
    run(arguments())
