"""E1 paired control timing and training. One supervised stage per invocation.

Use the verified project root, an idle GPU and reviewed reference hashes.
See README.md for prerequisites and the required stage wrappers.
"""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / 'runs'
LOG = RUNS / 'e1-duo'
GUARDS = {
    'guard.py': '92e7eeff277823e3fd21417296d42bab0f628299efe5b46946bf274b31319757',
    'limits.py': '475f997e7039763e1a6572010ea40eb75e5618ed022249ff92c696fd1af52e9e',
}
for filename, expected in GUARDS.items():
    p = HERE / filename
    if p.resolve() != p or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError('unexpected E1 guard')
sys.path.insert(0, str(HERE))
import guard
from guard import check, digest, read, readable, save
from limits import caps, faster

PAIRS = {'c2unmasked': 'd2mixture', 'd2shifted': 'd2anonymous'}
IDS = {'c2unmasked': '7', 'd2mixture': '4', 'd2shifted': '5', 'd2anonymous': '6'}
# Expected hashes come from independent, previously reviewed local records.
# Missing pins are rejected at admission. Synthetic tests need no pins.
BASE = {k: os.environ.get('CHOIRTRACE_E1_' + k.upper()) for k in ('c2', 'd2')}
SPLIT = os.environ.get('CHOIRTRACE_E1_SPLIT')
CLIPS = os.environ.get('CHOIRTRACE_E1_CLIPS')
STAGES = ('solo', 'trial', 'main')


def names(stage, lead):
    check(lead in IDS and stage in STAGES, 'unsupported E1 stage or arm')
    if stage == 'solo':
        return [lead]
    check(lead in PAIRS, 'use the registered lead')
    return [lead, PAIRS[lead]]


def folder(stage, lead):
    names(stage, lead)
    return LOG / f'{stage}-{lead}'


def args_for(arm, stage):
    check(arm in IDS, 'unsupported arm')
    number, steps, accum = {
        'pilot': ('01', 2, 1), 'long': ('02', 100, 2),
        'solo': ('03', 20, 2), 'trial': ('04', 20, 2), 'main': (None, 2000, 2)
    }[stage]
    run = arm + '01' if number is None else arm[:2] + 'smoke' + IDS[arm] + number
    return argparse.Namespace(run=run, arm=arm[:2].upper(), control=arm[2:],
                              seed=6416, steps=steps, accum=accum,
                              limit=0 if number is None else 8, weight=.05, lr=.0002)


def stamp():
    required = [SPLIT, CLIPS, *BASE.values()]
    for key in ('SUMMARY', 'AUDIT'):
        required.append(os.environ.get('CHOIRTRACE_E1_' + key))
    check(all(re.fullmatch('[0-9a-f]{64}', value or '') for value in required),
          'set the six reviewed CHOIRTRACE_E1_* SHA-256 pins')
    baseline, cache = guard.seal()
    check(baseline['launcher'] == list(GUARDS.values()), 'guard sources changed')
    check(baseline['data']['splits'] == SPLIT
          and baseline['data']['summary'] == os.environ['CHOIRTRACE_E1_SUMMARY']
          and cache.parent == ROOT / 'cache' and cache.resolve() == cache
          and baseline['audit'] == os.environ['CHOIRTRACE_E1_AUDIT'], 'wrong training index')
    check(HERE.resolve() == HERE and LOG.resolve() == LOG, 'redirected private record')
    check(read(cache / 'audit.json')['songs'] == 732, 'training QA mismatch')
    return dict(baseline, e1=digest(HERE / 'e1.py')), cache


def rows(run):
    path = readable(RUNS / run / 'steps.jsonl')
    with path.open() as f:
        return [json.loads(line) for line in f]


def verify_done(run):
    path = RUNS / run
    cfg = read(path / 'config.json')
    status = read(path / 'status.json')
    check(cfg['run'] == run and status['step'] == cfg['steps'] and status['state'] == 'done'
          and status['checkpoint'] == digest(path / 'latest.pt'), 'unverified ' + run)
    return cfg, status


def reference(arm, stage, seal):
    label = arm[:2]
    suffix = {'pilot': 'smoke01', 'long': 'smoke301', 'main': '01'}.get(stage, 'smoke101')
    run = label + suffix
    cfg, status = verify_done(run)
    args = args_for(arm, stage)
    check(cfg['code'] == seal['source'] and cfg['data'] == seal['data']
          and cfg['arm'] == args.arm and cfg['control'] == cfg['mode'] == 'aligned'
          and cfg['decoder'] == 'muscriptor-small' and cfg['rank'] == 8
          and cfg['smoke'] == bool(args.limit) and cfg['steps'] == args.steps
          and cfg['limit'] == args.limit and cfg['accum'] == args.accum
          and cfg['lr'] == args.lr and cfg['weight'] == args.weight and cfg['seed'] == 6416,
          'reference parameters changed')
    if stage == 'main':
        check(status['checkpoint'] == BASE[label] and cfg['songs'] == 659
              and cfg['clips'] == 15056 and cfg['clip_sha'] == CLIPS, 'wrong core reference')
    else:
        check(cfg['songs'] == 5 and cfg['clips'] == 138, 'wrong pilot reference')
    return cfg, rows(run)


def training_ids():
    p = ROOT / 'manifests/final/splits.csv'
    check(digest(p) == SPLIT, 'unexpected split')
    with p.open() as f:
        ids = {r['song_id'] for r in csv.DictReader(f) if r['split'] == 'train'}
    check(len(ids) == 792 and all(s.isdecimal() for s in ids), 'invalid train partition')
    return ids


def check_rows(args, actual, expected, allowed):
    check(len(actual) == len(expected) == args.steps, 'missing training steps')
    clips = []
    for i, (row, ref) in enumerate(zip(actual, expected), 1):
        check(row['step'] == ref['step'] == i and row['steps'] == args.steps
              and row['lr'] == ref['lr'] and row['tokens'] == ref['tokens'] > 0
              and row['crops'] == ref['crops'] and len(row['crops']) == args.accum,
              f'wrong step, crop, token count or learning rate at {i}')
        check(all(math.isfinite(row[k]) and row[k] > 0
                  for k in ('loss', 'event', 'jepa', 'norm', 'lr', 'peak_mib', 'seconds')),
              'invalid objective, gradient or timing')
        if i == 1:
            check(row['event'] == ref['event'], 'different first event loss')
        for sid, start, size, voice in row['crops']:
            check(sid in allowed and type(start) is int and start >= 0 and start % 120000 == 0
                  and type(size) is int and 24000 <= size <= 120000
                  and re.fullmatch(r'S[123]|A[12]|T[1-5]|B[12]', voice), 'invalid crop')
            clips.append([sid, start, size, voice])
    return clips


def code_hash(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def record(arm, stage, seal):
    args = args_for(arm, stage)
    path = RUNS / args.run
    cfg, status = verify_done(args.run)
    ref, schedule = reference(arm, stage, seal)
    check(cfg == dict(ref, **vars(args), mode=args.control), 'parameters differ beyond control')
    actual = rows(args.run)
    clips = check_rows(args, actual, schedule, training_ids())
    check(all(status[k] == v for k, v in actual[-1].items()), 'inconsistent final status')
    return dict(name=args.run, checkpoint=status['checkpoint'], clip_sha=cfg['clip_sha'],
                allocated=status['peak_mib'], crops=code_hash(clips),
                tokens=code_hash([r['tokens'] for r in actual]), event0=actual[0]['event'],
                draws=len(clips), effective_seconds=sum(c[2] for c in clips) / 24000,
                hashes={n: digest(path/n) for n in ('config.json', 'status.json', 'steps.jsonl')})


def check_exit(label):
    check(readable(RUNS/label/'stage.exit').read_text().strip() == '0', 'missing stage success ' + label)


def prerequisites(arm, seal):
    check_exit('job-c2anonymous01')
    prior = ['c2anonymous01']
    if arm in ('d2shifted', 'd2anonymous'):
        prior += ['c2unmasked01', 'd2mixture01']
    for run in prior:
        cfg, _ = verify_done(run)
        check(cfg['steps'] == 2000 and not cfg['smoke'] and cfg['data'] == seal['data']
              and cfg['code'] == seal['source'], 'incomplete previous E1 stage')
    for stage, marker in [('pilot', 'TRAIN_DIAGNOSTIC_END'), ('long', 'DONE')]:
        name = args_for(arm, stage).run
        paths = [name, 'job-'+name, 'diag-'+name]
        if stage == 'long' and not any(os.path.lexists(RUNS/p) for p in paths):
            continue
        check_exit('job-'+name)
        check_exit('diag-'+name)
        check(marker in readable(RUNS/('diag-'+name)/'stage.log').read_text().splitlines(),
              'diagnostic missing end marker')
        record(arm, stage, seal)


def fingerprint(path):
    st = path.lstat()
    check(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size > 0
          and not st.st_mode & 0o077 and st.st_uid == os.getuid()
          and path.resolve(strict=True) == path, 'unsafe cache entry')
    return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def catalogue(cache, clips, allowed):
    """All scheduled QA and MERT entries must be present in the E1 serial cache.

    Mirror d2.data.fetch's A/B-first lookup. Fingerprints detect replacement
    or edits. The data reader itself validates the loaded tensors each time.
    """
    files = {cache / 'qa' / (sid + '.json') for sid in allowed}
    for sid, start, _, voice in clips:
        base = start - start % 720000
        original = cache / 'features' / sid
        extra = cache / 'd2-v1' / sid
        for first, fallback in [(f'{base}.npz', f'{base}_mix.npy'),
                                (f'{base}_{voice}.npy', f'{base}_{voice}.npy')]:
            path = original / first
            if not os.path.lexists(path):
                path = extra / fallback
            files.add(path)
    listing = [(str(p.relative_to(cache)), fingerprint(p)) for p in sorted(files)]
    return dict(entries=len(files), metadata_sha256=code_hash(listing))


def schedule(arms, stage, seal, cache):
    allowed, all_clips = training_ids(), []
    for arm in arms:
        _, ref = reference(arm, stage, seal)
        clips = check_rows(args_for(arm, stage), ref, ref, allowed)
        if all_clips:
            check(clips == all_clips, 'paired reference crops differ')
        all_clips = clips
    return all_clips, catalogue(cache, all_clips, allowed)


def read_only_cache(trainer, cache):
    # Child-only I/O guards. get_index normally rewrites an identical audit
    # after a full index read. Require equality and retain the sealed file.
    def verify(path, value):
        check(path == cache / 'audit.json' and read(path) == value, 'missing or changed QA')
    def no_fill(*args, **kwargs):
        raise ValueError('cold serial MERT entry, no concurrent writes allowed')
    trainer.data.crops.write_json = verify
    trainer.data._save = no_fill


def compare_runs(actual, solo):
    check(all(actual[k] == solo[k] for k in
              ('clip_sha', 'crops', 'tokens', 'event0', 'draws', 'effective_seconds')),
          'trial and solo schedules or initialization differ')


def eligible(solos, trial):
    for arm, solo in solos.items():
        compare_runs(trial['metrics'][arm]['run'], solo['metrics'][arm]['run'])
    times = [solo['seconds'] for solo in solos.values()]
    return bool(trial['clean'] and trial['warm'] and trial['min_free'] >= 4096
                and faster(times, trial['seconds']))


def past(stage, lead, seal, expected_cache):
    path = folder(stage, lead)
    check_exit(f'op-e1-{stage}-{lead}')
    result = read(path / 'complete.json')
    check(result['stage'] == stage and result['arms'] == names(stage, lead)
          and result['stamp'] == seal and result['cache'] == expected_cache
          and result['warm'] and result['clean'] and result['min_free'] >= 4096
          and not os.path.lexists(path / 'review.json'), 'changed or unsafe timing')
    for arm in result['arms']:
        m = result['metrics'][arm]
        check(read(path / (arm + '.exit')) == 0 and m['run'] == record(arm, stage, seal)
              and m['log_sha256'] == digest(path / (arm + '.log')), 'changed child result')
        original = read(path / (arm + '.json'))
        check(all(original[k] == m[k] for k in ('start','end','run','reserved','free'))
              and original['pid_peak'] <= m['pid_peak'], 'altered timing record')
    events = list(result['metrics'].values())
    check(result['seconds'] == max(m['end'] for m in events)-min(m['start'] for m in events),
          'changed measurement span')
    return result


def specifications(stage, lead, seal, cache, free):
    arms = names(stage, lead)
    plan = dict(arms=arms, stage=stage, stamp=seal, initial_free=free,
                reserved=[], pid_peak=[], caps=[12288], parent=os.getpid())
    if stage == 'solo':
        return plan
    _, short_cache = schedule(arms, 'trial', seal, cache)
    solos = {a: past('solo', a, seal, short_cache) for a in arms}
    trial = None
    if stage == 'main':
        trial = past('trial', lead, seal, short_cache)
        check(trial['qualified'] and eligible(solos, trial), 'timing did not qualify, use serial')
    for a in arms:
        measurements = [solos[a]['metrics'][a]]
        if trial is not None:
            measurements.append(trial['metrics'][a])
        for k in ('reserved', 'pid_peak'):
            plan[k].append(max(m[k] for m in measurements))
    plan['caps'] = caps(plan['reserved'], plan['pid_peak'], free)
    plan['solo_seconds'] = {a: solos[a]['seconds'] for a in arms}
    return plan


def child(op, arm, fd):
    guard.check_fd(fd)
    plan = read(op / 'plan.json')
    stage = plan['stage']
    check(op == folder(stage, plan['arms'][0]) and plan['arms'] == names(stage, plan['arms'][0])
          and arm in plan['arms'] and os.getppid() == plan['parent'], 'invalid child')
    seal, cache = stamp()
    check(seal == plan['stamp'], 'project state changed')
    import torch
    from d2 import train as trainer
    read_only_cache(trainer, cache)
    args = args_for(arm, stage)
    cap = plan['caps'][plan['arms'].index(arm)]
    observed = {}

    @contextlib.contextmanager
    def device():
        guard.check_fd(fd)
        check(torch.cuda.is_available() and torch.cuda.device_count() == 1
              and '5090' in torch.cuda.get_device_name(0), 'wrong GPU')
        free, total = torch.cuda.mem_get_info(0)
        check(free >= 16*2**30 and 0 < cap <= 12288, 'unsafe device memory')
        torch.cuda.set_per_process_memory_fraction(min(.40, cap*2**20/total), 0)
        torch.cuda.reset_peak_memory_stats(0)
        try:
            yield torch.device('cuda:0')
        finally:
            free, pids = guard.snapshot()
            observed.update(reserved=torch.cuda.max_memory_reserved(0)/2**20,
                            pid_peak=pids.get(os.getpid(), 0), free=free)

    train_loop = trainer.optimize
    def timed(net, cfg, run, batches, cuda):
        ref, _ = reference(arm, stage, seal)
        check(cfg == dict(ref, **vars(args), mode=args.control), 'launch parameters changed')
        torch.cuda.synchronize()
        save(op / (arm+'.ready'), {'pid': os.getpid()})
        deadline = time.monotonic() + 600
        while not (op / 'go').is_file():
            check(os.getppid() == plan['parent'] and not (op / 'abort').exists()
                  and time.monotonic() < deadline, 'pre-training admission withdrawn')
            time.sleep(.05)
        observed['start'] = time.monotonic()
        status = train_loop(net, cfg, run, batches, cuda)
        torch.cuda.synchronize()
        observed['end'] = time.monotonic()
        return status

    trainer.gpu = device
    trainer.optimize = timed
    trainer.train(args)
    observed['run'] = record(arm, stage, seal)
    save(op / (arm+'.json'), observed)


def launch(op, arm, fd):
    work = op / arm
    work.mkdir(mode=0o700)
    env = dict(os.environ)
    for name in ('TMPDIR','TRITON_CACHE_DIR','CUDA_CACHE_PATH','NUMBA_CACHE_DIR','MPLCONFIGDIR'):
        directory = work / name
        directory.mkdir(mode=0o700)
        env[name] = str(directory)
    with (op / (arm+'.log')).open('xb') as f:
        return subprocess.Popen([sys.executable, '-I', '-B', '-u', str(HERE/'e1.py'),
                                 '_child', str(op), arm, str(fd)], pass_fds=(fd,),
                                stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                env=env, cwd=ROOT)


def ready_budget(plan, free, pids, ids):
    extras = [1024]
    if len(ids) == 2:
        extras = [max(1024, math.ceil(b-a)) for a, b in zip(plan['reserved'], plan['pid_peak'])]
    check(len(ids) == len(plan['arms']) == len(extras) == len(plan['caps']), 'unexpected lanes')
    growth = sum(max(0, cap+extra-pids[pid]) for pid, cap, extra in zip(ids, plan['caps'], extras))
    check(free-growth >= 4096, 'loaded lanes leave less than 4 GiB spare')


def execute(op, plan, fd, baseline, sessions, verify_cache):
    procs = {}
    peaks = {arm: 0 for arm in plan['arms']}
    low, clean = plan['initial_free'], True
    try:
        for arm in plan['arms']:
            guard.real_host()
            check(guard.live_preflight() == sessions, 'new session appeared before launch')
            free, pids = guard.snapshot()
            guard.gate(free, pids, [p.pid for p in procs.values()], baseline, plan)
            low = min(low, free)
            proc = launch(op, arm, fd)
            procs[arm] = proc
            guard.wait_for(op / (arm+'.ready'), procs.values())
            check(read(op / (arm+'.ready'))['pid'] == proc.pid, 'wrong process')
        verify_cache()
        check(guard.live_preflight() == sessions, 'new session appeared before start')
        guard.real_host()
        free, pids = guard.snapshot()
        low = min(low, free)
        ids = [p.pid for p in procs.values()]
        check(guard.background(pids, ids) == baseline and all(pid in pids for pid in ids),
              'GPU ownership changed before start')
        ready_budget(plan, free, pids, ids)
        check(all(p.poll() is None for p in procs.values()), 'missing child')
        save(op / 'go', {'started': time.time()})
        while any(p.poll() is None for p in procs.values()):
            free, pids = guard.snapshot()
            low = min(low, free)
            for arm, p in procs.items():
                peaks[arm] = max(peaks[arm], pids.get(p.pid, 0))
            if free < 4096 or sorted(set(pids) - set(ids)) != baseline:
                if clean:
                    save(op / 'review.json', {'observed_free': free, 'check_other_work': True})
                    print('Resource change. Review before any further launch.', flush=True)
                clean = False
            time.sleep(.5)
    finally:
        if not (op / 'go').exists():
            save(op / 'abort', {'no_training': True})
        # Never stop or replace a sibling, even on error.
        for arm, proc in procs.items():
            save(op / (arm+'.exit'), proc.wait())
    check(all(proc.returncode == 0 for proc in procs.values()), 'review child logs and exits')
    metrics = {a: read(op / (a+'.json')) for a in procs}
    for arm, m in metrics.items():
        m['log_sha256'] = digest(op / (arm+'.log'))
        m['pid_peak'] = max(peaks[arm], m['pid_peak'])
        low = min(low, m['free'])
        check(m['end'] > m['start'] and m['pid_peak'] >= m['reserved'] >= m['run']['allocated'] > 0,
              'invalid measurement')
    wall = max(m['end'] for m in metrics.values()) - min(m['start'] for m in metrics.values())
    check(max(m['start'] for m in metrics.values()) < min(m['end'] for m in metrics.values()),
          'no optimizer overlap')
    return dict(metrics=metrics, min_free=low, seconds=wall, clean=clean and low >= 4096)


def supervise(stage, lead, preview=False):
    guard.real_host()
    with guard.hold(guard.LOCK) as fd:
        guard.check_fd(fd)
        seal, cache = stamp()
        arms = names(stage, lead)
        op = folder(stage, lead)
        check(not os.path.lexists(op), 'stage already attempted')
        for arm in arms:
            check(not os.path.lexists(RUNS / args_for(arm, stage).run)
                  and not os.path.lexists(RUNS / (arm+'01'))
                  and not os.path.lexists(RUNS / ('job-'+arm+'01')), 'occupied run ID')
            prerequisites(arm, seal)
        clips, inventory = schedule(arms, stage, seal, cache)
        free, pids = guard.snapshot()
        baseline = guard.background(pids, [])
        plan = specifications(stage, lead, seal, cache, free)
        plan['cache'] = inventory
        guard.gate(free, pids, [], baseline, plan)
        if preview:
            print(json.dumps(dict(preview=True, arms=arms, runs=[args_for(a,stage).run for a in arms],
                                  cache=inventory, caps=plan['caps'], initial_free=free)))
            return
        def verify_cache():
            check(inventory == catalogue(cache, clips, training_ids()), 'training cache changed')
        op.mkdir(mode=0o700, parents=True, exist_ok=False)
        save(op / 'plan.json', plan)
        start = time.monotonic()
        outcome = execute(op, plan, fd, baseline, guard.live_preflight(), verify_cache)
        outcome['launch_to_exit'] = time.monotonic() - start
        check(stamp()[0] == seal, 'source, QA or split changed')
        verify_cache()
        outcome['warm'] = True
        if stage == 'trial':
            solos = {a: past('solo', a, seal, inventory) for a in arms}
            seconds = sum(s['seconds'] for s in solos.values())
            outcome['speedup'] = seconds/outcome['seconds']
            outcome['saved_fraction'] = 1-outcome['seconds']/seconds
            outcome['qualified'] = eligible(solos, outcome)
        save(op / 'complete.json', dict(plan, **outcome))
        print(json.dumps(outcome, allow_nan=False), flush=True)


def main():
    os.umask(0o077)
    if sys.argv[1:2] == ['_child']:
        _, _, op, arm, fd = sys.argv
        child(Path(op), arm, int(fd))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('lead', choices=list(IDS))
    parser.add_argument('--preview', action='store_true', help='verify admission under lock, launch nothing')
    args = parser.parse_args()
    supervise(args.stage, args.lead, args.preview)


if __name__ == '__main__':
    main()
