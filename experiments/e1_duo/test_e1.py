"""CPU-only, synthetic fixture tests. No audio, model imports or scheduler access."""
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1
from e1 import guard

A, B = 'c2unmasked', 'd2mixture'


def child():
    _, _, wd, arm, fd, lock, failure = sys.argv
    op = Path(wd)
    guard.LOCK = Path(lock)
    guard.check_fd(int(fd))
    e1.save(op / (arm+'.ready'), dict(pid=os.getpid()))
    deadline = time.monotonic()+10
    while not (op / 'go').exists():
        if (op / 'abort').exists() or time.monotonic() > deadline:
            return 2
        time.sleep(.01)
    if failure == arm:
        return 3
    start = time.monotonic()
    time.sleep(.25)
    e1.save(op / (arm+'.json'), dict(start=start, end=time.monotonic(), free=17000,
                                     pid_peak=4700, reserved=4000, run={'allocated':3800}))
    return 0


class TestE1(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.umask, os.umask(0o077))
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.temp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=e1.HERE))).resolve()
        stack.enter_context(patch.object(guard, 'LOCK', self.temp/'lock'))
        stack.enter_context(patch.object(e1, 'RUNS', self.temp/'runs'))
        stack.enter_context(patch.object(e1, 'LOG', self.temp/'logs'))
        self.plan = dict(arms=[A,B], caps=[7168,7168], initial_free=24192,
                         reserved=[4000,4000], pid_peak=[4700,4700])
        self.keys = dict(clip_sha='abc',crops='ccc',tokens='eee',event0=1.2,
                         draws=40,effective_seconds=190)
        self.solos = {a: dict(seconds=10, metrics={a: dict(run=copy.copy(self.keys),reserved=4000,
                                                           pid_peak=4700)}) for a in (A,B)}
        self.trial = dict(clean=True, warm=True, min_free=4096, seconds=19, qualified=True,
                          metrics={a: copy.deepcopy(self.solos[a]['metrics'][a]) for a in (A,B)})

    def test_pins(self):
        data = {'splits': '0'*64, 'summary': '1'*64}
        baseline = dict(data=data, audit='2'*64, launcher=guard.release_id())
        cache = self.temp / 'cache' / 'synthetic'
        cache.mkdir(parents=True)
        e1.save(cache/'audit.json', dict(songs=732))
        with patch.object(guard, 'seal', return_value=(baseline, cache)), \
             patch.object(e1, 'ROOT', self.temp), patch.object(e1, 'SPLIT', '0'*64), \
             patch.object(e1, 'CLIPS', '3'*64), patch.object(e1, 'BASE', {'c2':'4'*64,'d2':'5'*64}), \
             patch.dict(os.environ, CHOIRTRACE_E1_SUMMARY='1'*64, CHOIRTRACE_E1_AUDIT='2'*64):
            self.assertEqual(e1.stamp()[1], cache)
            for bad in ('', '3'*64):
                os.environ['CHOIRTRACE_E1_AUDIT'] = bad
                self.assertRaises(ValueError, e1.stamp)

    def test_idle_gpu_required(self):
        self.assertEqual(guard.background({23:4000}, [23]), [])
        self.assertRaises(ValueError, guard.background, {23:4000}, [])

    def test_diagnostic_counts(self):
        from diagnose import stats
        self.assertIsNone(stats([])['dominant'])
        probe = stats([('A1', 58, 0, .01), ('A1', 58, 0, .05), ('B1', 45, .05, .45)])
        self.assertEqual(probe['repeated_onsets'], 1)
        self.assertEqual(probe['short_lt_50ms'], 1)
        self.assertEqual(probe['peak_simultaneous'], {'A1': 2, 'B1': 1})
        self.assertEqual(probe['median_ms'], 50)

    def test_ids(self):
        self.assertEqual(e1.names('main',A), [A,B])
        self.assertEqual(e1.names('trial','d2shifted'), ['d2shifted','d2anonymous'])
        self.assertEqual(e1.names('solo',B), [B])
        for stage, arm in [('main', B), ('trial', 'd2anonymous'), ('solo', 'd2unmasked'),
                           ('main','../d2shifted'), ('queue',A)]:
            self.assertRaises(ValueError, e1.names, stage, arm)
        names = set()
        for arm, prefix in ((A,'c2smoke7'), (B,'d2smoke4'), ('d2shifted','d2smoke5'),
                            ('d2anonymous','d2smoke6')):
            for n, stage in enumerate(['pilot','long','solo','trial','main'], 1):
                args = e1.args_for(arm,stage)
                self.assertEqual(args.run, arm+'01' if n==5 else prefix+'0'+str(n))
                self.assertEqual(args.arm, arm[:2].upper())
                self.assertEqual(args.control, arm[2:])
                self.assertEqual(args.limit, 0 if n==5 else 8)
                self.assertEqual(args.steps, [2,100,20,20,2000][n-1])
                self.assertEqual(args.accum, 1 if n==1 else 2)
                self.assertEqual((args.seed,args.weight,args.lr), (6416,.05,.0002))
                names.add(args.run)
        self.assertEqual(len(names), 20)

    def test_crops(self):
        args = e1.args_for(A, 'solo')
        a = [dict(step=i+1, steps=20, tokens=81, loss=.8, event=.7, jepa=2, norm=2,
                  lr=.0002, peak_mib=3810, seconds=.9*(i+1),
                  crops=[['7', 0, 120000, 'S3'],['7',120000,47000,'T5']]) for i in range(20)]
        self.assertEqual(len(e1.check_rows(args, a, a, {'7'})), 40)
        self.assertRaises(ValueError, e1.check_rows, args, a, a, {'8'})
        for k,bad in (('norm',float('nan')), ('loss',float('inf')), ('jepa',0),
                      ('step',2), ('tokens',80), ('event',.71), ('lr',.0001),
                      ('crops',list(reversed(a[0]['crops'])))):
            altered = copy.deepcopy(a)
            altered[0][k] = bad
            self.assertRaises(ValueError, e1.check_rows, args, altered, a, {'7'})

    def test_measured_saving(self):
        self.assertTrue(e1.eligible(self.solos, self.trial))
        for key,bad in [('seconds',19.01), ('min_free',4095), ('clean',False), ('warm',False)]:
            self.assertFalse(e1.eligible(self.solos, dict(self.trial, **{key:bad})))
        for k in self.keys:
            trial = copy.deepcopy(self.trial)
            trial['metrics'][B]['run'][k] = 'changed'
            self.assertRaises(ValueError, e1.eligible, self.solos, trial)

    def test_main_requires_clean_matching_trial(self):
        def past(stage, arm, *_):
            return self.trial if stage == 'trial' else self.solos[arm]
        with patch.object(e1,'past',past), patch.object(e1,'schedule',return_value=([],{})):
            plan = e1.specifications('main', A, {}, self.temp, 24192)
            self.assertEqual(plan['arms'], [A,B])
            self.assertEqual(plan['caps'], [7168,7168])
            self.assertRaises(ValueError, e1.specifications,'trial', A, {},self.temp,17408)
            self.trial['seconds'] = 20.01
            self.assertRaises(ValueError, e1.specifications,'main', A, {},self.temp,24192)
            self.trial.update(seconds=10,qualified=False)
            self.assertRaises(ValueError, e1.specifications,'main', A, {},self.temp,24192)
        self.assertRaises(ValueError, e1.past, 'trial', A, {}, {})

    def test_cross_stage_recheck(self):
        seal = dict(source={'trained':'hash'}, data={'splits':e1.SPLIT})
        root = self.temp
        csv = root / 'manifests/final/splits.csv'
        csv.parent.mkdir(parents=True)
        csv.write_text('song_id,split\n'+''.join(f'{i},train\n' for i in range(792)))
        def fixture(name, args, aligned=False):
            outputs = e1.RUNS / name
            outputs.mkdir(parents=True)
            cfg = dict(vars(args), code=seal['source'], data=seal['data'], clips=138,
                       songs=5, smoke=True, clip_sha='abc', decoder='muscriptor-small',
                       mode=args.control, rank=8)
            if aligned:
                cfg.update(run=name, control='aligned', mode='aligned')
            e1.save(outputs / 'config.json', cfg)
            (outputs/'latest.pt').write_bytes(b'placeholder')
            digest = e1.digest(outputs/'latest.pt')
            with (outputs / 'steps.jsonl').open('x') as log:
                for i in range(1,args.steps+1):
                    row = dict(step=i, steps=args.steps, tokens=81, loss=.8,
                               event=.7, jepa=2, norm=2, lr=.0002, peak_mib=3810,
                               seconds=.9*i, crops=[['7', 0, 120000, 'S3']]*args.accum)
                    print(json.dumps(row), file=log)
            e1.save(outputs/'status.json',dict(row, state='done', checkpoint=digest))
        with patch.object(e1,'ROOT',root), patch.object(e1,'SPLIT',e1.digest(csv)):
            args = e1.args_for(A,'solo')
            fixture('c2smoke101', args, aligned=True)
            fixture(args.run,args)
            op = e1.folder('solo',A)
            op.mkdir(parents=True)
            stage = e1.RUNS / ('op-e1-solo-'+A)
            stage.mkdir()
            (stage/'stage.exit').write_text('0\n')
            (op / (A+'.log')).write_text('simulated\n')
            e1.save(op / (A+'.exit'), 0)
            m = dict(start=10, end=30, free=17000, reserved=4000, pid_peak=4700,
                     run=e1.record(A,'solo',seal))
            e1.save(op / (A+'.json'),m)
            m['log_sha256'] = e1.digest(op / (A+'.log'))
            e1.save(op/'complete.json',dict(stamp=seal,stage='solo',arms=[A],cache={},
                                            metrics={A:m}, min_free=17000,
                                            clean=True,warm=True,seconds=20))
            self.assertEqual(e1.past('solo',A,seal,{})['seconds'],20)
            self.assertRaises(ValueError,e1.past,'solo',A,seal,{'changed':1})
            (op / (A+'.log')).write_text('edited')
            self.assertRaises(ValueError,e1.past,'solo',A,seal,{})
            (e1.RUNS/args.run/'latest.pt').write_bytes(b'edited')
            self.assertRaises(ValueError,e1.record,A,'solo',seal)

    def test_cache_guards(self):
        cache = self.temp
        for name in ['qa','features/7','d2-v1/7']:
            (cache / name).mkdir(parents=True)
        e1.save(cache / 'qa/7.json', {})
        first = cache / 'features/7/720000.npz'
        stem = cache / 'd2-v1/7/720000_A2.npy'
        first.write_bytes(b'mix')
        clips = [['7',840000,120000,'A2']]
        self.assertRaises(FileNotFoundError, e1.catalogue, cache, clips, {'7'})
        stem.write_bytes(b'stem')
        before = e1.catalogue(cache, clips, {'7'})
        self.assertEqual(before['entries'],3)
        self.assertEqual(before,e1.catalogue(cache,clips,{'7'}))
        stem.write_bytes(b'changed')
        self.assertNotEqual(before, e1.catalogue(cache, clips, {'7'}))
        (cache/'features/7/720000_A2.npy').symlink_to(stem)
        self.assertRaises(ValueError, e1.catalogue, cache, clips, {'7'})
        fake = SimpleNamespace(data=SimpleNamespace(crops=SimpleNamespace()))
        e1.read_only_cache(fake, cache)
        e1.save(cache / 'audit.json', {'ok': True})
        fake.data.crops.write_json(cache / 'audit.json', {'ok': True})
        self.assertRaises(ValueError, fake.data.crops.write_json, cache/'audit.json', {'ok':False})
        self.assertRaises(ValueError, fake.data._save, stem, None)

    def test_admission_and_reserve(self):
        guard.gate(19100, {1:4700}, [1], [], self.plan)
        self.assertRaises(ValueError, guard.gate, 15000,{1:4700},[1],[],self.plan)
        self.assertRaises(ValueError, guard.gate, 19000,{},[1],[],self.plan)
        e1.ready_budget(self.plan, 15000, {1:4700,2:4700},[1,2])
        self.assertRaises(ValueError,e1.ready_budget,self.plan,10500,{1:4700,2:4700},[1,2])

    def test_lock(self):
        with guard.hold(guard.LOCK) as fd:
            guard.check_fd(fd)
            with self.assertRaises(BlockingIOError), guard.hold(guard.LOCK):
                self.fail()
        with guard.hold(guard.LOCK) as fd:
            guard.check_fd(fd)

    def simulate(self, low=False, failed='none', changed=False):
        op = self.temp / 'attempt'
        op.mkdir()
        procs = []
        def launch(op, arm, fd):
            (op / (arm+'.log')).write_text('fake')
            proc = subprocess.Popen([sys.executable,'-I','-B',str(Path(__file__).resolve()),
                                     '--fake',str(op),arm,str(fd),str(guard.LOCK),failed],pass_fds=(fd,))
            procs.append(proc)
            return proc
        def snapshot():
            n = len(procs)
            return (14000 if n==1 and low else 24192-4700*n,
                    {p.pid:4700 for p in procs if p.poll() is None})
        def verify_cache():
            if changed:
                raise ValueError('simulated cache drift')
        with patch.object(e1,'launch',launch), patch.object(guard,'real_host'), \
             patch.object(guard,'live_preflight',return_value=[]), patch.object(guard,'snapshot',snapshot), \
             guard.hold(guard.LOCK) as fd:
            args = (op, self.plan, fd, [], [], verify_cache)
            if low or changed or failed != 'none':
                self.assertRaises(ValueError, e1.execute, *args)
                self.assertEqual(len(procs), 1 if low else 2)
                self.assertEqual((op/'abort').exists(), low or changed)
                if failed == A:
                    self.assertEqual(e1.read(op / (A+'.exit')),3)
                    self.assertEqual(e1.read(op / (B+'.exit')),0)
                else:
                    self.assertEqual(e1.read(op / (A+'.exit')),2)
                return
            result = e1.execute(*args)
            self.assertTrue(result['clean'])
            self.assertEqual(len(procs), 2)
            self.assertGreater(result['seconds'],.2)
            self.assertEqual(set(result['metrics']),{A,B})

    def test_overlap(self):
        self.simulate()

    def test_second_not_admitted(self):
        self.simulate(low=True)

    def test_no_go_after_cache_change(self):
        self.simulate(changed=True)

    def test_sibling_preserved(self):
        self.simulate(failed=A)


if __name__ == '__main__':
    os.umask(0o077)
    if sys.argv[1:2] == ['--fake']:
        raise SystemExit(child())
    unittest.main()
