"""Filesystem, session and GPU preflight checks for the E1 supervisor."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

from limits import caps, admit_second

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / 'runs'
LOG = RUNS / 'e1-duo'
LOCK = ROOT / 'gpu.lock'

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def readable(p):
    check(p.is_file() and p.resolve() == p and p.stat().st_uid == os.getuid(), 'unsafe record')
    return p

def read(p):
    return json.loads(readable(p).read_bytes())

def save(p, obj):
    # Complete file before making a ready or result marker visible.
    check(p.parent.resolve() == p.parent, 'redirected output')
    tmp = p.with_name(p.name + '.part-' + str(os.getpid()))
    with tmp.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    check(not p.exists() and not p.is_symlink(), 'refuse to replace a record')
    os.rename(tmp, p)

def digest(p):
    h = hashlib.sha256()
    with readable(p).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()

def release_id():
    return [digest(HERE / name) for name in ('guard.py', 'limits.py')]


def real_host():
    check(sys.platform == 'linux' and os.getuid() != 0
          and socket.gethostname().split('.')[0] == os.environ.get('CHOIRTRACE_HOST')
          and str(ROOT) == os.environ.get('CHOIRTRACE_ROOT') and Path.cwd() == ROOT
          and ROOT.stat().st_uid == os.getuid() and ROOT.stat().st_mode & 0o777 == 0o700,
          'expected designated host and owner-only checkout')
    check(os.environ.get('CUDA_VISIBLE_DEVICES', '0') == '0'
          and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID',
          'use PCI_BUS_ID ordering with device 0')
    check(RUNS.resolve() == RUNS and RUNS.is_dir() and LOG.resolve() == LOG,
          'unsafe run destination')
    check(shutil.disk_usage(ROOT).free > 50 * 2**30, 'insufficient disk space')
    check(not os.path.lexists(ROOT/'manifests/final/decision.json'), 'training closed')
    check(os.environ.get('HF_HUB_OFFLINE') == '1', 'set HF_HUB_OFFLINE=1')

def seal():
    real_host()
    sys.path.insert(0, str(ROOT))
    from protocol import protocol
    from crops import cache_root
    from d2.train import source_hashes
    data = protocol()
    cache = cache_root(data)
    audit = cache/'audit.json'
    qa = read(audit)
    check(qa['songs'] > 0 and len(qa['used']) == qa['songs'], 'complete training audit required')
    return dict(data=data, audit=digest(audit), launcher=release_id(), source=source_hashes()), cache

@contextlib.contextmanager
def hold(path):
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        check(os.fstat(fd).st_uid == os.getuid() and os.fstat(fd).st_nlink == 1, 'bad lock')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        # Do not issue LOCK_UN, since an inherited descriptor can outlive the parent.
        os.close(fd)

def snapshot():
    def query(kind, fields):
        return subprocess.check_output(['nvidia-smi','-i','0','--query-'+kind+'='+fields,
            '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
    name, mem = query('gpu','name,memory.free').split(',')
    check('5090' in name, 'wrong GPU')
    pids = {}
    for line in query('compute-apps','pid,used_memory').splitlines():
        pid, value = map(int, line.split(','))
        pids[pid] = value
    return int(mem), pids

def background(pids, ours):
    # Public release requires exclusive access. No private service allowlist.
    check(not set(pids).difference(ours), 'unexpected GPU process')
    return []

def gate(free, pids, ours, baseline, plan):
    check(background(pids, ours) == baseline, 'GPU users changed')
    check(free >= 16384, 'less than 16 GiB free at startup')
    if len(plan['arms']) == 2:
        booked = caps(plan['reserved'], plan['pid_peak'], plan['initial_free'])
        check(booked == plan['caps'], 'changed allocation')
        if ours:
            check(ours[0] in pids, 'cannot confirm live first arm')
            admit_second(free, pids[ours[0]], booked, plan['reserved'], plan['pid_peak'])
        else:
            check(caps(plan['reserved'], plan['pid_peak'], free) == booked, 'insufficient free memory')

def live_preflight():
    real_host()
    sessions = []
    for cmd in (['tmux','list-sessions','-F','#{session_name}'],['screen','-ls']):
        if shutil.which(cmd[0]):
            r = subprocess.run(cmd,capture_output=True,text=True,timeout=8)
            if cmd[0]=='tmux':
                sessions.append(sorted(r.stdout.splitlines()))
            else:
                sessions.append(sorted(re.findall(r'^\s*([0-9]+\.\S+)',r.stdout,re.M)))
    return sessions

def wait_for(path, processes, seconds=360):
    deadline = time.monotonic()+seconds
    while not path.exists():
        check(time.monotonic()<deadline and all(p.poll() is None for p in processes),
              'readiness failed, see private logs')
        time.sleep(.10)

def check_fd(fd):
    check(os.path.samestat(os.fstat(fd), LOCK.stat()), 'missing project lock')
    fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
    # On this filesystem an independent open must still be excluded.
    try:
        with hold(LOCK):
            raise ValueError('exclusive flock unavailable')
    except BlockingIOError:
        pass
