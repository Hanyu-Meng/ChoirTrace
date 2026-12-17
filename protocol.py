"""Bind the materialized, verified archive to a composition-disjoint protocol."""
import argparse, csv, hashlib, json, os, re, socket, stat
from pathlib import Path
from frontend import checksum, write_json
import split

ROOT=Path(__file__).resolve().parent
# Importing this module for synthetic tests requires no private paths.
# Real runs additionally require an explicitly designated project and host.
DATA=Path(os.environ.get('CHOIRTRACE_DATA') or ROOT/'private'/'archive')
ZIP=DATA/'organized_mp3_200.zip'
FINAL=ROOT/'manifests/final'
CSV=FINAL/'splits.csv'
EXTERNAL=ROOT/'protocols/external.csv'
YOU=Path(os.environ.get('CHOIRTRACE_YOUCHORALE') or ROOT/'private'/'YouChorale')
EXTERNAL_HASH='4b99ad4d3eb2a3de1e180316bff0ad3df0a37703f3ad38ed644b49f1b2fbb1bd'
RUNS=ROOT/'runs'

def must(ok, explanation):
    if not ok: raise ValueError(explanation)

def read(path):
    return json.loads(Path(path).read_text())

def safe_name(s):
    must(re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}',s),'unsafe name')
    return s

def private(path):
    return (path.resolve()==path and path.is_dir() and path.stat().st_uid==os.getuid()
            and stat.S_IMODE(path.stat().st_mode)==0o700)

def receipt():
    for key in ('CHOIRTRACE_ROOT', 'CHOIRTRACE_HOST', 'CHOIRTRACE_DATA'):
        must(os.environ.get(key), 'set '+key+' for verified runs')
    must(Path(os.environ['CHOIRTRACE_ROOT'])==ROOT and Path.cwd()==ROOT
         and socket.gethostname().split('.')[0]==os.environ['CHOIRTRACE_HOST']
         and Path(os.environ['CHOIRTRACE_DATA'])==DATA and DATA!=ROOT
         and private(ROOT) and private(DATA),
         'expected the configured worker and owner-only project and archive directories')
    must(YOU.is_absolute() and YOU not in (ROOT, DATA), 'invalid YouChorale path')
    r=read(DATA/'verified.json')
    expected=dict(verified=True,archive=ZIP.name,files=18005,data_size=31440253292,
                  songs=1000,mp3=5087,master=1000,part_mp3=4087,directory=str(DATA))
    must(all(r.get(k)==v for k,v in expected.items()),'incomplete transfer receipt')
    f=ZIP.stat()
    must(ZIP.is_file() and not ZIP.is_symlink() and f.st_size==r['archive_size']
        and not f.st_mode & 0o077 and f.st_uid==os.getuid(),'archive changed')
    must(checksum(DATA/'files.json')==r['files_sha256'] and
         (DATA/(ZIP.name+'.sha256')).read_text().split()==[r['sha256'],ZIP.name],
         'missing or inconsistent archive digest')
    must(checksum(EXTERNAL)==EXTERNAL_HASH,'repertoire metadata mismatch')
    return dict(archive=r['sha256'],manifest=r['files_sha256'],size=f.st_size,mtime=f.st_mtime_ns,
                inode=f.st_ino,external=EXTERNAL_HASH)

def audit(rows):
    must(len(rows)==len({r['song_id'] for r in rows})==1000,'incomplete index')
    seen={}
    for r in rows:
        k=r['group_id']
        must(k and seen.setdefault(k,r['split'])==r['split'],'work leakage')
    must({'train','val','test'}<=set(seen.values())<={'train','val','test','excluded'},'invalid folds')

def protocol():
    info=receipt()
    meta=read(FINAL/'summary.json')
    must(meta.get('stage')=='final' and meta.get('songs')==1000 and
         meta.get('external_csv_sha256')==EXTERNAL_HASH and
         meta.get('splits_sha256')==checksum(CSV),'unverified split')
    with CSV.open() as f: audit(list(csv.DictReader(f)))
    info.update(splits=meta['splits_sha256'],summary=checksum(FINAL/'summary.json'))
    must(read(FINAL/'seal.json')==info,'archive or split has changed')
    return info

def prepare():
    info=receipt()
    must(checksum(ZIP)==info['archive'],'archive SHA-256 failed')
    if not (FINAL/'seal.json').exists():
        summary=split.finalize(ZIP,FINAL,split.SEED,1000,EXTERNAL)
        must(info==receipt(),'archive changed during preparation')
        with CSV.open() as f: audit(list(csv.DictReader(f)))
        info.update(splits=checksum(CSV),summary=checksum(FINAL/'summary.json'))
        write_json(FINAL/'seal.json',info)
    print(json.dumps(protocol(),sort_keys=True))
    print((FINAL/'summary.json').read_text())

if __name__=='__main__':
    os.umask(0o077)
    prepare()

