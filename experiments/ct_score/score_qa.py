"""CT-Score v1 predeclared structural and symbolic checks. No audio inference or held-out inputs."""
from pathlib import Path
import collections,hashlib,io,json,zipfile
from score_read import read_score,_label
import mido

OK_FLAGS={'pickup','short_final','tuplet'}
def midi_notes(data,family):
    m=mido.MidiFile(file=io.BytesIO(data))
    if m.type>1 or m.ticks_per_beat<=0: raise ValueError('invalid_midi')
    events=[];opened={};ans=[]
    for track in m.tracks:
        t=0
        for e in track:
            t+=e.time
            if e.type in ('note_on','note_off'):
                events.append((t,e.type=='note_on' and e.velocity>0,e.channel,e.note))
    for t,on,c,p in sorted(events):
        if on:
            if (c,p) in opened:raise ValueError('overlapping_pitch')
            opened[c,p]=t
        else:
            if (c,p) not in opened:raise ValueError('missing_onset')
            b=opened.pop((c,p))
            if b>=t:raise ValueError('nonpositive_note')
            ans.append((family,p,b/m.ticks_per_beat,(t-b)/m.ticks_per_beat))
    if opened or not ans:raise ValueError('missing_note')
    return ans

def agree(notes,midi,mode):
    # No transposition, shifting or matching by pitch order. Count one-to-one.
    def key(n):
        f,p,b,d=n
        return (f,p,round(b*48)) if mode=='on' else (f,p,round(b*48),round(d*48))
    a,b=[collections.Counter(map(key,seq)) for seq in (notes,midi)]
    return 2*sum((a&b).values())/max(1,len(notes)+len(midi))

def inspect(z,row):
    sid=row['song_id']
    assert sid.isdecimal() and row['split'] in ('train','val')
    root='organized_mp3_200/'+sid+'/'
    assert row['manifest']==root+'manifest.json'
    manifest=json.loads(z.read(row['manifest']))
    xml=z.read(root+'choral_music_score.xml')
    h=hashlib.sha256(xml).hexdigest()
    # The archive contains the SOURCE XML. The canonical conversion is a separate file.
    stated=manifest.get('source_xml_sha256')
    meta=dict(id=sid,source=row['source'],sha=h,declared=('missing' if not stated else 'equal' if stated==h else 'different'))
    if stated and stated!=h:raise ValueError("source XML SHA mismatch")
    try:
        score=read_score(xml,manifest)
    except ValueError as e:
        return dict(meta,flags=['reader_'+str(e)],status='reader_failed'),None
    flags=set(score['flags'])
    meta.update(flags=sorted(flags),meter=score['meter'],parts=score['part_families'],events=len(score['notes']))
    if (row['review_part_map']!='0' or flags-OK_FLAGS or sorted(score['part_families'])!=sorted('SATB')):
        return dict(meta,status='structure'),None
    midi=[];used=set()
    try:
        for p in manifest['parts']:
            name=p['midi_file']
            family=_label(p.get('detected_voice')) or _label(p.get('voice_label'))
            if not family or family in used or Path(name).name!=name or not name.lower().endswith('.mid'):
                raise ValueError('unmatched_part')
            used.add(family)
            midi+=midi_notes(z.read(root+name),family)
        assert used==set('SATB')
    except (KeyError,EOFError,OSError,ValueError) as e:
        return dict(meta,status='midi_error',error=type(e).__name__),None
    meta['pitch_onset']=agree(score['notes'],midi,'on')
    meta['pitch_onset_dur']=agree(score['notes'],midi,'dur')
    per={v:agree([n for n in score['notes'] if n[0]==v],[n for n in midi if n[0]==v],'on') for v in 'SATB'}
    meta['min_onset']=min(per.values())
    accepted=meta['min_onset']>=.95 and meta['pitch_onset_dur']>=.90
    return dict(meta,status='eligible' if accepted else 'symbolic_mismatch'),score if accepted else None

def summary(recs):
    count=collections.Counter
    return dict(n=len(recs),status=dict(count(x['status'] for x in recs)),
        hash_state=dict(count(x['declared'] for x in recs)),
        flags=dict(count(k for x in recs for k in x['flags'])),
        eligible_meters=dict(count(x['meter'] for x in recs if x['status']=='eligible')),
        eligible_source=dict(count(x['source'] for x in recs if x['status']=='eligible')),
        eligible_hash=dict(count(x['declared'] for x in recs if x['status']=='eligible')))
