"""24 kHz mixture-only inference frontend; no waveform mixing at inference."""
import io, math, os, json, hashlib, zipfile, subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch.nn import functional as F

SR, HOP, FPS, FFT = 24000, 240, 100, 4096
N_BINS, MIN_PITCH, PITCHES = 288, 21, 88
LABELS = [f'{v}{i+1}' for v,n in zip('SATB',(3,2,5,2)) for i in range(n)]
PART = {key:i for i,key in enumerate(LABELS)}
REV = 'ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683'
HASHES = {'model.safetensors':'e6dd2ab187d6dd62b6521cd7d8f932e237acf0c5757745a7232082e28391350d',
          'configuration_mert2.py':'77b53ec9d7ee31a599d744fb006e812c7eeaf7390deb46e2f460cf8c17b00bd6',
          'modeling_mert2.py':'69590e5e38d77df5a6bab2310e9d90bada874a2577ee9e7af24a5e96f44d8826',
          'config.json':'f2e194895f58be3ddba327255db129ff0e3bee550cc0ecf08e4d22d79ce3bca3'}
def checksum(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(2**22),b''): h.update(buf)
    return h.hexdigest()

def read_audio(source):
    if not isinstance(source,bytes) and Path(source).suffix.lower() in ('.m4a','.aac','.mp4','.webm'):
        p=subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-threads','1','-i',str(Path(source).resolve()),'-vn','-ac','1','-ar',str(SR),'-f','f32le','pipe:1'],check=True,stdout=subprocess.PIPE)
        wav=np.frombuffer(p.stdout,dtype='<f4').copy()
    else:
        data,sr=sf.read(io.BytesIO(source) if isinstance(source,bytes) else source,dtype='float32',always_2d=True)
        wav=data.mean(1)
        if sr!=SR:
            gcd=math.gcd(sr,SR)
            wav=resample_poly(wav,SR//gcd,sr//gcd).astype('float32')
    if len(wav)<1025 or not np.isfinite(wav).all(): raise ValueError('invalid audio')
    return np.ascontiguousarray(wav)

def spectrum(wave):
    """100 Hz log-magnitude samples, one third of a semitone apart."""
    if wave.ndim!=2: raise ValueError('expect [batch,samples]')
    spec=torch.stft(wave.float(),n_fft=FFT,hop_length=HOP,window=torch.hann_window(FFT,device=wave.device),
                    center=True,pad_mode='constant',return_complex=True).abs()
    grid=440*2**((torch.arange(N_BINS,device=wave.device)/3+21-69)/12)*FFT/SR
    lo=grid.long()
    weights=(grid-lo)[None,:,None]
    x=spec[:,lo,:]*(1-weights)+spec[:,lo+1,:]*weights
    return torch.log1p(x).transpose(1,2)[:,:(wave.shape[-1]+HOP-1)//HOP].contiguous()

def encoder(device):
    root=Path(__file__).resolve().parent/'mert'
    for n,expected in HASHES.items():
        if checksum(root/n)!=expected: raise ValueError('MERT checksum mismatch: '+n)
    from mert.modeling_mert2 import MERT2Model
    model=MERT2Model.from_pretrained(str(root),local_files_only=True,use_safetensors=True,
                                    attn_implementation='sdpa').requires_grad_(False).eval()
    return model.to(device)

@torch.no_grad()
def embed(enc,wave):
    # Initial, preregistered layer mixture. Layer numbers here are one-based.
    with torch.autocast(device_type=wave.device.type,dtype=torch.bfloat16,enabled=wave.is_cuda):
        out=enc(wave,output_hidden_states=True)
        if len(out.hidden_states)!=24:raise ValueError('unexpected encoder depth')
        z=sum(F.layer_norm(out.hidden_states[k-1].float(),(1024,)) for k in (6,12,18))/3.
    if not torch.isfinite(z).all() or z.shape[-1]!=1024:raise ValueError('invalid embedding')
    return z

def write_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    with tmp.open('x') as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')
    os.replace(tmp,path)

