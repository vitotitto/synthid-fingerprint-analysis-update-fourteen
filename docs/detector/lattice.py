"""Exploratory rendering grid check, separate from the Ring decision."""
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageOps
from scipy.ndimage import uniform_filter
from scipy.signal.windows import tukey
from scipy.fft import rfft2
import numpy as np
CUTOFF=.25
a,b=np.mgrid[-7:8,0:8]
take=(b>0)|(a>0)
a,b=a[take],b[take]
def features(pic):
    pic=ImageOps.exif_transpose(pic)
    if min(pic.size)<480 or max(pic.size)>2400:return None
    img=np.asarray(pic.convert("RGB"))
    h,w=img.shape[:2]
    y,x=a*(h//16),b*(w//16)
    phases=np.exp(-1j*np.pi*(y/h+x/w))
    winY=tukey(h,.18).astype('f')[:,None]
    winX=tukey(w,.18).astype('f')[None,:]
    val=img[:,:,0].astype("f")*.299+img[:,:,1].astype("f")*.587+img[:,:,2].astype("f")*.114
    layers=[]
    for i in [None,0,2]:
        v=val.copy() if i is None else img[:,:,i]-val
        v-=uniform_filter(v,7,mode='mirror')
        v/=uniform_filter(abs(v),15,mode='mirror')+.35*abs(v)+.55
        v-=v.mean();v*=winY;v*=winX
        f=rfft2(v,overwrite_x=True)[y,x]*phases
        layers.append(f/np.maximum(abs(f),.5))
    return np.stack(layers)

@lru_cache(1)
def template():
    return np.load(Path(__file__).with_name('grid.npy'),allow_pickle=False)
def compare(z,ref):
    if z is None:return None
    weights=ref.conj()*abs(ref)
    return float((z*weights).real.sum()/np.sum(abs(weights)))
def check(pic):
    s=compare(features(pic),template())
    return dict(score=s,threshold=CUTOFF,match=None if s is None else s>=CUTOFF)
