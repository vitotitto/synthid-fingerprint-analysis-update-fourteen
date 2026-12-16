"""Whole-frame phase comparison. The highest of three fixed scores wins."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import rfft2, irfft2
from .ring import field

NAMES=('square','landscape','portrait')
THRESHOLD=.065

@lru_cache(1)
def bank():
    with np.load(Path(__file__).with_suffix('.npz'),allow_pickle=False) as data:
        return data['ix'],data['weight']

def measure(pic):
    if min(pic.size)<480:
        return dict(score=None,threshold=THRESHOLD,match=None,reason='resolution')
    pic=ImageOps.exif_transpose(pic).convert('RGB')
    if pic.size!=(1024,1024):
        pic=pic.resize((1024,1024),Image.Resampling.LANCZOS)
    if pic.convert('L').getextrema()[0]==pic.convert('L').getextrema()[1]:
        return dict(score=None,threshold=THRESHOLD,match=None,reason='contrast')
    v=field(pic)
    freq=rfft2(v)
    ix,w=bank()
    z=freq.ravel()[ix]
    amp=np.maximum(abs(z),1e-5)
    align=(z/amp)*w.conj()
    scores=align.real.sum(axis=1)
    k=int(scores.argmax())
    score=float(scores[k])
    # Integrate contributions for the winning reference with magnitudes fixed.
    # None of the reference bins are on the DC or Nyquist column.
    freq.fill(0)
    freq.flat[ix[k]]=w[k]/amp[k]
    at=irfft2(freq,overwrite_x=True)*v*(v.size/2.)
    edges=np.arange(10)*1024//10
    grid=np.add.reduceat(np.add.reduceat(at,edges,axis=0,dtype='d'),edges,axis=1)
    if not np.isclose(grid.sum(),score,atol=2e-5):
        raise ArithmeticError('Diamond decomposition failed')
    y,x=np.divmod(ix[k],513)
    y=np.where(y>511,y-1024,y)
    angles=np.rint(np.angle(align[k],deg=True)).astype(int)
    return dict(score=score,threshold=THRESHOLD,match=score>=THRESHOLD,
                template=NAMES[k],scores=dict(zip(NAMES,map(float,scores))),
                grid=grid.round(8).tolist(),count=len(x),
                sites=np.column_stack((y,x)).tolist(),angles=angles.tolist())
