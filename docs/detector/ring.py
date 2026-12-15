"""Ring 1.0, a full-frame phase template learned from the 196 reference PNGs."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.fft import rfft2, irfft2
from scipy.ndimage import uniform_filter
from scipy.signal.windows import tukey
from PIL import Image, ImageOps

SIZE=8192
THRESHOLD=.050
def field(pic):
    pic=ImageOps.exif_transpose(pic)
    if max(pic.size)>2048:
        pic=pic.convert("RGB")
        pic.thumbnail((2048,2048),Image.Resampling.LANCZOS)
    rgb=np.asarray(pic.convert("RGB"))
    v=rgb[:,:,0].astype('f')*.299+rgb[:,:,1].astype('f')*.587+rgb[:,:,2].astype('f')*.114
    if float(v.max()-v.min())<.5:
        raise ValueError("No usable contrast for a phase measurement.")
    v-=uniform_filter(v,7,mode="mirror")
    v/=uniform_filter(np.abs(v),15,mode="mirror")+.35*abs(v)+.55
    v-=v.mean()
    h,w=v.shape
    v*=tukey(h,.18).astype('f')[:,None]
    v*=tukey(w,.18).astype('f')[None,:]
    return v

@lru_cache(1)
def bank():
    with np.load(Path(__file__).with_name('ring.npz'),allow_pickle=False) as f:
        y,x,z=f['y'].astype('i4'),f['x'].astype('i4'),f['z']
    assert len(y)==len(x)==len(z)==SIZE
    return y,x,z
def measure(pic,details=False):
    v=field(pic)
    h,w=v.shape
    y,x,ref=bank()
    ok=(abs(y)*2<h)&(x*2<w)
    count=int(ok.sum())
    if count<SIZE*.90 or min(h,w)<480:
        return dict(score=None,threshold=THRESHOLD,match=None,count=count,reason='resolution')
    ids=np.nonzero(ok)[0]
    y,x,ref=y[ok],x[ok],ref[ok]
    freq=rfft2(v)
    z=freq[y,x]
    # Undo the half-pixel convention on the template instead of shifting the input.
    target=ref*np.exp(1j*np.pi*(y/h+x/w))
    amp=abs(z).astype('d')
    valid=amp>1.e-5
    if valid.sum()<.95*count:
        return dict(score=None,threshold=THRESHOLD,match=None,count=count,reason='contrast')
    weight=target/np.maximum(amp,1.e-5)
    alignment=z*weight.conj()
    val=float(alignment.real.mean())
    if not np.isfinite(val):raise ValueError("No finite score")
    res=dict(score=val,threshold=THRESHOLD,match=bool(val>=THRESHOLD),count=count)
    if not details:return res
    # Hold magnitudes fixed. Integrate per-pixel contributions over the same
    # ten-by-ten grid as Fourteen. Each rFFT sample also represents its conjugate.
    freq.fill(0)
    freq[y,x]=weight
    at=irfft2(freq,s=(h,w),overwrite_x=True)
    at*=v*(h*w/(2.*count))
    g=np.add.reduceat(np.add.reduceat(at,np.arange(10)*h//10,axis=0,dtype='d'),np.arange(10)*w//10,axis=1)
    if not np.isclose(g.sum(),val,atol=2e-5):raise ArithmeticError('Ring decomposition failed')
    res.update(grid=g.round(8).tolist(),indices=None if count==SIZE else ids.tolist(),
               cosines=np.rint(alignment.real.clip(-1,1)*1000).astype(int).tolist(),
               angles=np.rint(np.angle(alignment,deg=True)).astype(int).tolist())
    return res

def predict(path):
    with Image.open(path,formats=('PNG','JPEG')) as im:
        if im.width*im.height>24_000_000 or getattr(im,'n_frames',1)!=1:
            raise ValueError('Expected one still image up to 24 megapixels')
        return measure(im)
