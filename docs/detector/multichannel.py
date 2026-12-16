"""Frozen 03B inference. Ring is measured separately by the original pipeline."""
from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import rfft2
from scipy.signal.windows import tukey
from scipy.ndimage import uniform_filter

ROOT=Path(__file__).resolve().parent
yy,xx=np.mgrid[-7:8,0:8]
valid=(xx>0)|(yy>0)
Y,X=yy[valid],xx[valid]
dy,dx=np.mgrid[-3:4,-3:4]
keep=((dy*dy+dx*dx)>=4)&((dy*dy+dx*dx)<=10)
dy,dx=dy[keep,None],dx[keep,None]
REF=np.load(ROOT/'grid.npy',allow_pickle=False)
with np.load(ROOT/'ring.npz',allow_pickle=False) as d:
    ry,rx,rz=d['y'].astype('i'),d['x'].astype('i'),d['z']

def whiten(u,n=7):
    v=u-uniform_filter(u,(n,n),mode='mirror')
    m=uniform_filter(np.abs(v),(2*n+1,2*n+1),mode='mirror')
    v/=m+.35*np.abs(v)+.55
    v-=v.mean()
    return v

def sample(F,h,w,H,W):
    y=Y*H;x=X*W
    usable=(np.abs(y)+4<h/2)&(x+4<w/2)
    y=np.where(usable,y,0);x=np.where(usable,x,0)
    a=y+dy;b=x+dx
    noise=np.mean(abs(F[np.where(b<0,-a,a),abs(b)])**2,axis=0)
    z=F[y,x]*np.exp(-1j*np.pi*(y/h+x/w))
    return np.where(usable,z/np.sqrt(noise+1e-8),0).astype('complex64')
def grids(h,w):
    # Form three explicit hypotheses. No file metadata, format or dimensions are features.
    sy=np.sqrt(1572864*h/w)
    sx=np.sqrt(1572864*w/h)
    return [(h//16,w//16),(int(round(sy))//16,int(round(sx))//16),(78,78)]

def represent(z,kind):
    if kind=='phase': return z[...,:3,:]/np.maximum(abs(z[...,:3,:]),1e-6)
    f=z/np.sqrt(1+abs(z)**2/9)
    return f/np.sqrt(.75+np.mean(abs(f)**2,axis=-1,keepdims=True))

def similarity(z,t):
    return np.sum((z*t.conj()).real,axis=-1)/np.maximum(np.sum(abs(t),axis=-1),1e-6)

def stats(z):
    phi=represent(z,'phase')
    f=represent(z,'robust')
    ref=REF*abs(REF)
    coeff=similarity(phi,ref)
    eeg=similarity(f[...,:3,:],ref)
    # Partition each plane into axes, inner frequencies and outer ones.
    masks=[(Y==0)|(X==0), (X!=0)&(Y!=0)&(X*X+Y*Y<=25), (X!=0)&(Y!=0)&(X*X+Y*Y>25)]
    arrays=[coeff,eeg]
    for mask in masks:
        a=f[...,:3,mask]
        u=REF[:,mask]/np.maximum(1.e-6,abs(REF[:,mask]))
        arrays.extend([similarity(a,u),np.mean(abs(a),axis=-1)])
    return np.concatenate(arrays,axis=-1).astype('f')

def design(z,kind):
    if kind=='summary':return stats(z)
    a=represent(z,kind)
    return np.concatenate([a.real,a.imag],axis=-1).reshape(*a.shape[:-2],-1).astype('f')

def linear(A,w):
    return np.einsum('...i,i->...',A,w[:-1],optimize=False)+w[-1]

# Candidate spacings implied by a 1536 x 1024 pixel budget at varying aspect ratios.
BANK=np.array([(a,b) for a in range(43,141) for b in range(43,141)
               if a*b<=6146 and (a+1)*(b+1)>=6142],dtype='i')
RR=np.hypot(ry,rx)
def reduce_bank(z,gr,rv,h,w,all_data=False):
    # z shape (hypotheses,5,112). Rank grid hypotheses without reading image dimensions as scores.
    v=z[:,0,:]
    ref=REF[0]*abs(REF[0])
    t=v/np.sqrt(1+abs(v)**2/9)
    corr=((t*ref.conj()).real.sum(-1)/abs(ref).sum()).real
    power=np.log1p(np.minimum(abs(v)**2,64)).mean(-1)
    # Each score has its own maximizer. Include alternatives to test changed aspect ratios.
    sel=[0,1,2,3+np.argmax(corr[3:]),3+np.argmax(power[3:])]
    good=(abs(ry)*2<h)&(rx*2<w)
    a=ry[good];b=rx[good]
    u=rv[good]
    q=u/np.maximum(abs(u),1e-5)*np.exp(-1j*np.pi*(a/h+b/w))*rz[good].conj()
    ring=float(q.real.mean()) if good.sum()>=.90*8192 and min(h,w)>=480 and (abs(u)>1e-5).mean()>=.95 else -1.
    bins=[]
    for lo,hi in [(100,160),(160,220),(220,280),(280,320),(320,361)]:
        y=q[(RR[good]>=lo)&(RR[good]<hi)]
        bins.append(y.real.sum()/max(1,len(y))**.5)
    if all_data:return z,gr,rv,corr,power
    return dict(z=z[sel],grid=gr[sel].astype(np.int16),ring=ring,bands=np.array(bins,dtype='f'))
def cpu_extract(rgb,all_data=False):
    h,w=rgb.shape[:2]
    gr=np.vstack([grids(h,w),BANK]).astype('i')
    v=rgb[:,:,0].astype('f')*.299+rgb[:,:,1].astype('f')*.587+rgb[:,:,2].astype('f')*.114
    wy=tukey(h,.18).astype('f')[:,None];wx=tukey(w,.18).astype('f')[None,:]
    data=[]
    # First find the two best grids in luma. Other channels only need the selected ones.
    def run(u):
        u*=wy;u*=wx
        return rfft2(u,overwrite_x=True)
    f=run(whiten(v));rv=f[ry%h,np.minimum(rx,w//2)]
    light=np.stack([sample(f,h,w,*p) for p in gr])
    del f
    if all_data:
        sel=gr;data=[light]
    else:
        d=reduce_bank(light[:,None],gr,rv,h,w)
        sel=d['grid'];data=[d['z'][:,0]]
    for j in range(1,5):
        if j<=2:u=whiten(rgb[:,:,(j-1)*2]-v)
        elif j==3:
            u=np.abs(whiten(v,3));u-=uniform_filter(u,17,mode='mirror')
        else:u=whiten(v,3)
        f=run(u)
        data.append(np.stack([sample(f,h,w,*p) for p in sel]))
        del f
    if all_data:return reduce_bank(np.stack(data,axis=1),gr,rv,h,w,True)
    d['z']=np.stack(data,axis=1)
    return d
def as_rgb(pic):
    pic=ImageOps.exif_transpose(pic).convert('RGB')
    if max(pic.size)>2048:pic.thumbnail((2048,2048),Image.Resampling.LANCZOS)
    return np.asarray(pic)

@lru_cache(1)
def templates():
    path=ROOT/'phase.npz'
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}
@lru_cache(3)
def coords(h,w):
    a=templates();y,x,z=a['y'],a['x'],a['z']
    ok=(abs(y)*2<h)&(x*2<w)
    valid=[];norm=[]
    for i in [0,1]:
        sel=ok&(a['pattern']==i)
        valid.append(np.sum(sel)>=.55*np.sum(a['pattern']==i))
        norm.append(max(1.,np.sum(abs(z[sel]))))
    ty=y[ok];tx=x[ok];ref=z[ok]*np.exp(1j*np.pi*(ty/h+tx/w))
    wt=np.where(a['pattern'][ok]==0,ref.conj()/norm[0],1j*ref.conj()/norm[1])
    # One column for each complex dot product.
    co=np.where(a['pattern'][ok]==0,0,1)
    return ty%h,tx,wt,co,valid
def phase_score(f,h,w):
    y,x,wt,co,valid=coords(h,w)
    q=f[y,x]
    if not isinstance(q,np.ndarray):q=q.get()
    a=wt*(q/np.maximum(1e-5,abs(q)))
    return np.array([a[co==0].real.sum() if valid[0] else -1.,a[co==1].imag.sum() if valid[1] else -1.],dtype='f')
def phase_rgb(rgb):
    h,w=rgb.shape[:2];v=rgb[:,:,0].astype('f')*.299+rgb[:,:,1].astype('f')*.587+rgb[:,:,2].astype('f')*.114
    v=whiten(v)
    v*=tukey(h,.18).astype('f')[:,None];v*=tukey(w,.18).astype('f')[None,:]
    return phase_score(rfft2(v,overwrite_x=True),h,w)
def extra(p2,p15,prior):
    # The earlier 1.5 reference requires additional multichannel support.
    return (p2>=.065)|((p15>=.032)&(prior>=.70))

with np.load(ROOT/'channels-base.npz',allow_pickle=False) as b:
    PREV=dict(b)
with np.load(ROOT/'channels.npz',allow_pickle=False) as b:
    WEIGHTS=dict(b)

def latent(z):
    # Per-plane and per-orientation phase and power summaries.
    f=represent(z,'robust')
    t=REF*abs(REF)
    u=similarity(f[...,:3,:],t)
    a=[]
    for mask in [Y==0,X==0,(X!=0)&(Y!=0)]:
        v=f[...,:3,mask]
        b=t[:,mask]
        a.extend([similarity(v,b),np.mean(np.abs(v),axis=-1)])
    directional=np.concatenate(a,axis=-1).astype('f')
    prev=linear(design(z,'robust'),PREV['robust'])
    pure=linear(design(z,'phase'),PREV['phase'])
    pooled=linear(design(z,'summary'),PREV['summary'])
    tpl=similarity(f,PREV['template']).mean(-1)
    combined=np.concatenate([np.stack([prev,pure,pooled*.25,tpl*5],axis=-1),u*3],axis=-1).astype('f')
    return combined,directional
def poly(base,direct,a,ring,bands,which):
    k=5 if 'search' in which else 3
    # Aggregate per-hypothesis evidence, preserving the native and size-adjusted checks.
    x=base[...,:k,:]
    d=direct[...,:k,:]
    use=which=='Directional' or 'directions' in which
    if which=='Directional':return np.concatenate([d[...,0,:],d.max(-2)],-1)
    core=[x[...,0,:],x[...,1,:],x.max(-2)]
    if use:
        core.extend([d[...,0,:],d.max(-2)])
    if k==5:
        core.extend([a[...,:3].max(-1,keepdims=True),a.max(-1,keepdims=True),x[...,3,:]])
    ring=np.where(ring<-.5,0,ring)
    ring_s=np.clip(ring*90,-3,5)
    core.extend([np.clip(bands,-3,4),ring_s[...,None]])
    return np.concatenate(core,axis=-1).astype('f')

NAME='Combined + search'
CUTOFF=2.9928721023559572

def measure(pic):
    if min(pic.size)<480:
        return dict(score=None,threshold=CUTOFF,match=None,reason='resolution')
    rgb=as_rgb(pic)
    v=cpu_extract(rgb)
    z=v['z'][None,None]
    base,direct=latent(z)
    aug=linear(design(z,'robust'),WEIGHTS['aug'])
    x=poly(base,direct,aug,np.array([[v['ring']]]),v['bands'][None,None],NAME)
    x=(x.clip(-8,8)-WEIGHTS[NAME+' mu'])/WEIGHTS[NAME+' sd']
    s=float(linear(x,WEIGHTS[NAME])[0,0])
    prior=float(base[0,0,:3,0].max())
    a,b=map(float,phase_rgb(rgb))
    phase=bool(extra(a,b,prior))
    return dict(score=s,threshold=CUTOFF,match=s>=CUTOFF or phase,
                channelMatch=s>=CUTOFF,phaseMatch=phase,phase2=a if a!=-1 else None,
                phase15=b if b!=-1 else None,support=prior)
