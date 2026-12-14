"""Inference for the frozen three-channel Fourteen detector."""
from pathlib import Path
from functools import lru_cache
import io, json
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import uniform_filter, median_filter, maximum_filter
from scipy.fft import idctn, next_fast_len, fft2
from scipy.signal.windows import tukey
from scipy.stats import qmc
from . import _jpeg as jc

with np.load(Path(__file__).with_name("fourteen.npz"), allow_pickle=False) as bank:
    sites=bank["sites"]
    W,knots,beta=bank["weights"],bank["knots"],bank["beta"]
    cfg=json.loads(bank["config"].item())

N=len(sites)
order=np.arange(N)
harm=sites//14
auto=cfg["base"]
scaling=cfg["scaling"]
threshold=scaling["threshold"]
freeidx=[2,4,5,6,7,8]

# Build frequency responses from the JPEG coefficient and pixel planes.
def ac_field(block,q,local=False):
    ny,nx=block.shape[:2]
    grid=np.empty((ny,nx,8,8),'f')
    for ys,xs in jc.quadrants(ny,nx):
        sl=block[ys,xs]
        psi=jc.native_influence(sl,q)
        psi-=psi.mean(axis=0)
        grid[ys,xs]=psi.reshape(sl.shape)
    v=idctn(grid,axes=(-2,-1),norm='ortho').transpose(0,2,1,3).reshape(ny*8,nx*8)
    if not local:return v,None
    # Suppress edges with large AC energy. Soft local contrast normalization.
    f=block.astype('f')*q.astype('f')
    f[:,:,0,0]=0
    e=uniform_filter(np.log1p((f*f).sum((2,3))/64.),size=3,mode='reflect')
    weight=np.clip(np.exp(-.32*(e-np.median(e))),.1,4.)
    return v,(v.reshape(ny,8,nx,8)*weight[:,None,:,None]).reshape(ny*8,nx*8)
def dc_field(block,q):
    u=jc.innovation(block[:,:,0,0].astype(float))
    scale=np.maximum(.5,median_filter(abs(u),footprint=jc.FOOTPRINT,mode='reflect'))
    delta=np.zeros(block.shape[:2],'f')
    delta[1:-1,1:-1]=jc.derivative(u,scale,q[0,0])
    return delta
def raw_fields(parts):
    coeff,sh,qt=parts
    for i,q in enumerate(qt):
        h,w=sh[i]
        block=coeff[i][:h//8,:w//8]
        a,alt=ac_field(block,q,i==0)
        yield a,h,w
        if i==0:yield alt,h,w
        yield dc_field(block,q),h/8,w/8
@lru_cache(maxsize=64)
def window(height,width,h,w):
    v=tukey(int(np.ceil(h)),.18)[:height].astype('f')
    u=tukey(int(np.ceil(w)),.18)[:width].astype('f')
    return v[:,None]*u[None,:]
def spectrum(img,h,w):
    # Handle noninteger block extents by applying the precise frequency factor when probing.
    ny=next_fast_len(int(np.ceil(h)));nx=next_fast_len(int(np.ceil(w)))
    z=fft2(img*window(*img.shape,h,w),s=(ny,nx))
    power=(z.real*z.real+z.imag*z.imag)
    bg=np.maximum(1.e-12,(uniform_filter(power,11,mode='wrap')*121.-uniform_filter(power,3,mode='wrap')*9.)/112.)
    return z,bg,h,w
def prepare(parts):return [spectrum(*f) for f in raw_fields(parts)]
def interp_terms(coord,n,extent):
    # sinc interpolation of centre-referenced FFT bins with a short Lanczos taper
    u=coord*n/extent
    grid=np.floor(u).astype(int)[...,None]+np.arange(-4,6)
    r=(u[...,None]-grid).astype('f')
    win=(np.sinc(r)*np.sinc(.2*r))
    # If the FFT is padded, centre according to the FFT grid, then account for that padding.
    win=win*np.exp(1j*np.pi*((1-1/n)*grid+(coord-u)[...,None])).astype('complex64')
    return grid%n,win
def direct(spec,coords):
    z,bg,h,w=spec
    ny,nx=z.shape
    y,x=coords.T
    iy=np.rint(y*ny/h).astype(int);ix=np.rint(x*nx/w).astype(int)
    valid=(abs(y)*2<h)&(abs(x)*2<w)
    # Evaluations exactly on native integer bins need no interpolation.
    if h==ny and w==nx and np.array_equal(iy,y) and np.array_equal(ix,x):
        raw=z[iy%ny,ix%nx]*np.exp(1j*np.pi*(y*(1-1/h)+x*(1-1/w)))
    else:
        yy,yw=interp_terms(y,ny,h)
        xx,xw=interp_terms(x,nx,w)
        raw=np.einsum('ij,ijk,ik->i',yw,z[yy[:,:,None],xx[:,None,:]],xw)
    power=bg[iy%ny,ix%nx]
    return np.where(valid,raw/np.sqrt(power+abs(raw)**2/16),0).astype('complex64')

def decoded(block,q,shape):
    h,w=shape
    a=idctn(block.astype('f')*q.astype('f'),axes=(-2,-1),norm='ortho')
    return a.transpose(0,2,1,3).reshape(a.shape[0]*8,a.shape[1]*8)[:h,:w]
def soft(img,n,b):
    # Softly whiten both large edges and local texture. Preserve signed coherent weak residuals.
    e=img-uniform_filter(img,n,mode='reflect')
    mag=uniform_filter(abs(e),n*2+1,mode='reflect')
    return e/(mag+.35*abs(e)+b)
def enhanced(parts):
    spec=prepare(parts)
    cf,sh,qt=parts
    for i in range(3):
        u=decoded(cf[i],qt[i],sh[i])
        if i==0:
            spec.append(spectrum(soft(u,3,.30),*sh[i]))
            spec.append(spectrum(soft(u,13,.85),*sh[i]))
        else:spec.append(spectrum(soft(u,9,.48),*sh[i]))
    return spec

# Search with the first 11 sites and evaluate all 120 at the proposed alignments.
pick=order[:11]
assert np.all(abs(harm[pick,1])<=1)
freq=sites[pick]
mult=harm[pick]
# A fractional position grid. The picture's shorter edge can contribute any fraction.
gy=np.arange(210,601)/600.
gx=np.arange(20,57)/56.
phase=np.exp(-2j*np.pi*(np.arange(64)/64.)[:,None]*mult[None,:,0]).astype('complex64')
yp=mult[:,1]>0;yn=mult[:,1]<0;yz=mult[:,1]==0
assert not (yp[8:].any() or yn[8:].any())
@lru_cache(maxsize=500)
def plan(n,extent,coord,vertical):
    grid=(gy if vertical else gx) if coord else np.array([1.])
    g=grid*coord
    rc,w=interp_terms(g,n,extent)
    # Gather the minimum required DFT span for this axis.
    unique,ii=np.unique(rc,return_inverse=True)
    mat=np.zeros((len(g),len(unique)),dtype='complex64')
    mat[np.arange(len(g))[:,None],ii.reshape(rc.shape)]=w
    s=g*n/extent
    lo=np.floor(s).astype(int)
    return unique,mat,lo%n,(lo+1)%n,(s-lo).astype('f'),(abs(g)*2<extent)
def gridpart(spec,fy,fx):
    z,bg,h,w=spec
    a,py,iy,jy,dy,vy=plan(z.shape[0],h,int(fy),True)
    if not np.any(vy):return 0.
    b,px,ix,jx,dx,vx=plan(z.shape[1],w,int(fx),False)
    if not np.any(vx):return 0.
    # Separable interpolation along each axis. Complex values are centred before interpolation.
    u=py@(z[np.ix_(a,b)]@px.T)
    d=bg[iy[:,None],ix]*(1-dx)+bg[iy[:,None],jx]*dx
    e=bg[jy[:,None],ix]*(1-dx)+bg[jy[:,None],jx]*dx
    power=d+(e-d)*dy[:,None]
    return u*(vy[:,None]&vx)/np.sqrt(np.maximum(power,1.e-12)+abs(u)**2/16.)

def search(grid,ks=(8,11),keep=False):
    # Keep a common displacement for all frequencies. Horizontal phase is eliminated exactly.
    flat=grid.reshape(len(pick),-1)
    def term(mask):
        a=phase[:,mask]@flat[mask]
        return a
    side=term(yp)+term(yn).conj()
    sideamp=abs(side)
    ref={}
    for k in ks:
        t=term(yz&(np.arange(len(pick))<k)).real+sideamp
        zero=flat[:k].real.sum(axis=0).reshape(len(gy),len(gx))
        ref['full'+str(k)]=float(zero[-1,-1])
        iy=zero[:,-1].argmax();ix=zero[-1,:].argmax()
        if zero[iy,-1]>zero[-1,ix]:ix=len(gx)-1
        else:iy=len(gy)-1
        ref['centre'+str(k)]=float(zero[iy,ix])
        ref['cy'+str(k)]=float(gy[iy]);ref['cx'+str(k)]=float(gx[ix])
        t=t.reshape(64,len(gy),len(gx))
        j,iy,ix=np.unravel_index(t.argmax(),t.shape)
        # Local second-order correction for non-grid scale and vertical phase.
        sy=0.;sx=0.;st=0.;gain=0.
        def adj(a,b,c):
            den=max(1.e-8,2.*float(b)-float(a)-float(c))
            delta=np.clip((float(c)-float(a))*.5/den,-.5,.5)
            return float(delta),float(.5*delta*delta*den)
        if 0<iy<len(gy)-1:
            sy,extra=adj(*t[j,iy-1:iy+2,ix]);gain+=extra
        if 0<ix<len(gx)-1:
            sx,extra=adj(*t[j,iy,ix-1:ix+2]);gain+=extra
        st,extra=adj(t[j-1,iy,ix],t[j,iy,ix],t[(j+1)%64,iy,ix]);gain+=extra
        y=gy[iy]+sy/600.;x=gx[ix]+sx/56.
        ty=(j+st)/64.
        local=flat[:k,iy*len(gx)+ix]*np.exp(-2j*np.pi*mult[:k,0]*ty)
        tx=np.angle(local[yp[:k]].sum()+local[yn[:k]].sum().conj())/(2*np.pi)
        ref['free'+str(k)]=float(t[j,iy,ix]+gain)
        for name,val in [('ry',y),('rx',x),('ty',ty),('tx',tx)]:
            ref[name+str(k)]=float(val)
    return ref

def adapt(q,y):
    i=np.clip(np.searchsorted(knots,y),1,len(knots)-1)
    a=np.clip((y-knots[i-1])/(knots[i]-knots[i-1]),0.,1.).astype('f')[...,None,None]
    return W[q,i-1]*(1-a)+W[q,i]*a
lookup=np.stack([adapt(q,gy)[:,:11] for q in range(2)])
def grids(p,q):
    initial=np.empty((11,len(gy),len(gx)),'complex64')
    adaptive=np.empty_like(initial)
    for k,j in enumerate(pick):
        old=0.; new=0.
        for i,spec in enumerate(p):
            w=lookup[q,:,k,i,None]
            keep1=i<7 and beta[j,i]!=0.
            if not keep1 and abs(w).max()<.004:continue
            tmp=gridpart(spec,*freq[k])
            if keep1:old=old+beta[j,i]*tmp
            new=new+w*tmp
        initial[k]=old;adaptive[k]=new
    return initial,adaptive
def shortlist(grid,k=5):
    # Eliminate horizontal shift exactly. Distinct candidates require separation in at least one scale.
    flat=grid.reshape(len(pick),-1)
    side=phase[:,yp]@flat[yp]+(phase[:,yn]@flat[yn]).conj()
    t=((phase[:,yz]@flat[yz]).real+abs(side)).reshape(64,len(gy),len(gx))
    val=t.max(0)
    mask=maximum_filter(val,(11,7),mode='nearest')==val
    opts=np.flatnonzero(mask)
    opts=opts[np.argsort(-val.ravel()[opts])[:k]]
    if len(opts)<k:opts=np.pad(opts,(0,k-len(opts)),mode='edge')
    iy,ix=np.unravel_index(opts,val.shape)
    j=t[:,iy,ix].argmax(0)
    def adj(a,b,c):
        den=np.maximum(1.e-8,2.*b-a-c)
        return np.clip(.5*(c-a)/den,-.5,.5)
    sy=adj(t[j,iy-1,ix],t[j,iy,ix],t[j,np.minimum(iy+1,len(gy)-1),ix])*((iy>0)&(iy<len(gy)-1))
    sx=adj(t[j,iy,ix-1],t[j,iy,ix],t[j,iy,np.minimum(ix+1,len(gx)-1)])*((ix>0)&(ix<len(gx)-1))
    st=adj(t[j-1,iy,ix],t[j,iy,ix],t[(j+1)%64,iy,ix])
    ty=(j+st)/64.
    local=grid[:,iy,ix]*np.exp(-2j*np.pi*mult[:,0,None]*ty)
    tx=np.angle(local[yp].sum(0)+local[yn].sum(0).conj())/(2*np.pi)
    v=np.column_stack([gy[iy]+sy/600.,gx[ix]+sx/56.,ty,tx])
    zero=grid.real.sum(0)
    ay=zero[:,-1].argmax();ax=zero[-1,:].argmax()
    cy,cx=(gy[ay],1.) if zero[ay,-1]>zero[-1,ax] else (1.,gx[ax])
    stats=[float(val[iy[0],ix[0]]),float(val[iy[1],ix[1]]),float(np.mean(val)),float(np.std(val)),float(np.sqrt(np.mean(abs(flat)**2)))]
    return np.vstack([[cy,cx,0.,0.],v]),stats
def probe(p,c):
    a=c.reshape(-1,2)
    return np.stack([direct(z,a) for z in p],axis=-1).reshape(*c.shape[:-1],len(p))
def details(p,q,poses):
    # The scoring sites past rank eleven have never entered the proposal search.
    coords=sites[order[:N]]
    wave=coords[None,:,:]*poses[:,None,:2]
    ph=np.exp(-2j*np.pi*(poses[:,2:]@(coords.T/14))).astype('complex64')
    filt=adapt(q,poses[:,0])
    z=probe(p,wave)*ph[:,:,None]
    zold=(z[:,:,:7]*beta[order[:N]]).sum(2)
    za=(z*filt).sum(2)
    def group(a):
        return [a[:,start:end].real.sum(1) for start,end in [(0,11),(11,17),(17,32),(32,64),(64,N)]]
    # Four overlapping regional scores. Multiplication by sine in space is a difference of two side bins.
    offsets=np.stack([wave[:,:11]+np.array(o) for o in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)]])
    # Evaluate side bins at a common local normalization so they may be combined linearly.
    delta=probe(p,offsets)*ph[None,:,:11,None]
    val=(delta*filt[None,:,:11]).sum(3).sum(2)
    ay=((val[1]-val[0])/(2j)).real;ax=((val[3]-val[2])/(2j)).real
    both=((val[6]+val[7]-val[4]-val[5])/4.).real
    core=za[:,:11]
    total=core.sum(1).real
    windows=np.stack([total+iy*ay+ix*ax+iy*ix*both for iy in [-1,1] for ix in [-1,1]])
    anchor=core[:,[0,4]].sum(1).real
    tilt=core[:,[1,2,3,5,6,7]].sum(1).real
    axis=core[:,8:].sum(1).real
    return np.column_stack([*group(zold),*group(za),anchor,tilt,axis,windows.min(0),windows.std(0),
        abs(core).sum(1),abs(core.imag).sum(1),np.sum(core.real>0,1),np.maximum(0,-core.real).sum(1)])

K=32
S=sites[order[:K]]
M=S//14
shift=np.array([[-.42,0],[.42,0],[0,-.42],[0,.42],[-2,0],[2,0],[0,-2],[0,2]])
# Compare the complex response on a regular design of trial scales, specific to this picture.
other_scales=.35+.65*qmc.Sobol(2,scramble=True,seed=1313).random_base2(6)
def linear(q,ys):
    o,s=(3.81,5.1) if q==0 else (3.57,3.59)
    old=np.pad(beta[order[:K]],((0,0),(0,4)))
    wa=adapt(q,ys)[:,:K]
    f=.80*wa/s+.20*old[None]/o
    for i,j,x1,x2 in [(11,17,.90,.95),(17,32,.8,.9)]:
        f[:,i:j]=.65*x1*wa[:,i:j]/s+.35*x2*old[None,i:j]/o
    return f
def measurements(p,r):
    u=np.asarray(r['pose']);q=r['quality']
    w=linear(q,u[:,0])
    coord=S[None]*u[:,None,:2]
    rot=np.exp(-2j*np.pi*(u[:,2:]@M.T)).astype('complex64')
    base=probe(p,coord)*rot[:,:,None]
    central=base*w
    # Reference sites span the whole scale range and are sampled independently of any proposed peaks.
    bg=probe(p,S[None,:17]*other_scales[:,None,:])*linear(q,other_scales[:,0])[:,:17]
    wave=coord[None,:,:17]+shift[:,None,None,:]
    side=(probe(p,wave)*rot[None,:,:17,None]*w[None,:,:17]).sum(-1)
    # Marginal power and independently fitted phase of luminance versus colour.
    yidx=[0,1,2,7,8]
    y=central[:,:,yidx].sum(-1)
    chroma=central.sum(-1)-y
    powers=np.mean(abs(bg.sum(-1))**2,axis=0)
    return {'u':central.sum(-1),'luma':y,'chroma':chroma,'near':side,'bg':powers,
            'bg_ch':np.mean(abs(bg)**2,axis=0),'ch':central[:,:17]}
def alignment_packet(parts):
    p=enhanced(parts)
    first,second=grids(p,int(parts[2][0][0,0]>=9))
    a=search(first)
    raw=np.array([a[k] for k in auto['names']])
    zz=(raw-auto['mu'])/auto['sd']
    initial=[[1.,1.,0.,0.],[a['cy11'],a['cx11'],0.,0.],[a['ry11'],a['rx11'],a['ty11'],a['tx11']]]
    poses,stats=shortlist(second)
    allposes=np.vstack([initial,poses])
    q=int(parts[2][0][0,0]>=9)
    r=details(p,q,allposes)
    meta=dict(quality=q,initial_score=float(zz.max()),initial=int(zz.max()>auto['threshold']),route=int(zz.argmax()),
              raw=raw.tolist(),pose=allposes.tolist(),data=r.tolist(),field=stats)
    return meta,p

def transforms(rows):
    a=np.asarray([r['data'] for r in rows])
    f=np.asarray([r['field'] for r in rows])
    raw=np.asarray([r['raw'] for r in rows])
    q=np.asarray([r['quality'] for r in rows])
    sf=np.where(q==0,5.10,3.59)[:,None]
    so=np.where(q==0,3.81,3.57)[:,None]
    old=a[:,:,0]/so
    core=a[:,:,5]/sf
    mix=.20*old+.8*core
    # Zero entries mean no positive replication during training. Tail scores are signed.
    tail=a[:,:,6:10]/sf[:,:,None]
    oldtail=a[:,:,1:5]/so[:,:,None]
    transverse=tail[:,:,0]
    confirm=tail@np.array([.90,.80,.60,.35])
    pooled=.65*confirm+.35*(oldtail@np.array([.95,.90,.65,.40]))
    norm=f[:,2:3]/sf
    # Soft correction for images which give high scores for many transforms, capped to protect strong matches.
    background=np.clip(norm-2.7,-.65,.6)
    energy=np.clip(a[:,:,15]/sf-core-.75,-.75,2.)
    perp=a[:,:,16]/sf-2.2
    local=a[:,:,14]/sf-1.5
    # A multiplicative correction estimated from the search field within this image.
    # On development controls mean maximum / mean field was 1.86 at both qualities.
    divisor=np.clip(norm/2.7,.67,1.5)
    relative=mix/divisor
    penalty=.3*energy+.15*perp+.1*local

    return (dict(aligned=mix, relative=relative, relative_check=relative+.55*pooled),)

def phase_model(z):
    # Candidates already have an estimated translation. Evaluate a common two-dimensional correction
    # against 14 aligned harmonics. Use both the coarse aliases and a fine 128-step vertical phase grid.
    idx=np.flatnonzero(abs(M[:17,1])<=1)
    u=z[:,:,idx]
    freq=M[idx]
    ny=128
    angles=np.arange(ny)*2*np.pi/ny
    wy=np.exp(-1j*angles[:,None]*freq[None,:,0]).astype('complex64')
    def group(n):
        m=freq[:,1]==n
        return u[:,:,m]@wy[:,m].T
    side=group(1)+group(-1).conj()
    phase_search=group(0).real+abs(side)
    sel=phase_search.argmax(2)
    dy=angles[sel]
    dx=np.angle(np.take_along_axis(side,sel[:,:,None],axis=2).squeeze(2))
    dY=(dy+np.pi)%(2*np.pi)-np.pi
    adjust=np.exp(-1j*(dy[:,:,None]*M[None,None,:,0]+dx[:,:,None]*M[None,None,:,1]))
    delta=np.sum((z*(adjust-1.)).real,axis=2)
    alias=phase_search.max(2)-phase_search[:,:,0]
    return delta,dY,dx,alias
def features(records,a):
    val=transforms(records)[0]
    b=val['relative_check']
    q=np.array([r['quality'] for r in records])
    f=np.array([r['field'] for r in records])
    sf=np.where(q==0,5.10,3.59)
    norm=np.clip(f[:,2]/sf/2.7,.67,1.5)
    coeff=np.ones((len(q),K),dtype='f')*.55
    coeff[:,:11]=1/norm[:,None]
    z=a['u']*coeff[:,None,:]
    # Check that the component construction recovers the existing detector.
    assert np.max(abs(z[:,:,:11].real.sum(2)-val['relative']))<.0001
    delta,dy,dx,alias=phase_model(z)
    near=a['near']*coeff[:,None,None,:17]
    # Centre response, local offsets and exact trial phase at the same proposed scale.
    center=z[:,:,:17]
    grad_y=(near[:,1]-near[:,0])/.84
    grad_x=(near[:,3]-near[:,2])/.84
    ky=S[:17,0]/126
    kx=S[:17,1]/14
    # Quadratic interpolation of the local agreement surface in the scale coordinates.
    def step(g,h,axis):
        slope=(g.real*axis).sum(-1)
        curvature=np.maximum((-h.real*axis**2).sum(-1),.6*(abs(center)*axis**2).sum(-1)+.1)
        d=np.clip(slope/curvature,-.23,.23)
        return slope*d-.5*curvature*d*d,d
    gainy,sy=step(grad_y,(near[:,1]+near[:,0]-2*center)/(.42**2),ky)
    gainx,sx=step(grad_x,(near[:,3]+near[:,2]-2*center)/(.42**2),kx)
    gain=np.minimum(.75,gainx+gainy)
    refs=a['bg']*coeff[:,:17]**2
    # Average variance of a random matched pose. Estimate independently of the chosen peak.
    spread=np.sqrt(refs.sum(1)/2.)[:,None]
    groups=[slice(0,11),slice(11,17),slice(17,32)]
    rem=b-z.sum(-1).real
    check=z[:,:,11:].real.sum(-1)
    energy=abs(center)
    incoherent=energy.sum(-1)-center.real.sum(-1)
    noise=np.sum(abs(near[:,4:])**2,axis=-1).mean(1)
    sideamp=near[:,4:].real.sum(-1)
    sat=(center.real**2).sum(-1)
    # Alignment of separately measured brightness and colour fields within core sites.
    luminance=a['luma'][:,:,:17]*coeff[:,None,:17]
    colour=a['chroma'][:,:,:17]*coeff[:,None,:17]
    coarse=np.array([0,4])
    yphase=luminance[:,:,:11].real.sum(-1)
    cphase=colour[:,:,:11].real.sum(-1)
    cbase=colour[:,:,coarse]
    cbasephase=cbase.real.sum(-1)
    align_cost=abs(cbase).sum(-1)-cbasephase
    othercolour=colour.real.sum(-1)-cbasephase
    phasejitter=np.abs(center.imag).sum(-1)
    # Random-pose strength and the peak-to-mean margin from the whole image.
    bgmean=f[:,2:3]
    ratio=f[:,3:4]/bgmean
    other=f[:,1:2]/bgmean
    signal=f[:,0:1]/bgmean
    rel=val['relative']
    old=val['aligned']
    axis=center[:,:,[8,9,10,13,14]].real.sum(-1)
    anchor=center[:,:,coarse].real.sum(-1)
    firstextra=z[:,:,11:17].real.sum(-1)
    weights=np.sqrt(np.maximum(refs,1e-8))
    profile=np.abs(center)/(weights[:,None,:]+.04)
    sky=center.real/(weights[:,None,:]+.04)
    per=energy/(energy.sum(-1,keepdims=True)+.01)
    def expand(x):return np.broadcast_to(x,b.shape)
    fields=dict(score=b,core=rel,raw=old,tail=b-rel,transverse=z[:,:,[11,12,15]].real.sum(-1),late=rem,other=z[:,:,17:].real.sum(-1),
                extra=firstextra,axis=axis,anchor=anchor,correction=delta,alias=alias,gain=gain,
                dispersion=expand(spread),null=expand(norm[:,None]),relative_spread=expand(ratio),second=expand(other),
                strongest=expand(signal),neighbour=np.sqrt(noise),side_agree=sideamp.mean(1),side_rms=np.sqrt(np.mean(sideamp**2,1)),
                vertical=grad_y.real.sum(-1),horizontal=grad_x.real.sum(-1),brightness=yphase,colour=cphase,
                anchorcolour=cbasephase,finecolour=othercolour,colour_error=align_cost,
                incoherent=incoherent,phasejitter=phasejitter,profile=profile.mean(-1),unweighted=sky.mean(-1),
                concentrated=(per**2).sum(-1),maximum=energy.max(-1),coherence=(center.real>0).sum(-1),
                neg=np.maximum(0,-center.real).sum(-1),dy=dy,dx=dx,sy=sy,sx=sx)
    return fields

def common(f):
    # Score offsets have a common unit, the free-search response before null calibration.
    # Limit influence of any isolated auxiliary indicator.
    def clamp(x):return np.clip(x,-2.5,2.5)
    return dict(phase=clamp(f['correction']/.12),scale=clamp((f['gain']-.05)/.08),
        anchor=clamp((f['anchor']-.26*f['core'])/.58),
        noise=clamp((f['neighbour']-1.43)/.14),
        competing=clamp((f['second']-1.8)/.075),
        variance=clamp((f['relative_spread']-.19)/.008),
        offpeak=clamp((f['dispersion']-1)/.025),
        colour=clamp((f['finecolour']-.05)/.10),
        spread=clamp((f['phasejitter']-2.4)/.58),
        regional=clamp((f['side_rms']-1.14)/.43),
        consensus=clamp((f['unweighted']-.126*f['core'])/.065),
        transverse=clamp((f['transverse']-.04)/.1),
        other=clamp((f['other']-.05)/.12),
        late=clamp((f['late']-.01)/.06),
        axis=clamp((f['axis']-.14*f['core'])/.36),
        tail=clamp((f['tail']-.16)/.2),
        peak=clamp((f['maximum']-.26*f['core'])/.35),
        negative=clamp((f['neg']-.17)/.13))

def protected(z):
    active=np.array([0,1,3])
    groups=np.array([0,1,1])
    u=(z[:,active]-np.array(scaling['mu'])[groups])/np.array(scaling['sd'])[groups]
    return u.max(1),active[u.argmax(1)]

def branch(z):
    u=z[:,freeidx]
    return u.max(1),np.asarray(freeidx)[u.argmax(1)]

def decide(z,base,rule):
    keep,ix0=protected(base)
    u,ix=branch(z)
    free=(u-rule['cut'])/rule['sd']+threshold
    # Branch scores are margins relative to each branch's own cutoff, not probabilities.
    choice=np.where(free>keep,ix,ix0)
    return np.maximum(free,keep),choice,(keep>threshold)|(u>rule['cut'])

def predict(path):
    """Return the Fourteen score, threshold, decision and alignment route."""
    return _analyse(path, False)


def _analyse(path, illustrate, *, details_for_plot=False):
    """Apply the frozen standard Q85 rule to the full supplied field of view."""
    with jc.open_input(path) as im:
        pic = ImageOps.exif_transpose(im).convert("RGB").resize((1000,1000),Image.Resampling.LANCZOS)
    jpeg = jc.encode(pic,85,2)
    r,p = alignment_packet(jc.extract(jpeg))
    if not np.isfinite(r["field"]).all() or r["field"][2] <= 0:
        raise ValueError("No usable contrast for a phase measurement.")
    x = {name:value[None] for name,value in measurements(p,r).items()}
    f = features([r],x)
    terms = common(f)
    score = f["score"]
    adjusted = score + sum(terms[name]*w for name,w in cfg["coefficients"].items())
    value,choice,hit = decide(adjusted,score,cfg["rule"])
    if not np.isfinite(value[0]):
        raise ValueError("The image did not yield a finite score.")
    winner = int(choice[0])
    result = dict(score=float(value[0]), threshold=float(threshold), match=bool(hit[0]),
                route=("full" if winner==0 else "centre" if winner in (1,3) else "free"))

    if details_for_plot:
        # The notebook uses the exact spectra and winning fit from this pass.
        return result, p, r, winner, f, terms
    if not illustrate:
        return result
    # Read the fine luminance residual at the winning alignment. These are
    # measured complex amplitudes, before multiplication by learned phase weights.
    pose = np.asarray(r["pose"])[winner]
    rotation = np.exp(-2j * np.pi * (mult @ pose[2:]))
    observed = direct(p[7], freq * pose[:2]) * rotation
    # Each of these signed terms enters the relative core score, across all channels.
    scale = (5.10, 3.59)[r["quality"]]
    divisor = np.clip(r["field"][2] / scale / 2.7, .67, 1.5)
    support = x["u"][0, winner, :len(pick)].real / divisor
    return result, freq.copy(), observed, support
