"""Coefficient reader for Fourteen's in-memory three-plane JPEG."""
from functools import lru_cache
from pathlib import Path
from ctypes.util import find_library
import ctypes as ct
import io, os, sys
import numpy as np
from PIL import Image

class Region(ct.Structure):
    _fields_=[(name,ct.c_int) for name in ['x','y','w','h']]


Filter=ct.CFUNCTYPE(ct.c_int,ct.POINTER(ct.c_short),Region,Region,ct.c_int,ct.c_int,ct.c_void_p)


class Transform(ct.Structure):
    _fields_=[('r',Region),('op',ct.c_int),('options',ct.c_int),('data',ct.c_void_p),('customFilter',Filter)]

@lru_cache(maxsize=1)
def library():
    names = [os.environ.get("TURBOJPEG_LIBRARY"), find_library("turbojpeg")]
    for folder in (Path(sys.prefix) / "Library" / "bin", Path(sys.prefix) / "lib", Path(sys.prefix) / "bin"):
        names.extend(str(folder / name) for name in
                     ("turbojpeg.dll", "libturbojpeg.so", "libturbojpeg.so.0", "libturbojpeg.dylib"))
    if os.name == "nt":
        names.extend(str(p) for p in sorted((Path(sys.prefix)/"pkgs").glob(
            "libjpeg-turbo-3.*/Library/bin/turbojpeg.dll"), reverse=True))
    for name in filter(None,names):
        try:
            lib=ct.CDLL(name)
            lib.tj3Init.argtypes=[ct.c_int];lib.tj3Init.restype=ct.c_void_p
            lib.tj3Destroy.argtypes=[ct.c_void_p];lib.tj3Destroy.restype=None
            lib.tj3GetErrorStr.argtypes=[ct.c_void_p];lib.tj3GetErrorStr.restype=ct.c_char_p
            lib.tj3Transform.argtypes=[ct.c_void_p,ct.c_char_p,ct.c_size_t,ct.c_int,
                ct.POINTER(ct.c_void_p),ct.POINTER(ct.c_size_t),ct.POINTER(Transform)]
            lib.tj3Transform.restype=ct.c_int
            return lib
        except (AttributeError,OSError):
            continue
    raise RuntimeError('Set TURBOJPEG_LIBRARY to a libturbojpeg 3 shared library.')



def extract(data):
    with Image.open(io.BytesIO(data)) as f:
        w,h=f.size
        layers=f.layer
        assert len(layers)==3
        tables=[np.array(f.quantization[k],dtype=float).reshape(8,8) for _,_,_,k in layers]
    mx=max(x for _,x,_,_ in layers)
    my=max(y for _,_,y,_ in layers)
    sizes=[((h*y+my-1)//my,(w*x+mx-1)//mx) for _,x,y,_ in layers]
    result=[np.empty(((h0+7)//8,(w0+7)//8,8,8),dtype='i2') for h0,w0 in sizes]
    filled=[np.zeros(a.shape[:2],bool) for a in result]
    errors=[]
    @Filter
    def capture(addr,area,plane,j,index,info):
        try:
            if any(v%8 for v in [area.w,area.h,area.x,area.y]):raise ValueError('Invalid block coordinates')
            ny,nx=area.h//8,area.w//8
            yy,xx=area.y//8,area.x//8
            bh,bw=result[j].shape[:2]
            htake,wtake=min(ny,bh-yy),min(nx,bw-xx)
            if htake>0 and wtake>0:
                src=np.ctypeslib.as_array(addr,shape=(ny*nx*64,)).reshape(ny,nx,8,8)
                result[j][yy:yy+htake,xx:xx+wtake]=src[:htake,:wtake]
                filled[j][yy:yy+htake,xx:xx+wtake]=True
            return 0
        except Exception as e:
            errors.append(str(e))
            return -1
    lib=library()
    handle=lib.tj3Init(2)
    if not handle:raise RuntimeError('JPEG transform initialization failed')
    try:
        dst=ct.c_void_p()
        size=ct.c_size_t()
        transform=Transform(Region(0,0,0,0),0,16,None,capture)
        status=lib.tj3Transform(handle,data,len(data),1,ct.byref(dst),ct.byref(size),ct.byref(transform))
        if status or not all(a.all() for a in filled):raise ValueError(str(errors or 'Incomplete JPEG plane coverage'))
    finally:lib.tj3Destroy(handle)
    return result,sizes,tables

def encode(image,q,ss):
    with io.BytesIO() as out:
        image.save(out,format='JPEG',quality=q,subsampling=ss)
        return out.getvalue()

def quadrants(ny,nx):
    for ys in [slice(0,ny//2),slice(ny//2,ny)]:
        for xs in [slice(0,nx//2),slice(nx//2,nx)]:
            yield ys,xs

def derivative(k,scale,q):
    """Derivative for a positive Cauchy code, with scale expressed in quantization steps."""
    left=k-.5
    right=k+.5
    s2=scale**2
    mass_angle=np.arctan2(scale,s2+left*right)
    return 2*k*scale/((s2+left*left)*(s2+right*right)*mass_angle*q)

def innovation(a):
    return a[1:-1,1:-1]-.25*(a[:-2,1:-1]+a[2:,1:-1]+a[1:-1,:-2]+a[1:-1,2:])

def native_influence(block, quant):
    s = block.reshape(-1, 64).astype('int32')
    s[:, 0] = 0
    mag = abs(s)
    p = ((mag != 0).sum(axis=0) + .5) / (len(s) + 1)
    scale = .5 * np.tan(np.pi * p / 2)
    levels = np.arange(1, mag.max() + 1, dtype='d')[:, None]
    lookup = np.vstack([np.zeros(64), derivative(levels, scale, quant.ravel())])
    return np.sign(s) * lookup[mag, np.arange(64)]

FOOTPRINT=np.ones((5,5),bool)
FOOTPRINT[2,2]=False
