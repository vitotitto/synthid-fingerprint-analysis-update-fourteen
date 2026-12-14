"""Browser adapter for the fixed, internal Q85 JPEG."""
import io
import numpy as np
from PIL import Image
from js import jpegCodec
from pyodide.ffi import to_js
from pathlib import Path

def run(op, data, w=0, h=0):
    return jpegCodec(op,to_js(np.frombuffer(data,np.uint8)),w,h).to_py()

def open_input(path):
    with Image.open(path,formats=("JPEG","PNG")) as im:
        if im.format=="PNG": return im.copy()
        mode="CMYK" if im.mode=="CMYK" else "RGB"
        rgb=run(mode,Path(path).read_bytes(),*im.size)
        pic=Image.frombytes(mode,im.size,bytes(rgb),"raw","CMYK;I" if mode=="CMYK" else mode)
        pic.info["exif"]=im.info.get("exif",b"")
        return pic

def encode(image,q,ss):
    assert q==85 and ss==2 and image.size==(1000,1000) and image.mode=="RGB"
    return bytes(run("encode",image.tobytes()))

def extract(data):
    with Image.open(io.BytesIO(data)) as f:
        tables=[np.array(f.quantization[k],dtype=float).reshape(8,8) for _,_,_,k in f.layer]
    buf=run("coefficients",data)
    coeff=np.frombuffer(buf,dtype=np.int16).copy()
    blocks=[v.reshape(-1,n,8,8) for v,n in zip(np.split(coeff,[1000000,1000000+3969*64]),(125,63,63))]
    return blocks,[(1000,1000),(500,500),(500,500)],tables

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
