"""The same reporting entry point runs in the build and in the browser."""
import json
import numpy as np
from PIL import Image
from . import _engine as engine
from . import evidence

def measure(path):
    with Image.open(path, formats=("JPEG","PNG")) as im:
        if im.width*im.height>24_000_000:
            raise ValueError("size limit")
        if getattr(im,"n_frames",1)!=1:
            raise ValueError("expected still image")
        w,h=im.size
        if im.getexif().get(274,1) in (5,6,7,8):
            w,h=h,w
    details = evidence.explain(path)
    maps=details["maps"]
    if not np.allclose(maps.sum(axis=(1,2)),details["waves"].real,atol=2e-4,rtol=1e-5):
        raise ArithmeticError("Regional scores disagree with the measured frequency contributions.")
    def pairs(z):
        return np.column_stack([z.real,z.imag]).round(7).tolist()
    return json.dumps(dict(**details['result'], width=w, height=h,
        sites=details['frequencies'].tolist(), positions=details['positions'].round(4).tolist(),
        vectors=pairs(details['waves']), observed=pairs(details['observed']),
        maps=maps.round(8).tolist(), grid=details['regions'].round(7).tolist(),
        core=details['core'], rest=details['rest'], bias=details['intercept'],
        adjustments=details['adjustments']),allow_nan=False,separators=(',',':'))
