import json
from PIL import Image
from . import browser, ring, lattice, _jpeg, multichannel, diamond

def analyse(path):
    with Image.open(path,formats=('JPEG','PNG')) as im:
        if im.width*im.height>24_000_000 or max(im.size)>32768:
            raise ValueError('size limit')
        if getattr(im,'n_frames',1)!=1:raise ValueError('expected still image')
        fmt=im.format
        if 'A' in im.getbands() or 'transparency' in im.info:
            if im.convert('RGBA').getchannel('A').getextrema()[0]<255:
                raise ValueError('transparent image')
    with _jpeg.open_input(path) as picture:
        r=ring.measure(picture,True)
        grid=lattice.check(picture)
        d=diamond.measure(picture)
        m=multichannel.measure(picture)
    f=json.loads(browser.measure(path))
    return json.dumps(dict(f=f,r=r,g=grid,d=d,m=m,format=fmt),separators=(',',':'),allow_nan=False)
