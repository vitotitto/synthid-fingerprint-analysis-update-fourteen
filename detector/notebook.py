"""Small local notebook front end for the released Fourteen model."""
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from matplotlib import colors
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from . import predict
from .display import _repeat
from .evidence import explain

ROOT = Path(__file__).resolve().parent.parent
INK, GREY, LINE = '#152f31', '#475e61', '#d3dfdd'
TEAL, RUST = '#00766b', '#bd4b25'
MAP = colors.LinearSegmentedColormap.from_list(
    'wave_support', ['#c7471a', '#ffaf59', '#f4f6f4', '#56d9ca', '#00817d'])
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff', '.bmp'}


def _signed(x):
    return f'{x:+.2f}'.replace('-', '−')


def _load(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


class _Page:
    """Coordinates count from the top left of a 1200-unit figure."""
    def __init__(self, height):
        self.h = height
        self.fig = Figure(figsize=(12, height/100), dpi=100, facecolor='white')

    def text(self, x, y, text, size=11, colour=INK, bold=False, anchor='left'):
        self.fig.text(x/1200, 1-y/self.h, text, ha=anchor, va='center',
                      fontsize=size, color=colour, weight='bold' if bold else 'normal',
                      parse_math=False)

    def rule(self, y):
        self.fig.add_artist(Line2D([.02, .98], [1-y/self.h]*2,
                                   transform=self.fig.transFigure, color=LINE, lw=.85))

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x/1200, 1-(y+h)/self.h, w/1200, h/self.h])

    def display(self, description):
        from IPython.display import Image as InlineImage, display
        with BytesIO() as buf:
            self.fig.savefig(buf, format='png', dpi=125, facecolor='white')
            display(InlineImage(data=buf.getvalue(), width=1100, alt=description))


def _picture(ax, im, grid=None, limit=None):
    """Register the cell edges to the same pixel edges as the full photograph."""
    w, h = im.size
    ax.imshow(im, extent=(0,w,h,0), interpolation='lanczos')
    if grid is not None:
        rows, cols = grid.shape
        level = np.clip(grid/limit, -1, 1)
        rgba = MAP(.5 + .5*level)
        rgba[:, :, 3] = .09 + .78 * np.sqrt(abs(level))
        ax.imshow(rgba, extent=(0,w,h,0), interpolation='nearest')
        ax.vlines(np.arange(1, cols)*w/cols, 0, h, color='white', lw=.44, alpha=.32)
        ax.hlines(np.arange(1, rows)*h/rows, 0, w, color='white', lw=.44, alpha=.32)
    ax.set(xlim=(0,w), ylim=(h,0))
    ax.set_axis_off()


def _key(page, x, y, width, limit):
    ax = page.axes(x, y, width, 8)
    ax.imshow(np.linspace(-1,1,256)[None], cmap=MAP, aspect='auto', interpolation='nearest')
    ax.set_axis_off()
    page.text(x, y+25, _signed(-limit), 9.4, RUST)
    page.text(x+width/2, y+25, '0', 9.4, GREY, anchor='center')
    page.text(x+width, y+25, _signed(limit), 9.4, TEAL, anchor='right')


def _verdict(result):
    return 'Possible Gemini pipeline' if result['match'] else 'No clear match'


def compare_roses():
    """Rerun Fourteen locally. Historical external readings refer to exact file hashes."""
    with (ROOT/'results'/'case_checks.csv').open(encoding='utf-8', newline='') as stream:
        records = {r['sha256']: r for r in csv.DictReader(stream) if r['image']=='rose'}
    items = []
    for name, file in [('Original', 'rose_original.jpeg'),
                       ('After filtering and blur', 'rose_blurred.jpg'),
                       ('Regenerated', 'rose_regenerated.png')]:
        path = ROOT/'figures'/file
        record = records.get(sha256(path.read_bytes()).hexdigest())
        if record is None:
            raise ValueError(f'{file} differs from the file in the recorded checks.')
        data = explain(path)
        items.append((name, _load(path), data, record['recorded_google_check']))
    page = _Page(833)
    limit = max(1.e-6, max(abs(d['regions']).max() for _,_,d,_ in items))
    alt = []
    for j,(name,im,d,official) in enumerate(items):
        x = 24+390*j
        r = d['result']
        page.text(x,27,name,14,INK,True)
        _picture(page.axes(x,53,372,279),im)
        page.text(x,365,f"{r['score']:.2f}",21,TEAL if r['match'] else GREY,True)
        page.text(x+372,365,_verdict(r),11,TEAL if r['match'] else GREY,True,'right')
        page.text(x,403,'Recorded SynthID check',10.5,GREY)
        page.text(x+372,403,official.capitalize(),11,INK,True,'right')
        _picture(page.axes(x,498,372,279),im,d['regions'],limit)
        alt.append(f"{name}. Fourteen {r['score']:.2f}. Recorded SynthID check {official}.")
    page.rule(432)
    page.text(24,463,'Frequency contributions by region',14,INK,True)
    page.text(1176,463,'Same colour scale for all three pictures',10.7,GREY,anchor='right')
    page.text(24,803,'Each square shows its contribution to the frequency score.',10.4,GREY)
    page.text(782,805,'Against',10,RUST,True,'right')
    _key(page,802,790,276,limit)
    page.text(1096,805,'For',10,TEAL,True)
    page.display(' '.join(alt) + ' Maps show signed contributions on a shared scale.')
    return {name:d['result'] for name,_,d,_ in items}


def _spectrum(ax, coords, waves, selected):
    """All 120 sampled sites in the fitted full-frame coordinate system."""
    strength = np.abs(waves)
    area = 10 + 202*strength/max(1e-9, strength.max())
    hues = [TEAL if x>=0 else RUST for x in waves.real]
    ax.axvline(0, color=LINE, lw=.85, zorder=0)
    ax.scatter(coords[:,1],coords[:,0],s=area,c=hues,alpha=.84,
               edgecolors='white',linewidths=.45)
    if selected is not None:
        fy, fx = coords[selected]
        ax.scatter(fx, fy, s=area[selected]+168, facecolors='none',
                   edgecolors=INK, linewidths=1.4, zorder=4)
    ax.set(xlim=(-300,300),ylim=(516,-22),xticks=[-280,-140,0,140,280],
           yticks=[0,100,200,300,400,500])
    ax.set_xlabel('Cycles across', fontsize=9.6, color=GREY)
    ax.set_ylabel('Cycles down', fontsize=9.6, color=GREY)
    ax.set_axisbelow(True)
    ax.grid(color=LINE, linewidth=.5, alpha=.63)
    ax.tick_params(colors=GREY, length=0, pad=6, labelsize=9)
    ax.spines[:].set_visible(False)


def _phase(ax, waves):
    """Display the vector after the model removes its expected phase at each site."""
    v = waves / max(1e-9, np.max(abs(waves)))
    theta = np.linspace(0, 2*np.pi, 257)
    for r in [.5,1]:
        ax.plot(r*np.cos(theta),r*np.sin(theta),color=LINE,lw=.95)
    ax.plot([-1,1],[0,0],color=LINE,lw=.95)
    ax.plot([0,0],[-1,1],color=LINE,lw=.95)
    for point in v[np.argsort(-abs(v))]:
        c = TEAL if point.real>=0 else RUST
        ax.plot([0,point.real],[0,point.imag],color=c,alpha=.8,lw=1.65)
        ax.scatter(point.real,point.imag,s=31,c=c,edgecolor='white',lw=.6,zorder=3)
    ax.scatter(0,0,s=14,c=INK,zorder=4)
    for x,y,t in [(-1.23,0,'180°'),(1.19,0,'0°'),(0,1.14,'90°'),(0,-1.14,'−90°')]:
        ax.text(x,y,t,ha='center',va='center',fontsize=9,color=GREY)
    ax.set(aspect='equal',xlim=(-1.54,1.54),ylim=(-1.25,1.25))
    ax.set_axis_off()


def _bars(ax, coords, waves):
    ids = np.argsort(-abs(waves.real), kind='stable')[:7]
    x = waves[ids].real
    peak = max(1.e-6,abs(x).max())
    ax.axvline(0,color=GREY,lw=.8)
    ax.barh(np.arange(len(x)), x, color=[TEAL if v>=0 else RUST for v in x],height=.40)
    ax.set_yticks(np.arange(len(x)),[f'({y}, {a:+d})'.replace('+0)', '0)').replace('-', '−')
                                     for y,a in coords[ids]])
    ax.set_xticks([])
    ax.tick_params(length=0,pad=7,colors=GREY,labelsize=9.6)
    ax.set_xlim(min(0,x.min())-.28*peak if x.min()<0 else -.01*peak,
                max(0,x.max())+.32*peak)
    ax.set_ylim(len(x)-.55,-.45)
    for i,n in enumerate(x):
        ax.text(n+np.copysign(.035*peak,n),i,_signed(n),
                ha='left' if n>=0 else 'right',va='center',color=INK,fontsize=9.5)
    ax.spines[:].set_visible(False)


def _one(path, frequency=None):
    d = explain(path, wave=frequency)
    res = d['result']
    page = _Page(971)
    verdict = _verdict(res)
    page.text(24,38,verdict,21,TEAL if res['match'] else INK,True)
    page.text(1176,37,f"Score  {res['score']:.2f}      Threshold  {res['threshold']:.3f}",
              13,INK,False,'right')
    page.rule(76)
    image = _load(path)
    grid = d['regions']
    limit = max(1e-6,abs(grid).max())
    tile = _repeat(d['frequencies'][:11],d['observed'])
    amp = max(1.e-8,abs(tile).max())
    columns = [24,414,804]
    selected = d['selected']
    region_title = 'Frequency contributions by region'
    if selected is not None:
        y, x = d['frequencies'][selected]
        region_title = f'Frequency ({y}, {x})  ·  {_signed(d["waves"][selected].real)}'.replace('-', '−')
    for x,label in zip(columns,['Your picture',region_title,'One repeat']):
        page.text(x,108,label,13,INK,True)
    _picture(page.axes(24,137,372,262),image)
    _picture(page.axes(414,137,372,262),image,grid,limit)
    ax = page.axes(804,137,372,262)
    ax.imshow(tile,cmap='gray',vmin=-amp,vmax=amp,interpolation='lanczos')
    ax.set_axis_off()
    short = path.name if len(path.name)<=36 else path.name[:17]+'…'+path.name[-15:]
    page.text(24,431,short,10.5,GREY)
    _key(page,431,415,338,limit)
    page.text(990,431,'11 frequency components, amplified',10.5,GREY,anchor='center')
    page.rule(468)
    for x,label in zip(columns,['Spectrum · 120 frequencies','Phase · 11 search frequencies','Largest contributions']):
        page.text(x,498,label,13,INK,True)
    _spectrum(page.axes(82,533,292,202),d['frequencies'],d['waves'],selected)
    _phase(page.axes(414,523,372,246),d['waves'][:11])
    _bars(page.axes(891,527,278,244),d['frequencies'],d['waves'])
    page.text(24,798,'Larger dots mean stronger responses.' if selected is None
              else 'The ring marks the selected frequency.',10,GREY)
    page.text(414,798,'Right = agreement with the fitted phase.',10,GREY)
    page.text(804,798,'Cycles down and across a fitted full frame.',10,GREY)
    page.rule(829)
    terms = [('11 search frequencies',d['core']),('109 other frequencies',d['rest']),
             ('Crop adjustment',sum(d['adjustments'].values())),
             ('Calibration offset',d['intercept']),('Final score',res['score'])]
    for i,(name,n) in enumerate(terms):
        page.text(24+i*239,861,name,10.8,GREY)
        page.text(24+i*239,895,_signed(n) if i!=4 else f'{n:.2f}',16,INK,True)
    routes = dict(full='Whole frame',centre='Centred',free='Free position')
    page.text(24,944,'Best fit  ·  '+routes[res['route']],10.6,GREY)
    page.text(1176,944,'Teal adds to the score. Orange subtracts.',10.6,GREY,anchor='right')
    page.display(f"{short}. {verdict}. Score {res['score']:.2f}, threshold {res['threshold']:.3f}. "
                 f"The 11 search frequencies contribute {_signed(d['core'])} and the other "
                 f"109 contribute {_signed(d['rest'])}. {region_title}.")
    return res


def check(path, frequency=None, *, wave=None):
    """Show a picture or a folder summary. Select a frequency by cycles down and across."""
    if wave is not None:  # Accept notebooks saved with the earlier keyword.
        if frequency is not None:
            raise TypeError("Specify the frequency only once.")
        frequency = wave
    target = Path(path).expanduser()
    if not target.exists():
        print(f'No file or folder found at {target}. Check the path in the cell above.')
        return None
    if not target.is_dir():
        try:
            return _one(target, frequency)
        except (OSError, ValueError) as error:
            print(f'Could not measure {target.name}. {error}')
            return None
    if frequency is not None:
        print("Select a single picture to map one frequency. Showing folder scores below.")
    files = sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        print('No supported images in this folder.')
        return {}
    results = {}
    print(f"{'Score':>8}   {'Fourteen':<26}  File")
    for p in files:
        try:
            r = predict(p)
            results[p.name] = r
            print(f"{r['score']:8.2f}   {_verdict(r):<26}  {p.name}")
        except (OSError, ValueError) as error:
            print(f'Could not measure {p.name}. {error}')
    return results
