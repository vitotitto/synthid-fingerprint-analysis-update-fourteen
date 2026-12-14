"""Attribute the linear part of Fourteen at its selected alignment.

The decision is made in _engine before any plotting. All adaptive factors and the
background estimates stay fixed in this decomposition. There is no spatial
allocation of the intercept, the search decision, or the 18 free-crop adjustments.
"""
import numpy as np
from scipy.fft import fft2, ifft2
from . import _engine as e


def _weights(packet, winner):
    q = packet["quality"]
    y = packet["pose"][winner][0]
    fixed_unit, adaptive_unit = ((3.81, 5.10), (3.57, 3.59))[q]
    divisor = np.clip(packet["field"][2] / (2.7 * adaptive_unit), .67, 1.5)
    fixed = np.pad(e.beta, ((0, 0), (0, 4))).astype(complex) / fixed_unit
    adaptive = e.adapt(q, np.array([y]))[0].astype(complex) / adaptive_unit
    weights = np.empty_like(adaptive)
    weights[:11] = (.20 * fixed[:11] + .80 * adaptive[:11]) / divisor
    for lo, hi, a, b in [(11, 17, .95, .90), (17, 32, .90, .80),
                         (32, 64, .65, .60), (64, 120, .40, .35)]:
        weights[lo:hi] = .55 * (.35 * a * fixed[lo:hi] + .65 * b * adaptive[lo:hi])
    return weights


def _field(spec, coords, factors, rows, cols, selected):
    """Per-wave terms and the corresponding real inner product on a spatial grid."""
    spectrum, power, h, w = spec
    ny, nx = spectrum.shape
    y, x = coords.T
    valid = (2 * abs(y) < h) & (2 * abs(x) < w)
    iy = np.rint(y * ny / h).astype(int) % ny
    ix = np.rint(x * nx / w).astype(int) % nx
    yy, wy = e.interp_terms(y, ny, h)
    xx, wx = e.interp_terms(x, nx, w)
    # The same ten interpolation taps and centring phase as the joint nine-pose probe.
    raw = np.einsum('ij,ijk,ik->i', wy, spectrum[yy[:, :, None], xx[:, None, :]], wx)
    scale = np.sqrt(power[iy, ix] + abs(raw)**2 / 16.)
    multiplier = np.where(valid, factors / scale, 0.)
    signed = multiplier * raw

# Separate the two axes of the inverse attribution. This computes all
    # 120 grids together, without allocating 120 complete image-sized fields.
    from scipy.fft import fft
    def basis(n, index, weight):
        mask=np.zeros((len(multiplier),n),np.complex128)
        np.add.at(mask,(np.arange(len(multiplier))[:,None],index),weight)
        return fft(mask,axis=1,overwrite_x=True)
    ybasis=basis(ny,yy,wy)*multiplier[:,None]
    xbasis=basis(nx,xx,wx)
    residual=ifft2(spectrum.astype(np.complex128),overwrite_x=True).real.copy()
    def edges(n,extent,count):
        cells=np.minimum(((np.arange(n)+.5)*count/extent).astype(int),count-1)
        return np.searchsorted(cells,np.arange(count+1))
    xedges=edges(nx,w,cols)
    yedges=edges(ny,h,rows)
    maps=np.empty((len(multiplier),rows,cols))
    for i,(start,end) in enumerate(zip(xedges,xedges[1:])):
        segment=residual[:,start:end].T
        x=xbasis[:,start:end]
        dot=(x.real.copy()@segment)*ybasis.real-(x.imag.copy()@segment)*ybasis.imag
        maps[:,:,i]=np.add.reduceat(dot,yedges[:-1],axis=1)
    return signed,maps


def explain(path, bins=10, wave=None):
    """Return the unchanged prediction and a conditional decomposition in score units."""
    if not isinstance(bins, int) or not 2 <= bins <= 32:
        raise ValueError("Choose between 2 and 32 rows and columns.")
    selected = None
    if wave is not None:
        pair = np.asarray(wave)
        if pair.shape != (2,) or not np.any(np.all(e.sites == pair, axis=1)):
            raise ValueError("Choose a (down, across) pair listed in FEATURES.md.")
        selected = int(np.flatnonzero(np.all(e.sites == pair, axis=1))[0])
    result, planes, packet, winner, features, terms = e._analyse(
        path, False, details_for_plot=True)
    pose = np.array(packet['pose'][winner])
    positions = e.sites * pose[:2]
    undo = np.exp(-2j * np.pi * (e.harm @ pose[2:])).astype('complex64')
    weights = _weights(packet, winner)
    route = result['route']
    if route == 'free':
        unit = e.cfg['rule']['sd']
        intercept = result['threshold'] - e.cfg['rule']['cut'] / unit
        adjustments = {k: float(terms[k][0, winner] * v / unit)
                       for k, v in e.cfg['coefficients'].items()}
    else:
        group = int(route == 'centre')
        unit = e.scaling['sd'][group]
        intercept = -e.scaling['mu'][group] / unit
        adjustments = {}
    parts = np.zeros((len(e.sites), len(planes)), complex)
    maps = np.zeros((len(e.sites),bins, bins), dtype=float)
    for i, spec in enumerate(planes):
        parts[:, i], grid = _field(spec, positions, undo * weights[:, i] / unit, bins, bins, selected)
        maps += grid
    regions = maps.sum(axis=0) if selected is None else maps[selected]
    waves = parts.sum(axis=1)
    measured = e.direct(planes[7], positions[:11]) * undo[:11]
    core = waves[:11].real.sum()
    rest = waves[11:].real.sum()
    # Reject inconsistent charts rather than rescaling a map to fit a prediction.
    checks = [(regions.sum(), core + rest if selected is None else waves[selected].real),
              (core, features['core'][0, winner] / unit),
              (rest, features['tail'][0, winner] / unit),
              (core + rest + sum(adjustments.values()) + intercept, result['score'])]
    if not all(np.isclose(a, b, rtol=1e-5, atol=2e-4) for a, b in checks):
        raise ArithmeticError("Could not reconcile the plotted contributions with the prediction.")
    return dict(result=result, frequencies=e.sites.copy(), positions=positions,
                observed=measured, waves=waves, regions=regions, maps=maps, channels=parts, selected=selected,
                core=float(core), rest=float(rest), adjustments=adjustments,
                intercept=float(intercept))
