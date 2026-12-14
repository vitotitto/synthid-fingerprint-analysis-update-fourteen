"""Notebook view for Fourteen. Plotting is optional for ordinary predict() calls."""
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ._engine import _analyse

INK = "#192925"
GREEN = "#08765E"
SLATE = "#516365"
CLAY = "#AA4C2E"
RULE = "#D9E1DE"


def _repeat(frequencies, observed, size=256):
    """Real Fourier synthesis on one tile centred at the fitted origin."""
    fy, fx = (frequencies // 14).T
    t = (np.arange(size) + 0.5) / size - 0.5
    down = np.exp(2j * np.pi * np.outer(t, fy))
    across = np.exp(2j * np.pi * np.outer(fx, t))
    return 2 * ((down * observed) @ across).real


def _figure(path, result, frequencies, observed, support):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(11, 5.56), facecolor="white")
    panel_height = .292 * 11 / fig.get_figheight()
    text = fig.text
    match = result["match"]
    colour = GREEN if match else SLATE
    title = "Possible Gemini pipeline" if match else "No clear match"
    text(.025, .902, title, fontsize=20, weight="bold", color=colour)
    text(.975, .911, f"Score  {result['score']:.2f}       Threshold  {result['threshold']:.3f}",
         fontsize=12, color=INK, ha="right")
    fig.add_artist(Line2D(
        [.025, .975], [.852, .852], transform=fig.transFigure, color=RULE, lw=.85))
    left, middle, right = .025, .35, .676
    for x, label in [(left, "Your picture"), (middle, "One repeat"), (right, "Which waves agree?")]:
        text(x, .788, label, fontsize=12, weight="bold", color=INK)

    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    tile = _repeat(frequencies, observed)
    limit = max(np.max(np.abs(tile)), 1e-8)
    for start, data, options in [(left, image, {}), (middle, tile, dict(cmap="gray", vmin=-limit, vmax=limit))]:
        ax = fig.add_axes([start, .16, .292, panel_height])
        ax.imshow(data, interpolation="lanczos", **options)
        ax.set_axis_off()
    name = path.name
    if len(name) > 34:
        name = name[:17] + "…" + name[-14:]
    text(left, .098, name, fontsize=10, color=SLATE)
    text(middle, .098, "11 brightness waves, amplified", fontsize=10, color=SLATE)

    # The same axis limits on the examples make weak chance matches visible.
    bars = fig.add_axes([right + .086, .16, .21, panel_height])
    positions = np.arange(len(support))
    bars.barh(positions, support, height=.52,
              color=[GREEN if value >= 0 else CLAY for value in support])
    bars.set_xlim(min(-.5, support.min() * 1.12), max(3., support.max() * 1.12))
    bars.set_ylim(len(support) - .5, -.5)
    bars.set_yticks(positions, [f"({y}, {x:+d})".replace("+0)", "0)").replace("-", "−")
                                for y, x in frequencies])
    bars.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    bars.tick_params(length=0, labelsize=9, colors=SLATE)
    bars.set_axisbelow(True)
    bars.xaxis.grid(color=RULE, linewidth=.6)
    bars.axvline(0, color=SLATE, linewidth=.8)
    bars.spines[:].set_visible(False)
    text(right, .061, "Support from brightness and colour", fontsize=10, color=SLATE)
    return fig


def _show_one(path):
    from IPython.display import Image as InlineImage, display

    result, frequencies, observed, support = _analyse(path, True)
    fig = _figure(path, result, frequencies, observed, support)
    with BytesIO() as buf:
        fig.savefig(buf, format="png", dpi=135, facecolor="white")
        display(InlineImage(data=buf.getvalue(), width=1000, alt=(
            f"{path.name}. {'Possible Gemini pipeline' if result['match'] else 'No clear match'}. "
            f"Score {result['score']:.2f}, threshold {result['threshold']:.3f}. "
            "A measured brightness tile and signed support at the eleven search frequencies.")))
    return result


def show(path):
    """Show one picture or all supported images directly inside a folder."""
    target = Path(path).expanduser()
    if not target.is_dir():
        return _show_one(target)
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
    files = sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not files:
        print("No supported images found in this folder.")
    results = {}
    for file in files:
        try:
            results[file.name] = _show_one(file)
        except (OSError, ValueError) as exc:
            print(f"Could not score {file.name}. {exc}")
    return results
