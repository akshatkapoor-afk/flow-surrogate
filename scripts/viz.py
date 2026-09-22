"""Shared plotting style, so every figure in the repo reads as one system.

Colour choices here are not taste, they follow from what each quantity IS:

* u, v, p are SIGNED (freestream is positive, the recirculation behind the
  cylinder is negative). Signed data gets a DIVERGING map with a neutral
  midpoint pinned at zero, so "which side of zero" is visible at a glance and
  the colour bar is symmetric.
* |error| is a MAGNITUDE, never negative. Magnitude gets a SEQUENTIAL map that
  increases monotonically in lightness.
* No rainbow maps (jet, turbo, rainbow). They are still common in CFD papers
  and they are actively misleading: their lightness is non-monotonic, so they
  invent bright "features" where the data is smooth and flatten real structure
  elsewhere.

The categorical pair for line plots was validated with the palette checker
(lightness band, chroma floor, colour-vision-deficiency separation, contrast):
blue vs orange separate cleanly. Series also carry distinct markers, so identity
never rests on colour alone.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN = "#3B5FC0", "#B5620A", "#1F7A54"
INK, MUTED, GRID = "#1a1a1a", "#5c5c5c", "#d8d8d6"

SERIES = {                       # model -> (colour, marker)
    "unet": (BLUE, "o"),
    "fno": (ORANGE, "s"),
    "solver": (GREEN, "^"),
}

CMAP_SIGNED = "RdBu_r"           # diverging, neutral midpoint at zero
CMAP_MAG = "Purples"             # sequential, LIGHT -> DARK: zero error stays
                                 # near-white and recedes into the page, rather
                                 # than rendering as a heavy black slab. Purple,
                                 # not red, so it cannot be mistaken for the red
                                 # half of the diverging maps above.


def use_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "lines.linewidth": 2.0,
        "figure.dpi": 130, "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def signed_field(ax, arr, title, mask=None):
    """Draw a signed field with the colour scale forced symmetric about zero."""
    lim = float(abs(arr).max()) or 1.0
    im = ax.imshow(arr, origin="lower", cmap=CMAP_SIGNED, vmin=-lim, vmax=lim)
    _finish(ax, im, title, mask)
    return im


def magnitude_field(ax, arr, title, mask=None, vmax=None):
    im = ax.imshow(arr, origin="lower", cmap=CMAP_MAG, vmin=0.0,
                   vmax=vmax if vmax is not None else float(arr.max()) or 1.0)
    _finish(ax, im, title, mask)
    return im


def _finish(ax, im, title, mask):
    # outline the cylinder so the geometry is unmistakable in every panel
    if mask is not None:
        ax.contour(mask, levels=[0.5], colors="k", linewidths=0.7)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6, length=2, color=MUTED)
    cb.outline.set_visible(False)
