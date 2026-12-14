r"""Shared figure style for AMR-OOD paper figures.

Design rules applied throughout (see the project's dataviz guidance):
  - colorblind-safe categorical palette (Okabe-Ito) assigned in fixed order;
  - one-hue sequential map for magnitude, orange<->neutral-gray<->blue diverging
    for polarity; never a rainbow, never a hue at the diverging midpoint;
  - no dual y-axes anywhere;
  - hairline, solid, recessive grid on the value axis only; no top/right spines;
  - thin marks with air in the band, a surface gap between touching bars;
  - selective direct labels; text wears ink colors, marks wear series colors;
  - NO in-plot descriptive titles -- the LaTeX \caption carries the description;
    panels get a short "(a)" tag only.

Figures are authored at final print size (``figsize`` in inches equals the
width the figure occupies in the paper) so that point sizes here are the point
sizes on the page.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Okabe-Ito colorblind-safe palette, mapped to the semantic slots we use.
C = {
    "blue":    "#0072B2",  # slot 1: primary / recurring / +genotype
    "orange":  "#E69F00",  # slot 2: secondary / species-only
    "aqua":    "#009E73",  # slot 3
    "red":     "#D55E00",  # alert: structurally new / worst
    "sky":     "#56B4E9",
    "violet":  "#AA4499",
    "magenta": "#CC79A7",
}
MODEL_CYCLE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#8a8a8a"]

# Ink tokens: all text uses these, never a series colour.
INK = "#1b1b1b"      # primary text
INK2 = "#5c5c5c"     # secondary text
MUTED = "#949494"    # tertiary / annotation
GRID = "#e9e9e9"     # hairline grid, one step off surface
BASE = "#c9c9c9"     # axis rule / de-emphasised mark
SURFACE = "#ffffff"

# sequential (magnitude >= 0): single hue, light -> dark
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f2f7fc", "#c2dbef", "#7fb4dc", "#3d84bd", "#0d4a80"])
SEQ_GREEN = LinearSegmentedColormap.from_list(
    "seq_green", ["#e6f5ee", "#9bd9bf", "#4bb98c", "#1a8f60", "#0c5d3c"])
# diverging (polarity around 0): warm <-> neutral gray <-> cool
DIVERGE = LinearSegmentedColormap.from_list(
    "div_ob", ["#8c4a00", "#E69F00", "#f6d9a8", "#f2f2f2", "#a9d4ef", "#3d90c9", "#00537f"])

BASE_FONT = 7.4


def use_style(font=BASE_FONT):
    plt.rcParams.update({
        "figure.dpi": 400, "savefig.dpi": 400,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": font,
        "axes.titlesize": font + 0.6, "axes.labelsize": font,
        "xtick.labelsize": font - 0.3, "ytick.labelsize": font - 0.3,
        "legend.fontsize": font - 0.3,
        "axes.edgecolor": BASE, "axes.linewidth": 0.6,
        "axes.grid": False,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "axes.labelcolor": INK, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False, "legend.handlelength": 1.0,
        "legend.handletextpad": 0.5, "legend.columnspacing": 1.1,
        "legend.borderpad": 0.2, "legend.labelspacing": 0.35,
        "lines.linewidth": 1.4, "lines.markersize": 3.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def clean(ax, axis="y"):
    """Recessive frame: no top/right spines, hairline grid on the value axis."""
    ax.spines[["top", "right"]].set_visible(False)
    if axis:
        ax.grid(axis=axis, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=2.2, pad=1.8)


def cell(ax):
    """Frame for a heatmap: no spines, white separators between cells."""
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=2.0)


def panel(ax, tag, pad=4):
    """Short '(a)' panel tag only -- description lives in the LaTeX caption."""
    ax.set_title(tag, loc="left", fontsize=BASE_FONT + 0.6, color=INK,
                 fontweight="bold", pad=pad)


use_style()
