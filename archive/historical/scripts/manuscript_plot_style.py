"""Shared visual system for manuscript figures.

The palette is colorblind-safe, and marker shape always duplicates color so
policy identities remain legible in grayscale and at print size.
"""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.ticker import PercentFormatter

POLICY_COLORS = {
    "dirty": "#202124",
    "dirty_no_repair": "#202124",
    "offline": "#4C566A",
    "question_only": "#C46B45",
    "online": "#16897A",
    "hybrid": "#625FB5",
    "oracle_clean": "#8A929A",
}

POLICY_MARKERS = {
    "dirty": "x",
    "dirty_no_repair": "x",
    "offline": "o",
    "question_only": "s",
    "online": "^",
    "hybrid": "D",
}

DATASET_COLORS = {
    "BIRD": "#4C566A",
    "MMQA": "#C46B45",
    "SQuALL": "#16897A",
    "WikiSQL": "#625FB5",
}

DATASET_MARKERS = {"BIRD": "o", "MMQA": "s", "SQuALL": "^", "WikiSQL": "D"}

STRUCTURAL_COLOR = "#4C566A"
SEMANTIC_COLOR = "#C46B45"
PROFILE_COLORS = {"small": "#16897A", "large": "#625FB5"}
GRID_COLOR = "#D9DEE3"
TEXT_COLOR = "#343A40"
AXIS_COLOR = "#8A929A"
REFERENCE_COLOR = "#6F7780"
CI_ALPHA = 0.11


def apply_style() -> None:
    """Apply the paper-wide Matplotlib typography and stroke defaults."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": 7.3,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.1,
            "axes.titleweight": "bold",
            "axes.labelcolor": TEXT_COLOR,
            "axes.edgecolor": AXIS_COLOR,
            "axes.linewidth": 0.6,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "lines.linewidth": 1.25,
            "lines.markersize": 3.5,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.handletextpad": 0.4,
            "legend.columnspacing": 1.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.transparent": False,
        }
    )


def style_axis(axis, *, grid: str = "y", left_spine: bool = False) -> None:
    """Use the same light-grid, minimal-spine treatment on every panel."""
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color=GRID_COLOR, linewidth=0.5, alpha=0.8, zorder=0)
    axis.tick_params(axis="both", which="both", direction="out", length=2.2, width=0.55)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_visible(left_spine)
    axis.spines["bottom"].set_color(AXIS_COLOR)
    axis.spines["bottom"].set_linewidth(0.6)
    if left_spine:
        axis.spines["left"].set_color(AXIS_COLOR)
        axis.spines["left"].set_linewidth(0.6)


def format_probability(axis, *, decimals: int = 0) -> None:
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=decimals))


def format_gap(axis, *, decimals: int = 0) -> None:
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=decimals))
