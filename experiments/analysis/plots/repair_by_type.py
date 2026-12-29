"""Plot exact cell restoration for the three policies in RQ1. Run from any directory."""

import csv
from itertools import accumulate
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
policies = ["Offline", "Question-only", "Online"]
# Match the error order used in the single-error tables and the policy symbols in Fig. 2.
types = [
    "Missing",
    "Typographical",
    "Format/syntax",
    "Misfielded",
    "Synonym",
    "Abbreviation",
    "Embedded",
]
styles = [("o", "#4C566A"), ("s", "#C46038"), ("^", "#008574")]
# Allocate a little more space to long headings without shrinking the labels.
edges = list(accumulate([0.85, 1.14, 1.13, 0.97, 0.90, 1.08, 0.93], initial=0))
centers = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
with (ROOT / "repair_by_type.csv").open() as source:
    rows = list(csv.DictReader(source))
data = {
    (r["policy"], r["error_type"]): (int(r["exact_restorations"]), int(r["flagged_corruptions"]))
    for r in rows
}
assert len(data) == len(rows) == len(policies) * len(types)
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8})
# Retain the same light-to-dark scale in both versions. Only the new results change text color.
scale = LinearSegmentedColormap.from_list("rates", ["#f6f9fc", "#dbeaf6", "#afd1ea"])
for suffix, ink in [("", "#273AB1"), ("_clean", "#303845")]:
    fig = plt.figure(figsize=(7.15, 1.50), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.20, 7.01)
    ax.set_ylim(3.015, -0.54)
    ax.set_axis_off()
    for j, kind in enumerate(types):
        # Keep the recorded error-type key for the CSV, and use the short taxonomy label in the figure.
        label = "Format" if kind == "Format/syntax" else kind
        ax.text(
            centers[j],
            -0.25,
            label,
            va="center",
            ha="center",
            fontsize=7.25,
            fontweight="bold",
            color=ink if not suffix and label != kind else "black",
        )
    for i, policy in enumerate(policies):
        marker, accent = styles[i]
        ax.plot(
            -1.137,
            i + 0.50,
            marker=marker,
            markersize=3.7,
            mfc="white",
            mec=accent,
            mew=0.95,
            ls="none",
        )
        ax.text(-1.033, i + 0.5, policy, ha="left", va="center", fontsize=7.55, color="black")
        for j, kind in enumerate(types):
            n, d = data[policy, kind]
            assert 0 <= n <= d and d > 0
            ax.add_patch(
                Rectangle(
                    (edges[j] + 0.009, i + 0.018),
                    edges[j + 1] - edges[j] - 0.018,
                    0.964,
                    facecolor=scale(n / d),
                    edgecolor="none",
                )
            )
            ax.text(
                centers[j],
                i + 0.331,
                f"{n / d:.1%}",
                ha="center",
                va="center",
                fontsize=8.65,
                fontweight="bold",
                color=ink,
            )
            ax.text(
                centers[j],
                i + 0.72,
                f"{n} / {d}",
                ha="center",
                va="center",
                fontsize=7.15,
                color=ink,
            )
    fig.savefig(
        ROOT.parent / "figures" / ("repair_by_type" + suffix + ".pdf"),
        metadata={
            "Title": "Exact restoration by error type",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)
