"""Rebuild the revised figures with Python, NumPy and Matplotlib. No inference required."""

import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, PercentFormatter
from matplotlib.transforms import Bbox

ROOT = Path(__file__).parent
OUT = ROOT.parent / "figures"
OUT.mkdir(exist_ok=True)
with open(ROOT / "chart.csv") as f:
    rows = list(csv.DictReader(f))
P = ["offline", "question_only", "active"]
D = ["BIRD", "MMQA", "SQuALL", "WikiSQL"]
styles = dict(
    zip(
        P + ["dirty", "Syntactic", "Semantic"] + D,
        zip(
            ["Offline", "Question-only", "Online", "No repair", "Syntactic", "Semantic"] + D,
            [
                "#4C566A",
                "#C46038",
                "#008574",
                "#26272C",
                "#4C566A",
                "#C46038",
                "#4C566A",
                "#C46038",
                "#008574",
                "#7564AC",
            ],
            ["o", "s", "^", "x", "o", "s", "o", "s", "^", "D"],
        ),
    )
)


def study(panel, arm, d="Macro", k="accuracy", only=None):
    sub = [
        r
        for r in rows
        if r["panel"] == panel
        and r["arm"] == arm
        and r["dataset"] == d
        and r["metric"] == k
        and (only is None or r["x"] == only)
    ]
    assert sub
    if panel != "single":
        sub.sort(key=lambda r: float(r["x"]))
    return np.array([[float(r[t] or "nan") for r in sub] for t in ("estimate", "low", "high")])


def style(a):
    label, c, m = styles[a]
    return dict(
        label=label, c=c, marker=m, markersize=3.3, mfc="white", mec=c, mew=0.8, ls="-", lw=1.15
    )


def handles(arms):
    return [Line2D([], [], **style(a)) for a in arms]


def basic(ax, t="", yl="", xl="", lim=None, ticks=None, pct=True):
    ax.set_axisbelow(True)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(length=0, pad=2.5)
    ax.grid(axis="y", color="#d9dee3", lw=0.5)
    if t:
        ax.set_title(t, pad=4)
    if yl:
        ax.set_ylabel(yl, labelpad=3)
    if xl:
        ax.set_xlabel(xl, labelpad=3)
    if lim:
        ax.set_ylim(*lim)
    if ticks is not None:
        ax.set_yticks(ticks)
    if pct:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def lines(ax, p, a, d="Macro", k="accuracy", x=None, shade=False):
    y, l, h = study(p, a, d, k)
    if x is None:
        x = sorted(
            float(r["x"])
            for r in rows
            if r["panel"] == p and r["arm"] == a and r["dataset"] == d and r["metric"] == k
        )
    if shade:
        ax.fill_between(x, l, h, color=styles[a][1], alpha=0.10, lw=0)
    ax.plot(x, y, **style(a))


def save(fig, name):
    # Use the same crop for the two companion figures despite the two-line coverage label.
    box = Bbox.from_extents(0.045, -0.015, 7.155, 2.86) if name in ("scope", "width") else "tight"
    fig.savefig(
        OUT / (name + suffix + ".pdf"),
        bbox_inches=box,
        pad_inches=0.035,
        metadata={"CreationDate": None, "ModDate": None, "Title": name.replace("_", " ")},
    )
    plt.close(fig)


def mark_original(fig, axes, labels, legends=()):
    """Retain the original wording in black in the marked manuscript only."""
    if suffix:
        return
    for text in labels:
        text.set_color("black")
    for ax, xlabels, ylabels in axes:
        for ticks, original in [(ax.get_xticklabels(), xlabels), (ax.get_yticklabels(), ylabels)]:
            for tick in ticks:
                if original is True or tick.get_text() in original:
                    tick.set_color("black")
    for legend in [*fig.legends, *legends]:
        for text in legend.get_texts():
            text.set_color("black")


def summary():
    fig, ax = plt.subplots(
        1, 3, figsize=(7.15, 2.1), gridspec_kw={"width_ratios": [1.56, 0.87, 1.17]}
    )
    fig.subplots_adjust(left=0.092, right=0.99, top=0.81, bottom=0.235, wspace=0.42)
    a, b, c = ax
    basic(
        a,
        "a  Mixed-error accuracy",
        "Answer accuracy",
        lim=(0.285, 1.02),
        ticks=np.arange(0.3, 1.01, 0.1),
    )
    a.set_xticks(range(5), D + ["BED-TQA"], fontsize=6.65)
    a.axhline(1, color="#818d99", lw=0.65, ls=":")
    a.text(4.34, 0.972, "Clean data", ha="right", va="top", fontsize=6.1)

    def dots(ax, x, val, key):
        y, l, h = np.asarray(val).ravel()
        opts = style(key)
        opts["ls"] = "none"
        ax.errorbar(x, y, yerr=[[y - l], [h - y]], capsize=1.5, elinewidth=0.8, **opts)

    for i, key in enumerate(["dirty"] + P):
        for j, d in enumerate(D + ["Macro"]):
            dots(a, j + (i - 1.5) * 0.157, study("mixed", key, d), key)
    basic(b, "b  Detection in the\nanswer-supporting scope", xl="Detection score", pct=False)
    b.set_xlim(0, 0.635)
    b.set_ylim(-0.46, 2.5)
    b.set_yticks([2, 1, 0], ["Offline", "Question-\nonly", "Online"], fontsize=6.55)
    b.set_xticks([0, 0.2, 0.4, 0.6])
    b.grid(False)
    b.grid(axis="x", color="#d9dee3", lw=0.55)
    b.xaxis.set_major_formatter(PercentFormatter(1, 0))
    for j, key in enumerate(P):
        r, f = [study("mixed", key, k=m)[0, 0] for m in ("recall", "typed_f1")]
        color = styles[key][1]
        b.plot([f, r], [2 - j] * 2, color=color, lw=0.7, alpha=0.72)
        b.plot(r, 2 - j, "o", mec="white", mew=0.5, c=color, ms=4.4)
        b.plot(f, 2 - j, "D", mfc="white", mec=color, ms=4, mew=0.95)
    basic(
        c,
        "c  Single-error answer\naccuracy by category",
        "Mean answer accuracy",
        lim=(0.60, 1.005),
        ticks=np.arange(0.60, 1.01, 0.10),
    )
    c.set_xticks([0, 1, 2], ["Syntactic", "Semantic", "Embedded"], fontsize=6.6)
    c.set_xlim(-0.35, 2.35)
    for i, key in enumerate(P):
        for j, g in enumerate(["syntactic", "lexical", "embedded"]):
            dots(c, j + (i - 1) * 0.17, study("single", key, only=g), key)
    h = handles(["dirty"] + P)
    for line in h:
        line.set_ls("none")
    h.extend(
        [
            Line2D([], [], label=m, marker=s, c="#444955", mfc=f, ms=4, ls="none")
            for m, s, f in [("Recall", "o", "#444955"), ("Typed F1", "D", "white")]
        ]
    )
    fig.legend(
        handles=h,
        ncol=6,
        loc="lower center",
        bbox_to_anchor=(0.52, -0.045),
        columnspacing=1.6,
        handletextpad=0.35,
        handlelength=1,
    )
    mark_original(
        fig,
        [
            (a, True, {"40%", "50%", "60%", "70%", "80%", "90%", "100%"}),
            (b, True, True),
            (c, True, {"70%", "80%", "90%"}),
        ],
        [a.yaxis.label, b.xaxis.label, c.title, c.yaxis.label],
    )
    save(fig, "mixed_and_single")


def sensitivity():
    """Use a common linear accuracy scale and separate log axes for rows and tokens."""
    with (ROOT / "row_count_summary.csv").open() as stream:
        scales = {
            (int(r["rows"]), r["policy"]): r
            for r in csv.DictReader(stream)
            if r["dataset"] == "All"
        }
    sizes = [100, 1000, 10000]
    assert len(scales) == 9 and all(int(r["n"]) == 120 for r in scales.values())
    fig = plt.figure(figsize=(7.15, 3.43))
    columns = [(0.069, 0.242), (0.405, 0.242), (0.749, 0.241)]
    a, b, c = [fig.add_axes([x, 0.567, w, 0.283]) for x, w in columns]
    d, e, f = [fig.add_axes([x, 0.106, w, 0.294]) for x, w in columns]
    acc_lim = (0.4, 1.0)
    acc_ticks = [0.4, 0.6, 0.8, 1.0]
    for ax, title, yl, xl in [
        (a, "a  Detection budget", "Answer accuracy", "Detection budget (log scale)"),
        (b, "b  Query context", "", ""),
        (c, "c  Error density", "", "Target error density"),
        (d, "d  Database width", "Answer accuracy", "Distractor columns"),
    ]:
        basic(ax, title, yl, xl, acc_lim, acc_ticks)
    a.set_xscale("log", base=2)
    for k in P:
        lines(a, "budget", k, shade=True)
        lines(c, "density", k, shade=True)
        lines(d, "width", k, shade=True)
    a.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    a.xaxis.set_minor_locator(NullLocator())
    for k in ["Syntactic", "Semantic"]:
        lines(b, "context", k)
    b.set_xticks(range(4), ["Data", "+ question", "+ plan", "+ literals"])
    b.set_xlim(-0.30, 3.45)
    b.legend(
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.5, 0.655),
        frameon=True,
        framealpha=1,
        facecolor="white",
        edgecolor="none",
        fontsize=6.65,
        handlelength=1.35,
        handletextpad=0.35,
        columnspacing=0.95,
        borderpad=0.05,
    )
    c.set_xticks([1, 3, 10], ["1%", "3%", "10%"])
    d.set_xticks([0, 8, 16, 32])
    basic(e, "e  Row count and cost", "Mean tokens (log scale)", "Rows (log scale)", pct=False)
    e.set_xscale("log")
    e.set_xlim(68, 15500)
    e.set_xticks(sizes, ["100", "1,000", "10,000"])
    e.xaxis.set_minor_locator(NullLocator())
    e.set_yscale("log")
    e.set_ylim(2100, 320000)
    e.set_yticks([3000, 10000, 30000, 100000, 300000], ["3k", "10k", "30k", "100k", "300k"])
    e.yaxis.set_minor_locator(NullLocator())
    for k in P:
        label, color, _ = styles[k]
        y, lo, hi = np.array(
            [[float(scales[n, label]["tokens" + s]) for n in sizes] for s in ("", "_low", "_high")]
        )
        assert min(lo) >= e.get_ylim()[0] and max(hi) <= e.get_ylim()[1]
        e.fill_between(sizes, lo, hi, color=color, alpha=0.10, lw=0)
        e.plot(sizes, y, **style(k))
    basic(
        f,
        "f  Query scope",
        "(Online − Offline)/Offline",
        "Query columns / database columns",
        (-0.2, 1.0),
        [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )
    f.xaxis.label.set_size(7.2)  # Keep the full ratio label within the panel.
    f.axhline(0, color="#888e96", lw=0.75)
    f.set_xlim(0.08, 0.76)
    f.set_xticks([0.2, 0.4, 0.6])
    f.xaxis.set_major_formatter(PercentFormatter(1, 0))
    for key in D:
        # Match the same scope group on each dataset before dividing by Offline.
        def scope(arm):
            return {
                float(r["x"]): (int(r["n"]), float(r["estimate"]))
                for r in rows
                if r["panel"] == "scope"
                and r["dataset"] == key
                and r["arm"] == arm
                and r["metric"] == "accuracy"
            }

        online, offline = scope("active"), scope("offline")
        assert online and online.keys() == offline.keys()
        xs = sorted(offline)
        assert all(online[x][0] == offline[x][0] and offline[x][1] > 0 for x in xs)
        ys = [(online[x][1] - offline[x][1]) / offline[x][1] for x in xs]
        assert min(ys) >= f.get_ylim()[0] and max(ys) <= f.get_ylim()[1]
        f.plot(xs, ys, **style(key))
    f.legend(
        ncol=2,
        loc="upper right",
        fontsize=6.1,
        handlelength=1.25,
        handletextpad=0.25,
        columnspacing=0.7,
        borderaxespad=0.05,
    )
    fig.legend(handles=handles(P), ncol=3, loc="upper center", bbox_to_anchor=(0.50, 1.012))
    mark_original(
        fig,
        [
            (a, {"8", "16", "32"}, {"60%", "80%"}),
            (b, True, {"60%", "80%"}),
            (c, True, {"60%", "80%", "100%"}),
            (d, True, {"60%", "80%"}),
            (f, True, {"−20%", "0%", "20%", "40%", "60%", "80%"}),
        ],
        [
            a.title,
            a.yaxis.label,
            c.title,
            d.xaxis.label,
            d.yaxis.label,
            f.title,
            f.xaxis.label,
            f.yaxis.label,
        ],
        [b.get_legend(), f.get_legend()],
    )
    save(fig, "sensitivity")


def detailed(p):
    keys = {
        "reuse": ["usd_1k", "accuracy"],
        "width": ["accuracy", "tokens"],
        "scope": ["accuracy", "coverage"],
    }[p]
    ds = D if p != "reuse" else ["BIRD", "SQuALL", "WikiSQL"]
    arms = P
    fig, axes = plt.subplots(
        2, len(ds), figsize=(7.15, 2.96 if p == "reuse" else 2.84), sharex="col"
    )
    fig.subplots_adjust(left=0.099, right=0.99, top=0.839, bottom=0.15, hspace=0.145, wspace=0.30)
    if p != "reuse":
        fig.subplots_adjust(top=0.833, bottom=0.16, hspace=0.20, wspace=0.325)
    for j, d in enumerate(ds):
        for i, k in enumerate(keys):
            a = axes[i, j]
            basic(
                a,
                d if i == 0 else "",
                {
                    "accuracy": "Answer accuracy",
                    "coverage": "Plan columns\nchecked",
                    "usd_1k": "Cost per 1,000\nqueries (USD)",
                    "tokens": "Mean tokens",
                }[k]
                if j == 0
                else "",
                pct=k in ("coverage", "accuracy"),
            )
            if k == "usd_1k":
                a.set_yscale("log")
                a.set_ylim(0.115, 55)
                a.set_yticks([0.2, 1, 5, 25], ["0.2", "1", "5", "25"])
                a.yaxis.set_minor_locator(NullLocator())
            elif k == "tokens":
                a.set_yscale("log")
                a.set_ylim(2000, 33500)
                a.set_yticks([3000, 6000, 12000, 24000], ["3k", "6k", "12k", "24k"])
                a.yaxis.set_minor_locator(NullLocator())
            else:
                a.set_ylim((0.13 if k == "coverage" else 0.19), 1.045)
                a.set_yticks([0.2, 0.4, 0.6, 0.8, 1])
            if p == "reuse":
                a.set_xscale("linear")
                xx = [1, 2, 4, 6, 7, 8, 10, 12, 14] if d == "BIRD" else [1, 2, 3, 4]
                a.set_xticks(xx, xx)
                a.xaxis.set_minor_locator(NullLocator())
            elif p == "width":
                a.set_xticks([0, 8, 16, 32])
                a.margins(x=0.07)
            else:
                a.xaxis.set_major_formatter(PercentFormatter(1, 0))
                # Place ticks at the measured group medians, including BIRD's two groups.
                medians = [
                    sorted(
                        float(r["x"])
                        for r in rows
                        if r["panel"] == p
                        and r["dataset"] == d
                        and r["metric"] == k
                        and r["arm"] == arm
                    )
                    for arm in arms
                ]
                assert all(x == medians[0] for x in medians)
                a.set_xticks(medians[0])
                a.margins(x=0.07)
            for key in arms:
                lines(a, p, key, d, k, shade=True)
    fig.text(
        0.54,
        0.017,
        {
            "reuse": "Questions per source",
            "width": "Added columns",
            "scope": "Share of database columns referenced by the plan",
        }[p],
        ha="center",
        fontsize=7.6,
    )
    fig.legend(
        handles=handles(arms),
        ncol=len(arms),
        loc="upper center",
        bbox_to_anchor=(0.52, 1.013),
        handlelength=2.55,
        handletextpad=0.48,
    )
    save(fig, {"reuse": "reuse", "width": "width", "scope": "scope"}[p])


for suffix, ink in [("", "#273AB1"), ("_clean", "#303845")]:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.4,
            "axes.labelsize": 7.55,
            "axes.titlesize": 8.2,
            "axes.titleweight": "bold",
            "axes.labelcolor": ink,
            "axes.edgecolor": "#8A929A",
            "axes.linewidth": 0.6,
            "xtick.labelsize": 6.9,
            "ytick.labelsize": 6.9,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    if "--appendix-only" in sys.argv:
        for panel in ["width", "scope"]:
            detailed(panel)
        continue
    sensitivity()
    if "--sensitivity-only" not in sys.argv:
        summary()
        for panel in ["reuse", "width", "scope"]:
            detailed(panel)
