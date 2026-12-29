#!/usr/bin/env python3
"""Build compact Section 7 figures from frozen, validated result summaries.

This script is presentation-only: it makes no provider calls and does not
modify any of the figures used by the full legacy experiments section.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from manuscript_plot_style import (
    AXIS_COLOR,
    CI_ALPHA,
    DATASET_COLORS,
    DATASET_MARKERS,
    POLICY_COLORS,
    POLICY_MARKERS,
    REFERENCE_COLOR,
    SEMANTIC_COLOR,
    STRUCTURAL_COLOR,
    apply_style,
    style_axis,
)
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "artifacts/figures"
GENERATED = ROOT / "artifacts/tables"
PREVIEWS = ROOT / "artifacts/previews"
MANIFEST = ROOT / "artifacts/main_assets_manifest.json"

RQ1_PRIMARY = ROOT / "evidence/rq1/rq1_primary_by_dataset_v1.csv"
RQ1_SUPPORT = ROOT / "evidence/rq1/rq1_supporting_by_dataset_v1.csv"
RQ1_SINGLE = ROOT / "evidence/rq1/rq1_single_error_macro_by_type_v2.csv"
RQ2_BUDGET = ROOT / "evidence/rq2/rq2_budget_by_dataset_v1.csv"
RQ2_CONTEXT = ROOT / "evidence/rq2/rq2_context_by_dataset_v1.csv"
RQ2_DENSITY = ROOT / "evidence/rq2/rq2_density_summary_v2.csv"
RQ2_DISTRACTOR = ROOT / "evidence/rq2/rq2_distractor_summary_v2.csv"
RQ2_FOOTPRINT = ROOT / "evidence/rq2/rq2_footprint_paired_gaps_v2.csv"
RQ2_FOOTPRINT_SUMMARY = ROOT / "evidence/rq2/rq2_footprint_strata_summary_v2.csv"
RQ3_REUSE = ROOT / "evidence/rq3/reuse_operating_points_v1.csv"
RQ4_TABLE_SOURCE = ROOT / "evidence/rq4/heldout_selector_summary_v1.csv"

POLICIES = ("offline", "question_only", "online", "hybrid")
POLICY_LABELS = {
    "offline": "Offline",
    "question_only": "Question-only",
    "online": "Online",
    "hybrid": "Hybrid",
}
SYSTEM_LABELS = {"dirty_no_repair": "No repair", **POLICY_LABELS}
DATASETS = ("BIRD", "MMQA", "SQuALL", "WikiSQL")
FAMILIES = {
    "Syntactic": (
        "missing_value",
        "typographical_corruption",
        "format_syntax_inconsistency",
        "misfielded_value",
    ),
    "Semantic": ("synonymous_representation", "abbreviated_representation"),
    "Embedded": ("embedded_value",),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def select_one(frame: pd.DataFrame, **conditions: object) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for column, value in conditions.items():
        mask &= frame[column].astype(str) == str(value)
    rows = frame.loc[mask]
    if len(rows) != 1:
        raise ValueError(f"expected one row for {conditions}, found {len(rows)}")
    return rows.iloc[0]


def finish_axis(axis: plt.Axes, *, grid: str = "y") -> None:
    style_axis(axis, grid=grid, left_spine=False)


def save_figure(figure: plt.Figure, filename: str) -> tuple[Path, Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURES / filename
    png_path = PREVIEWS / f"{Path(filename).stem}.png"
    metadata = {
        "CreationDate": None,
        "ModDate": None,
        "Creator": "TQA Budgeted Experiments",
    }
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.025, metadata=metadata)
    figure.savefig(png_path, dpi=260, bbox_inches="tight", pad_inches=0.025)
    plt.close(figure)
    return pdf_path, png_path


def build_rq1() -> tuple[Path, Path]:
    primary = pd.read_csv(RQ1_PRIMARY)
    support = pd.read_csv(RQ1_SUPPORT)
    single = pd.read_csv(RQ1_SINGLE)
    apply_style()
    policies = ("offline", "question_only", "online")
    systems = ("dirty_no_repair", *policies)

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(7.15, 2.38),
        gridspec_kw={"width_ratios": (1.55, 0.9, 1.15), "wspace": 0.41},
    )

    # (a) Preserve dataset heterogeneity for the primary end-to-end result.
    axis = axes[0]
    x = np.arange(5)
    datasets = (*DATASETS, "Macro")
    offsets = dict(zip(systems, np.linspace(-0.22, 0.22, len(systems)), strict=True))
    for system in systems:
        rows = [select_one(primary, system=system, dataset=dataset) for dataset in datasets]
        y = np.array([float(row["estimate"]) for row in rows])
        low = np.array([float(row["ci_low"]) for row in rows])
        high = np.array([float(row["ci_high"]) for row in rows])
        color = POLICY_COLORS[system]
        axis.errorbar(
            x + offsets[system],
            y,
            yerr=np.vstack((y - low, high - y)),
            color=color,
            marker=POLICY_MARKERS[system],
            markerfacecolor="white" if system != "dirty_no_repair" else color,
            markeredgewidth=0.85,
            linewidth=0,
            elinewidth=0.65,
            capsize=1.35,
            markersize=3.5,
            label=SYSTEM_LABELS[system],
            zorder=3,
        )
    axis.axhline(1.0, color=REFERENCE_COLOR, linewidth=0.75, linestyle=(0, (2, 2)))
    axis.text(4.38, 0.984, "Clean/oracle", ha="right", va="top", fontsize=5.8, color=REFERENCE_COLOR)
    axis.set_title("a  Mixed-error answer accuracy", loc="center")
    axis.set_ylabel("Answer accuracy")
    axis.set_xticks(x, (*DATASETS, "BED-TQA"))
    axis.set_xlim(-0.42, 4.45)
    axis.set_ylim(0.34, 1.015)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    finish_axis(axis)

    # (b) Show why table-wide detection is not the relevant end point.
    axis = axes[1]
    y_positions = np.arange(len(policies))[::-1]
    for y_pos, policy in zip(y_positions, policies, strict=True):
        recall = float(select_one(support, dataset="Macro", policy=policy, metric="answer_scope_recall")["estimate"])
        typed = float(select_one(support, dataset="Macro", policy=policy, metric="scope_typed_f1")["estimate"])
        axis.plot([typed, recall], [y_pos, y_pos], color="#C7CCD1", linewidth=0.9, zorder=1)
        axis.scatter(recall, y_pos, s=21, color=POLICY_COLORS[policy], marker="o", edgecolor="white", linewidth=0.45, zorder=3)
        axis.scatter(typed, y_pos, s=19, facecolor="white", edgecolor=POLICY_COLORS[policy], marker="D", linewidth=0.9, zorder=3)
    axis.set_title("b  Answer-supporting\nscope detection", loc="center")
    axis.set_yticks(y_positions, [POLICY_LABELS[p] for p in policies])
    axis.set_xlabel("Macro score")
    axis.set_xlim(0.0, 0.62)
    axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    finish_axis(axis, grid="x")
    axis.legend(
        handles=[
            Line2D([], [], color="#3E4650", marker="o", linestyle="None", markersize=3.8, label="Recall"),
            Line2D([], [], color="#3E4650", marker="D", markerfacecolor="white", linestyle="None", markersize=3.6, label="Typed F1"),
        ],
        loc="center left",
        fontsize=6.2,
        handletextpad=0.25,
        borderaxespad=0.1,
    )

    # (c) Compact descriptive summary; inferential type-specific results remain in the appendix.
    axis = axes[2]
    family_x = np.arange(len(FAMILIES))
    exact = single[single["metric"] == "exact_answer_accuracy"]
    for policy in policies:
        values = []
        for error_types in FAMILIES.values():
            subset = exact[(exact["system"] == policy) & exact["error_type"].isin(error_types)]
            if len(subset) != len(error_types):
                raise ValueError(f"incomplete isolated-error family for {policy}/{error_types}")
            values.append(float(subset["estimate"].mean()))
        axis.plot(
            family_x,
            values,
            color=POLICY_COLORS[policy],
            marker=POLICY_MARKERS[policy],
            markerfacecolor="white",
            markeredgewidth=0.75,
            markersize=3.4,
            linewidth=1.05,
            label=POLICY_LABELS[policy],
        )
    axis.set_title("c  Single-error answer\naccuracy by category", loc="center")
    axis.set_xticks(family_x, list(FAMILIES))
    axis.set_ylim(0.62, 0.99)
    axis.set_ylabel("Mean answer accuracy")
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    finish_axis(axis)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        ncol=len(systems),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.018),
        fontsize=6.0,
        columnspacing=0.8,
        handletextpad=0.25,
    )
    figure.subplots_adjust(left=0.068, right=0.995, top=0.90, bottom=0.24)
    return save_figure(figure, "rq1_core_evidence_compact_v1.pdf")


def build_rq2() -> tuple[Path, Path]:
    budget = pd.read_csv(RQ2_BUDGET)
    context = pd.read_csv(RQ2_CONTEXT)
    density = pd.read_csv(RQ2_DENSITY)
    distractor = pd.read_csv(RQ2_DISTRACTOR)
    footprint_summary = pd.read_csv(RQ2_FOOTPRINT_SUMMARY)
    apply_style()
    policies = ("offline", "question_only", "online")

    figure = plt.figure(figsize=(7.15, 3.95))
    outer = figure.add_gridspec(2, 1, height_ratios=(1.0, 0.95), hspace=0.40)
    top = outer[0].subgridspec(1, 2, wspace=0.27)
    bottom = outer[1].subgridspec(1, 3, wspace=0.34)
    axes = [figure.add_subplot(top[0, 0]), figure.add_subplot(top[0, 1])]
    axes.extend(figure.add_subplot(bottom[0, i]) for i in range(3))

    # (a) Absolute budget exposes the Question-only/Online coverage crossover.
    axis = axes[0]
    budget_points = (("fixed_0", 0), ("fixed_8", 8), ("fixed_16", 16), ("fixed_32", 32))
    for policy in policies:
        rows = [
            select_one(
                budget,
                dataset="Macro",
                policy=policy,
                metric="exact_answer_accuracy",
                budget_label=label,
            )
            for label, _ in budget_points
        ]
        x = [value for _, value in budget_points]
        y = np.array([float(row["estimate"]) for row in rows])
        low = np.array([float(row["ci_low"]) for row in rows])
        high = np.array([float(row["ci_high"]) for row in rows])
        axis.fill_between(x, low, high, color=POLICY_COLORS[policy], alpha=CI_ALPHA, linewidth=0)
        axis.plot(x, y, color=POLICY_COLORS[policy], marker=POLICY_MARKERS[policy], markerfacecolor="white", markeredgewidth=0.75, markersize=3.4, label=POLICY_LABELS[policy])
    axis.set_title("a  Detection budget", loc="center")
    axis.set_xlabel("Budget")
    axis.set_ylabel("Answer accuracy")
    axis.set_xticks((0, 8, 16, 32))
    axis.set_ylim(0.42, 0.84)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    finish_axis(axis)

    # (b) Scope and detector family are fixed; only evidence is added.
    axis = axes[1]
    contexts = (
        ("fixed_data_only", "Data"),
        ("fixed_question_masked", "+ question"),
        ("fixed_plan_redacted", "+ plan"),
        ("fixed_plan_literals", "+ literals"),
    )
    for group, label, color, marker in (
        ("structural", "Syntactic", STRUCTURAL_COLOR, "o"),
        ("semantic", "Semantic", SEMANTIC_COLOR, "s"),
    ):
        rows = [select_one(context, error_group=group, dataset="Macro", context=name, metric="exact_answer_accuracy") for name, _ in contexts]
        x = np.arange(4)
        y = np.array([float(row["estimate"]) for row in rows])
        low = np.array([float(row["ci_low"]) for row in rows])
        high = np.array([float(row["ci_high"]) for row in rows])
        axis.fill_between(x, low, high, color=color, alpha=CI_ALPHA, linewidth=0)
        axis.plot(x, y, color=color, marker=marker, markerfacecolor="white", markeredgewidth=0.75, markersize=3.5, label=label)
    axis.set_title("b  Detector context", loc="center")
    axis.set_ylabel("Answer accuracy")
    axis.set_xticks(np.arange(4), [label for _, label in contexts])
    # Leave room for the complete semantic series and its lower confidence band.
    axis.set_ylim(0.56, 0.98)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    finish_axis(axis)
    axis.legend(loc="center left", ncol=2, fontsize=6.0, columnspacing=0.75, handletextpad=0.25)

    # (c) Nested corruption ladders at a fixed column-normalized budget.
    axis = axes[2]
    density_levels = (("d01", 1), ("d03", 3), ("frozen_high", 10))
    for policy in policies:
        rows = [select_one(density, dataset="Macro", density_level=level, policy=policy, metric="exact_answer_accuracy") for level, _ in density_levels]
        axis.plot(
            [value for _, value in density_levels],
            [float(row["estimate"]) for row in rows],
            color=POLICY_COLORS[policy],
            marker=POLICY_MARKERS[policy],
            markerfacecolor="white",
            markeredgewidth=0.7,
            markersize=3.2,
        )
    axis.set_title("c  Error density", loc="center")
    axis.set_xlabel("Error density")
    axis.set_ylabel("Answer accuracy")
    axis.set_xticks((1, 3, 10), ("1%", "3%", "10%"))
    # Include the 95.25% and 96% estimates at 1% density with marker headroom.
    axis.set_ylim(0.48, 1.0)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    finish_axis(axis)

    # (d) The intervention holds the question, corruption, and answer schema fixed.
    axis = axes[3]
    for policy in policies:
        policy_rows = distractor[(distractor["policy"] == policy) & (distractor["metric"] == "exact_answer_accuracy")]
        grouped = policy_rows.groupby("added_width", sort=True)["estimate"].mean()
        axis.plot(
            grouped.index,
            grouped.values,
            color=POLICY_COLORS[policy],
            marker=POLICY_MARKERS[policy],
            markerfacecolor="white",
            markeredgewidth=0.7,
            markersize=3.2,
        )
    axis.set_title("d  Database size", loc="center")
    axis.set_xlabel("Distractor columns")
    axis.set_ylabel("Answer accuracy")
    axis.set_xticks((0, 8, 16, 32))
    axis.set_ylim(0.42, 0.82)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    finish_axis(axis)

    # (e) Dataset-specific footprint strata; this panel is intentionally observational.
    axis = axes[4]
    summary_rows = footprint_summary[
        (footprint_summary["policy"].isin(("offline", "online")))
        & (footprint_summary["metric"] == "exact_answer_accuracy")
    ][["dataset", "footprint_stratum", "footprint_median", "policy", "estimate"]]
    merged = summary_rows.pivot(
        index=["dataset", "footprint_stratum", "footprint_median"],
        columns="policy",
        values="estimate",
    ).reset_index()
    if merged[["offline", "online"]].isna().any().any():
        raise ValueError("missing Online or Offline footprint estimates")
    if (merged["offline"] <= 0).any():
        raise ValueError("relative footprint improvement requires positive Offline accuracy")
    merged["relative_improvement"] = (
        merged["online"] - merged["offline"]
    ) / merged["offline"]
    for dataset in DATASETS:
        rows = merged[merged["dataset"] == dataset].sort_values("footprint_median")
        x = rows["footprint_median"].to_numpy(dtype=float)
        y = rows["relative_improvement"].to_numpy(dtype=float)
        axis.plot(x, y, color=DATASET_COLORS[dataset], marker=DATASET_MARKERS[dataset], markerfacecolor="white", markeredgewidth=0.7, markersize=3.0, linewidth=1.0, label=dataset)
    axis.axhline(0, color=AXIS_COLOR, linewidth=0.65)
    axis.set_title("e  Query scope", loc="center")
    axis.set_xlabel("Query columns / database columns")
    axis.set_ylabel(r"$(\mathrm{Online}-\mathrm{Offline})/\mathrm{Offline}$")
    axis.set_xlim(0.04, 0.90)
    # Show the full relative range, including BIRD's 84.5% narrow-scope gain.
    axis.set_ylim(-0.20, 0.90)
    axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    finish_axis(axis)
    dataset_legend = axis.legend(
        loc="upper right",
        ncol=2,
        fontsize=4.8,
        columnspacing=0.55,
        handlelength=1.0,
        handletextpad=0.2,
        borderaxespad=0.1,
    )
    for label in dataset_legend.get_texts():
        label.set_fontweight("bold")

    handles = [
        Line2D([], [], color=POLICY_COLORS[p], marker=POLICY_MARKERS[p], markerfacecolor="white", linestyle="-", markersize=3.2, label=POLICY_LABELS[p])
        for p in policies
    ]
    figure.legend(handles=handles, ncol=len(policies), loc="upper center", bbox_to_anchor=(0.5, 1.005), fontsize=6.1, columnspacing=1.0, handletextpad=0.3)
    figure.subplots_adjust(left=0.072, right=0.99, top=0.89, bottom=0.12)
    return save_figure(figure, "rq2_regime_summary_compact_v1.pdf")


def build_rq3() -> tuple[Path, Path]:
    reuse = pd.read_csv(RQ3_REUSE)
    apply_style()
    policies = ("offline", "question_only", "online")
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(7.15, 2.70),
        sharex="col",
        gridspec_kw={"height_ratios": (1.0, 0.92), "hspace": 0.10, "wspace": 0.20},
    )
    for index, dataset in enumerate(("BIRD", "SQuALL", "WikiSQL")):
        dataset_rows = reuse[reuse["dataset"] == dataset]
        available = sorted(dataset_rows["reuse"].astype(int).unique())
        for policy in policies:
            rows = dataset_rows[dataset_rows["policy"] == policy].sort_values("reuse")
            x = rows["reuse"].to_numpy(dtype=float)
            cost = 1000 * rows["amortized_cost_usd"].to_numpy(dtype=float)
            cost_low = 1000 * rows["amortized_cost_usd_ci_low"].to_numpy(dtype=float)
            cost_high = 1000 * rows["amortized_cost_usd_ci_high"].to_numpy(dtype=float)
            accuracy = rows["exact_answer_accuracy"].to_numpy(dtype=float)
            accuracy_low = rows["exact_answer_accuracy_ci_low"].to_numpy(dtype=float)
            accuracy_high = rows["exact_answer_accuracy_ci_high"].to_numpy(dtype=float)
            for axis, values, low, high in (
                (axes[0, index], cost, cost_low, cost_high),
                (axes[1, index], accuracy, accuracy_low, accuracy_high),
            ):
                axis.fill_between(x, low, high, color=POLICY_COLORS[policy], alpha=CI_ALPHA, linewidth=0)
                axis.plot(x, values, color=POLICY_COLORS[policy], marker=POLICY_MARKERS[policy], markerfacecolor="white", markeredgewidth=0.7, markersize=3.1, linewidth=1.1, label=POLICY_LABELS[policy])
        axes[0, index].set_title(dataset, pad=2.5)
        for axis in (axes[0, index], axes[1, index]):
            axis.set_xscale("log", base=2)
            axis.set_xlim(0.84, 16.7 if dataset == "BIRD" else 4.7)
            axis.set_xticks(available)
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            finish_axis(axis)
        axes[0, index].set_yscale("log")
        axes[0, index].set_ylim(0.05, 30)
        axes[0, index].tick_params(axis="x", labelbottom=False)
        axes[1, index].set_ylim(0.35, 1.02)
        axes[1, index].set_yticks((0.4, 0.6, 0.8, 1.0))
        axes[1, index].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0, 0].set_ylabel("Cost per 1,000\nqueries (USD)")
    axes[1, 0].set_ylabel("Answer accuracy")
    axes[1, 1].set_xlabel("Question reuse per source")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=len(policies), loc="upper center", bbox_to_anchor=(0.52, 1.015), fontsize=6.0, columnspacing=1.0, handletextpad=0.3)
    figure.subplots_adjust(left=0.082, right=0.995, top=0.84, bottom=0.16)
    return save_figure(figure, "rq3_reuse_compact_v1.pdf")


def write_rq4_table() -> Path:
    GENERATED.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(RQ4_TABLE_SOURCE).set_index("population")
    squall = summary.loc["SQuALL"]
    wikisql = summary.loc["WikiSQL"]
    path = GENERATED / "rq4_heldout_compact_v2.tex"
    path.write_text(
        "\n".join(
            (
                r"\begin{tabular}{@{}lrrr@{}}",
                r"\toprule",
                r"Dataset & Pareto-efficient & Target met & Mean shortfall (pp) \\",
                r"\midrule",
                (
                    f"SQuALL & {100 * squall['pareto_set_hit_rate_selected']:.1f}\\% & "
                    f"{100 * squall['quality_constraint_satisfaction_rate_selected']:.1f}\\% & "
                    f"{100 * squall['mean_quality_shortfall_selected']:.1f} \\\\"
                ),
                (
                    f"WikiSQL & {100 * wikisql['pareto_set_hit_rate_selected']:.1f}\\% & "
                    f"{100 * wikisql['quality_constraint_satisfaction_rate_selected']:.1f}\\% & "
                    f"{100 * wikisql['mean_quality_shortfall_selected']:.1f} \\\\"
                ),
                r"\bottomrule",
                r"\end{tabular}",
                "",
            )
        ),
        encoding="utf-8",
    )
    return path


def main() -> None:
    inputs = (
        RQ1_PRIMARY,
        RQ1_SUPPORT,
        RQ1_SINGLE,
        RQ2_BUDGET,
        RQ2_CONTEXT,
        RQ2_DENSITY,
        RQ2_DISTRACTOR,
        RQ2_FOOTPRINT,
        RQ2_FOOTPRINT_SUMMARY,
        RQ3_REUSE,
        RQ4_TABLE_SOURCE,
    )
    missing = [path for path in inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(missing)
    artifacts: list[Path] = []
    artifacts.extend(build_rq1())
    artifacts.extend(build_rq2())
    artifacts.extend(build_rq3())
    artifacts.append(write_rq4_table())
    payload = {
        "schema_version": 1,
        "status": "complete_and_validated",
        "provider_calls": 0,
        "purpose": "anonymous artifact assets regenerated from frozen result summaries",
        "inputs": [{"path": rel(path), "sha256": sha256(path)} for path in inputs],
        "script": {"path": rel(Path(__file__)), "sha256": sha256(Path(__file__))},
        "artifacts": [{"path": rel(path), "sha256": sha256(path)} for path in artifacts],
    }
    MANIFEST.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "artifacts": [rel(path) for path in artifacts]}, indent=2))


if __name__ == "__main__":
    main()
