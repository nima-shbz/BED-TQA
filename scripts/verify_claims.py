#!/usr/bin/env python3
"""Recompute current point estimates from deidentified outcomes, without inference."""

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name):
    path = ROOT / name
    with (
        gzip.open(path, "rt", encoding="utf8")
        if name.endswith(".gz")
        else path.open(encoding="utf8")
    ) as file:
        yield from csv.DictReader(file)


def current(name):
    paths = list(ROOT.glob("*/" + name + ".csv"))
    if len(paths) != 1:
        raise ValueError(f"Expected one summary for {name}")
    return read(paths[0].relative_to(ROOT).as_posix())


def cases(name):
    return read("records/" + name + ".csv.gz")


def group(rows, *keys):
    by = defaultdict(list)
    for row in rows:
        by[tuple(row[k] for k in keys)].append(row)
    return dict(by)


def match(value, expected, label):
    if not math.isclose(float(value), float(expected), abs_tol=1e-8, rel_tol=1e-10):
        raise ValueError(f"{label} recomputed {value}, expected {expected}")


def mean(rows, metric):
    return fmean(float(row[metric]) for row in rows if row[metric] != "")


def macro(rows, metric):
    return fmean(mean(part, metric) for part in group(rows, "dataset").values())


def sample(rows, r):
    if r["dataset"] not in ("Macro", "All"):
        rows = [x for x in rows if x["dataset"] == r["dataset"]]
    match(len(rows), r["n"], "support")
    match(len({x["case"] for x in rows}), len(rows), "unique cases")
    return rows


def mixed():
    data = group(cases("mixed"), "arm", "budget")
    match(len(data), 68, "arms and budgets")
    keys = {r["case"] for r in data["active", "C"]}
    match(len(keys), 1572, "mixed support")
    estimates = {}
    for r in current("main_summary"):
        key = r["arm"], r["budget"]
        rows = sample(data[key], r)
        if r["dataset"] == "Macro":
            if keys != {x["case"] for x in rows}:
                raise ValueError(key)
            if r["budget"] == "C":
                estimates[r["arm"]] = r
        if r["recall_n"]:
            match(sum(x["recall"] != "" for x in rows), r["recall_n"], str(key) + " recall support")
        for k in ("accuracy", "tokens", "actions", "recall", "typed_f1"):
            if not r[k]:
                continue
            match(macro(rows, k), r[k], f"{key} {r['dataset']} {k}")
    match(estimates["active"]["recall_n"], 1497, "in-scope recall")
    for arm, percent in [
        ("active", 67.2),
        ("offline", 51.8),
        ("question_only", 68.4),
        ("pick_type", 76.4),
        ("pick_learned", 78.6),
    ]:
        match(round(100 * float(estimates[arm]["accuracy"]), 1), percent, arm)
    for arm, base, k, target in (
        ("active", "offline", "accuracy", 29.7),
        ("active", "offline", "tokens", -42.6),
        ("gen", "gen_offline", "accuracy", 24.2),
    ):
        change = 100 * (float(estimates[arm][k]) / float(estimates[base][k]) - 1)
        match(round(change, 1), target, arm + " relative " + k)
    print("Mixed, reference and generated plans, action orders, budget sweep and recall verified")
    return estimates, keys


def single_error():
    data = group(cases("single_error"), "policy")
    labels = {
        "active": "Online",
        "offline": "Offline",
        "question_only": "Question-only",
        "fixed": "Batch",
    }
    ids = {r["case"] for r in data["No repair",]}
    match(len(ids), 6134, "single-error support")
    for (policy,), rows in data.items():
        if {r["case"] for r in rows} != ids or len(rows) != len(ids):
            raise ValueError(policy)
    for r in current("single_summary"):
        if r["level"] == "all":
            match(macro(data[labels[r["policy"]],], "accuracy"), r["accuracy"], r["policy"])
            match(macro(data["No repair",], "accuracy"), r["unrepaired"], "unrepaired")
    for r in read("rq1/single_error/means.csv"):
        if (
            r["study"] == "full"
            and r["group"] == "All"
            and r["metric"] == "accuracy"
            and (r["policy"],) in data
        ):
            match(macro(data[r["policy"],], "accuracy"), r["mean"], r["policy"])
    print("Single-error accuracy verified for 6,134 cases per policy")


def action_order(estimates, keys):
    data = group(cases("random_draws"), "plan")
    for (plan,), rows in data.items():
        if {r["case"] for r in rows} != keys:
            raise ValueError(plan)
        for r in rows:
            draws = json.loads(r["token_draws"])
            match(len(draws), 100, "Random sample size")
            match(len(r["correct"]), 100, "Random decisions")
            match(fmean(map(int, r["correct"])), r["accuracy"], "Random accuracy")
            match(fmean(draws), r["tokens"], "Random costs")
    for r in current("random_summary"):
        if r["policy"] == "random":
            rows = sample(data[r["plan"],], r)
            match(macro(rows, "accuracy") * 100, r["accuracy_pct"], "Random")
            match(macro(rows, "tokens"), r["mean_tokens"], "Random tokens")
        elif r["dataset"] == "Macro" and r["plan"] == "ref":
            arm = {"online": "active", "type": "pick_type", "learned": "pick_learned"}.get(
                r["policy"], r["policy"]
            )
            match(float(estimates[arm]["accuracy"]) * 100, r["accuracy_pct"], arm)
            match(estimates[arm]["tokens"], r["mean_tokens"], arm)
    print("Random selections and reference-plan comparisons verified")


def repair():
    data = group(cases("practical_averaged"), "plan", "policy")
    for r in current("practical_summary"):
        rows = sample(data[r["plan"], r["policy"]], r)
        for k in ("oracle", "practical", "unrepaired", "actions", "total_tokens", "repair_tokens"):
            output = {
                "oracle": "oracle_pct",
                "practical": "practical_pct",
                "unrepaired": "dirty_pct",
            }.get(k, k)
            match(
                macro(rows, k) * (100 if output.endswith("_pct") else 1),
                r[output],
                r["policy"] + " " + k,
            )
    print("LLM-based repair and oracle accuracy and token counts verified")


def sensitivity():
    data = group(cases("row_count"), "policy", "size")
    for r in current("row_count_summary"):
        rows = sample(data[r["policy"], r["rows"]], r)
        for k in ("accuracy", "tokens", "actions", "unrepaired"):
            match(mean(rows, k), r[k], str((r["dataset"], r["policy"], r["rows"], k)))
    for study in ("density", "width"):
        data = group(cases(study), "arm", "level")
        for r in current(study + "_summary"):
            rows = [
                x
                for x in data[r["policy"], r["level"]]
                if (r["sample"] == "full" or x["panel"] == "1")
                and (r["budget"] == "C" or r["budget"] == x["cap"])
            ]
            match(len(rows), r["n"], study + " support")
            for k in ("accuracy", "tokens", "actions", "unrepaired"):
                match(mean(rows, k), r[k], study + " " + k)
    context = {
        r["group"]: r
        for r in read("rq2/context/means.csv")
        if r["run"] == "new" and r["metric"] == "acc"
    }
    for r in current("chart"):
        if r["panel"] == "context" and r["metric"] == "accuracy":
            g = {"Syntactic": "structural", "Semantic": "semantic"}[r["arm"]]
            match(context[g]["N" + r["x"]], r["estimate"], "context levels")
    print("Row count, density, width and four context levels verified")


def reuse():
    data = group(cases("static_reuse"), "dataset", "arm")
    costs = {}
    for r in current("reuse"):
        a = int(r["A"])
        key = r["dataset"], r["arm"]
        if key not in data:
            continue
        rows = [
            x for x in data[key] if int(x["position"]) <= a and r["order"] in ("all", x["order"])
        ]
        for k in ("accuracy", "tokens", "usd_1k", "hits", "actions"):
            value = mean(rows, k)
            if r["arm"] == "offline" and k in ("tokens", "usd_1k", "actions"):
                value /= a
            match(value, r[k], str((key, a, k)))
            if k in ("tokens", "usd_1k"):
                costs[r["dataset"], r["order"], r["arm"], a, k] = value
    for r in current("crossovers"):
        ds, order, arm, k = r["dataset"], r["order"], r["arm"], r["unit"]
        if (ds, arm) not in data:
            continue
        a = sorted(n for d, o, p, n, m in costs if (d, o, p, m) == (ds, order, arm, k))
        cheaper = [n for n in a if costs[ds, order, "offline", n, k] <= costs[ds, order, arm, n, k]]
        if cheaper:
            match(cheaper[0], r["first"], str((ds, order, arm, k)))
        elif r["first"]:
            raise ValueError(r)
    print("Static workload costs and reuse crossovers verified")


def appendix(keys):
    fixed = group(cases("fixed"), "dataset")
    rows = [row for part in fixed.values() for row in part]
    if {x["case"] for x in rows} != keys:
        raise ValueError("Fixed candidate set")
    for r in current("fixed_summary"):
        part = sample(rows, r)
        name = r["policy"]
        match(macro(part, name) * 100, r["accuracy_pct"], "fixed " + name)
        if r["mean_tokens"]:
            match(macro(part, name + "_tokens"), r["mean_tokens"], "fixed tokens")
    models = group(cases("detector_models"), "model", "policy")
    for r in current("detector_models"):
        part = models[r["model"], r["policy"]]
        match(len(part), r["n"], "model population")
        match(macro(part, "accuracy") * 100, r["accuracy"], r["model"])
        for k in ("usd_1k", "tokens", "actions", "linking_tokens"):
            match(macro(part, k), r[k], k)
    runs = list(cases("detector_stages"))
    stages = group(runs, "policy", "variant")
    for r in current("detector_stages"):
        group_rows = stages[r["policy"], r["variant"]]
        match(len(group_rows), r["n"], r["variant"])
        match(macro(group_rows, "accuracy") * 100, r["accuracy_pct"], r["variant"])
    for r in current("detector_confirmation"):
        part = [
            x for x in runs if x["variant"] == r["variant"] and r["policy"] in (x["policy"], "all")
        ]
        for name, k in [
            ("confirmed", "confirmation_actions"),
            ("flags", "embedded_flags"),
            ("actions", "actions"),
            ("true", "embedded_true"),
        ]:
            match(sum(int(x[k]) for x in part), r[name], name)
    groups = group(cases("context"), "family")
    for r in read("rq2/context/means.csv"):
        if r["run"] == "new" and (r["group"],) in groups:
            part = groups[r["group"],]
            match(len(part), r["n"], "context support")
            for i in range(4):
                match(macro(part, "new_" + r["metric"] + str(i)), r["N" + str(i)], "context")
    print("Fixed-output oracle, model comparisons, detector stages and context outcomes verified")


def check_table4(estimates):
    random = next(
        r
        for r in current("random_summary")
        if r["dataset"] == "Macro" and r["plan"] == "ref" and r["policy"] == "random"
    )
    rows = list(current("table4"))
    order = ["active", "type", "learned", "random", "pick_type", "pick_learned"]
    match(len(rows), len(order), "Table 4 length")
    for arm, row in zip(order, rows):
        if arm == "random":
            acc = float(random["accuracy_pct"])
            tokens = float(random["mean_tokens"])
        else:
            acc = 100 * float(estimates[arm]["accuracy"])
            tokens = float(estimates[arm]["tokens"])
        match(round(acc, 1), row["accuracy_percent"], arm + " Table 4 accuracy")
        match(round(tokens), row["mean_tokens"], arm + " Table 4 tokens")
    return rows


def dynamic():
    """Average questions within each stream, then streams within each dataset."""
    rows = list(read("rq3/dynamic/questions.csv"))
    match(len(rows), 1404, "workload rows")
    match(len({x["source"] for x in rows}), 12, "dynamic sources")
    match(len({x["stream"] for x in rows}), 36, "dynamic streams")
    for r in rows:
        match(int(r["uncached"]) + int(r["hits"]), r["actions"], "completed actions")
        match(int(r["det"]) + int(r["link"]), r["tokens"], "dynamic token sum")
    by = group(rows, "dataset", "schedule", "policy", "stream")
    values = {}
    for (dataset, schedule, policy, stream), block in by.items():
        for k in ("accuracy", "tokens", "actions", "usd_1k", "hits"):
            values.setdefault((dataset, schedule, policy, k), []).append(mean(block, k))
    match(len(by), 216, "source and seed combinations by schedule and policy")
    costs = {}
    for r in read("rq3/dynamic/summary.csv"):
        p, s = r["policy"], r["schedule"]
        datasets = ["BIRD", "SQuALL", "WikiSQL"] if r["dataset"] == "all" else [r["dataset"]]
        schedules = ["early", "late"] if s == "paired" else [s]
        for k in ("accuracy", "tokens", "actions", "usd_1k", "hits"):
            v = fmean(fmean(values[d, j, p, k]) for d in datasets for j in schedules)
            match(v, r[k], f"{s} {p} {k}")
            if r["dataset"] == "all" and s == "spread" and k == "usd_1k":
                costs[p] = v
    print("Dynamic updates verified across 36 streams and 1,404 outcomes")
    return costs


if __name__ == "__main__":
    estimates, keys = mixed()
    action_order(estimates, keys)
    check_table4(estimates)
    appendix(keys)
    single_error()
    repair()
    sensitivity()
    reuse()
    dynamic()
