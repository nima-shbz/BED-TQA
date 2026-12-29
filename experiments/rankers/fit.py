"""Reconstruct both rankers on held-out datasets and score their predictions.
Run after extracting both archives together. Requires Python 3.10+ and NumPy.
"""

import csv
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = zipfile.Path(Path(__file__).resolve().parents[1] / "measurements.zip") / "rankers"
from policies import rank
from replay import evaluate, records

ROLES = ("join", "filter", "group_aggregate", "order", "projection")
DETECTORS = (
    "missing_value",
    "typographical_corruption",
    "format_syntax_inconsistency",
    "misfielded_value",
    "synonymous_representation",
    "abbreviated_representation",
    "embedded_value",
)


def read_matrix():
    with (ROOT / "features.csv").open("r", encoding="utf-8") as h:
        rows = list(csv.reader(h))
    names = rows.pop(0)
    assert len(names[6:]) == 31 and len(rows) == 22518
    keys = [(int(r[0]), int(r[1])) for r in rows]
    assert len(keys) == len(set(keys))
    with (ROOT / "labels.csv").open("r", encoding="utf-8") as h:
        labels = {(int(r["case"]), int(r["action"])): int(r["detected"]) for r in csv.DictReader(h)}
    assert set(labels) == set(keys)
    y = np.array([labels[k] for k in keys], dtype=float)
    datasets = np.array([r[2] for r in rows])
    role = np.eye(len(ROLES))[[ROLES.index(r[3]) for r in rows]]
    det = np.eye(len(DETECTORS))[[DETECTORS.index(r[4]) for r in rows]]
    profile = np.array([r[6:] for r in rows], dtype=float)
    cross = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(len(keys), -1)
    bias = np.ones((len(rows), 1))
    full = np.hstack([bias, role, det, cross(role, det), profile, cross(det, profile)])
    assert full.shape == (22518, 296) and np.isfinite(full).all()
    return keys, datasets, y, {"type_only": np.hstack([bias, det]), "learned": full}, rows


def fit(x, y, w):
    """Newton updates with backtracking. L2 coefficient 2, unpenalized intercept."""
    beta = np.zeros(x.shape[1])
    rate = np.average(y, weights=w)
    beta[0] = np.log((rate + 1e-7) / (1 - rate + 1e-7))
    penalty = np.full(len(beta), 2.0)
    penalty[0] = 0.0

    def loss(b):
        z = x @ b
        return (np.logaddexp(0, z) - y * z) @ w + 0.5 * (b * penalty) @ b

    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        grad = x.T @ (w * (p - y)) + penalty * beta
        hess = x.T @ ((w * p * (1 - p))[:, None] * x)
        hess.flat[:: len(beta) + 1] += penalty
        step = np.linalg.solve(hess, grad)
        if abs(step @ grad) < 1e-7:
            break
        before = loss(beta)
        while loss(beta - step) > before and np.linalg.norm(step) > 1e-8:
            step *= 0.5
        beta -= step
    return beta


def main():
    keys, ds, y, matrices, meta = read_matrix()
    predicted = {p: {} for p in matrices}
    for held in sorted(set(ds)):
        train, test = ds != held, ds == held
        counts = Counter(ds[train])
        assert len(counts) == 3 and held not in counts
        num_train = int(train.sum())
        weight = np.array([num_train / (3 * counts[k]) for k in ds[train]])
        for policy, x in matrices.items():
            beta = fit(x[train], y[train], weight)
            score = 1 / (1 + np.exp(-np.clip(x[test] @ beta, -30, 30)))
            predicted[policy].update({keys[i]: float(v) for i, v in zip(np.where(test)[0], score)})
        print(held, "training actions", int(train.sum()), "test actions", int(test.sum()))
    # Only now open held-out outcomes and the original fitted scores for validation.
    totals = defaultdict(lambda: defaultdict(list))
    original = {(int(r[0]), int(r[1])): r for r in meta}
    labels = dict(zip(keys, y))
    worst = 0.0
    for c, outcome in records():
        for policy, field in (("type_only", "p_type"), ("learned", "p_learned")):
            actions = []
            for a in c["actions"]:
                key = (c["case"], a["id"])
                row = original[key]
                assert row[2:6] == [c["dataset"], a["role"], a["detector"], str(a["tie"])]
                flags = outcome["actions"][a["id"]]["flags"]
                assert labels[key] == any((1 << k) & outcome["corrupted_flag_mask"] for k in flags)
                value = predicted[policy][key]
                worst = max(worst, abs(value - a[field]))
                actions.append({**a, field: value})
            order = rank(actions, policy)
            assert order == rank(c["actions"], policy), (c["case"], policy)
            acc, tokens = evaluate(order, outcome, c["C"])
            totals[policy][c["dataset"]].append((acc, tokens))
    print("Maximum absolute score discrepancy", worst)
    assert worst < 1e-6
    for policy, by_dataset in totals.items():
        a, t = [mean(mean(r[k] for r in vals) for vals in by_dataset.values()) for k in (0, 1)]
        print(policy, f"{a * 100:.2f}% accuracy, {t:,.0f} mean tokens")
        assert round(100 * a, 2) == {"type_only": 77.64, "learned": 79.64}[policy]


if __name__ == "__main__":
    main()
