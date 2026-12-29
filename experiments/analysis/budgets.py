"""Reproduce Figure 3(a) from correct-answer counts without running detectors.

Use Python 3 and NumPy. The unit resampled within each dataset is a physical
source. All questions, seeds, budgets and policies for each source stay together.
Each dataset contributes one quarter of each estimate and bootstrap replicate.
"""

import csv
import zipfile
from pathlib import Path

import numpy as np

root = zipfile.Path(Path(__file__).resolve().parents[1] / "measurements.zip")
with (root / "tables/budget_sources.csv").open() as f:
    rows = list(csv.DictReader(f))
with (root / "tables/chart.csv").open() as f:
    chart = {(r["arm"], int(r["x"])): r for r in csv.DictReader(f) if r["panel"] == "budget"}
with (root / "tables/main_summary.csv").open() as f:
    table = {(r["arm"], r["budget"], r["dataset"]): r for r in csv.DictReader(f)}
arms = ["offline", "question_only", "active"]
caps = [1, 2, 4, 8, 16, 32]
sizes = {"BIRD": 372, "MMQA": 423, "SQuALL": 384, "WikiSQL": 393}
assert len(rows) == 249 * len(caps) and len(chart) == 18
rng = np.random.default_rng(20261222)
points = []
reps = []
for dataset, size in sizes.items():
    records = {(int(r["cluster"]), int(r["budget"])): r for r in rows if r["dataset"] == dataset}
    sources = sorted({k[0] for k in records})
    m = len(sources)
    n = np.array([int(records[s, 1]["n"]) for s in sources])
    assert n.sum() == size
    for k in caps:
        assert all(int(records[s, k]["n"]) == n[i] for i, s in enumerate(sources))
    y = np.array([[int(records[s, k][a]) for k in caps for a in arms] for s in sources])
    assert np.all((0 <= y) & (y <= n[:, None]))
    weights = rng.multinomial(m, np.ones(m) / m, size=10000)
    points.append(y.sum(axis=0) / size)
    reps.append((weights @ y) / (weights @ n)[:, None])
    for i, k in enumerate(caps):
        for j, a in enumerate(arms):
            target = table[a, str(k), dataset]
            assert int(target["n"]) == size
            assert abs(points[-1][3 * i + j] - float(target["accuracy"])) < 1e-10
mean = np.mean(points, axis=0)
lo, hi = np.quantile(np.mean(reps, axis=0), [0.025, 0.975], axis=0)
print("Cap   Offline  Question-only  Online    (answer accuracy, %)")
for i, k in enumerate(caps):
    for j, a in enumerate(arms):
        ix = 3 * i + j
        ref = chart[a, k]
        assert int(ref["n"]) == 1572
        assert abs(mean[ix] - float(table[a, str(k), "Macro"]["accuracy"])) < 1e-10
        np.testing.assert_allclose(
            [mean[ix], lo[ix], hi[ix]],
            [float(ref[c]) for c in ["estimate", "low", "high"]],
            rtol=0,
            atol=1e-10,
        )
    print(
        f"{k:3d}   {100 * mean[3 * i]:6.2f}   {100 * mean[3 * i + 1]:10.2f}   {100 * mean[3 * i + 2]:7.2f}"
    )
