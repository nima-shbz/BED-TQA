"""Recompute dynamic update estimates and source-cluster intervals from question outcomes."""

import collections
import csv
import itertools
import math
import tempfile
import zipfile
from pathlib import Path

import numpy as np

root = zipfile.Path(Path(__file__).resolve().parents[1] / "measurements.zip")
source = root / "updates"
ds = ["BIRD", "SQuALL", "WikiSQL"]
policies = ["offline", "online"]
schedules = ["early", "late", "spread"]
metrics = [
    "accuracy",
    "actions",
    "uncached",
    "hits",
    "tokens",
    "det",
    "link",
    "usd_1k",
    "det_usd_1k",
    "link_usd_1k",
    "repairs",
]


def csvrows(f):
    with f.open() as g:
        return list(csv.DictReader(g))


def write(n, rs):
    with (work / n).open("w") as f:
        z = csv.DictWriter(f, rs[0].keys())
        z.writeheader()
        z.writerows(rs)


def verify():
    by = collections.defaultdict(list)
    q = csvrows(source / "questions.csv")
    assert len(q) == 1404
    for r in q:
        for k in metrics:
            r[k] = float(r[k])
        for k in ["position", "budget", "updates"]:
            r[k] = int(r[k])
        assert r["actions"] <= r["budget"] and r["uncached"] + r["hits"] == r["actions"]
        assert r["det"] + r["link"] == r["tokens"]
        by[r["schedule"], r["policy"], r["stream"]].append(r)
    ids = sorted({r["stream"] for r in q})
    assert len(ids) == 36 and len(by) == 216 and len({r["source"] for r in q}) == 12
    for s, p in itertools.product(schedules, policies):
        selected = [r for r in q if r["schedule"] == s and r["policy"] == p]
        assert len(selected) == 234 and sum(r["updates"] for r in selected) == 1938
        assert sum(r["updates"] > 0 for r in selected) == (181 if s == "spread" else 112)
    for stream in ids:
        blocks = [by[s, p, stream] for s, p in itertools.product(schedules, policies)]
        assert (
            len(
                {
                    tuple(
                        (
                            r["dataset"],
                            r["source"],
                            r["seed"],
                            r["position"],
                            r["case"],
                            r["budget"],
                        )
                        for r in b
                    )
                    for b in blocks
                }
            )
            == 1
        )
        assert len({sum(r["updates"] for r in b) for b in blocks}) == 1
        for s in schedules:
            assert len({tuple(r["batch"] for r in by[s, p, stream]) for p in policies}) == 1
    return by, ids


def produce(by, ids):
    vals = {}
    meta = {}
    prefix = []
    for a in ids:
        for s, p in itertools.product(schedules, policies):
            block = by[s, p, a]
            meta[a] = (block[0]["dataset"], block[0]["source"])
            for i in range(1, len(block) + 1):
                vals[s, p, a, i] = np.mean([[r[k] for k in metrics] for r in block[:i]], axis=0)
            vals[s, p, a, None] = vals[s, p, a, len(block)]
        for p in policies:
            for i in [*range(1, len(by["spread", p, a]) + 1), None]:
                vals["paired", p, a, i] = (vals["early", p, a, i] + vals["late", p, a, i]) / 2

    def group(d, s, p, i=None):
        return np.mean([vals[s, p, a, i] for a in ids if meta[a][0] == d], axis=0)

    for d in ds:
        for s in schedules + ["paired"]:
            for p in policies:
                for i in range(1, 15 if d == "BIRD" else 5):
                    prefix.append(
                        dict(
                            dataset=d,
                            schedule=s,
                            policy=p,
                            position=i,
                            **dict(zip(metrics, group(d, s, p, i))),
                        )
                    )
    write("prefix.csv", prefix)
    out = []
    for d in ds + ["all"]:
        selected = ds if d == "all" else [d]
        for s in schedules + ["paired"]:
            for p in policies:
                y = np.mean([group(t, s, p) for t in selected], axis=0)
                out.append(dict(dataset=d, schedule=s, policy=p, **dict(zip(metrics, y))))
                if d == "all" or s in ["paired", "spread"]:
                    print(d, s, p, *[round(x, 5) for x in y])
    write("summary.csv", out)
    # Source-cluster bootstrap paired on policy, seed and update schedule.
    rng = np.random.default_rng(42017)
    stats = {}
    for d in ds:
        sources = sorted({meta[a][1] for a in ids if meta[a][0] == d})
        assert len(sources) == dict(BIRD=3, SQuALL=4, WikiSQL=5)[d]
        draw = rng.integers(len(sources), size=(5000, len(sources)))
        for p in policies:
            for s in schedules + ["paired"]:
                q = np.array(
                    [
                        np.mean(
                            [vals[s, p, a, None] for a in ids if meta[a] == (d, source)], axis=0
                        )
                        for source in sources
                    ]
                )
                stats[d, s, p] = np.vstack((q.mean(axis=0), q[draw].mean(axis=1)))

    def mat(s, p):
        return np.mean([stats[d, s, p] for d in ds], axis=0)

    diffs = []

    def compare(name, first, second):
        x = mat(*first)
        y = mat(*second)
        for j, k in enumerate(metrics):
            delta = x[:, j] - y[:, j]
            lo, hi = np.percentile(delta[1:], [2.5, 97.5])
            pct = 100 * delta[0] / y[0, j] if y[0, j] else None
            diffs.append(
                dict(comparison=name, metric=k, delta=delta[0], low=lo, high=hi, relative_pct=pct)
            )
            if (
                k in ["actions", "accuracy", "tokens", "usd_1k"]
                and "early" not in name
                and "late" not in name
            ):
                print(
                    name,
                    k,
                    round(delta[0], 6),
                    round(lo, 6),
                    round(hi, 6),
                    "relative",
                    round(pct, 5) if pct is not None else "-",
                )

    for p in policies:
        for base in ("early", "late", "paired"):
            compare(p + "_spread_minus_" + base, ("spread", p), (base, p))
    for s in schedules + ["paired"]:
        compare("online_minus_offline_" + s, (s, "online"), (s, "offline"))
    write("paired.csv", diffs)
    # Static workload uses the same question order, with all operations applied before Q1.
    old = csvrows(root / "tables/reuse.csv")
    xover = []
    for d in ds:
        for s in ["static", "early", "late", "paired", "spread"]:

            def cost(p, s=s, d=d):
                if s == "static":
                    return [
                        float(r["usd_1k"])
                        for r in old
                        if r["dataset"] == d
                        and r["order"] == "0"
                        and r["arm"] == ("online_reuse" if p == "online" else p)
                    ]
                return [
                    r["usd_1k"]
                    for r in prefix
                    if r["dataset"] == d and r["schedule"] == s and r["policy"] == p
                ]

            f, o = cost("offline"), cost("online")
            assert len(f) == len(o) == (14 if d == "BIRD" else 4)
            where = [i for i, (a, b) in enumerate(zip(f, o), 1) if a <= b]
            xover.append(
                dict(
                    dataset=d,
                    schedule=s,
                    first=where[0] if where else None,
                    offline_cheaper_at=" ".join(map(str, where)),
                    max_A=len(o),
                    offline_final=f[-1],
                    online_final=o[-1],
                )
            )
            print(d, s, "offline at or below online:", where, round(f[-1], 4), round(o[-1], 4))
    write("crossovers.csv", xover)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        produce(*verify())
        for name in ("prefix.csv", "summary.csv", "paired.csv", "crossovers.csv"):
            for x, y in zip(csvrows(work / name), csvrows(source / name), strict=True):
                assert x.keys() == y.keys()
                for key in x:
                    if x[key] != y[key]:
                        assert math.isclose(
                            float(x[key]), float(y[key]), abs_tol=1e-8, rel_tol=1e-9
                        ), (name, key, x[key], y[key])
        print("Verified 1,404 question outcomes, 36 streams and both update frequencies.")
