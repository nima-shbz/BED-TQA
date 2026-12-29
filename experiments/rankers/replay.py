"""Run fixed orders against the reference-plan action bank. Python 3.10+."""

import argparse
import csv
import json
import math
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

from policies import rank

HERE = zipfile.Path(Path(__file__).resolve().parents[1] / "measurements.zip") / "rankers"
LIMITS = {"C/4": 0.25, "C/2": 0.5, "C": 1.0, "2C": 2.0}


def records():
    with (
        (HERE / "candidates.jsonl").open("r", encoding="utf-8") as left,
        (HERE / "outcomes.jsonl").open("r", encoding="utf-8") as right,
    ):
        for x, y in zip(left, right, strict=True):
            c, o = json.loads(x), json.loads(y)
            if c["case"] != o["case"] or len(c["actions"]) != len(o["actions"]):
                raise ValueError("Mismatched candidate and outcome rows")
            yield c, o


def evaluate(order, evidence, budget):
    """Score the affordable prefix. The mask indexes anonymous flags within this case."""
    events = evidence["actions"]
    if sorted(order) != list(range(len(events))) or any(type(x) is not int for x in order):
        raise ValueError("Return each eligible integer action ID exactly once")
    if type(budget) is not int or budget < 0:
        raise ValueError("Expected a nonnegative integer cap")
    tokens = evidence["setup_tokens"]
    restored = 0
    for action in order[:budget]:
        event = events[action]
        tokens += event["tokens"]
        for cell in event["flags"]:
            restored |= 1 << cell
    restored &= evidence["corrupted_flag_mask"]
    return evidence["correct"][str(restored)], tokens


def orders(case, policy):
    if policy != "random":
        yield rank([a.copy() for a in case["actions"]], policy)
        return
    # Reproduce the original random baseline and its initial column shuffle.
    key = "mixed:{dataset}:{seed}:{question_id}".format(**case)
    for draw in range(100):
        rng = random.Random(f"{draw}|{key}")
        rng.shuffle(list({a["column"] for a in case["actions"]}))
        order = list(range(len(case["actions"])))
        rng.shuffle(order)
        yield order


def run(policies, caps, verify=False):
    results = defaultdict(lambda: defaultdict(list))
    sources, states, n, num_actions = set(), 0, 0, 0
    if verify:
        with (HERE / "policy_results.csv").open() as f:
            expected = {
                (r["dataset"], r["question_id"], int(r["seed"])): r
                for r in csv.DictReader(f)
                if r["plan"] == "reference"
            }
    for case, evidence in records():
        ds = case["dataset"]
        n += 1
        sources.add((ds, case["source"]))
        num_actions += len(case["actions"])
        states += len(evidence["correct"])
        if verify:
            b = expected.pop((ds, case["question_id"], case["seed"]))
            assert case["C"] == int(b["budget"]) and case["source"] == int(b["source_index"])
            assert len(case["actions"]) == int(b["pool"])
            assert int(b["no_repair"]) == evidence["correct"]["0"]
            assert max(evidence["correct"].values()) == int(b["oracle_selection"])
            # Every union of effects has a stored outcome, including no action.
            masks = {0}
            for a in evidence["actions"]:
                m = sum(1 << cell for cell in a["flags"]) & evidence["corrupted_flag_mask"]
                masks |= {x | m for x in masks}
            assert masks == set(map(int, evidence["correct"]))
        for policy in policies:
            seqs = list(orders(case, policy))
            for cap in caps:
                limit = math.ceil(case["C"] * LIMITS[cap])
                scores, costs = zip(*(evaluate(order, evidence, limit) for order in seqs))
                score, tokens = mean(scores), mean(costs)
                if verify and cap == "C" and policy != "custom":
                    assert math.isclose(score, float(b[policy]), abs_tol=1e-9)
                    assert math.isclose(tokens, float(b[policy + "_tokens"]), abs_tol=1e-9)
                results[policy, cap][ds].append((score, tokens))
    print(
        f"{n:,} instances, {len(sources)} sources, {num_actions:,} candidate actions, {states:,} repair sets"
    )
    if verify:
        assert not expected and (n, len(sources), num_actions, states) == (1572, 249, 22518, 723410)
        with (HERE / "figure_2.csv").open() as f:
            curves = {r["cap"]: r for r in csv.DictReader(f) if r["panel"] == "actions"}
    print("Policy          Cap      Accuracy    Mean tokens")
    for (policy, cap), datasets in results.items():
        score, tokens = [
            mean(mean(r[i] for r in rows) for rows in datasets.values()) for i in (0, 1)
        ]
        print(f"{policy:14} {cap:>4} {100 * score:11.2f}% {tokens:14,.1f}")
        if verify and policy != "custom":
            column = policy.capitalize().replace("_", "-")
            assert abs(100 * score - float(curves[cap][column])) < 1e-7
        if verify and policy == "custom" and cap == "C":
            assert round(100 * score, 2) == 73.53
    if verify:
        print("Verified all action sets, default outcomes and token totals, and all action curves.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choices = ["online", "type_only", "learned", "custom", "random"]
    parser.add_argument("--policy", choices=choices)
    parser.add_argument("--cap", choices=LIMITS, default="C")
    parser.add_argument(
        "--verify", action="store_true", help="Use the original unedited policies for verification."
    )
    args = parser.parse_args()
    if args.verify:
        run(choices, list(LIMITS), verify=True)
    else:
        run([args.policy] if args.policy else choices[:-1], [args.cap])
