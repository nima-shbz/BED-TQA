"""Recompute BED-TQA results from saved measurements without model calls."""

import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

from analysis import metrics as claims

BASE = Path(__file__).resolve().parent
DIGEST = "6af70b399797b688cd409ca5c73fd23f7b64d2aaacd2a5b9b6d88c0cd24b81e3"


def summary():
    """Return rows for the small results table displayed on GitHub."""
    names = {
        "offline": "Offline",
        "question_only": "Question-only",
        "active": "Online",
        "gen_offline": "Offline",
        "gen_question_only": "Question-only",
        "gen": "Online",
    }
    rows = {
        (r["arm"], r["dataset"]): r for r in claims.current("main_summary") if r["budget"] == "C"
    }
    for arm, policy in names.items():
        for dataset in ("Macro", "BIRD", "MMQA", "SQuALL", "WikiSQL"):
            r = rows[arm, dataset]
            yield [
                "Generated" if arm.startswith("gen") else "Reference",
                policy,
                dataset,
                r["n"],
                format(float(r["accuracy"]) * 100, ".1f"),
                format(float(r["tokens"]), ".0f"),
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="draw four PDFs in outputs/figures")
    parser.add_argument(
        "--intervals", action="store_true", help="bootstrap budget and update estimates"
    )
    parser.add_argument(
        "--rankers", action="store_true", help="refit and verify the fixed-output study"
    )
    parser.add_argument("--all", action="store_true", help="run all optional analyses")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so all validation checks are active.")
    if hashlib.sha256((BASE / "measurements.zip").read_bytes()).hexdigest() != DIGEST:
        raise ValueError("The measurements archive differs from the released data.")
    with (BASE / "results.csv").open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        if list(rows) != list(summary()):
            raise ValueError("results.csv differs from the per-dataset summaries.")
    print("BED-TQA  |  Offline verification")
    estimates, keys = claims.mixed()
    claims.single_error()
    claims.repair()
    claims.sensitivity()
    claims.action_order(estimates, keys)
    claims.appendix(keys)
    claims.reuse()
    dynamic = claims.dynamic()
    print("\nAnswer accuracy at B = C, reference plans and oracle repair")
    print(f"{'Policy':<19}{'Accuracy':>10}{'Mean tokens':>15}")
    for arm, label in (
        ("offline", "Offline"),
        ("question_only", "Question-only"),
        ("active", "Online"),
    ):
        r = estimates[arm]
        print(f"{label:<19}{float(r['accuracy']):>10.1%}{float(r['tokens']):>15,.0f}")
    print("1,572 question–seed instances. Each dataset receives equal weight.")
    print("\nOnline action selection at the same budget")
    print(f"{'Scope':<20}{'Ranking method':<28}{'Accuracy':>10}{'Mean tokens':>15}")
    for r in claims.check_table4(estimates):
        print(
            f"{r['selection_scope']:<20}{r['ranking_method']:<28}{float(r['accuracy_percent']):>9.1f}%{int(r['mean_tokens']):>15,}"
        )
    print("\nFewest questions per source at which Offline costs no more than Online")
    for r in claims.current("crossovers"):
        if (r["order"], r["arm"], r["unit"]) == ("all", "online", "usd_1k"):
            print(
                f"{r['dataset']:<15}{r['first']:>3} question" + ("s" if r["first"] != "1" else "")
            )
    print("\nUpdates between successive questions, USD per 1,000 queries")
    for policy, label in (("offline", "Incremental Offline"), ("online", "Online with reuse")):
        print(f"{label:<23} {dynamic[policy]:.2f}")

    def run(script, *opts):
        sys.stdout.flush()
        subprocess.run([sys.executable, str(BASE / script), *opts], check=True)

    if args.all or args.intervals:
        run("analysis/budgets.py")
        run("analysis/updates.py")
    if args.all or args.figures:
        run("analysis/figures.py")
    if args.all or args.rankers:
        run("rankers/fit.py")
        run("rankers/replay.py", "--verify")
    print("\nAll requested checks passed.")


if __name__ == "__main__":
    main()
