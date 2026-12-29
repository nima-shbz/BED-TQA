"""Verify the recorded study offline and display the principal comparisons."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
import verify_claims as claims
import verify_release as release


def main():
    print("BED-TQA  |  Offline verification\n")
    release.main()
    estimates, keys = claims.mixed()
    claims.single_error()
    claims.repair()
    claims.sensitivity()
    claims.action_order(estimates, keys)
    claims.appendix(keys)
    claims.reuse()
    dynamic = claims.dynamic()
    print("\nRQ1   Answer accuracy at B = C, reference plans and oracle repair")
    print(f"{'Policy':<19}{'Accuracy':>10}{'Mean tokens':>15}")
    for arm, label in (
        ("offline", "Offline"),
        ("question_only", "Question-only"),
        ("active", "Online"),
    ):
        r = estimates[arm]
        print(f"{label:<19}{float(r['accuracy']):>10.1%}{float(r['tokens']):>15,.0f}")
    print("1,572 question–seed instances. Each dataset receives equal weight.")
    print("\nRQ2   Online action selection at the same budget")
    print(f"{'Scope':<20}{'Ranking method':<28}{'Accuracy':>10}{'Mean tokens':>15}")
    for r in claims.check_table4(estimates):
        print(
            f"{r['selection_scope']:<20}{r['ranking_method']:<28}{float(r['accuracy_percent']):>9.1f}%{int(r['mean_tokens']):>15,}"
        )
    print("\nRQ3   First prefix at which Offline costs no more than Online")
    for r in claims.current("crossovers"):
        if (r["order"], r["arm"], r["unit"]) == ("all", "online", "usd_1k"):
            print(
                f"{r['dataset']:<15}{r['first']:>3} question" + ("s" if r["first"] != "1" else "")
            )
    print("\nUpdates between successive questions, USD per 1,000 queries")
    for policy, label in (("offline", "Incremental Offline"), ("online", "Online with reuse")):
        print(f"{label:<23} {dynamic[policy]:.2f}")
    print("\nAll checks passed. See results/README.md for tables, figures and assumptions.")


if __name__ == "__main__":
    main()
