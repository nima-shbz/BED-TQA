# Refit rankers and replay recorded checks

From the repository root, run the two commands below. Refitting requires NumPy. Replay uses standard Python.

```bash
python scripts/action_selection/refit.py
python scripts/action_selection/replay/run.py --verify
```

The [training matrix](training/README.md) has 22,518 candidate actions. The dataset column defines four held-out folds. For each fold the remaining three datasets provide training labels. The label is one if a check flags a genuinely corrupted cell. The model receives features computed before detection. It never receives the gold answer or the label as an input.

The reference-plan replay uses **recorded GPT-5-mini outputs** for 1,572 cases. The two files in `replay/` pair anonymous candidate descriptions with observed flags, costs and precomputed answer correctness for reachable repair sets. The verifier checks 723,410 repair sets across 249 sources. Refitting gives 77.64% for detector identity and 79.64% for all features on this fixed bank.

The manuscript evaluates interleaved execution with GPT-5.4-mini. Table 4 uses the held-out scores to select actions, then checks the current data after earlier repairs. Those outcomes are in [the current evidence](../../results/README.md). The appendix's fixed GPT-5.4-mini comparison has its own [summary](../../results/rq2/fixed_summary.csv). Neither comparison should be reconstructed with the older GPT-5-mini flags.

To try a different static ordering, edit the `custom` function branch in `replay/policies.py` and run `python scripts/action_selection/replay/run.py --policy custom --cap C`. The verifier expects the unmodified example.
