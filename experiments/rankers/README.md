# Training and testing action rankers

Both scripts read the `rankers/` directory in [measurements.zip](../measurements.zip). Run them from the repository root after installing the analysis dependencies.

```bash
python experiments/rankers/fit.py
python experiments/rankers/replay.py --verify
```

This **fixed-output replay** uses recorded GPT-5-mini detections for 1,572 instances and 249 sources. It checks 723,410 reachable repair sets. With a budget of `C`, refitting yields 77.64% answer accuracy using detector identity and 79.64% using all features. For the interleaved GPT-5.4-mini results, use [the main workflow](../README.md).

To test another ordering, change the `custom` branch in [policies.py](policies.py) and run `python experiments/rankers/replay.py --policy custom --cap C`. Use an unmodified checkout for verification.

## Training data

The reference-plan replay has 22,518 candidate actions. The pair (case, action) joins each row of `features.csv` to one row of `labels.csv`. Case numbers identify the replay records. Action numbers are local to the case. Dataset names control the folds. The case, action, dataset and tie fields are excluded from both design matrices.

## Targets and evaluation

The binary label is 1 when the check flagged at least one corrupted cell. It can be 1 even if the answer was already correct or remains incorrect after repair. For every held-out dataset, train on actions from the other three datasets. Each of the three contributes the same total weight, and the mean action weight is 1. Both models minimize weighted binary cross-entropy summed over actions plus an L2 penalty with coefficient 2 under the half-squared-norm convention. The intercept is unpenalized.

Rank by predicted probability, using the shared tie order. At B = C take at most C eligible checks. The replay uses their recorded flags for oracle repair. It looks up the SQL answer score for the resulting set of repairs. The evaluation averages scores and costs within datasets, then averages the four datasets equally.

## Inputs

Type-only uses the intercept and seven detector indicators. Learned uses an intercept, indicators for the five SQL roles and seven detectors, their 35 interactions, the 31 numeric inputs below and each numeric input multiplied by each detector indicator. This gives 296 coefficients. Scores and labels are checked against the recorded replay only after the held-out predictions have been computed.

The numeric columns are already transformed. In the definitions below log1p(x) means the natural logarithm of 1 + x.

- The first six inputs describe whether the question linker selected the column, the link score (zero if absent), whether a SQL literal or question mention is available and whether either has an exact match in the column. We compare trimmed, case-folded strings.
- The next two give log1p of the number of distinct candidate columns and the number of eligible checks for this column divided by seven.
- The remaining 23 describe the dirty column. Values are stripped and nulls become empty strings. Counts of distinct, modal and singleton values use case-folding. Fractions use the row count. The median length is computed over nonempty strings with a minimum of one. The size features are log1p(rows)/4, log1p(median length)/2, log1p(maximum length divided by the median) and log1p(distinct values)/3.
- Missing markers include the empty string, n/a, na, null, nan, n.a., none, unknown, missing, -, --, ?, not available, unspecified and nil. Numeric values parse as finite floating-point numbers after comma removal. Alphabetic means at least one letter. Alphanumeric means at least one letter and one digit. Space means a literal space. Each mixed indicator marks a column with both matching and nonmatching values.
- The other indicators record uppercase strings of length 2–5, a .0 suffix or a multi-digit integer with a leading zero. A shape replaces runs of digits with 0 and runs of ASCII letters with A. Shape count uses log1p. Modal shape frequency is a fraction.

No raw column values, model requests or test answers are provided to the rankers. The numeric inputs permit refitting the two reference-plan policies without re-running schema linking or accessing the original tables.
