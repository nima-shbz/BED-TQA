# BED-TQA

**Budgeted Data Error Detection for Table Question Answering**

A detection action checks one column for one error type. Given a limited number of actions, which checks help recover the correct answer?

## Start here

Open [the results guide](results/README.md) to inspect the figures, tables and underlying records. In the downloaded package, open `START_HERE.html` for a clickable overview.

To check the reported results, run one command from the project root. It works offline with Python 3.9 or later and requires no installation, external data or model access.

```sh
python3 review.py
```

| Question | What to inspect | Evidence |
| --- | --- | --- |
| [RQ1 · Answer accuracy](results/README.md#rq1) | Compare policies and test the effects of repair timing, generated plans and repair quality. | [Figure 2](results/figures/mixed_and_single.pdf) · [Figure 5](results/figures/repair_by_type.pdf) |
| [RQ2 · Policy sensitivity](results/README.md#rq2) | Vary the budget, query context, database size and action order. | [Figure 3](results/figures/sensitivity.pdf) · [Table 4](results/rq2/table4.csv) |
| [RQ3 · Cost efficiency](results/README.md#rq3) | Compare costs as more questions share a database or its contents change. | [Figure 4](results/figures/reuse.pdf) · [Updates](results/rq3/dynamic/summary.csv) |

## Main comparison

The study uses 1,572 mixed-error question–seed instances with reference plans and oracle repair. Each policy can perform up to as many actions as there are database columns. The four datasets receive equal weight.

| Policy | Information used | Answer accuracy | Mean tokens per question |
| --- | --- | ---: | ---: |
| Offline | Database alone | 51.8% | 5,647 |
| Question-only | Question and schema links | 68.4% | 3,805 |
| Online | Question, schema links and plan, with repairs during execution | 67.2% | 3,242 |

[Reproduce the experiments](docs/REPRODUCIBILITY.md) · [Explore the implementation](docs/REPOSITORY_GUIDE.md) · [Inspect prompts](prompts/README.md) · [Check data access and limitations](docs/DATASETS.md)

Earlier experiments are grouped in [the archive](archive/README.md). The checks above use only the current study.
