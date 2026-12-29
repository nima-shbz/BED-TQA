#!/usr/bin/env python3
"""Load every condition and run the benchmark's structural validation gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqa_experiments.benchmark import FrozenBenchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark_root", type=Path)
    arguments = parser.parse_args()

    benchmark = FrozenBenchmark(arguments.benchmark_root)
    validated = {"mixed": 0, "single_error": 0}
    for suite_kind in validated:
        for suite_id in benchmark.suite_ids(suite_kind):
            benchmark.load(suite_id, validate=True)
            validated[suite_kind] += 1
    print(json.dumps({**benchmark.counts(), "validated": validated}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
