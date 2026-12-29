"""Smoke tests for the public examples. No external services are used."""

import json
import sys
from pathlib import Path

import pytest

from tqa_experiments import experiment_runner
from tqa_experiments.benchmark import FrozenBenchmark
from tqa_experiments.execution import execute_reference

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("kind", ["mixed", "single_error"])
def test_example_suite_round_trip(kind):
    dataset = FrozenBenchmark(ROOT / "examples" / "mini_benchmark")
    cases = dataset.suite_ids(kind)
    assert cases
    for suite_id in cases:
        case = dataset.load(suite_id, validate=True)
        assert case.changes
        assert execute_reference(case.dirty_entry) != execute_reference(case.clean_entry)


def test_local_validation(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(
        sys, "argv", ["bed-tqa", "--config", "examples/config.json", "--validate-only"]
    )
    experiment_runner.main()
    counts = json.loads(capsys.readouterr().out)
    assert counts["validated_conditions"] == 1


def test_paid_inference_requires_opt_in(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", ["bed-tqa", "--config", "examples/config.json"])
    with pytest.raises(SystemExit, match="--allow-paid-api"):
        experiment_runner.main()


def test_quickstart_output(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT))
    from examples.quickstart import main

    main()
    output = capsys.readouterr().out.strip()
    assert output in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "After repair: Seattle" in output
