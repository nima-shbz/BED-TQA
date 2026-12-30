"""Regression checks run without downloads, model calls or private benchmark files."""

import csv
import io
import zipfile
from collections import Counter
from copy import deepcopy

import pytest

from experiments import reconstruct_corruptions as cli
from tqa_experiments.conditions import FrozenBenchmark
from tqa_experiments.frozen_replay import case_id, replay
from tqa_experiments.reconstruction import digest
from tqa_experiments.semantic_replay import abbreviations, render
from tqa_experiments.taxonomy import ErrorType


def toy():
    columns = ["id", "name", "city", "date", "a", "b", "status", "organization", "note"]
    row = [1, "Jamie", "Seattle", "2020-03-04", "east", "west", "happy", "United States", "gold"]
    entry = {
        "id_": "demo",
        "Question": "Which city?",
        "SQL": "SELECT city FROM customers WHERE id = 1",
        "tables": {
            "table_names": ["customers"],
            "tables": [{"table_columns": columns, "table_content": [row]}],
        },
        "answer": [["Seattle"]],
        "_source": {"table_id": "demo-source"},
    }
    ops = [
        ["missing_value", 0, 0, 1, "out_of_scope"],
        ["typographical_corruption", 0, 0, 2, "output"],
        ["format_syntax_inconsistency", 0, 0, 3, "out_of_scope"],
        ["misfielded_value", 0, 0, 4, "gating", 5, "out_of_scope"],
        ["synonymous_representation", 0, 0, 6, "value", "test", 0],
        [
            "abbreviated_representation",
            0,
            0,
            7,
            "out_of_scope",
            "abbreviation",
            abbreviations(row[7]).index("US"),
        ],
        ["embedded_value", 0, 0, 8, "out_of_scope"],
    ]
    case = {
        "seed": 1701,
        "operations": ops,
        "sha256": "9f8ec742574ea6783f2de951150776344a3b31699bee83c99e280b40dc623491",
    }
    return entry, case, {"test": ["glad"]}


def test_replay_all_types_and_separate_swap_roles():
    entry, case, rules = toy()
    original = deepcopy(entry)
    changes = replay("WikiSQL", entry, case, rules)
    assert entry == original
    assert [row["corrupted_value"] for row in changes] == [
        "",
        "Seattpe",
        "04/03/2020",
        "west",
        "east",
        "glad",
        "US",
        "reported as gold",
    ]
    assert changes[3]["operation_id"] == changes[4]["operation_id"]
    assert changes[3]["scope"] != changes[4]["scope"]
    assert len({row["operation_id"] for row in changes}) == 7


def test_refuse_wrong_values_and_reused_cells():
    entry, case, rules = toy()
    with pytest.raises(ValueError, match="digest mismatch"):
        replay("WikiSQL", entry, case, {"test": ["different"]})
    case["operations"].append(case["operations"][0])
    with pytest.raises(ValueError, match="duplicate change"):
        replay("WikiSQL", entry, case, rules)
    case["operations"][0][2] = -1
    with pytest.raises(ValueError, match="Negative cell"):
        replay("WikiSQL", entry, case, rules)


def test_word_templates():
    rules = {
        "test": [
            "{0:title} {1:upper:1}{2:upper:1}",
            "{0:raw:1}.{1:raw:1}.",
            "{0:title:-4}",
            "{0:dotted}.",
        ]
    }
    assert render("example high school", "test", 0, rules) == "Example HS"
    assert render("NorthShore", "test", 1, rules) == "N.S."
    assert render("redhill", "test", 2, rules) == "Hill"
    assert render("abc", "test", 3, rules) == "A.B.C."


def test_rebuild_offline_roundtrip_and_protect_modified_files(tmp_path, monkeypatch):
    entry, case, rules = toy()
    control = {"seed": 2701, "operations": [], "sha256": digest([])}
    spec = {"scale": "small", "cases": [case, control], "clean_sha256": digest(entry)}
    monkeypatch.setattr(cli, "load_plan", lambda: ({"WikiSQL": {"demo": spec}}, rules))
    monkeypatch.setattr(cli, "inputs", lambda *args: {"demo": entry})

    def scores(_):
        return {
            case_id("mixed:WikiSQL:1701:demo"): (0, None),
            case_id("mixed:WikiSQL:2701:demo"): (1, None),
            **{
                case_id(f"single:WikiSQL:1701:{ty}:demo"): (
                    int(ty != "typographical_corruption"),
                    None,
                )
                for ty in ErrorType
            },
        }

    monkeypatch.setattr(cli, "recorded_scores", scores)
    dest = cli.run(tmp_path, "WikiSQL")
    assert cli.run(tmp_path, "WikiSQL") == dest
    bench = FrozenBenchmark(dest)
    assert len(bench.suite_ids("single_error")) == 14
    assert len(bench.load("mixed:WikiSQL:1701:demo").changes) == 8
    assert len(bench.load("single:WikiSQL:1701:misfielded_value:demo").changes) == 2
    assert bench.load("mixed:WikiSQL:2701:demo").clean_control
    monkeypatch.setattr(cli, "inputs", lambda *args: pytest.fail("Verification must work offline"))
    assert cli.run(tmp_path, "WikiSQL", verify_only=True) == dest
    log = dest / "mixed_change_log.jsonl"
    log.write_bytes(b"local changes")
    with pytest.raises(ValueError, match="differs"):
        cli.run(tmp_path, "WikiSQL", verify_only=True)
    monkeypatch.setattr(cli, "inputs", lambda *args: {"demo": entry})
    with pytest.raises(ValueError, match="differs"):
        cli.run(tmp_path, "WikiSQL")
    assert log.read_bytes() == b"local changes"
    entry["tables"]["tables"][0]["table_content"][0][2] = "Boston"
    with pytest.raises(ValueError, match="Clean input mismatch"):
        cli.run(tmp_path, "WikiSQL")


def test_pinned_manifest_covers_measurements():
    plans, rules = cli.load_plan()
    assert sum(map(len, plans.values())) == 585
    total = Counter()
    keys = {"mixed": set(), "single_error": set()}
    for dataset, plan in plans.items():
        for identifier, item in plan.items():
            for case in item["cases"]:
                seed = case["seed"]
                keys["mixed"].add(case_id(f"mixed:{dataset}:{seed}:{identifier}"))
                for ty, table, row, col, role, *params in case["operations"]:
                    assert min(table, row, col) >= 0
                    assert role in {"value", "gating", "output", "out_of_scope"}
                    total[ErrorType(ty)] += 2 if ty == "misfielded_value" else 1
                    keys["single_error"].add(case_id(f"single:{dataset}:{seed}:{ty}:{identifier}"))
                    if ty == "misfielded_value":
                        assert len(params) == 2 and isinstance(params[0], int) and params[0] != col
                    elif ty in ("synonymous_representation", "abbreviated_representation"):
                        family, i = params
                        assert isinstance(i, int) and i >= 0
                        assert family == "abbreviation" or i < len(rules[family])
                    else:
                        assert not params
    assert total.total() == 79475 and len(total) == 7
    assert len(keys["mixed"]) == 1572 and len(keys["single_error"]) == 6134
    with zipfile.ZipFile(cli.CONFIG.parent / "measurements.zip") as z:
        for suite, expected in keys.items():
            with z.open(f"records/{suite}.csv") as f:
                assert {
                    row["case"] for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
                } == expected


def test_manifest_checksum_precedes_parsing(tmp_path):
    (tmp_path / "corruptions.json.gz").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        cli.load_plan(tmp_path)


def test_missing_source_and_verification_do_not_download(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli.wiki, "urlopen", lambda *args, **kwargs: pytest.fail("Unexpected network call")
    )
    with pytest.raises(FileNotFoundError):
        cli.run(tmp_path, "WikiSQL")
    with pytest.raises(FileNotFoundError):
        cli.run(tmp_path, "WikiSQL", verify_only=True)
    assert not (tmp_path / "benchmarks/evaluation-wikisql").exists()


def test_reject_incorrect_no_repair_result():
    entry, case, rules = toy()
    changes = replay("WikiSQL", entry, case, rules)
    sid = "mixed:WikiSQL:1701:demo"
    with pytest.raises(ValueError, match="No-repair score mismatch"):
        cli.check_scores(entry, [("mixed", {"suite_id": sid}, changes)], {case_id(sid): (1, None)})


def test_check_squall_prerequisite_before_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.wiki.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli, "inputs", lambda *args: pytest.fail("Should stop before downloads"))
    with pytest.raises(RuntimeError, match="Node.js"):
        cli.run(tmp_path, download=True)
    assert not (tmp_path / "benchmarks").exists()
