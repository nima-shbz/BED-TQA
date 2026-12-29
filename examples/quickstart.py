"""Run one local detection action and observe its effect on a SQL answer."""

from difflib import get_close_matches
from pathlib import Path

from tqa_experiments import OnlinePolicy
from tqa_experiments.benchmark import FrozenBenchmark
from tqa_experiments.cells import CellRef
from tqa_experiments.entries import cell_value, iter_tables, set_cell_value
from tqa_experiments.execution import execute_reference
from tqa_experiments.policy_types import DetectionFinding, ProbeRecord, ProbeStatus
from tqa_experiments.taxonomy import ErrorType

DATA = Path(__file__).resolve().parent / "mini_benchmark"
CITIES = ("Boston", "Chicago", "Denver", "Seattle")
TYPO = ErrorType.TYPOGRAPHICAL_CORRUPTION


class CityDetector:
    """A small local example of the detector bank interface."""

    def applicability(self, entry, table, column, detector):
        return column == "city" and detector == TYPO, "city spelling"

    def run_probe(self, entry, candidate):
        key = candidate.key
        table = dict(iter_tables(entry))[key.table]
        findings = []
        for row in range(len(table["table_content"])):
            cell = CellRef(key.table, key.column, row)
            value = cell_value(entry, cell)
            if value not in CITIES and get_close_matches(value, CITIES, cutoff=0.8):
                findings.append(DetectionFinding(cell, TYPO, 1.0, TYPO))
        return ProbeRecord(candidate, ProbeStatus.EXECUTED, findings=tuple(findings))


def fix_spelling(state, cells):
    """Use the nearest known spelling only for flagged cells."""
    for cell in cells:
        value = cell_value(state, cell)
        replacement = get_close_matches(value, CITIES, n=1, cutoff=0.8)[0]
        set_cell_value(state, cell, replacement)


def main():
    benchmark = FrozenBenchmark(DATA)
    case = benchmark.load(benchmark.suite_ids("mixed")[0])
    entry = case.dirty_entry
    print(entry["Question"])
    print("Before repair:", execute_reference(entry)[0][0])
    result = OnlinePolicy(CityDetector()).run(
        entry,
        physical_source=case.physical_source,
        question=entry["Question"],
        repair=fix_spelling,
        budget=1,
    )
    for record in result.records:
        for finding in record.findings:
            cell = finding.cell
            print(f"Flagged {cell.table}.{cell.column} at row index {cell.row}")
    answer = execute_reference(result.state)
    print("After repair:", answer[0][0])
    assert answer == execute_reference(case.clean_entry)


if __name__ == "__main__":
    main()
