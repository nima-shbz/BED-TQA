"""Unified read-only iteration over pinned benchmark source releases."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .source_adapters import (
    iter_kaggledbqa_examples,
    iter_squall_entries,
    iter_wikisql_entries,
    kaggledbqa_entry,
)


def _normalized_entries(
    path: Path, dataset: str
) -> Iterator[dict[str, Any]]:
    for entry in json.loads(path.read_text()):
        result = dict(entry)
        result.setdefault("_source", {})["dataset"] = dataset
        yield result


def configured_source_entries(
    root: Path,
    dataset: str,
    maximum_rows: int,
    *,
    mmqa_partitions: Iterable[str] = ("mmqa_len_lt100", "mmqa_len_ge100"),
) -> Iterable[dict[str, Any] | Exception]:
    """Yield common-format entries or auditable adapter exclusions."""

    upstream = root / "sources/upstream"
    if dataset == "MMQA":
        known = {"mmqa_len_lt100", "mmqa_len_ge100"}
        requested = tuple(mmqa_partitions)
        unknown = set(requested) - known
        if unknown:
            raise ValueError(f"unknown MMQA partitions: {sorted(unknown)}")
        for partition in requested:
            yield from _normalized_entries(
                root / f"sources/normalized/{partition}.json", dataset
            )
    elif dataset == "Spider":
        yield from _normalized_entries(root / "sources/normalized/spider.json", dataset)
    elif dataset == "BIRD":
        yield from _normalized_entries(root / "sources/normalized/bird.json", dataset)
    elif dataset == "WikiSQL":
        yield from iter_wikisql_entries(upstream / "wikisql")
    elif dataset == "SQuALL":
        yield from iter_squall_entries(
            upstream / "squall",
            root / "sources/derived/squall_completed_sql_v1.json",
            max_total_rows=maximum_rows,
        )
    elif dataset == "KaggleDBQA":
        checkout = upstream / "kaggledbqa"
        for _stem, index, example in iter_kaggledbqa_examples(checkout, partition="test"):
            try:
                yield kaggledbqa_entry(
                    checkout,
                    example,
                    partition="test",
                    index=index,
                    max_total_rows=maximum_rows,
                )
            except Exception as error:  # noqa: BLE001 - exclusions are audited
                yield error
    else:
        raise ValueError(f"unknown dataset {dataset}")
