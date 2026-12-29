"""Seeded, disjoint allocation over explicit benchmark strata."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256

from .cells import CellRef
from .taxonomy import ErrorType


class ScopeStratum(StrEnum):
    TARGET = "answer_supporting"
    DISTRACTOR = "outside_answer_supporting"


@dataclass(frozen=True, order=True)
class QuotaKey:
    dataset: str
    scale: str
    scope: ScopeStratum
    error_type: ErrorType
    role: str

    def __post_init__(self) -> None:
        if not self.dataset or not self.scale or not self.role:
            raise ValueError("quota dataset, scale, and role must be non-empty")
        if self.scope is ScopeStratum.TARGET and self.role not in {
            "output",
            "value",
            "gating",
        }:
            raise ValueError("target quotas require an output, value, or gating role")
        if self.scope is ScopeStratum.DISTRACTOR and self.role != "out_of_scope":
            raise ValueError("distractor quotas require role='out_of_scope'")


@dataclass(frozen=True)
class AllocationCandidate:
    candidate_id: str
    entry_id: str
    cells: tuple[CellRef, ...]
    key: QuotaKey

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.entry_id:
            raise ValueError("allocation candidate identifiers must be non-empty")
        if not self.cells or len(set(self.cells)) != len(self.cells):
            raise ValueError("candidate cells must be a non-empty unique tuple")
        if self.key.error_type is ErrorType.MISFIELDED_VALUE:
            if len(self.cells) != 2:
                raise ValueError("misfielded candidates must contain exactly two affected cells")
            first, second = self.cells
            if first.table != second.table or first.row != second.row:
                raise ValueError("misfielded cells must share a table row")
        elif len(self.cells) != 1:
            raise ValueError("non-misfielded candidates must affect exactly one cell")

    @property
    def affected_cells(self) -> int:
        return len(self.cells)


@dataclass(frozen=True)
class AllocationResult:
    accepted: tuple[AllocationCandidate, ...]
    target_cells: Mapping[QuotaKey, int]
    realized_cells: Mapping[QuotaKey, int]
    underfill_cells: Mapping[QuotaKey, int]
    rejected_conflicts: int
    rejected_quota_full: int

    @property
    def occupied_cells(self) -> frozenset[tuple[str, CellRef]]:
        return frozenset(
            (candidate.entry_id, cell)
            for candidate in self.accepted
            for cell in candidate.cells
        )


@dataclass(frozen=True, order=True)
class GlobalQuotaKey:
    """A benchmark-level quota independent of dataset, scale, and role.

    The design requires equal error-type mass over the benchmark, while dataset,
    physical scale, and dependency role are balance dimensions only where the
    eligible support permits them. Keeping those concepts separate prevents an
    impossible Cartesian quota from silently weakening candidate eligibility.
    """

    scope: ScopeStratum
    error_type: ErrorType


@dataclass(frozen=True)
class BalancedAllocationResult:
    accepted: tuple[AllocationCandidate, ...]
    reserves: tuple[AllocationCandidate, ...]
    target_cells: Mapping[GlobalQuotaKey, int]
    realized_cells: Mapping[GlobalQuotaKey, int]
    underfill_cells: Mapping[GlobalQuotaKey, int]
    realized_by_dataset: Mapping[tuple[GlobalQuotaKey, str], int]
    realized_by_scale: Mapping[tuple[GlobalQuotaKey, str], int]
    realized_by_role: Mapping[tuple[GlobalQuotaKey, str], int]
    rejected_conflicts: int
    rejected_entry_caps: int
    rejected_dataset_caps: int

    @property
    def occupied_cells(self) -> frozenset[tuple[str, CellRef]]:
        return frozenset(
            (candidate.entry_id, cell)
            for candidate in self.accepted
            for cell in candidate.cells
        )


@dataclass(frozen=True)
class AllocationSearchResult:
    """Result of bounded deterministic tie-order search for one benchmark seed."""

    result: BalancedAllocationResult
    benchmark_seed: int
    selection_seed: int
    attempt: int
    attempts_executed: int

    @property
    def complete(self) -> bool:
        return not any(self.result.underfill_cells.values())


def _global_key(candidate: AllocationCandidate) -> GlobalQuotaKey:
    return GlobalQuotaKey(candidate.key.scope, candidate.key.error_type)


def _stable_tiebreak(seed: int, candidate_id: str) -> int:
    digest = sha256(f"{seed}:{candidate_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _restart_seed(benchmark_seed: int, attempt: int) -> int:
    if attempt == 0:
        return benchmark_seed
    digest = sha256(
        f"{benchmark_seed}:allocation_restart:{attempt}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "big")


def allocate_globally_balanced_with_restarts(
    candidates: Iterable[AllocationCandidate],
    quotas: Mapping[GlobalQuotaKey, int],
    *,
    seed: int,
    maximum_attempts: int,
    role_targets: Mapping[tuple[GlobalQuotaKey, str], int] | None = None,
    max_cells_per_dataset: Mapping[GlobalQuotaKey, int] | None = None,
    max_operations_per_entry: int | None = None,
    max_operations_per_entry_type: int | None = 1,
    max_distinct_entries_per_dataset: int | None = None,
    reserve_multiplier: int = 3,
    preselected: Iterable[AllocationCandidate] = (),
    prefer_new_entries: bool = False,
) -> AllocationSearchResult:
    """Run bounded deterministic tie-order restarts without relaxing constraints.

    Attempt zero is exactly the original benchmark-seed allocation. Later attempts
    derive internal selection seeds from the benchmark seed and attempt number. The
    first complete allocation is returned; if none completes, the result with the
    smallest total underfill is retained with deterministic attempt-order tie-breaking.
    """

    if maximum_attempts < 1:
        raise ValueError("maximum_attempts must be positive")
    pool = tuple(candidates)
    initial = tuple(preselected)
    best: AllocationSearchResult | None = None
    best_underfill: int | None = None
    for attempt in range(maximum_attempts):
        selection_seed = _restart_seed(seed, attempt)
        result = allocate_globally_balanced(
            pool,
            quotas,
            seed=selection_seed,
            role_targets=role_targets,
            max_cells_per_dataset=max_cells_per_dataset,
            max_operations_per_entry=max_operations_per_entry,
            max_operations_per_entry_type=max_operations_per_entry_type,
            max_distinct_entries_per_dataset=max_distinct_entries_per_dataset,
            reserve_multiplier=reserve_multiplier,
            preselected=initial,
            prefer_new_entries=prefer_new_entries,
        )
        search = AllocationSearchResult(
            result=result,
            benchmark_seed=seed,
            selection_seed=selection_seed,
            attempt=attempt,
            attempts_executed=attempt + 1,
        )
        underfill = sum(result.underfill_cells.values())
        if best is None or best_underfill is None or underfill < best_underfill:
            best = search
            best_underfill = underfill
        if underfill == 0:
            return search
    if best is None:  # pragma: no cover - guarded by maximum_attempts
        raise AssertionError("allocation search executed no attempts")
    return best


def allocate_globally_balanced(
    candidates: Iterable[AllocationCandidate],
    quotas: Mapping[GlobalQuotaKey, int],
    *,
    seed: int,
    role_targets: Mapping[tuple[GlobalQuotaKey, str], int] | None = None,
    max_cells_per_dataset: Mapping[GlobalQuotaKey, int] | None = None,
    max_operations_per_entry: int | None = None,
    max_operations_per_entry_type: int | None = 1,
    max_distinct_entries_per_dataset: int | None = None,
    reserve_multiplier: int = 3,
    preselected: Iterable[AllocationCandidate] = (),
    prefer_new_entries: bool = False,
) -> BalancedAllocationResult:
    """Fill global type quotas while balancing eligible dataset/scale/role support.

    Quotas and caps are measured in affected cells, so a misfielded swap costs two.
    Candidate choice is deterministic for a seed. Roles are soft targets; dataset
    caps and entry caps are hard. ``prefer_new_entries`` is an explicit benchmark-
    construction mode: it spreads high-level corruptions across question entries
    before adding another operation to an already represented entry. The historical
    default remains concentration-first for reproducible replay of earlier pilots.
    Reserve candidates are disjoint from the accepted set and provide deterministic
    replacements for later semantic-ledger failures.
    """

    normalized_quotas = dict(quotas)
    if any(not isinstance(value, int) or value < 0 for value in normalized_quotas.values()):
        raise ValueError("all global quotas must be non-negative integers")
    if reserve_multiplier < 0:
        raise ValueError("reserve_multiplier must be non-negative")
    for cap in (
        max_operations_per_entry,
        max_operations_per_entry_type,
        max_distinct_entries_per_dataset,
    ):
        if cap is not None and cap < 1:
            raise ValueError("entry caps must be positive or None")

    pool = list(candidates)
    if len({candidate.candidate_id for candidate in pool}) != len(pool):
        raise ValueError("candidate_id values must be unique")
    unknown = {_global_key(candidate) for candidate in pool} - normalized_quotas.keys()
    if unknown:
        raise ValueError(f"candidate strata have no declared global quota: {sorted(unknown)!r}")
    pool_by_id = {candidate.candidate_id: candidate for candidate in pool}
    initial = tuple(preselected)
    if len({candidate.candidate_id for candidate in initial}) != len(initial):
        raise ValueError("preselected candidate IDs must be unique")
    for candidate in initial:
        if pool_by_id.get(candidate.candidate_id) != candidate:
            raise ValueError(
                f"preselected candidate is absent or differs from pool: {candidate.candidate_id}"
            )

    role_targets = dict(role_targets or {})
    dataset_caps = dict(max_cells_per_dataset or {})
    grouped: dict[GlobalQuotaKey, list[AllocationCandidate]] = defaultdict(list)
    for candidate in pool:
        grouped[_global_key(candidate)].append(candidate)

    # Scarce quota groups are processed first. Equal scarcity is seed-randomized,
    # avoiding a permanent taxonomy priority while protecting hard-to-fill groups.
    ordered_keys = sorted(
        normalized_quotas,
        key=lambda key: (
            sum(item.affected_cells for item in grouped[key])
            / max(1, normalized_quotas[key]),
            _stable_tiebreak(seed, f"{key.scope}:{key.error_type}"),
        ),
    )
    occupied: set[tuple[str, CellRef]] = set()
    realized: Counter[GlobalQuotaKey] = Counter()
    by_dataset: Counter[tuple[GlobalQuotaKey, str]] = Counter()
    by_scale: Counter[tuple[GlobalQuotaKey, str]] = Counter()
    by_role: Counter[tuple[GlobalQuotaKey, str]] = Counter()
    entry_operations: Counter[str] = Counter()
    entry_type_operations: Counter[tuple[str, ErrorType]] = Counter()
    selected_entries_by_dataset: dict[str, set[str]] = defaultdict(set)
    accepted: list[AllocationCandidate] = []
    rejected_conflicts = 0
    rejected_entry_caps = 0
    rejected_dataset_caps = 0

    for candidate in initial:
        quota_key = _global_key(candidate)
        cost = candidate.affected_cells
        coordinates = {(candidate.entry_id, cell) for cell in candidate.cells}
        if realized[quota_key] + cost > normalized_quotas[quota_key]:
            raise ValueError(f"preselected candidates exceed quota {quota_key!r}")
        if coordinates & occupied:
            raise ValueError("preselected candidates contain a cell conflict")
        if (
            max_operations_per_entry is not None
            and entry_operations[candidate.entry_id] >= max_operations_per_entry
        ):
            raise ValueError("preselected candidates exceed the per-entry operation cap")
        entry_type_key = (candidate.entry_id, candidate.key.error_type)
        if (
            max_operations_per_entry_type is not None
            and entry_type_operations[entry_type_key] >= max_operations_per_entry_type
        ):
            raise ValueError("preselected candidates exceed the per-entry type cap")
        dataset_entries = selected_entries_by_dataset[candidate.key.dataset]
        if (
            max_distinct_entries_per_dataset is not None
            and candidate.entry_id not in dataset_entries
            and len(dataset_entries) >= max_distinct_entries_per_dataset
        ):
            raise ValueError("preselected candidates exceed the dataset entry cap")
        dataset_key = (quota_key, candidate.key.dataset)
        dataset_cap = dataset_caps.get(quota_key)
        if dataset_cap is not None and by_dataset[dataset_key] + cost > dataset_cap:
            raise ValueError("preselected candidates exceed a dataset/type/scope cap")
        accepted.append(candidate)
        occupied.update(coordinates)
        realized[quota_key] += cost
        by_dataset[dataset_key] += cost
        by_scale[(quota_key, candidate.key.scale)] += cost
        by_role[(quota_key, candidate.key.role)] += cost
        entry_operations[candidate.entry_id] += 1
        entry_type_operations[entry_type_key] += 1
        dataset_entries.add(candidate.entry_id)

    initial_ids = {candidate.candidate_id for candidate in initial}

    def score(candidate: AllocationCandidate, quota_key: GlobalQuotaKey) -> tuple[int, ...]:
        role_key = (quota_key, candidate.key.role)
        role_deficit = max(0, role_targets.get(role_key, 0) - by_role[role_key])
        entry_is_new = (
            candidate.entry_id
            not in selected_entries_by_dataset[candidate.key.dataset]
        )
        if prefer_new_entries:
            return (
                0 if entry_is_new else 1,
                -role_deficit,
                by_dataset[(quota_key, candidate.key.dataset)],
                by_scale[(quota_key, candidate.key.scale)],
                entry_operations[candidate.entry_id],
                _stable_tiebreak(seed, candidate.candidate_id),
            )
        return (
            -role_deficit,
            by_dataset[(quota_key, candidate.key.dataset)],
            by_scale[(quota_key, candidate.key.scale)],
            1 if entry_is_new else 0,
            entry_operations[candidate.entry_id],
            _stable_tiebreak(seed, candidate.candidate_id),
        )

    for quota_key in ordered_keys:
        remaining = [
            candidate
            for candidate in grouped[quota_key]
            if candidate.candidate_id not in initial_ids
        ]
        while realized[quota_key] < normalized_quotas[quota_key] and remaining:
            remaining.sort(key=lambda candidate: score(candidate, quota_key))
            selected_index = None
            for index, candidate in enumerate(remaining):
                cost = candidate.affected_cells
                if realized[quota_key] + cost > normalized_quotas[quota_key]:
                    continue
                coordinates = {(candidate.entry_id, cell) for cell in candidate.cells}
                if coordinates & occupied:
                    rejected_conflicts += 1
                    continue
                if (
                    max_operations_per_entry is not None
                    and entry_operations[candidate.entry_id] >= max_operations_per_entry
                ):
                    rejected_entry_caps += 1
                    continue
                entry_type_key = (candidate.entry_id, candidate.key.error_type)
                if (
                    max_operations_per_entry_type is not None
                    and entry_type_operations[entry_type_key]
                    >= max_operations_per_entry_type
                ):
                    rejected_entry_caps += 1
                    continue
                dataset_entries = selected_entries_by_dataset[candidate.key.dataset]
                if (
                    max_distinct_entries_per_dataset is not None
                    and candidate.entry_id not in dataset_entries
                    and len(dataset_entries) >= max_distinct_entries_per_dataset
                ):
                    rejected_entry_caps += 1
                    continue
                dataset_key = (quota_key, candidate.key.dataset)
                dataset_cap = dataset_caps.get(quota_key)
                if dataset_cap is not None and by_dataset[dataset_key] + cost > dataset_cap:
                    rejected_dataset_caps += 1
                    continue
                selected_index = index
                break
            if selected_index is None:
                break
            candidate = remaining.pop(selected_index)
            cost = candidate.affected_cells
            coordinates = {(candidate.entry_id, cell) for cell in candidate.cells}
            accepted.append(candidate)
            occupied.update(coordinates)
            realized[quota_key] += cost
            by_dataset[(quota_key, candidate.key.dataset)] += cost
            by_scale[(quota_key, candidate.key.scale)] += cost
            by_role[(quota_key, candidate.key.role)] += cost
            entry_operations[candidate.entry_id] += 1
            entry_type_operations[(candidate.entry_id, candidate.key.error_type)] += 1
            selected_entries_by_dataset[candidate.key.dataset].add(candidate.entry_id)

    reserve_limits = {
        key: normalized_quotas[key] * reserve_multiplier for key in normalized_quotas
    }
    reserve_cells: Counter[GlobalQuotaKey] = Counter()
    reserves: list[AllocationCandidate] = []
    accepted_ids = {candidate.candidate_id for candidate in accepted}
    for candidate in sorted(pool, key=lambda item: _stable_tiebreak(seed, item.candidate_id)):
        quota_key = _global_key(candidate)
        cost = candidate.affected_cells
        if candidate.candidate_id in accepted_ids:
            continue
        if reserve_cells[quota_key] + cost > reserve_limits[quota_key]:
            continue
        coordinates = {(candidate.entry_id, cell) for cell in candidate.cells}
        if coordinates & occupied:
            continue
        reserves.append(candidate)
        reserve_cells[quota_key] += cost

    realized_map = {key: realized[key] for key in normalized_quotas}
    return BalancedAllocationResult(
        accepted=tuple(accepted),
        reserves=tuple(reserves),
        target_cells=normalized_quotas,
        realized_cells=realized_map,
        underfill_cells={
            key: normalized_quotas[key] - realized[key] for key in normalized_quotas
        },
        realized_by_dataset=dict(by_dataset),
        realized_by_scale=dict(by_scale),
        realized_by_role=dict(by_role),
        rejected_conflicts=rejected_conflicts,
        rejected_entry_caps=rejected_entry_caps,
        rejected_dataset_caps=rejected_dataset_caps,
    )


def allocate_disjoint(
    candidates: Iterable[AllocationCandidate],
    quotas: Mapping[QuotaKey, int],
    *,
    seed: int,
) -> AllocationResult:
    """Allocate candidate operations without replacement under exact cell quotas.

    Candidate order is randomized by the benchmark seed. A multi-cell operation is
    accepted atomically only when every affected cell is free and the stratum has room
    for its full affected-cell cost.
    """

    normalized_quotas = dict(quotas)
    if any(not isinstance(value, int) or value < 0 for value in normalized_quotas.values()):
        raise ValueError("all allocation quotas must be non-negative integers")
    pool = list(candidates)
    if len({candidate.candidate_id for candidate in pool}) != len(pool):
        raise ValueError("candidate_id values must be unique")
    unknown = {candidate.key for candidate in pool} - normalized_quotas.keys()
    if unknown:
        raise ValueError(f"candidate strata have no declared quota: {sorted(unknown)!r}")

    rng = random.Random(seed)
    rng.shuffle(pool)
    occupied: set[tuple[str, CellRef]] = set()
    realized: Counter[QuotaKey] = Counter()
    accepted: list[AllocationCandidate] = []
    rejected_conflicts = 0
    rejected_quota_full = 0

    for candidate in pool:
        cost = candidate.affected_cells
        if realized[candidate.key] + cost > normalized_quotas[candidate.key]:
            rejected_quota_full += 1
            continue
        coordinates = {(candidate.entry_id, cell) for cell in candidate.cells}
        if coordinates & occupied:
            rejected_conflicts += 1
            continue
        accepted.append(candidate)
        occupied.update(coordinates)
        realized[candidate.key] += cost

    realized_map = {key: realized[key] for key in normalized_quotas}
    underfill = {
        key: normalized_quotas[key] - realized[key]
        for key in normalized_quotas
    }
    return AllocationResult(
        accepted=tuple(accepted),
        target_cells=normalized_quotas,
        realized_cells=realized_map,
        underfill_cells=underfill,
        rejected_conflicts=rejected_conflicts,
        rejected_quota_full=rejected_quota_full,
    )


def equal_target_quotas(
    *,
    datasets: Iterable[str],
    scales: Iterable[str],
    roles: Iterable[str],
    cells_per_stratum: int,
) -> dict[QuotaKey, int]:
    """Build equal per-type target quotas over declared dataset/scale/role strata."""
    if cells_per_stratum < 0:
        raise ValueError("cells_per_stratum must be non-negative")
    return {
        QuotaKey(dataset, scale, ScopeStratum.TARGET, error_type, role):
        cells_per_stratum
        for dataset in datasets
        for scale in scales
        for role in roles
        for error_type in ErrorType
    }
