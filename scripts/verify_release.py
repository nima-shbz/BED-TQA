#!/usr/bin/env python3
"""Offline structural and anonymization checks for the reviewer repository."""

from __future__ import annotations

import gzip
import hashlib
import re
from pathlib import Path

from freeze_checksums import release_files

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "README.md",
    "review.py",
    "START_HERE.html",
    "docs/REPRODUCIBILITY.md",
    "docs/RELEASE_SCOPE.md",
    "results/README.md",
    "docs/DATASETS.md",
    "docs/LICENSE_STATUS.md",
    "pyproject.toml",
    "configs/benchmark/default.json",
    "configs/datasets.json",
    "configs/paper/study_design.json",
    "configs/policies/default.json",
    "docs/BENCHMARK_CONSTRUCTION.md",
    "docs/POLICIES.md",
    "docs/REPOSITORY_GUIDE.md",
    "docs/ARTIFACT_FORMATS.md",
    "docs/MODELS_AND_PROMPTS.md",
    "examples/quickstart.py",
    "examples/build_toy_benchmark.py",
    "examples/compare_policies.py",
    "examples/mini_benchmark/clean_entries.jsonl",
    "configs/experiments/example_local.json",
    "examples/notebooks/01_benchmark_construction.ipynb",
    "examples/notebooks/02_policy_comparison.ipynb",
    "src/tqa_experiments/corruptions.py",
    "src/tqa_experiments/experiment_runner.py",
    "src/tqa_experiments/detector_bank.py",
    "src/tqa_experiments/policies.py",
    "results/shared/main_summary.csv",
    "results/rq2/figure3a_sources.csv",
    "results/rq2/table4.csv",
    "scripts/verify_figure3a.py",
    "results/rq3/dynamic/questions.csv",
    "results/records/mixed.csv.gz",
    "results/records/single_error.csv.gz",
    "results/shared/mixed_population.csv",
    "prompts/templates.tex",
    "scripts/action_selection/training/features.csv.gz",
    "scripts/action_selection/training/labels.csv.gz",
    "scripts/action_selection/refit.py",
    "scripts/action_selection/replay/run.py",
    "scripts/check_dynamic.py",
    "src/tqa_experiments/interleaved_online.py",
    "src/tqa_experiments/dynamic.py",
    "results/figures/mixed_and_single.pdf",
    "results/figures/sensitivity.pdf",
    "results/figures/reuse.pdf",
    "results/figures/repair_by_type.pdf",
    "scripts/verify_claims.py",
    "scripts/regenerate_main_assets.py",
    "SHA256SUMS",
)
TEXT_SUFFIXES = {
    ".cfg",
    ".html",
    ".tex",
    ".csv",
    ".sh",
    ".bib",
    ".gz",
    ".ini",
    ".ipynb",
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
FORBIDDEN_PATH_PARTS = {
    ".env",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    ".ds_store",
    "credentials",
    "private",
    "service-account",
    "vertexai-",
}
FORBIDDEN_TEXT = (
    "/" + "Users/",
    "/" + "home/",
    "/" + "var/folders/",
    "/" + "mnt/data/",
    "-----BEGIN " + "PRIVATE KEY-----",
    '"' + "private" + "_key" + '"',
    '"' + "client" + "_email" + '"',
)
SECRET_PATTERNS = (
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:gh[pousr]_[0-9A-Za-z]{20,}|github_pat_[0-9A-Za-z_]{15,})\b"),
    re.compile(r"\b(?:glpat-[a-zA-Z0-9_-]{15,}|hf_[a-zA-Z0-9]{24,}|xox[a-z]-[\w-]{14,})"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"),
    re.compile(r"(?i)\bbearer\s+[\w./+-]{14,}"),
    re.compile(r"(?i)https?://[^\s/@]{1,100}:[^\s/@]{1,100}@"),
    re.compile(
        r"(?i)(?:api[_.-]?key|access.token|password|client.secret|private.key)[\s\"']{0,4}[:=]\s*[\"'][\w+./=-]{8,}"
    ),
)


def main() -> None:
    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            raise FileNotFoundError(relative)

    checked = 0
    files = {p.relative_to(ROOT).as_posix(): p for p in release_files()}
    for path in files.values():
        relative = path.relative_to(ROOT)
        if ".git" in relative.parts:
            continue
        lowered = str(relative).lower()
        if (
            any(part in lowered for part in FORBIDDEN_PATH_PARTS)
            or path.suffix.lower() in {".key", ".p12", ".pfx", ".pem", ".token", ".log"}
            or path.name in {".netrc", "id_rsa", "id_ed25519"}
        ):
            raise AssertionError(f"forbidden release path: {relative}")
        if path.suffix.lower() in {".pdf", ".png"}:
            # Binary assets have a separate metadata check during packaging.
            continue
        if path.suffix and path.suffix.lower() not in TEXT_SUFFIXES:
            raise ValueError(f"Unexpected file type: {relative}")
        if path.suffix.lower() == ".gz":
            with gzip.open(path, "rt", encoding="utf8") as stream:
                text = stream.read()
        else:
            text = path.read_text(encoding="utf-8")
        for marker in FORBIDDEN_TEXT:
            if marker in text:
                raise AssertionError(f"forbidden identifying text in {relative}")
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                raise AssertionError(f"credential-like text in {relative}")
        checked += 1

    checksum_path = ROOT / "SHA256SUMS"
    seen = set()
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        if relative in seen or relative not in files:
            raise ValueError(f"Duplicate or missing file: {relative}")
        seen.add(relative)
        path = files[relative]

        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise AssertionError(f"checksum mismatch: {relative}")

    if set(files) != seen:
        raise ValueError(f"Files missing from checksum manifest: {sorted(set(files) - seen)}")
    print(f"Release verified. {checked} text files scanned and {len(seen)} checksums matched.")


if __name__ == "__main__":
    main()
