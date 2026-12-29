#!/usr/bin/env python3
"""Write deterministic SHA-256 checksums for every released artifact file."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "SHA256SUMS"
EXCLUDED_PARTS = {
    ".git",
    ".pytest_cache",
    ".ipynb_checkpoints",
    ".mypy_cache",
    ".ruff_cache",
    "__pycache__",
    ".venv",
    "outputs",
    "build",
    "dist",
}


def release_files():
    """Exclude generated local environments, dependency metadata and figure output."""
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_PARTS and not d.endswith(".egg-info")]
        for name in dirs + files:
            if (Path(base) / name).is_symlink():
                raise ValueError(f"Symlink in release: {name}")
        for name in files:
            if name in (".DS_Store", "Thumbs.db") or name.startswith("._"):
                continue
            path = Path(base) / name
            if path != OUTPUT:
                yield path


def main() -> None:
    lines = []
    for path in sorted(release_files()):
        relative = path.relative_to(ROOT)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {relative.as_posix()}")
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} checksums to {OUTPUT.name}")


if __name__ == "__main__":
    main()
