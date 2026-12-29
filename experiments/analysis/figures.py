#!/usr/bin/env python3
"""Redraw the four empirical figures without altering any source or release PDF."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("mixed_and_single", "sensitivity", "reuse", "repair_by_type")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "outputs/figures")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Require byte-identical PDFs (same plotting environment only)",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "plots"
        shutil.copytree(ROOT / "analysis/plots", src)
        with zipfile.ZipFile(ROOT / "measurements.zip") as data:
            for item in ("chart.csv", "repair_by_type.csv", "row_count_summary.csv"):
                (src / item).write_bytes(data.read("tables/" + item))
        for script in ("draw.py", "repair_by_type.py"):
            subprocess.run(
                [sys.executable, script],
                cwd=src,
                env=dict(os.environ, MPLBACKEND="Agg"),
                check=True,
            )
        for name in NAMES:
            pdf = Path(folder) / "figures" / (name + "_clean.pdf")
            data = pdf.read_bytes()
            if not data.startswith(b"%PDF"):
                raise ValueError(name)
            released = ROOT / "figures" / (name + ".pdf")
            if args.check:
                if released.read_bytes() != data:
                    raise ValueError(f"{name} differs. Check plotting versions and fonts.")
            else:
                args.output.mkdir(exist_ok=True, parents=True)
                dest = args.output / (name + ".pdf")
                if dest.resolve() == released.resolve():
                    raise ValueError("Choose a location outside the archived figures")
                dest.write_bytes(data)
            print(name, "identical" if args.check else "generated")


if __name__ == "__main__":
    main()
