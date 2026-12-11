"""CLI entry point to freeze all expanded JSS benchmark datasets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schemaguard.benchmarks import write_sealed_benchmarks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sealed expanded JSS benchmarks.")
    parser.add_argument(
        "--prior-root",
        type=Path,
        default=Path(r"./prior_archive"),
        help="Path to the pinned prior research directory containing raw SROIE/SGD/notice sources.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
        help="Destination directory for sealed JSONL benchmarks.",
    )
    args = parser.parse_args()
    manifest = write_sealed_benchmarks(args.prior_root, args.out_dir)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
