"""Check a packaged dataset against the invariants training relies on.

Reads only rows.parquet, segments.parquet and manifest.json, so it costs a
second or two and needs no API key, no database and no GPU. Run it twice:
once when the build finishes, and again on the cluster after the transfer,
where it also proves the files arrived whole.

    python scripts/check_dataset.py data/datasets/detection-acras2-8-v1

Exits non-zero if anything is wrong, so it can gate a training job:

    python scripts/check_dataset.py "$STAGE" && srun python scripts/train.py ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from acras.dataset_preparation.verify import check_dataset, describe_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="the dataset directory")
    parser.add_argument("--history-seconds", type=int, default=None,
                        help="override the manifest's t, to test a shorter window")
    parser.add_argument("--quiet", action="store_true", help="only report problems")
    args = parser.parse_args(argv)

    if not (args.root / "manifest.json").is_file():
        print(f"{args.root}/manifest.json is missing. An unfinished build has no "
              f"manifest: it is written last, so its absence means the build did "
              f"not reach the end.", file=sys.stderr)
        return 2

    if not args.quiet:
        print(describe_dataset(args.root))
        print()

    problems = check_dataset(args.root, history_seconds=args.history_seconds)
    if problems:
        print(f"{len(problems)} problem(s):", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print("consistent: every row's whole history lies inside its own segment, "
          "segments tile frames.bin, and the index agrees with the clock.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
