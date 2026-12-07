"""Write the two decisions training reads back: split.json and normalization.npz.

Both are decisions, not runtime behaviour, so they are made once here and read
by every job afterwards -- the laptop and the cluster, today and in the write-up.
A seed is not enough: a library version bump reshuffles a seeded permutation and
silently moves the test set.

    python scripts/prepare_training.py data/datasets/detection-acras2-8-v1

Needs no API key, no database and no GPU, but it does read frames.bin, so run it
where the audio is. Order matters: the split is written first and the statistics
are computed from the part it names, never from a split this script invents on
the side.

    python scripts/prepare_training.py "$STAGE" --shuffle-days   # the comparison

`--shuffle-days` breaks the chronological block structure on purpose. The gap
between its score and the chronological one is the size of the day-to-day
leakage, which is a finding to report rather than a knob to tune.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from acras.training.dataset import load_rows
from acras.training.normalization import (
    APPLIED_SET,
    NORMALIZATION_FILE,
    NORMALIZED_WEATHER_COLUMNS,
    normalize,
)
from acras.training.splits import (
    SPLITS,
    check_split,
    describe_split,
    make_day_split,
    rows_for,
    write_split,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="the dataset directory")
    parser.add_argument("--train", type=float, default=0.70, help="share of days to train on")
    parser.add_argument("--val", type=float, default=0.15, help="share of days to validate on")
    parser.add_argument("--embargo-days", type=int, default=1,
                        help="days dropped from train either side of val and test. "
                             "1 closes the midnight-crossing history hole; 0 leaves it")
    parser.add_argument("--shuffle-days", action="store_true",
                        help="interleave days instead of splitting chronologically")
    parser.add_argument("--seed", type=int, default=0, help="only used with --shuffle-days")
    parser.add_argument("--skip-normalization", action="store_true",
                        help="write split.json only, and do not read frames.bin")
    args = parser.parse_args(argv)

    if not (args.root / "manifest.json").is_file():
        print(f"{args.root}/manifest.json is missing. The manifest is written last, "
              f"so its absence means the build did not finish.", file=sys.stderr)
        return 2

    rows = load_rows(args.root)
    print(f"{len(rows):,} rows over {rows['group_day'].nunique()} days")

    split = make_day_split(
        rows,
        train=args.train,
        val=args.val,
        embargo_days=args.embargo_days,
        shuffle=args.shuffle_days,
        seed=args.seed,
    )
    # Refuse an empty or all-negative part here rather than on the cluster: that
    # is the failure that runs a whole job and leaves a model nobody can rank.
    check_split(rows, split)
    print(describe_split(rows, split))

    dropped = rows["group_day"].nunique() - sum(len(split[which]) for which in SPLITS)
    if dropped:
        print(f"\n{dropped} day(s) embargoed out of train, so not in any part")

    write_split(
        args.root / "split.json",
        split,
        train=args.train,
        val=args.val,
        embargo_days=args.embargo_days,
        shuffle=args.shuffle_days,
        seed=args.seed if args.shuffle_days else None,
        rows=int(len(rows)),
    )
    print(f"\nwrote {args.root / 'split.json'}")

    if args.skip_normalization:
        print("skipped normalization.npz")
        return 0

    parts = [rows_for(rows, split, which) for which in SPLITS]
    arrays = normalize(*parts, args.root)
    print(f"wrote {args.root / NORMALIZATION_FILE}: {len(arrays)} arrays, "
          f"six series of per-bin mean/std plus "
          f"{len(NORMALIZED_WEATHER_COLUMNS)} weather columns, per part")
    print(f"a model applies the '{APPLIED_SET}' statistics to every part; the "
          f"others are stored to measure drift between the day blocks")

    dead = [name for name in ("vlfAzimuth", "vlfElevation")
            if not arrays[f"{APPLIED_SET}.{name}.std"].any()]
    if dead:
        print(f"zero variance throughout {', '.join(dead)} -- the std is stored as 0, "
              f"so whatever divides must check it first")
    return 0


if __name__ == "__main__":
    sys.exit(main())
