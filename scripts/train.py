"""Train the helicopter detector on a prepared dataset.

    python scripts/prepare_training.py data/datasets/detection-acras2-8-v1
    python scripts/train.py data/datasets/detection-acras2-8-v1

Needs `split.json` and `normalization.npz` beside the dataset, both written by
`prepare_training.py`. The best checkpoint by validation average precision is
saved, and the test split is scored once, from that checkpoint, at the end.
The pipeline itself lives in `acras.training.train`.

Before a real run, check the wiring by overfitting a handful of rows -- the loss
should go to ~0, and if it does not, something is broken that more data will not fix:

    python scripts/train.py "$ROOT" --max-train-rows 256 --epochs 30 --no-early-stop
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from acras.dataset_preparation.dataset import SERIES_COLUMNS
from acras.training.train import TrainConfig, fit


def main(argv: list[str] | None = None) -> int:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the dataset directory")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--clip", type=float, default=defaults.clip, help="gradient-norm clip; 0 disables")
    parser.add_argument("--patience", type=int, default=defaults.patience,
                        help="epochs without val AP improvement before stopping")
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--workers", type=int, default=defaults.workers)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--max-train-rows", type=int, default=None,
                        help="train on the first N rows only, for the overfit sanity check")
    parser.add_argument("--max-eval-rows", type=int, default=None,
                        help="score a random subset of this many val and test rows, for CPU smoke runs")
    parser.add_argument("--max-range", type=float, default=None, metavar="METRES",
                        help="leave out positives whose closest approach is farther than this")
    parser.add_argument("--train-days-fraction", type=float, default=defaults.train_days_fraction,
                        help="train on this share of the training days, drawn at random (0 to 1)")
    parser.add_argument("--train-stride", type=int, default=defaults.train_stride, metavar="SECONDS",
                        help="keep only training rows at least this many seconds apart in time; 60 "
                             "with a 60 s history means no two rows share audio. Val and test are unchanged")
    parser.add_argument("--series", nargs="+", choices=("all", *SERIES_COLUMNS), default=list(defaults.series),
                        metavar="NAME", help="inputs the model reads: 'all' six, or names. Default: all "
                                             "but vlfAzimuth and vlfElevation, which are zero at ACRAS2-8")
    parser.add_argument("--history", type=int, default=None, metavar="SECONDS",
                        help="use only the last SECONDS of input, at least 16. Default: what the dataset was built with")
    parser.add_argument("--pooled-bins", type=int, default=defaults.pooled_bins, metavar="N",
                        help="regions each series' frequency axis is averaged into after the convolutions")
    parser.add_argument("--train-negatives-fraction", type=float, default=defaults.train_negatives_fraction,
                        help="train on this share of the training negatives, all positives kept (0 to 1)")
    parser.add_argument("--windy-negative-weight", type=int, default=defaults.windy_negative_weight, metavar="N",
                        help="count training negatives in the windiest third N times")
    parser.add_argument("--out", type=Path, default=defaults.out, help="where to write the checkpoint")
    args = parser.parse_args(argv)

    if not (args.root / "split.json").is_file() or not (args.root / "normalization.npz").is_file():
        print(f"{args.root} needs split.json and normalization.npz; "
              f"run scripts/prepare_training.py first", file=sys.stderr)
        return 2

    fit(args.root, TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        clip=args.clip,
        patience=args.patience,
        early_stop=not args.no_early_stop,
        workers=args.workers,
        seed=args.seed,
        max_train_rows=args.max_train_rows,
        max_eval_rows=args.max_eval_rows,
        max_range_m=args.max_range,
        train_days_fraction=args.train_days_fraction,
        train_stride=args.train_stride,
        series=tuple(SERIES_COLUMNS) if "all" in args.series else tuple(args.series),
        history_seconds=args.history,
        pooled_bins=args.pooled_bins,
        train_negatives_fraction=args.train_negatives_fraction,
        windy_negative_weight=args.windy_negative_weight,
        out=args.out,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
