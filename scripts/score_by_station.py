"""Validation scores of a run, one station at a time.

    python scripts/score_by_station.py data/datasets/detection-pooled-v1 \
        data/runs/acras-train-NUMBER

A run on a pooled dataset prints one score over every station. This splits the
saved validation scores (`val_scores.npz`) by the station each row came from,
and reports AUC, average precision, the best F1 and the AUC by closest
distance for each. Nothing is rescored: the model is not needed, only the
scores the run saved.

The rows are rebuilt from the dataset's `rows.parquet` and the run's own
`split.json`, and checked against the saved labels, so a run from a different
split or dataset is refused.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from acras.training.dataset import load_rows
from acras.training.splits import read_split, rows_for

DISTANCE_BANDS_M = ((0, 2000), (2000, 3000), (3000, 5000))


def load_validation(root: Path, run: Path):
    """The validation rows of a run, with the logits and labels it saved for them.

    The rows are rebuilt from the dataset and the run's own split, then checked
    against the saved labels.
    """
    scores = np.load(run / "val_scores.npz")
    logits, labels = scores["logits"], scores["labels"]
    rows = rows_for(load_rows(root), read_split(run / "split.json"), "val")
    if len(rows) != len(labels) or not np.array_equal(rows["present"].to_numpy(), labels):
        raise SystemExit(f"{run} was not scored on the validation rows of {root}: "
                         f"{len(labels)} scores against {len(rows)} rows, or the labels differ "
                         f"(was it trained with --max-range or --max-eval-rows?)")
    return rows, logits, labels


def score_by_station(root: Path, run: Path) -> dict[str, dict]:
    """AUC, AP, best F1 and AUC by distance, for each station in the validation split."""
    rows, logits, labels = load_validation(root, run)

    result = {}
    for name in sorted(rows["station"].unique()):
        mine = (rows["station"] == name).to_numpy()
        y, s = labels[mine], logits[mine]
        precision, recall, _ = precision_recall_curve(y, s)
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        entry = {"rows": int(mine.sum()), "positives": int(y.sum()),
                 "auc": float(roc_auc_score(y, s)),
                 "ap": float(average_precision_score(y, s)),
                 "best_f1": float(f1.max()), "by_distance": {}}
        ranges = rows["min_range_m"].to_numpy()[mine]
        for low, high in DISTANCE_BANDS_M:
            keep = (y == 0) | ((ranges > low) & (ranges <= high))
            n = int(y[keep].sum())
            if 0 < n < keep.sum():
                entry["by_distance"][(low, high)] = (n, float(roc_auc_score(y[keep], s[keep])))
        result[name] = entry
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the dataset directory (needs rows.parquet)")
    parser.add_argument("run", type=Path, help="a run directory (needs val_scores.npz and split.json)")
    args = parser.parse_args()

    for name, entry in score_by_station(args.root, args.run).items():
        print(f"{name}: {entry['rows']:,} val rows, {entry['positives']:,} positive")
        print(f"  AUC {entry['auc']:.3f}   AP {entry['ap']:.3f}   best F1 {entry['best_f1']:.3f}")
        for (low, high), (n, auc) in entry["by_distance"].items():
            print(f"  {low / 1000:g}-{high / 1000:g} km  {n:>6} positives  AUC {auc:.3f}")


if __name__ == "__main__":
    main()
