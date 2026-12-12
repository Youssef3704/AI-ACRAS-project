"""Logistic regression on the average level in a few frequency bands.

    python -m acras.training.logistic_regression_baseline data/datasets/detection-acras2-8-v3

One feature per band: the mean dB over the label window (the labelled second and
the 15 before it). No weather, no direction, no change over time. It uses the
network's split and `ring.parquet` filter, so its validation scores compare
directly with the network's. The test split is not scored.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from ...dataset_preparation.dataset import SERIES_COLUMNS, VALUES_PER_FRAME
from ..dataset import load_rows, read_manifest
from ..splits import read_split, rows_for

#: (series, low Hz, high Hz)
BANDS = (
    ("vlfSpectrogram", 0, 10), ("vlfSpectrogram", 10, 20), ("vlfSpectrogram", 20, 30), ("vlfSpectrogram", 30, 40),
    ("lfSpectrogram", 40, 100), ("lfSpectrogram", 100, 200), ("lfSpectrogram", 200, 300),
    ("lfSpectrogram", 300, 450), ("lfSpectrogram", 450, 600), ("lfSpectrogram", 600, 801),
)
BIN_HZ = {"vlfSpectrogram": (0.0, 0.2), "lfSpectrogram": (40.0, 0.95)}  # first bin, step


def band_columns(series: str, low: float, high: float) -> np.ndarray:
    columns = np.arange(VALUES_PER_FRAME)[SERIES_COLUMNS[series]]
    first, step = BIN_HZ[series]
    hz = first + step * np.arange(len(columns))
    return columns[(hz >= low) & (hz < high)]


def features(root: Path, rows: pd.DataFrame, window: int) -> np.ndarray:
    """`(rows, bands)` mean level over the `window` frames ending at each row, month by month."""
    frames = np.memmap(root / "frames.bin", dtype="int16", mode="r").reshape(-1, VALUES_PER_FRAME)
    columns = [band_columns(*band) for band in BANDS]
    out = np.zeros((len(rows), len(BANDS)), dtype="float64")
    position = rows["position"].to_numpy()
    for _, index in rows.groupby(rows["group_day"].str[:7]).indices.items():
        ends = position[index]
        start, stop = ends.min() - window + 1, ends.max() + 1
        chunk = np.asarray(frames[start:stop])
        levels = np.stack([chunk[:, c].mean(axis=1) for c in columns], axis=1)
        total = np.vstack([np.zeros(len(BANDS)), np.cumsum(levels, axis=0)])
        out[index] = (total[ends - start + 1] - total[ends - start + 1 - window]) / window
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the dataset directory")
    parser.add_argument("--window", type=int, default=16, help="seconds averaged, ending at the row")
    args = parser.parse_args()

    history = int(read_manifest(args.root)["spec"]["history_seconds"])
    if not 1 <= args.window <= history:
        parser.error(f"--window must be between 1 and {history}")
    rows = load_rows(args.root)
    ring_path = args.root / "ring.parquet"
    if ring_path.is_file():
        rows["ring"] = pd.read_parquet(ring_path)["ring"].to_numpy()
    split = read_split(args.root / "split.json")
    train, val = rows_for(rows, split, "train"), rows_for(rows, split, "val")
    if "ring" in rows.columns:
        train = train[~train["ring"]].reset_index(drop=True)
    print(f"train {len(train)}  val {len(val)}  window {args.window} s")

    x_train, x_val = features(args.root, train, args.window), features(args.root, val, args.window)
    mean, std = x_train.mean(axis=0), x_train.std(axis=0) + 1e-6
    x_train, x_val = (x_train - mean) / std, (x_val - mean) / std
    y_train, y_val = train["present"].to_numpy(dtype=int), val["present"].to_numpy(dtype=int)

    # "balanced" weights the classes as the network's `pos_weight` does.
    model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(x_train, y_train)
    for name, x, y in (("train", x_train, y_train), ("val", x_val, y_val)):
        score = model.predict_proba(x)[:, 1]
        predicted = score >= 0.5
        precision, recall, _ = precision_recall_curve(y, score)
        best_f1 = (2 * precision * recall / np.maximum(precision + recall, 1e-12)).max()
        print(f"{name:>5}  AUC {roc_auc_score(y, score):.3f}  AP {average_precision_score(y, score):.3f}  "
              f"best F1 {best_f1:.3f}  P {y[predicted].mean():.3f}  R {predicted[y == 1].mean():.3f}  "
              f"(share positive {y.mean():.3f})")

    print("\nweights (per standard deviation of the band level)")
    for (series, low, high), weight in zip(BANDS, model.coef_[0]):
        print(f"  {series[:3].rstrip('S'):>3} {low:>3}-{min(high, 800):<3} Hz  {weight:+.2f}")


if __name__ == "__main__":
    main()
