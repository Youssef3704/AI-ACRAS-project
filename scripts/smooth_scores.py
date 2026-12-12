"""Does averaging the model's scores over the last seconds find helicopters better?

    python scripts/smooth_scores.py data/datasets/detection-pooled-v1 data/runs/acras-train-NUMBER

The model scores every second on its own. A helicopter lasts minutes, so a real
one should give a run of high scores and a false alarm should be a lone spike.
Here each row's score is replaced by a summary of the scores of the last
`window` seconds, using only seconds up to the row's own (what a live system
would have), and the new score is judged the same way as the old one.

Only rows whose whole longest window is in the data are judged, for every
window, and `window = 1` (no smoothing) is scored on those same rows. Without that the
comparison would be unfair: positives come as every second of a pass, but
negatives come in blocks of about 20 s, so a long window is only possible for
the late rows of a negative block.

Fair about the threshold: the validation days are cut in two. The threshold (and
nothing else) is tuned on the earlier half; every number reported is measured on
the later half. The threshold-free numbers (AUC, AP) do not depend on it.
Test scores are not saved by `train.py`, so nothing here touches the test split.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from score_by_station import load_validation


def smooth_scores(logits: np.ndarray, stations: np.ndarray, seconds: np.ndarray, window: int,
                  how: str = "mean", cutoff: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Each row's score over the last `window` seconds, and which rows have a whole window.

    `seconds` is each row's moment in whole seconds. A row has a whole window when
    all `window` seconds ending at its own (same station) are rows of the data.
    The others get NaN and `False` in the mask.

    how="mean":     the average logit of the window.
    how="fraction": the share of the window's seconds with a logit above `cutoff`
                    (the voting rule: count the seconds that look like a helicopter).
    """
    if how not in ("mean", "fraction"):
        raise ValueError(f"how must be 'mean' or 'fraction', not {how!r}")
    if window < 1:
        raise ValueError("window must be at least 1 second")
    values = logits.astype(np.float64) if how == "mean" else (logits > cutoff).astype(np.float64)

    order = np.lexsort((seconds, stations))  # by station, then time
    s, t, v = stations[order], seconds[order], values[order]
    if (np.diff(t)[s[1:] == s[:-1]] <= 0).any():
        raise ValueError("two rows of one station share a second")
    total = np.concatenate([[0.0], np.cumsum(v)])  # total[k] is the sum of the first k values
    first = np.arange(len(v)) - (window - 1)  # where each window would begin
    ok = first >= 0
    start = np.where(ok, first, 0)
    # Same station and no gap: times strictly increase, so a span of exactly
    # window-1 seconds across window rows means every second in between is a row.
    ok &= (s[start] == s) & (t - t[start] == window - 1)
    out = np.full(len(v), np.nan)
    index = np.flatnonzero(ok)
    out[index] = (total[index + 1] - total[start[index]]) / window

    smoothed = np.full(len(v), np.nan)
    smoothed[order] = out
    return smoothed, ~np.isnan(smoothed)


def best_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """The score threshold with the best F1 on these rows."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def metrics_at(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    """AUC and AP (no threshold), then accuracy, precision, recall and F1 at the threshold."""
    predicted = scores >= threshold
    positive = labels == 1
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return {"auc": float(roc_auc_score(labels, scores)), "ap": float(average_precision_score(labels, scores)),
            "accuracy": float((predicted == positive).mean()), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if tp else 0.0}


def evaluate_window(logits, labels, stations, seconds, later_half, common, window: int, how: str, cutoff: float):
    """Tune the threshold on the earlier half, measure on the later half.

    `common` marks the rows judged for every window, so that all windows,
    and the unsmoothed score, are compared on the same rows.
    """
    smoothed, _ = smooth_scores(logits, stations, seconds, window, how, cutoff)
    tune, test = common & ~later_half, common & later_half
    threshold = best_f1_threshold(smoothed[tune], labels[tune])
    result = metrics_at(smoothed[test], labels[test], threshold)
    result.update(threshold=threshold, rows=int(test.sum()), tuned_on=int(tune.sum()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the dataset directory (needs rows.parquet)")
    parser.add_argument("run", type=Path, help="a run directory (needs val_scores.npz and split.json)")
    parser.add_argument("--windows", type=int, nargs="+", default=[1, 5, 10, 15], help="seconds; 1 is no smoothing")
    args = parser.parse_args()

    rows, logits, labels = load_validation(args.root, args.run)
    stations = rows["station"].to_numpy()
    seconds = ((rows["moment"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).astype("int64").to_numpy()
    days = np.array(sorted(rows["group_day"].unique()))
    later_days = set(days[len(days) // 2:])
    later_half = rows["group_day"].isin(later_days).to_numpy()
    _, common = smooth_scores(logits, stations, seconds, max(args.windows))
    print(f"{len(rows):,} validation rows, of which {int(common.sum()):,} have {max(args.windows)} seconds of history "
          f"and are judged; threshold tuned on days up to {days[len(days) // 2 - 1]}, "
          f"measured from {days[len(days) // 2]}\n")

    # What the voting rule calls "a second that looks like a helicopter".
    cutoff = best_f1_threshold(logits[~later_half], labels[~later_half])
    for how in ("mean", "fraction"):
        print(f"how = {how}" + (f"  (a second counts when its logit is above {cutoff:.2f})" if how == "fraction" else ""))
        print(f"{'window':>6} {'rows':>8} {'AUC':>6} {'AP':>6} {'acc':>6} {'prec':>6} {'rec':>6} {'F1':>6}  threshold")
        for window in args.windows:
            r = evaluate_window(logits, labels, stations, seconds, later_half, common, window, how, cutoff)
            print(f"{window:>6} {r['rows']:>8} {r['auc']:>6.3f} {r['ap']:>6.3f} {r['accuracy']:>6.3f} "
                  f"{r['precision']:>6.3f} {r['recall']:>6.3f} {r['f1']:>6.3f}  {r['threshold']:.3f}")
        print()


if __name__ == "__main__":
    main()
