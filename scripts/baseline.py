"""Simple models to compare the neural network against.

    python scripts/prepare_training.py data/datasets/detection-acras2-8-v1   # only if split.json is missing
    python scripts/baseline.py data/datasets/detection-acras2-8-v1
    python scripts/baseline.py data/datasets/detection-acras2-8-v1 --no-weather

Trains three models on the train days and scores them on the validation days,
with the same split and the same metrics as `train.py`:

    loudness   one number: the average level of the 40-800 Hz spectrogram
    logistic   logistic regression on all the features below
    boosting   gradient-boosted trees on the same features

Features of one row: the level in a few frequency bands, in the two bands where
a helicopter should stand out (300-700 Hz, and the 10-25 Hz of the main rotor),
how much the spectrum has sharp peaks (a rotor makes evenly spaced tones), and
how strongly the sound comes from one direction, all averaged over the seconds
the label covers; the same numbers minus their average over the earlier seconds
of the history (is it getting louder?); and the weather, unless --no-weather.

Why --no-weather: each day has its own weather, so a flexible model can learn
"on the day with this temperature there was a helicopter", which says nothing
about a new day.

No GPU needed. The test days are scored only with `--test`: use it once, at the end.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from acras.dataset_preparation.dataset import NORMALIZED_WEATHER_COLUMNS, SERIES_COLUMNS
from acras.training.dataset import AcrasWindows, load_rows, open_frames, read_manifest
from acras.training.splits import read_split, rows_for
from acras.training.train import evaluate

LF_BANDS = 10  # about 76 Hz each, over 40-800 Hz
VLF_BANDS = 4  # 10 Hz each, over 0-40 Hz
RANGE_BANDS_M = (0, 2000, 3000, 4000, 5000)

# Bin k of lfSpectrogram is 40 + 0.95 k Hz; bin k of vlfSpectrogram is 0.2 k Hz.
LF_300_700_HZ = slice(274, 696)  # where helicopter and background differ most
VLF_10_25_HZ = slice(50, 126)  # blade-passage frequency of a main rotor

FRAME_FEATURES = (
    "loudness",
    *(f"lf_band_{i}" for i in range(LF_BANDS)),
    *(f"vlf_band_{i}" for i in range(VLF_BANDS)),
    "lf_300_700hz",
    "vlf_10_25hz",
    "lf_peakiness",
    "vlf_peakiness",
    "azimuth_peak",
    "elevation_peak",
)
SOUND_FEATURES = (
    *(f"{name}_now" for name in FRAME_FEATURES),
    *(f"{name}_rise" for name in FRAME_FEATURES),
)
FEATURES = (*SOUND_FEATURES, *NORMALIZED_WEATHER_COLUMNS)


def describe_frames(frames: np.ndarray) -> np.ndarray:
    """(n, 1451) raw frames -> (n, len(FRAME_FEATURES)), one line per second."""
    part = {name: frames[:, columns].astype("float32") for name, columns in SERIES_COLUMNS.items()}
    columns = [part["lfSpectrogram"].mean(axis=1)]
    for series, bands in (("lfSpectrogram", LF_BANDS), ("vlfSpectrogram", VLF_BANDS)):
        columns += [band.mean(axis=1) for band in np.array_split(part[series], bands, axis=1)]
    columns.append(part["lfSpectrogram"][:, LF_300_700_HZ].mean(axis=1))
    columns.append(part["vlfSpectrogram"][:, VLF_10_25_HZ].mean(axis=1))
    for series in ("lfSpectrogram", "vlfSpectrogram"):
        # The strongest bin above the typical one: high when there are clear tones.
        columns.append(part[series].max(axis=1) - np.median(part[series], axis=1))
    for series in ("lfAzimuth", "lfElevation"):
        # High when the sound comes from one direction, near 0 when from everywhere.
        columns.append(part[series].max(axis=1) - part[series].mean(axis=1))
    return np.stack(columns, axis=1)


def running_totals(root: Path, chunk: int = 20_000) -> np.ndarray:
    """totals[k] = sum of the frame features over frames 0..k-1.

    The average over any window is then one subtraction, instead of reading the
    same audio again for every row: neighbouring rows share most of their window.
    """
    frames = open_frames(root)
    totals = np.zeros((len(frames) + 1, len(FRAME_FEATURES)))
    for start in range(0, len(frames), chunk):
        stop = min(start + chunk, len(frames))
        totals[start + 1 : stop + 1] = describe_frames(np.asarray(frames[start:stop]))
        print(f"\rreading the audio: {stop / len(frames):4.0%}", end="", flush=True)
    print()
    return np.cumsum(totals, axis=0)


def make_features(data: AcrasWindows, totals: np.ndarray, offset: int, window: int) -> np.ndarray:
    """One line per row, in the order of FEATURES. Missing weather stays NaN."""
    end = data.position + 1 - offset  # one past the last second the label covers
    middle = end - (window + 1)  # the label covers window + 1 seconds, as in model.py
    start = data.position + 1 - data.t
    now = (totals[end] - totals[middle]) / (window + 1)
    before = (totals[middle] - totals[start]) / (middle - start)[:, None]
    return np.hstack([now, now - before, data.weather]).astype("float32")


def make_models(seed: int, n_features: int) -> dict:
    # "balanced" gives positives and negatives the same total weight, as
    # pos_weight does for the neural network.
    def logistic():
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        )

    boosting = HistGradientBoostingClassifier(
        class_weight="balanced",
        learning_rate=0.05,
        max_iter=200,
        min_samples_leaf=200,
        # Its own early stopping holds out random rows, which are near-copies of
        # the rows beside them, so it would never notice overfitting.
        early_stopping=False,
        random_state=seed,
    )
    return {
        "loudness": (logistic(), [FEATURES.index("loudness_now")]),
        "logistic": (logistic(), list(range(n_features))),
        "boosting": (boosting, list(range(n_features))),
    }


def recall_by_distance(scores: np.ndarray, data: AcrasWindows) -> dict[str, float]:
    """Recall per distance band, at the threshold that flags 1 negative row in 10."""
    positive = data.target == 1
    threshold = np.quantile(scores[~positive], 0.9)
    recalls = {}
    for low, high in zip(RANGE_BANDS_M, RANGE_BANDS_M[1:]):
        band = positive & (data.min_range_m > low) & (data.min_range_m <= high)
        if band.any():
            recalls[f"{low // 1000}-{high // 1000} km"] = float((scores[band] >= threshold).mean())
    return recalls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the dataset directory")
    parser.add_argument("--out", type=Path, default=None, help="default: data/runs/baseline-<dataset name>")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-weather", action="store_true", help="use the sound features only")
    parser.add_argument("--test", action="store_true", help="also score the test days: only once, at the end")
    args = parser.parse_args()

    for name in ("split.json", "normalization.npz"):
        if not (args.root / name).is_file():
            raise SystemExit(f"{args.root / name} is missing: run scripts/prepare_training.py first")
    suffix = "-no-weather" if args.no_weather else ""
    out = args.out or Path("data/runs") / f"baseline-{args.root.resolve().name}{suffix}"
    names = SOUND_FEATURES if args.no_weather else FEATURES

    spec = read_manifest(args.root)["spec"]
    history, offset, window = (int(spec[k]) for k in ("history_seconds", "offset_seconds", "window_seconds"))
    if history <= offset + window + 1:
        raise SystemExit(f"a history of {history} s leaves no earlier seconds to compare with")

    rows, split = load_rows(args.root), read_split(args.root / "split.json")
    totals = running_totals(args.root)
    parts = ["train", "val"] + (["test"] if args.test else [])
    tables, data, features = {}, {}, {}
    for part in parts:
        tables[part] = rows_for(rows, split, part)
        data[part] = AcrasWindows(args.root, tables[part], history_seconds=history)
        features[part] = make_features(data[part], totals, offset, window)[:, : len(names)]
        print(f"{part:<5} {len(tables[part]):>8,} rows, {data[part].target.mean():.1%} positive")
    print(f"{len(names)} features{' (no weather)' if args.no_weather else ''}")

    # A weather column with no value at all on the train days teaches nothing, and
    # the boosting model refuses it: make it constant everywhere.
    empty = np.isnan(features["train"]).all(axis=0)
    for part in parts:
        features[part][:, empty] = 0.0

    results = {}
    scores_of = {part: {} for part in parts}
    for name, (model, columns) in make_models(args.seed, len(names)).items():
        print(f"training {name}...", flush=True)
        model.fit(features["train"][:, columns], data["train"].target)
        results[name] = {}
        for part in parts:
            scores = model.decision_function(features[part][:, columns])
            scores_of[part][name] = scores
            results[name][part] = evaluate(scores, data[part].target, data[part])
            results[name][part]["recall_by_distance"] = recall_by_distance(scores, data[part])

    for part in parts[1:]:
        print(f"\n{part.upper()} (guessing at random gives AP {data[part].target.mean():.3f})")
        print(f"{'model':<10} {'train AP':>9} {'AP':>6} {'AUC':>6} {'precision':>10} {'recall':>7}")
        for name, result in results.items():
            r = result[part]
            print(f"{name:<10} {result['train']['ap']:>9.3f} {r['ap']:>6.3f} {r['auc']:>6.3f} "
                  f"{r['precision']:>10.3f} {r['recall']:>7.3f}")
        print("\nrecall by closest distance, when 10% of the negative rows raise a false alarm")
        print(pd.DataFrame({n: r[part]["recall_by_distance"] for n, r in results.items()}).T.round(3).to_string())

    out.mkdir(parents=True, exist_ok=True)
    settings = {"dataset": str(args.root), "no_weather": args.no_weather, "features": list(names)}
    (out / "metrics.json").write_text(json.dumps({"settings": settings, **results}, indent=2) + "\n")
    for part in parts[1:]:
        # One line per row, to look at the mistakes afterwards.
        kept = tables[part][["moment", "position", "present", "source", "min_range_m"]]
        kept.assign(**scores_of[part]).to_parquet(out / f"{part}_scores.parquet")
    print(f"\nresults in {out}")


if __name__ == "__main__":
    main()
