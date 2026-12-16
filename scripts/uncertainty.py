"""How far can the scores move by chance? Day-level bootstrap of AUC and AP.

    python scripts/uncertainty.py data/datasets/detection-acras2-8-v3 \
        data/runs/acras2-8_vlfspec_60s_job5267939 data/runs/baseline-acras2-8-v3

Compares the network and the baselines on the same validation and test rows.
Rows of one day are correlated (overlapping windows, one weather), so the
bootstrap resamples whole days, not rows. For each of `--resamples` draws it
recomputes AUC and AP of every model and the network's gain over boosting, then
prints the median and the 2.5-97.5 % interval.

The network's test scores are computed from `best.pt` and saved beside it as
`test_scores.npz` (a run made by `train.py` keeps only the validation scores).
Baseline scores come from `scripts/baseline.py --test`.

No GPU needed. Intervals say how much the score depends on which days landed in
the split; they do not include the variation between training seeds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from acras.training.dataset import AcrasWindows, load_rows
from acras.training.model import BinaryClassificationHelicopterModel
from acras.training.splits import read_split, rows_for
from acras.training.train import make_loader, predict


def network_test_scores(root: Path, run: Path, series: list[str], workers: int) -> np.ndarray:
    """Logits of the best checkpoint on the test rows, cached in the run folder."""
    cache = run / "test_scores.npz"
    if cache.is_file():
        return np.load(cache)["logits"]
    checkpoint = torch.load(run / "best.pt", map_location="cpu")
    rows = load_rows(root)
    test = rows_for(rows, read_split(root / "split.json"), "test")
    data = AcrasWindows(root, test, history_seconds=checkpoint["history_seconds"])
    model = BinaryClassificationHelicopterModel(
        series=series, history_seconds=checkpoint["history_seconds"], pooled_bins=checkpoint.get("pooled_bins", 4)  # older checkpoints do not store it
    )
    model.load_state_dict(checkpoint["state_dict"])
    logits, labels, _ = predict(model, make_loader(data, 256, shuffle=False, workers=workers), torch.nn.BCEWithLogitsLoss())
    np.savez_compressed(cache, logits=logits, labels=labels)
    return logits


def bootstrap(days: np.ndarray, labels: np.ndarray, scores: dict[str, np.ndarray], draws: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(days, return_inverse=True)
    by_day = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    out = {f"{name} {metric}": [] for name in scores for metric in ("AUC", "AP")}
    out["network - boosting AP"], out["network - boosting AUC"] = [], []
    for _ in range(draws):
        picked = np.concatenate([by_day[i] for i in rng.integers(0, len(unique), len(unique))])
        y = labels[picked]
        if y.min() == y.max():
            continue
        values = {}
        for name, s in scores.items():
            values[name] = (roc_auc_score(y, s[picked]), average_precision_score(y, s[picked]))
            out[f"{name} AUC"].append(values[name][0])
            out[f"{name} AP"].append(values[name][1])
        out["network - boosting AUC"].append(values["network"][0] - values["boosting"][0])
        out["network - boosting AP"].append(values["network"][1] - values["boosting"][1])
    return pd.DataFrame(out)


def report(title: str, days, labels, scores, draws, seed) -> None:
    point = {name: (roc_auc_score(labels, s), average_precision_score(labels, s)) for name, s in scores.items()}
    boot = bootstrap(days, labels, scores, draws, seed)
    print(f"\n{title}: {len(labels)} rows, {len(np.unique(days))} days, {draws} resamples of days")
    print(f"{'model':<22}{'AUC':>8}{'  95% interval':>18}{'AP':>8}{'  95% interval':>18}")
    for name in scores:
        a, b = boot[f"{name} AUC"], boot[f"{name} AP"]
        print(f"{name:<22}{point[name][0]:>8.3f}  [{a.quantile(.025):.3f}, {a.quantile(.975):.3f}]"
              f"{point[name][1]:>8.3f}  [{b.quantile(.025):.3f}, {b.quantile(.975):.3f}]")
    for metric in ("AUC", "AP"):
        d = boot[f"network - boosting {metric}"]
        print(f"network - boosting {metric}: {point['network'][0 if metric == 'AUC' else 1] - point['boosting'][0 if metric == 'AUC' else 1]:+.3f}"
              f"  [{d.quantile(.025):+.3f}, {d.quantile(.975):+.3f}]  "
              f"network better in {(d > 0).mean():.0%} of resamples")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the dataset directory")
    parser.add_argument("run", type=Path, help="the network run directory (best.pt, val_scores.npz)")
    parser.add_argument("baseline", type=Path, help="the baseline directory (val_scores.parquet, test_scores.parquet)")
    parser.add_argument("--series", nargs="+", default=["vlfSpectrogram"])
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = load_rows(args.root)
    split = read_split(args.root / "split.json")
    for which in ("val", "test"):
        part = rows_for(rows, split, which)
        base = pd.read_parquet(args.baseline / f"{which}_scores.parquet")
        if len(base) != len(part) or not (base["moment"].to_numpy() == part["moment"].to_numpy()).all():
            raise SystemExit(f"{which}: the baseline scores are not on the network's rows")
        labels = part["present"].to_numpy().astype(int)
        logits = (np.load(args.run / "val_scores.npz")["logits"] if which == "val"
                  else network_test_scores(args.root, args.run, args.series, args.workers))
        scores = {"network": logits, "boosting": base["boosting"].to_numpy(),
                  "logistic": base["logistic"].to_numpy(), "loudness": base["loudness"].to_numpy()}
        days = pd.to_datetime(part["moment"]).dt.strftime("%Y-%m-%d").to_numpy()
        report(f"{which.upper()}  {args.run.name}", days, labels, scores, args.resamples, args.seed)


if __name__ == "__main__":
    main()
