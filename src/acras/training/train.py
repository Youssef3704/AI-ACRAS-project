"""The training pipeline: one epoch, evaluation, and `fit`, which runs it all.

`scripts/train.py` only parses arguments and calls `fit`. Everything that
decides how a model is trained lives here, so a notebook or a test can call it
without going through a command line.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader

from ..config import DEVICE
from .dataset import LIVE_SERIES_ACRAS2, ROW_SOURCES, AcrasWindows, load_rows, read_manifest
from .model import BinaryClassificationHelicopterModel
from .plots import save_roc_curve
from .splits import SPLITS, read_split, rows_for

__all__ = ["TrainConfig", "fit", "train_one_epoch", "predict", "evaluate"]


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-2  # AdamW's decoupled decay; 0 turns it into Adam
    clip: float = 1.0  # gradient-norm clip; 0 disables
    patience: int = 5  # epochs without val AP improvement before stopping
    early_stop: bool = True
    workers: int = 4
    seed: int = 0
    max_train_rows: int | None = None  # overfit sanity check
    max_eval_rows: int | None = None  # random subset of val and test, for CPU smoke runs
    max_range_m: float | None = None  # keep only positives that came this close
    train_days_fraction: float = 1.0  # share of the training days to learn from, for a learning curve
    train_stride: int = 1  # keep training rows at least this many seconds apart (60 = no overlap)
    series: tuple[str, ...] = LIVE_SERIES_ACRAS2  # which of a frame's six series the model reads
    history_seconds: int | None = None  # seconds of input; None is what the dataset was built with
    pooled_bins: int = 4  # regions each series' frequency (or angle) axis is averaged into
    train_negatives_fraction: float = 1.0  # share of the training negatives to learn from
    windy_negative_weight: int = 1  # times a windy training negative counts
    out: Path = Path("checkpoints")


def thin_rows(rows: pd.DataFrame, stride: int) -> pd.DataFrame:
    """Keep rows so that, within a station, kept rows are at least `stride` seconds apart.

    Going through each station in time order, a row is kept when it is `stride`
    seconds or more after the last row kept. A row's input is the `t` seconds
    before it, so with `stride >= t` no two kept rows share a frame. Time order is
    by `moment`, not by position in the table.
    """
    seconds = (rows["moment"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy("int64")
    stations = rows["station"].to_numpy()
    order = np.lexsort((seconds, stations))
    keep = np.zeros(len(rows), dtype=bool)
    last_station, last_kept = None, 0
    for i in order:
        if stations[i] != last_station or seconds[i] - last_kept >= stride:
            keep[i] = True
            last_station, last_kept = stations[i], seconds[i]
    return rows[keep].reset_index(drop=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.to(DEVICE, non_blocking=True) for key, value in batch.items()}


def make_loader(dataset: AcrasWindows, batch_size: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=workers > 0,
    )


def train_one_epoch(model, loader, criterion, optimizer, clip: float) -> float:
    model.train()
    total, seen = 0.0, 0
    for batch in loader:
        batch = to_device(batch)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(batch), batch["y"])
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        n = batch["y"].shape[0]
        total += loss.item() * n
        seen += n
    return total / seen


@torch.no_grad()
def predict(model, loader, criterion) -> tuple[np.ndarray, np.ndarray, float]:
    """Logits, labels and mean loss over a loader that is NOT shuffled.

    The order matters: `evaluate` indexes the dataset's `source` array by
    position, so a shuffled loader would pair scores with the wrong pools.
    """
    model.eval()
    logits, labels, total = [], [], 0.0
    for batch in loader:
        batch = to_device(batch)
        out = model(batch)
        total += criterion(out, batch["y"]).item() * batch["y"].shape[0]
        logits.append(out.cpu())
        labels.append(batch["y"].cpu())
    logits = torch.cat(logits).numpy()
    labels = torch.cat(labels).numpy()
    return logits, labels, total / len(labels)


def evaluate(logits: np.ndarray, labels: np.ndarray, dataset: AcrasWindows, threshold: float = 0.5) -> dict:
    """Threshold-free scores, then precision/recall and a per-pool breakdown.

    A single pooled score can be carried by easy negatives, so the breakdown
    reports, per pool, the share predicted positive: recall for `positive`, the
    false-positive rate for every negative pool.
    """
    probs = 1.0 / (1.0 + np.exp(-logits))
    predicted = probs >= threshold
    positive = labels == 1

    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    metrics = {
        "auc": float(roc_auc_score(labels, probs)) if 0 < positive.sum() < len(labels) else float("nan"),
        "ap": float(average_precision_score(labels, probs)) if positive.any() else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
    }
    by_source = {}
    for code, name in enumerate(ROW_SOURCES):
        mask = dataset.source == code
        if mask.any():
            by_source[name] = {"rows": int(mask.sum()), "predicted_positive": float(predicted[mask].mean())}
    metrics["by_source"] = by_source
    return metrics


def fit(root: Path | str, config: TrainConfig) -> dict:
    """Train on the split in `root`, keep the best checkpoint, score test once.

    Returns the test metrics. The checkpoint is chosen on validation average
    precision, so the test split never influences which epoch is kept.
    """
    root = Path(root)
    set_seed(config.seed)
    built = int(read_manifest(root)["spec"]["history_seconds"])
    t = config.history_seconds or built  # a shorter history reads only the last t seconds of a row
    if t > built:
        raise ValueError(f"history of {t} s asked for, but the dataset was built with {built} s")

    rows = load_rows(root)
    # `ring` marks negatives with a helicopter just outside the radius, written
    # by scripts/flag_distant_helicopters.py. Added before the split, which
    # renumbers the rows.
    ring_path = root / "ring.parquet"
    if ring_path.is_file():
        rows["ring"] = pd.read_parquet(ring_path)["ring"].to_numpy()
    split = read_split(root / "split.json")
    parts = {which: rows_for(rows, split, which) for which in SPLITS}
    # Dropped from training only: val and test keep every row, so their scores
    # stay comparable with runs made without the flags.
    if "ring" in rows.columns:
        ring = parts["train"]["ring"]
        print(f"dropping {int(ring.sum())} ambiguous negatives from train")
        parts["train"] = parts["train"][~ring].reset_index(drop=True)
    # A closer-range task, without rebuilding: positives farther than this are
    # left out of every split (not turned into negatives). The share of
    # positives changes with it, so AP is not comparable across ranges.
    if config.max_range_m:
        for which, part in parts.items():
            far = (part["present"] == 1) & (part["min_range_m"] > config.max_range_m)
            print(f"{which}: leaving out {int(far.sum())} positives beyond {config.max_range_m:g} m")
            parts[which] = part[~far].reset_index(drop=True)
    # Whole days, drawn at random so season is not confounded with amount, and
    # nested for one seed: the days of 0.25 are among those of 0.5. Val and test
    # are untouched. Normalisation stays the one computed on all training days.
    if config.train_days_fraction < 1:
        days = np.array(sorted(parts["train"]["group_day"].unique()))
        np.random.default_rng(config.seed).shuffle(days)
        kept = days[: max(1, round(config.train_days_fraction * len(days)))]
        parts["train"] = parts["train"][parts["train"]["group_day"].isin(kept)].reset_index(drop=True)
        print(f"training on {len(kept)} of {len(days)} days, "
              f"{int((parts['train']['present'] == 1).sum())} positive rows")
    # Training rows that do not overlap: at stride 60 and a 60 s history, no two
    # kept rows share a frame. Validation and test are untouched.
    if config.train_stride > 1:
        before = len(parts["train"])
        parts["train"] = thin_rows(parts["train"], config.train_stride)
        print(f"train stride {config.train_stride} s: kept {len(parts['train'])} of {before} rows, "
              f"{int((parts['train']['present'] == 1).sum())} positive")
        if config.train_stride < t:
            print(f"note: stride {config.train_stride} s is shorter than the {t} s history, "
                  f"so kept rows still overlap")
    # How much do negatives matter? Keep every positive and a random share of
    # the negatives. `pos_weight` is computed from what is left.
    if config.train_negatives_fraction < 1:
        train = parts["train"]
        negatives = train.index[train["present"] == 0]
        kept = np.random.default_rng(config.seed).choice(
            negatives, size=round(config.train_negatives_fraction * len(negatives)), replace=False)
        keep = train["present"] == 1
        keep.loc[kept] = True
        parts["train"] = train[keep].reset_index(drop=True)
        print(f"training on {len(kept)} of {len(negatives)} negatives")
    # Wind is where the model does worst: show it windy negatives more often.
    # Repeating a row N times gives it N times the weight of a calm negative in
    # the loss; `pos_weight` then rebalances positives against all of them.
    if config.windy_negative_weight > 1:
        train = parts["train"]
        wind = train["wind_speed_10m"]
        threshold = wind.quantile(2 / 3)
        windy = train[(train["present"] == 0) & (wind > threshold)]
        parts["train"] = pd.concat([train] + [windy] * (config.windy_negative_weight - 1), ignore_index=True)
        print(f"{len(windy)} windy negatives (wind above {threshold:.1f} km/h) "
              f"count {config.windy_negative_weight} times")
    if config.max_train_rows:
        parts["train"] = parts["train"].iloc[: config.max_train_rows]
    if config.max_eval_rows:
        # Sampled, not the first N: rows are ordered by time, so the head of the
        # split is a single stretch of days. Sorted again to keep time order.
        for which in ("val", "test"):
            if len(parts[which]) > config.max_eval_rows:
                parts[which] = (
                    parts[which].sample(config.max_eval_rows, random_state=config.seed)
                    .sort_index()
                    .reset_index(drop=True)
                )

    datasets = {which: AcrasWindows(root, part, history_seconds=t) for which, part in parts.items()}
    loaders = {
        which: make_loader(ds, config.batch_size, shuffle=(which == "train"), workers=config.workers)
        for which, ds in datasets.items()
    }
    print({which: len(ds) for which, ds in datasets.items()}, f"device={DEVICE}")

    model = BinaryClassificationHelicopterModel(series=config.series, history_seconds=t,
                                                pooled_bins=config.pooled_bins).to(DEVICE)
    print(f"inputs: {', '.join(config.series)}, last {t} s, {config.pooled_bins} pooled bins")
    # Negatives per positive in the TRAIN split only; val and test are scored
    # with the same weight so their losses are comparable to train's.
    pos_weight = torch.tensor(datasets["train"].positive_weight(), device=DEVICE)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    config.out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = config.out / "best.pt"
    best_ap, bad_epochs = -1.0, 0

    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, config.clip)
        logits, labels, val_loss = predict(model, loaders["val"], criterion)
        val = evaluate(logits, labels, datasets["val"])
        print(f"epoch {epoch:3d}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  "
              f"AUC {val['auc']:.3f}  AP {val['ap']:.3f}  "
              f"P {val['precision']:.3f}  R {val['recall']:.3f}", flush=True)

        # A NaN AP compares False, so it counts as no improvement.
        if val["ap"] > best_ap:
            best_ap, bad_epochs = val["ap"], 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                        "history_seconds": t, "pooled_bins": config.pooled_bins, "val": val}, checkpoint_path)
        else:
            bad_epochs += 1
            if config.early_stop and bad_epochs >= config.patience:
                print(f"no val AP improvement for {config.patience} epochs; stopping")
                break

    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE)["state_dict"])
    # AUC of each range against all negatives does not depend on how many
    # positives there are, so runs with different --max-range compare here.
    val_logits, val_labels, _ = predict(model, loaders["val"], criterion)
    ranges = datasets["val"].min_range_m
    print("\nbest epoch, val AUC by closest distance (against all negatives)")
    for low, high in ((0, 2000), (2000, 3000), (0, 3000), (3000, 5000)):
        keep = (val_labels == 0) | ((ranges > low) & (ranges <= high))
        if 0 < val_labels[keep].sum() < keep.sum():
            print(f"  {low / 1000:g}-{high / 1000:g} km  {int(val_labels[keep].sum()):>6} rows  "
                  f"AUC {roc_auc_score(val_labels[keep], val_logits[keep]):.3f}")

    # The test split is scored once, from the best validation checkpoint.
    logits, labels, test_loss = predict(model, loaders["test"], criterion)
    test = evaluate(logits, labels, datasets["test"])
    print(f"\nTEST  loss {test_loss:.4f}  AUC {test['auc']:.3f}  AP {test['ap']:.3f}  "
          f"P {test['precision']:.3f}  R {test['recall']:.3f}")
    print(json.dumps(test["by_source"], indent=2))

    # The threshold (a logit) with the best F1 on val. Chosen and measured on the
    # same rows, so slightly optimistic.
    precision, recall, thresholds = precision_recall_curve(val_labels, val_logits)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.argmax(f1[:-1]))
    threshold = float(thresholds[best])
    test["val_best_f1"] = {"f1": float(f1[best]), "precision": float(precision[best]),
                           "recall": float(recall[best]), "threshold_logit": threshold}
    print(f"\nbest val F1 {f1[best]:.3f}  P {precision[best]:.3f}  R {recall[best]:.3f}  "
          f"at logit {threshold:.2f}  (share positive in val {val_labels.mean():.1%})")

    (config.out / "test_metrics.json").write_text(json.dumps(test, indent=2) + "\n")
    np.savez_compressed(config.out / "val_scores.npz", logits=val_logits, labels=val_labels)
    try:
        save_roc_curve(val_logits, val_labels, config.out / "val_roc.png", threshold)
    except ImportError:
        print("matplotlib is not installed: no ROC image (val_scores.npz has the scores)")
    return test
