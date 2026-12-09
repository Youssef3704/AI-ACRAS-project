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
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from ..config import DEVICE
from .dataset import ROW_SOURCES, AcrasWindows, load_rows, read_manifest
from .model import BinaryClassificationHelicopterModel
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
    out: Path = Path("checkpoints")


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
    t = int(read_manifest(root)["spec"]["history_seconds"])

    rows = load_rows(root)
    split = read_split(root / "split.json")
    parts = {which: rows_for(rows, split, which) for which in SPLITS}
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

    model = BinaryClassificationHelicopterModel(history_seconds=t).to(DEVICE)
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
                        "history_seconds": t, "val": val}, checkpoint_path)
        else:
            bad_epochs += 1
            if config.early_stop and bad_epochs >= config.patience:
                print(f"no val AP improvement for {config.patience} epochs; stopping")
                break

    # The test split is scored once, from the best validation checkpoint.
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE)["state_dict"])
    logits, labels, test_loss = predict(model, loaders["test"], criterion)
    test = evaluate(logits, labels, datasets["test"])
    print(f"\nTEST  loss {test_loss:.4f}  AUC {test['auc']:.3f}  AP {test['ap']:.3f}  "
          f"P {test['precision']:.3f}  R {test['recall']:.3f}")
    print(json.dumps(test["by_source"], indent=2))
    (config.out / "test_metrics.json").write_text(json.dumps(test, indent=2) + "\n")
    return test
