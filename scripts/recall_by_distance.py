"""How well a trained checkpoint finds helicopters at each distance.

    python scripts/recall_by_distance.py data/datasets/detection-acras2-8-v3 \
        data/runs/acras-train-NUMBER/best.pt

Scores the validation days only, so the test split stays untouched. Each distance
band is compared against ALL negatives. The model is rebuilt from the checkpoint's
shapes, but the forward pass is the one in the current `model.py`: do not score a
run whose forward pass differed (for example one trained without weather).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from acras.config import DEVICE
from acras.dataset_preparation.dataset import SERIES_COLUMNS
from acras.training.dataset import AcrasWindows, load_rows
from acras.training.model import BinaryClassificationHelicopterModel
from acras.training.splits import read_split, rows_for

BANDS_M = (0, 2000, 3000, 4000, 5000)


def load_model(path: Path) -> BinaryClassificationHelicopterModel:
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint["state_dict"]
    names = tuple(name for name in SERIES_COLUMNS if f"convs.{name}.0.weight" in state)
    convs = [state[f"convs.{names[0]}.{level}.weight"] for level in (0, 2, 4)]
    width = state["positions"].shape[2]
    layers = {key.split(".")[2] for key in state if key.startswith("transformer.layers.")}
    model = BinaryClassificationHelicopterModel(
        series=names,
        history_seconds=checkpoint["history_seconds"],
        pooled_bins=checkpoint.get("pooled_bins", 4),  # absent in checkpoints older than the option
        conv_channels=tuple(w.shape[0] for w in convs),
        kernel_sizes=tuple(w.shape[2] for w in convs),
        single_token_encoder_input_output_d=width,
        n_layers=len(layers),
        ff_multiplier=state["transformer.layers.0.linear1.weight"].shape[0] // width,
    )
    model.load_state_dict(state)
    print(f"checkpoint from epoch {checkpoint['epoch']}, saved val AP {checkpoint['val']['ap']:.3f}")
    return model.to(DEVICE).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the dataset directory")
    parser.add_argument("checkpoint", type=Path, help="best.pt from a run")
    parser.add_argument("--max-rows", type=int, default=None, help="random subset, for a quick try")
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    rows = rows_for(load_rows(args.root), read_split(args.root / "split.json"), "val")
    if args.max_rows and len(rows) > args.max_rows:
        rows = rows.sample(args.max_rows, random_state=0).sort_index().reset_index(drop=True)
    data = AcrasWindows(args.root, rows, history_seconds=model.history_seconds)

    logits = []
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=256, num_workers=4):
            logits.append(model({k: v.to(DEVICE) for k, v in batch.items()}).cpu())
    score = torch.cat(logits).numpy()

    positive = data.target == 1
    negative_scores = score[~positive]
    # The threshold that raises a false alarm on 1 negative row in 10, so that
    # recall is comparable between models whose scores are scaled differently.
    strict = np.quantile(negative_scores, 0.9)
    print(f"\nfalse alarms at threshold 0.5: {(negative_scores >= 0).mean():.1%} of negative rows")
    print(f"{'closest distance':>18} {'rows':>7} {'recall@0.5':>11} {'recall@10%FA':>13} {'AUC':>6}")
    for low, high in zip(BANDS_M, BANDS_M[1:]):
        band = positive & (data.min_range_m > low) & (data.min_range_m <= high)
        if not band.any():
            continue
        labels = np.r_[np.ones(band.sum()), np.zeros(len(negative_scores))]
        auc = roc_auc_score(labels, np.r_[score[band], negative_scores])
        print(f"{low / 1000:>8.0f} to {high / 1000:.0f} km {band.sum():>7} "
              f"{(score[band] >= 0).mean():>11.1%} {(score[band] >= strict).mean():>13.1%} {auc:>6.3f}")


if __name__ == "__main__":
    main()
